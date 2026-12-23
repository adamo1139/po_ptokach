"""LFM3 auxiliary outputs for the single-device, in-process vLLM worker."""

from functools import wraps


def enable_lfm3_capture(cls, target_ids):
    if getattr(cls, "supports_eagle3", False):
        return
    if tuple(target_ids) != (2, 6, 10, 18, 22):
        raise ValueError(f"Unexpected DFlash2 target layers: {target_ids}")
    # vLLM numbers hidden states from the embedding output at index zero.
    expected = tuple(i + 1 for i in target_ids)
    original = cls.forward

    def set_layers(self, layers):
        if tuple(layers) != expected:
            raise ValueError(f"Expected LFM3 hidden states {expected}, got {layers}")
        if hasattr(self, "_oprd_aux"):
            return
        self._oprd_aux = []

        def capture(block, inputs, output):
            index = len(self._oprd_aux)
            if (
                index >= len(target_ids)
                or block is not self.model.layers[target_ids[index]]
            ):
                raise RuntimeError("Unexpected LFM3 capture order")
            delta, residual = output
            # Materialize before the next fused RMSNorm updates the residual.
            self._oprd_aux.append(
                delta + residual if residual is not None else delta.clone()
            )

        for i in target_ids:
            self.model.layers[i].register_forward_hook(capture)

    @wraps(original)
    def forward(self, *args, **kwargs):
        if not hasattr(self, "_oprd_aux"):
            return original(self, *args, **kwargs)
        try:
            result = original(self, *args, **kwargs)
            if len(self._oprd_aux) != len(expected):
                raise RuntimeError(
                    f"Captured {len(self._oprd_aux)} of {len(expected)} LFM3 states"
                )
            return result, self._oprd_aux
        finally:
            self._oprd_aux = []

    cls.forward = forward
    cls.set_aux_hidden_state_layers = set_layers
    cls.get_eagle3_default_aux_hidden_state_layers = lambda self: expected
    cls.has_own_lm_head = getattr(cls, "has_own_lm_head", False)
    cls.has_own_embed_tokens = getattr(cls, "has_own_embed_tokens", False)
    cls.supports_eagle3 = True
