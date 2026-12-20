"""LFM3 packed training with optimized and reference kernels."""

from types import MethodType
import torch
from torch.nn import functional as F
from transformers.models.lfm3.modeling_lfm3 import Lfm3ShortConv, Lfm3MLP, Lfm3RMSNorm


def install_packed_conv(model):
    from short_conv import short_conv_forward

    for module in model.modules():
        if isinstance(module, Lfm3ShortConv):
            if module.conv.bias is not None:
                raise ValueError("Packed kernel expects bias-free convolutions")
            module.forward = MethodType(short_conv_forward, module)
    model._packed_triton = True


def configure_model(
    model,
    *,
    triton_conv=True,
    liger=True,
    compile_blocks=True,
    keep_layers=0,
    compile_backend="inductor",
    cuda_graphs=False,
):
    """Install training-only forwards without changing checkpoint parameter names."""
    layers = model.model.layers
    if not 0 <= keep_layers <= len(layers):
        raise ValueError("Invalid number of non-checkpointed layers")
    if triton_conv:
        install_packed_conv(model)
    else:
        isolate_convolutions(model)

    if liger:
        from liger_kernel.ops import LigerSiLUMulFunction
        from liger_kernel.transformers.rms_norm import LigerRMSNorm

        def mlp(self, x):
            return self.w2(LigerSiLUMulFunction.apply(self.w1(x), self.w3(x), 1.0, 1.0))

        for module in list(model.modules()):
            if isinstance(module, Lfm3MLP):
                module.forward = MethodType(mlp, module)
            for name, child in list(module.named_children()):
                if isinstance(child, Lfm3RMSNorm):
                    norm = LigerRMSNorm(
                        child.weight.numel(),
                        eps=child.variance_epsilon,
                        casting_mode="llama",
                        in_place=False,
                    )
                    norm.weight = child.weight
                    setattr(module, name, norm)

    # Keep a tunable number of blocks' activations for backward. At 16k even
    # one extra block can cost GiBs, so allow single-layer increments.
    model.activation_checkpointing_enable()
    for i, layer in enumerate(layers):
        if i >= len(layers) - keep_layers:
            layer.gradient_checkpointing = False
        if compile_blocks:
            layer.forward = torch.compile(
                layer.forward,
                dynamic=True,
                backend=compile_backend,
                mode="reduce-overhead" if cuda_graphs else None,
            )


def fused_loss():
    from liger_kernel.transformers.fused_linear_cross_entropy import (
        LigerFusedLinearCrossEntropyLoss,
    )

    return LigerFusedLinearCrossEntropyLoss(reduction="sum")


def weighted_projection(head, hidden, batch, denominator, loss_fn):
    """Accumulate each distinct weight separately, freeing its head gradient immediately."""
    leaf = hidden.detach().requires_grad_()
    weights = batch["weights"][0]
    labels = batch["labels"][0].to(hidden.device)
    total = hidden.new_zeros((), dtype=torch.float32)
    for weight in torch.unique(weights):
        # The packed loader supplies weights on CPU, avoiding GPU nonzero syncs.
        idx = torch.where(weights == weight)[0].to(hidden.device)
        loss = loss_fn(
            head.weight, leaf.index_select(0, idx), labels.index_select(0, idx)
        )
        scaled = loss.float() * (float(weight) / denominator)
        scaled.backward()
        total += scaled.detach()
        del loss, scaled
    hidden.backward(leaf.grad)
    return total


def isolate_convolutions(model):
    # The torch convolution fallback does not consume seq_idx. Insert enough
    # zeros to flush its causal history, only inside the convolution branch.
    def before(module, args, kwargs):
        indices, size = kwargs["conv_layout"]
        x = args[0] if args else kwargs["hidden_states"]
        if size == x.size(1):
            return
        padded = x.new_zeros(1, size, x.size(2)).index_copy_(1, indices, x)
        if args:
            return (padded,), kwargs
        return args, dict(kwargs, hidden_states=padded)

    def after(module, args, kwargs, out):
        indices, size = kwargs["conv_layout"]
        if size != indices.numel():
            return out.index_select(1, indices)

    count = 0
    for module in model.modules():
        if isinstance(module, Lfm3ShortConv):
            if module.in_proj.bias is not None:
                raise ValueError(
                    "This packed path assumes bias-free convolution inputs"
                )
            module.register_forward_pre_hook(before, with_kwargs=True)
            module.register_forward_hook(after, with_kwargs=True)
            count += 1
    if not count:
        raise ValueError("No LFM3 convolution layers found")


def forward(model, batch):
    device = model.device
    seq = batch["seq_idx"][0]
    if getattr(model, "_packed_triton", False):
        layout = seq.to(device)
    else:
        gap = model.config.conv_L_cache - 1
        indices = torch.arange(len(seq)) + gap * seq
        layout = (indices.to(device), int(indices[-1]) + 1)
    kwargs = dict(
        input_ids=batch["input_ids"].to(device),
        position_ids=batch["position_ids"].to(device),
        conv_layout=layout,
        use_cache=False,
    )
    if model.config._attn_implementation in (
        "flash_attention_2",
        "kernels-community/flash-attn2",
    ):
        pos = batch["position_ids"][0]
        cu = torch.cat([torch.where(pos == 0)[0], torch.tensor([len(pos)])]).to(
            device, dtype=torch.int32
        )
        maximum = int(pos.max()) + 1
        kwargs.update(
            cu_seq_lens_q=cu,
            cu_seq_lens_k=cu,
            max_length_q=maximum,
            max_length_k=maximum,
        )
    return model.model(**kwargs).last_hidden_state[0]


def backward(model, batch, denominator, chunk=512, loss_fn=None, *, offload=False):
    if offload:
        # Only offload tensors saved by the backbone forward. Keep the head
        # and checkpoint recomputation on GPU, including the full attention span.
        with torch.autograd.graph.save_on_cpu(pin_memory=model.device.type == "cuda"):
            hidden = forward(model, batch)
    else:
        hidden = forward(model, batch)
    if loss_fn is not None:
        return weighted_projection(model.lm_head, hidden, batch, denominator, loss_fn)
    labels = batch["labels"][0].to(hidden.device)
    weights = batch["weights"][0].to(hidden.device)
    # Backpropagate through the expensive backbone only once. The full
    # 16k x 128k logit tensor alone would take ~4 GiB in BF16.
    leaf = hidden.detach().requires_grad_()
    total = hidden.new_zeros((), dtype=torch.float32)
    for i in range(0, len(hidden), chunk):
        sl = slice(i, i + chunk)
        losses = F.cross_entropy(
            model.lm_head(leaf[sl]).float(), labels[sl], reduction="none"
        )
        loss = (losses * weights[sl]).sum() / denominator
        loss.backward()
        total += loss.detach()
    hidden.backward(leaf.grad)
    return total
