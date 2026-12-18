"""LFM3 packed forward and vocabulary-chunked backward."""

import torch
from torch.nn import functional as F
from transformers.models.lfm3.modeling_lfm3 import Lfm3ShortConv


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
    gap = model.config.conv_L_cache - 1
    indices = torch.arange(len(seq)) + gap * seq
    kwargs = dict(
        input_ids=batch["input_ids"].to(device),
        position_ids=batch["position_ids"].to(device),
        conv_layout=(indices.to(device), int(indices[-1]) + 1),
        use_cache=False,
    )
    if model.config._attn_implementation == "flash_attention_2":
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


def backward(model, batch, denominator, chunk=512):
    hidden = forward(model, batch)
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
