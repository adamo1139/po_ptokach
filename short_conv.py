"""Packed depthwise causal convolution for LFM3, channels last."""

import torch
import triton
import triton.language as tl


@triton.jit
def _causal(
    X,
    W,
    Seq,
    Out,
    Dy,
    Dw,
    N,
    C: tl.constexpr,
    K: tl.constexpr,
    BACKWARD: tl.constexpr,
    T: tl.constexpr,
    D: tl.constexpr,
):
    t = tl.program_id(0) * T + tl.arange(0, T)
    c = tl.program_id(1) * D + tl.arange(0, D)
    idx = t[:, None] * C + c[None, :]
    valid = (t[:, None] < N) & (c[None, :] < C)
    segment = tl.load(Seq + t, t < N, -1)
    result = tl.full((T, D), 0.0, tl.float32)
    if BACKWARD:
        x = tl.load(X + idx, valid, 0.0).to(tl.float32)
    for lag in tl.static_range(K):
        # Forward reads the past. The transposed operator reads the future.
        other = t + lag if BACKWARD else t - lag
        same = tl.load(Seq + other, (other >= 0) & (other < N), -2) == segment
        address = other[:, None] * C + c[None, :]
        w = tl.load(W + c * K + K - 1 - lag, c < C, 0.0).to(tl.float32)
        if BACKWARD:
            value = tl.load(Dy + address, valid & same[:, None], 0.0).to(tl.float32)
            partial = tl.sum(x * value, axis=0)
            tl.store(
                Dw + tl.program_id(0) * C * K + c * K + K - 1 - lag, partial, c < C
            )
        else:
            value = tl.load(X + address, valid & same[:, None], 0.0).to(tl.float32)
        result += value * w[None, :]
    tl.store(Out + idx, result, valid)


class PackedConv(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, seq):
        n, c = x.shape
        k = w.shape[1]
        x, w, seq = x.contiguous(), w.contiguous(), seq.contiguous()
        ctx.save_for_backward(x, w, seq)
        out = torch.empty_like(x)
        _causal[(triton.cdiv(n, 32), triton.cdiv(c, 64))](
            x, w, seq, out, None, None, n, c, k, False, 32, 64
        )
        return out

    @staticmethod
    def backward(ctx, dy):
        x, w, seq = ctx.saved_tensors
        n, c = x.shape
        k = w.shape[1]
        dx = torch.empty_like(x)
        dw = torch.empty(
            (triton.cdiv(n, 32), c, k), device=x.device, dtype=torch.float32
        )
        _causal[(dw.shape[0], triton.cdiv(c, 64))](
            x, w, seq, dx, dy.contiguous(), dw, n, c, k, True, 32, 64
        )
        return dx, dw.sum(0).to(w.dtype), None


def short_conv_forward(
    self, hidden_states, *, conv_layout, cache=None, attention_mask=None, **kwargs
):
    if cache is not None or hidden_states.size(0) != 1 or attention_mask is not None:
        raise ValueError(
            "Packed convolution requires one unpadded training sequence without KV cache"
        )
    b, c, x = self.in_proj(hidden_states[0]).chunk(3, dim=-1)
    y = PackedConv.apply(b * x, self.conv.weight[:, 0, :], conv_layout)
    return self.out_proj(c * y).unsqueeze(0)
