"""Two-stage LFM3 training with a complete rollout replica on each GPU."""

from contextlib import nullcontext
from datetime import timedelta

import torch
import torch.distributed as dist
from transformers.masking_utils import (
    create_causal_mask,
    create_recurrent_attention_mask,
    create_sliding_window_causal_mask,
)


class ResponseMSE(torch.autograd.Function):
    """Mean over tokens and width. Keep only BF16 states across layers."""

    @staticmethod
    def forward(ctx, x, target):
        if x.shape != target.shape or not x.numel():
            raise ValueError("Invalid response states")
        ctx.save_for_backward(x, target)
        total = x.new_zeros((), dtype=torch.float32)
        for a, b in zip(x.split(512), target.split(512), strict=True):
            total += (a.float() - b.float()).square_().sum()
        return total / x.numel()

    @staticmethod
    def backward(ctx, grad):
        x, target = ctx.saved_tensors
        scale = grad * (2 / x.numel())
        dx = torch.empty_like(x)
        for i in range(0, len(x), 512):
            sl = slice(i, i + 512)
            dx[sl] = (x[sl].float() - target[sl].float()) * scale
        return dx, None


class Stage(torch.nn.Module):
    """Own disjoint modules of a tied LFM3. Use the same masks and RoPE as Lfm3Model."""

    def __init__(self, model, stage):
        super().__init__()
        self.config = model.config
        self.stage = stage
        net = model.model
        if (
            stage not in (0, 1)
            or len(net.layers) < 2
            or model.lm_head.weight is not net.embed_tokens.weight
        ):
            raise ValueError("Expected tied LFM3 and two stages")
        mid = len(net.layers) // 2
        span = slice(0, mid) if stage == 0 else slice(mid, None)
        self.embed_tokens = net.embed_tokens if stage == 0 else None
        self.layers = net.layers[span]
        self.types = self.config.layer_types[span]
        self.rotary_emb = net.rotary_emb
        self.norm = net.embedding_norm if stage == 1 else None
        self.sites = len(net.layers) + 1

    def get_input_embeddings(self):
        return self.embed_tokens

    def get_output_embeddings(self):
        return None  # The head is tied to the embedding on stage zero.

    def forward(self, inputs, start, targets=None):
        x = self.embed_tokens(inputs) if self.embed_tokens is not None else inputs
        if x.shape[0] != 1 or not 0 < start < x.shape[1]:
            raise ValueError("Expected one unpadded trajectory and nonempty response")
        pos = torch.arange(x.shape[1], device=x.device).unsqueeze(0)
        make = {
            "full_attention": create_causal_mask,
            "sliding_attention": create_sliding_window_causal_mask,
            "conv": create_recurrent_attention_mask,
        }
        masks = {
            k: make[k](
                config=self.config,
                inputs_embeds=x,
                attention_mask=None,
                cache=None,
                position_ids=pos,
            )
            for k in set(self.types)
        }
        rope = {
            k: self.rotary_emb(x, position_ids=pos, layer_type=k)
            for k in self.rotary_emb.layer_types
        }
        outputs = []
        for layer, kind in zip(self.layers, self.types, strict=True):
            x = layer(
                x,
                attention_mask=masks[kind],
                position_embeddings=rope.get(kind),
                position_ids=pos,
                cache=None,
            )
            outputs.append(x[0, start:].clone())
        if self.norm is not None:
            outputs.append(self.norm(x[:, start:])[0])
        if targets is None:
            return x, outputs
        loss = (
            torch.stack(
                [ResponseMSE.apply(a, b) for a, b in zip(outputs, targets, strict=True)]
            ).sum()
            / self.sites
        )
        return x, loss


def groups(rank, world):
    if world < 2 or world % 2:
        raise ValueError("PP=2 requires an even GPU count")
    for ranks in (list(range(0, world, 2)), list(range(1, world, 2))):
        group = dist.new_group(ranks, timeout=timedelta(minutes=60))
        if rank in ranks:
            data = group
    for first in range(0, world, 2):
        group = dist.new_group([first, first + 1], timeout=timedelta(minutes=60))
        if first == rank // 2 * 2:
            pair = group
    return data, pair


def share_samples(local, pair, device, capacity, context):
    # Exchange integer trajectories once, without pickling or per-token collectives.
    packet = torch.zeros((capacity, context + 3), dtype=torch.int32, device=device)
    for i, (prompt, response, turns) in enumerate(local):
        ids = prompt + response
        packet[i, : len(ids) + 3] = torch.tensor(
            [len(prompt), len(ids), turns, *ids], dtype=torch.int32, device=device
        )
    both = torch.empty((2 * capacity, context + 3), dtype=torch.int32, device=device)
    dist.all_gather_into_tensor(both, packet, group=pair)
    return [
        (row[3 : 3 + n].long().unsqueeze(0), start, turns)
        for row, (start, n, turns) in zip(both, both[:, :3].tolist(), strict=True)
        if n
    ]


def pipeline(policy, teacher, samples, scale, pair, rank, overlap_tokens=16384):
    """Overlap stage 0's next forward with stage 1's forward/backward.
    Limit the combined length of two live graphs. Drain before the last
    microbatch so DDP reduces exactly once per update.
    """
    first = rank - rank % 2
    stage = rank % 2
    metrics = torch.zeros(2, device=samples[0][0].device)

    def back(pending):
        output, loss, grad = pending
        torch.autograd.backward((output, loss), (grad, None))

    def receive(output):
        grad = torch.empty_like(output)
        dist.broadcast(grad, src=first + 1, group=pair)
        return grad

    pending = None
    for i, (ids, start, weight) in enumerate(samples):
        final = i == len(samples) - 1
        with nullcontext() if final else policy.no_sync():
            if stage == 0:
                x = y = ids
            else:
                wire = torch.empty(
                    (2, 1, ids.size(1), teacher.config.hidden_size),
                    dtype=next(teacher.parameters()).dtype,
                    device=ids.device,
                )
                dist.broadcast(wire, src=first, group=pair)
                x = wire[0].detach().requires_grad_()
                y = wire[1]
            with torch.no_grad():
                boundary, targets = teacher(y, start)
            output, mse = policy(x, start, targets)
            loss = mse * (scale * weight)
            metrics[0] += mse.detach()
            metrics[1] += mse.detach() * weight
            if stage == 1:
                loss.backward()
                dist.broadcast(x.grad, src=first + 1, group=pair)
            else:
                if pending is not None:
                    grad = receive(pending[0])
                wire = torch.stack([output.detach(), boundary])
                dist.broadcast(wire, src=first, group=pair)
                del wire, boundary, targets
                if pending is not None:
                    back((*pending, grad))
                    del grad
                pending = (output, loss)
                # The peer is already sending this gradient. Receive it now
                # if overlapping the next graph would exceed our token budget.
                if (
                    i >= len(samples) - 2
                    or ids.size(1) + samples[i + 1][0].size(1) > overlap_tokens
                ):
                    back((*pending, receive(output)))
                    pending = None
            if stage == 1:
                del targets, wire, boundary
            del output, loss, mse, x, y
    return metrics


@torch.no_grad()
def clip_pair(params, pair):
    norms = torch.stack(
        [torch.linalg.vector_norm(p.grad, dtype=torch.float32) for p in params]
    )
    total = norms.square().sum()
    dist.all_reduce(total, group=pair)
    norm = total.sqrt()
    if not torch.isfinite(norm):
        raise FloatingPointError("Nonfinite full model gradient")
    torch._foreach_mul_([p.grad for p in params], (1 / (norm + 1e-6)).clamp(max=1))
    return norm


@torch.no_grad()
def refresh(stages, pair, rank):
    # Each stage has already synchronized gradients across its DP replicas.
    # Only the peer needs a copy for next-step generation and HF export.
    for i, stage in enumerate(stages):
        for p in stage.parameters():
            dist.broadcast(p.detach(), src=rank - rank % 2 + i, group=pair)
