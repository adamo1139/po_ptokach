"""One local optimizer per rank, sharded Nesterov outer state."""

import torch
import torch.distributed as dist
from torch.optim._muon import muon


def nesterov(snapshot, velocity, mean, lr, momentum):
    delta = snapshot - mean
    velocity.mul_(momentum).add_(delta)
    snapshot.add_(delta, alpha=-lr).add_(velocity, alpha=-lr * momentum)


def batched_muon(params, residuals, buffers, lr):
    """Same Newton-Schulz polynomial as torch.optim.Muon, one norm per matrix."""
    grads = [p.grad for p in params]
    torch._foreach_lerp_(buffers, grads, 1 - 0.95)
    g = torch.stack(torch._foreach_lerp(grads, buffers, 0.95))
    rows, cols = g.shape[-2:]
    if rows > cols:
        g = g.transpose(1, 2)
    g.div_(torch.linalg.vector_norm(g, dim=(-2, -1), keepdim=True).clamp_min_(1e-7))
    for _ in range(5):
        gram = torch.bmm(g, g.transpose(1, 2))
        poly = torch.baddbmm(gram, gram, gram, beta=-4.775, alpha=2.0315)
        g = torch.baddbmm(g, poly, g, beta=3.4445)
    if rows > cols:
        g = g.transpose(1, 2)
    adjusted = lr * 0.2 * max(rows, cols) ** 0.5
    for p, low, update in zip(params, residuals, g.unbind()):
        x = p.float().add_(low).mul_(1 - lr * 0.01).add_(update, alpha=-adjusted)
        p.copy_(x)
        low.copy_(x.sub_(p))
        p.grad = None


class Local:
    def __init__(self, model, batch_size=1, fused_adam=False):
        excluded = {
            model.get_input_embeddings().weight,
            model.get_output_embeddings().weight,
        }
        self.matrices = [
            p for p in model.parameters() if p.ndim == 2 and p not in excluded
        ]
        if any(p.dtype != torch.bfloat16 for p in self.matrices):
            raise TypeError("Muon matrix weights must be BF16")
        matrices = set(self.matrices)
        self.other = [p for p in model.parameters() if p not in matrices]
        # Keep low bits of matrix weights separately so small updates survive BF16 rounding.
        self.low = [torch.zeros_like(p) for p in self.matrices]
        self.momentum = [torch.zeros_like(p) for p in self.matrices]
        if batch_size < 1:
            raise ValueError("Muon batch size must be positive")
        groups = {}
        for i, p in enumerate(self.matrices):
            groups.setdefault(p.shape, []).append(i)
        self.groups = [
            indices[j : j + batch_size]
            for indices in groups.values()
            for j in range(0, len(indices), batch_size)
        ]
        self.master = [p.detach().float().clone() for p in self.other]
        self.adam = torch.optim.AdamW(
            self.master,
            betas=(0.9, 0.95),
            weight_decay=0,
            foreach=False,
            fused=fused_adam,
        )

    @torch.no_grad()
    def step(self, lr):
        for group in self.groups:
            if len(group) > 1:
                batched_muon(
                    [self.matrices[i] for i in group],
                    [self.low[i] for i in group],
                    [self.momentum[i] for i in group],
                    lr,
                )
                continue
            i = group[0]
            p, low, buf = self.matrices[i], self.low[i], self.momentum[i]
            x = p.float().add_(low)
            muon(
                [x],
                [p.grad],
                [buf],
                lr=lr,
                weight_decay=0.01,
                momentum=0.95,
                nesterov=True,
                ns_coefficients=(3.4445, -4.775, 2.0315),
                ns_steps=5,
                eps=1e-7,
                adjust_lr_fn="match_rms_adamw",
                has_complex=False,
            )
            p.copy_(x)
            low.copy_(x.sub_(p))
            p.grad = None
        for p, x in zip(self.other, self.master):
            x.grad = p.grad.float()
            p.grad = None
        self.adam.param_groups[0]["lr"] = lr
        self.adam.step()
        self.adam.zero_grad(set_to_none=True)
        for p, x in zip(self.other, self.master):
            p.copy_(x)

    def state_dict(self):
        return dict(
            low=self.low,
            momentum=self.momentum,
            master=self.master,
            adam=self.adam.state_dict(),
        )

    def load_state_dict(self, state):
        for key in ("low", "momentum", "master"):
            for dst, src in zip(getattr(self, key), state[key], strict=True):
                dst.copy_(src)
        self.adam.load_state_dict(state["adam"])


class Outer:
    """Reduce FP32 weights in chunks. Snapshot minus mean equals mean delta."""

    def __init__(self, inner, rank, world):
        self.inner = inner
        self.rank, self.world = rank, world
        self.snapshot = []
        for x in self.chunks():
            self.snapshot.append(x.chunk(world)[rank].clone())
        self.velocity = [torch.zeros_like(x) for x in self.snapshot]

    @torch.no_grad()
    def chunks(self, write=False):
        for params, states, split in [
            (self.inner.matrices, self.inner.low, True),
            (self.inner.other, self.inner.master, False),
        ]:
            for p, state in zip(params, states):
                for w, s in zip(p.view(-1).split(2**24), state.view(-1).split(2**24)):
                    size = w.numel()
                    x = w.float().add_(s) if split else s.clone()
                    x = torch.nn.functional.pad(x, (0, (-size) % self.world))
                    yield x
                    if write:
                        w.copy_(x[:size])
                        s.copy_(x[:size] - w if split else x[:size])

    @torch.no_grad()
    def sync(self, lr=0.7, momentum=0.6):
        for x, ref, v in zip(
            self.chunks(True), self.snapshot, self.velocity, strict=True
        ):
            if self.world == 1:
                mean = x
            else:
                mean = torch.empty_like(ref)
                dist.reduce_scatter_tensor(mean, x)
                mean.div_(self.world)
            nesterov(ref, v, mean, lr, momentum)
            if self.world == 1:
                x.copy_(ref)
            else:
                dist.all_gather_into_tensor(x, ref)
