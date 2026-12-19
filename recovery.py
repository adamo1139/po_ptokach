"""One rolling BF16 snapshot. A restart initializes fresh optimizers."""

import json
import os

import torch
import torch.distributed as dist
from safetensors import safe_open
from safetensors.torch import save_file


INTERVAL = 100
FILENAME = "recovery.safetensors"


def due(step, benchmark):
    return not benchmark and step > 0 and step % INTERVAL == 0


@torch.no_grad()
def averaged_weights(model, outer):
    """Reduce temporary FP32 chunks to rank zero without advancing MuLoCo."""
    weights = {}
    for name, p in model.named_parameters():
        if outer.rank == 0:
            dst = torch.empty(p.shape, dtype=p.dtype, device="cpu")
            weights[name] = dst
        offset = 0
        for part in p.view(-1).split(2**24):
            x = part.to(dtype=torch.float32, copy=True)
            if outer.world > 1:
                dist.reduce(x, dst=0)
            if outer.rank == 0:
                dst.view(-1)[offset : offset + part.numel()].copy_(x.div_(outer.world))
            offset += part.numel()
    return weights


def save(path, model, outer, step, settings, run):
    weights = averaged_weights(model, outer)
    if outer.rank == 0:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        metadata = dict(
            format="pt",
            step=str(step),
            settings=json.dumps(settings, sort_keys=True),
            wandb_id=run.id if run and run.id else "",
        )
        try:
            save_file(weights, tmp, metadata=metadata)
            with tmp.open("rb") as f:
                os.fsync(f.fileno())
            tmp.replace(path)
            fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        finally:
            tmp.unlink(missing_ok=True)
        print(f"Rolling weights saved at step {step}: {path}", flush=True)
    if outer.world > 1:
        dist.barrier()


def metadata(path):
    with safe_open(path, framework="pt", device="cpu") as f:
        return f.metadata()


@torch.no_grad()
def load(path, model, settings):
    with safe_open(path, framework="pt", device="cpu") as f:
        meta = f.metadata()
        if meta["settings"] != json.dumps(settings, sort_keys=True):
            raise ValueError("Recovery settings or dataset mismatch")
        params = dict(model.named_parameters())
        if set(f.keys()) != params.keys():
            raise ValueError("Recovery parameter names mismatch")
        for name, p in params.items():
            value = f.get_tensor(name)
            if value.shape != p.shape or value.dtype != p.dtype:
                raise ValueError(f"Recovery tensor mismatch: {name}")
            p.copy_(value)
        return int(meta["step"])
