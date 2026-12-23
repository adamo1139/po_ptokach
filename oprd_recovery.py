"""One recoverable OPRD update on a single node with shared local storage."""

import json
import os

import torch
import torch.distributed as dist


def settings(report):
    # Paths and output cadence may change without changing the update schedule.
    ignore = {
        "out",
        "data",
        "resume",
        "save_every",
        "recovery_every",
        "no_wandb",
        "vllm_python",
        "vllm_kv_mib",
        "cuda_graphs",
        "dflash2",
        "dspark",
        "speculative_config",
        "resumed_step",
    }
    return {k: v for k, v in report.items() if k not in ignore}


def checkpoint(root):
    path = root / "recovery.json"
    if not path.is_file():
        raise FileNotFoundError(f"No completed recovery checkpoint in {root}")
    meta = json.loads(path.read_text())
    if (
        meta["slot"] not in (0, 1)
        or not isinstance(meta["step"], int)
        or meta["step"] <= 0
    ):
        raise ValueError("Invalid recovery checkpoint")
    return meta


def shard(root, slot, stage):
    return root / f"recovery-{slot}-{stage}.pt"


def write_stage(path, step, stage, model, opt):
    with path.open("wb") as f:
        torch.save(
            dict(
                step=step,
                stage=stage,
                model=model.state_dict(),
                optimizer=opt.state_dict(),
            ),
            f,
        )
        f.flush()
        os.fsync(f.fileno())


def publish(root, slot, step, report):
    # Commit only after both stage files have been flushed. Never overwrite
    # either live shard while writing the next generation.
    tmp = root / "recovery.json.tmp"
    with tmp.open("w") as f:
        json.dump(dict(slot=slot, step=step, settings=settings(report)), f)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(root / "recovery.json")
    fd = os.open(root, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    for stage in range(2):
        shard(root, 1 - slot, stage).unlink(missing_ok=True)


def save(root, step, report, rank, model, opt):
    # DDP synchronizes each stage. Only one pair writes for all replicas.
    if rank < 2:
        slot = 1 - checkpoint(root)["slot"] if (root / "recovery.json").exists() else 0
        write_stage(shard(root, slot, rank), step, rank, model, opt)
    dist.barrier()
    if rank == 0:
        publish(root, slot, step, report)
        print(f"Rolling recovery saved at step {step}", flush=True)
    dist.barrier()


def restore(root, meta, report, stage, model, opt):
    # Keep the rollout version in checkpoint metadata for provenance only.
    saved = meta["settings"].copy()
    current = settings(report)
    saved.pop("vllm_version", None)
    current.pop("vllm_version", None)
    if saved != current or meta["step"] > report["steps"]:
        raise ValueError("Recovery settings or dataset mismatch")
    state = torch.load(
        shard(root, meta["slot"], stage),
        map_location="cpu",
        mmap=True,
        weights_only=True,
    )
    if state["step"] != meta["step"] or state["stage"] != stage:
        raise ValueError("Inconsistent recovery shards")
    model.load_state_dict(state["model"])
    opt.load_state_dict(state["optimizer"])


def clear(root):
    # Only called once final HF export has succeeded.
    (root / "recovery.json").unlink(missing_ok=True)
    for slot in (0, 1):
        for stage in (0, 1):
            shard(root, slot, stage).unlink(missing_ok=True)
