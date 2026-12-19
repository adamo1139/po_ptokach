"""Measure the communication part of one MuLoCo round on the actual host."""

import argparse
import os
import statistics
import time

from packed import STAGES, SYNC, WORKERS
import torch
import torch.distributed as dist


def budget(seconds):
    rounds = sum(stage[1] for stage in STAGES)
    return rounds, (43200 / rounds - seconds) / SYNC


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--params", type=int, default=1_700_000_000)
    parser.add_argument("--repeats", type=int, default=5)
    a = parser.parse_args()
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    world = dist.get_world_size()
    if world != WORKERS:
        raise ValueError("Launch one process on each of eight GPUs")
    for dtype in (torch.bfloat16, torch.float32):
        chunk = torch.zeros(min(32 * 1024**2, a.params), device="cuda", dtype=dtype)
        times = []
        for i in range(a.repeats + 1):
            dist.barrier()
            torch.cuda.synchronize()
            start = time.perf_counter()
            for offset in range(0, a.params, chunk.numel()):
                dist.all_reduce(chunk[: a.params - offset])
            torch.cuda.synchronize()
            elapsed = torch.tensor(time.perf_counter() - start, device="cuda")
            dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
            if i:
                times.append(elapsed.item())
        if not dist.get_rank():
            seconds = statistics.median(times)
            rounds, limit = budget(seconds)
            print(
                f"{dtype} {world} GPUs | median {seconds:.3f}s worst {max(times):.3f}s "
                f"| {seconds * 1000 / SYNC:.1f} ms/update | {rounds} rounds "
                f"| max local update {limit:.3f}s before outer math and I/O"
            )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
