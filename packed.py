"""One independent worker per GPU. Global counts refer to tokens consumed."""

import json
from pathlib import Path

import numpy as np
import torch

CONTEXT = 16384
WORKERS = 8
SYNC = 16
USER_WEIGHT = 0.2
# Separate tails align exact token milestones with full outer updates.
# Keep the token batches and LR schedule independent of synchronization frequency.
SEGMENTS = ((1_400_000_000, 1536, 1.0),) + ((200_000_000, 256, 0.05),) * 3
if any(steps % SYNC for _, steps, _ in SEGMENTS):
    raise ValueError("Each segment must end on a MuLoCo sync")
STAGES = tuple((tokens, steps // SYNC, weight) for tokens, steps, weight in SEGMENTS)
TOTAL_TOKENS = sum(tokens for tokens, _, _ in SEGMENTS)
EXPORTS = {1_600_000_000: "1600m", 1_800_000_000: "1800m", TOTAL_TOKENS: "final"}


def schedule(rank):
    """Yield (step, reasoning weight, [(target start, length), ...])."""
    if not 0 <= rank < WORKERS:
        raise ValueError(rank)
    base = step = 0
    for tokens, steps, weight in SEGMENTS:
        per_worker = tokens // WORKERS
        packs = (per_worker + CONTEXT - 1) // CONTEXT
        for i in range(steps):
            batch = []
            for j in range(i * packs // steps, (i + 1) * packs // steps):
                length = min(CONTEXT, per_worker - j * CONTEXT)
                start = base + j * CONTEXT * WORKERS + rank * length
                batch.append((start, length))
            step += 1
            yield step, weight, batch
        base += tokens


class Packed:
    def __init__(self, path):
        path = Path(path)
        self.meta = json.loads((path / "manifest.json").read_text())
        if self.meta.get("loss_types") != {"normal": 0, "reasoning": 1, "user": 2}:
            raise ValueError("Regenerate data with user loss masks using prepare.py")
        self.tokens = np.memmap(path / "tokens.bin", mode="r", dtype="<u4")
        self.loss_types = np.memmap(path / "loss_types.bin", mode="r", dtype="u1")
        self.starts = np.memmap(path / "starts.bin", mode="r", dtype="<u8")
        if (
            len(self.tokens) != self.meta["tokens"]
            or len(self.loss_types) != len(self.tokens)
            or self.starts[0] != 0
        ):
            raise ValueError("Mismatched dataset files")

    def block(self, start, n, weight):
        if not (0 < n <= CONTEXT and 0 <= start <= len(self.tokens) - n):
            raise ValueError((start, n))
        stop = start + n
        lo, hi = self.starts.searchsorted([start, stop])
        boundaries = (self.starts[lo:hi] - start).astype(np.int32)
        new = np.zeros(n, dtype=bool)
        new[boundaries] = True
        labels = self.tokens[start:stop].astype(np.int64)
        inputs = np.roll(labels, 1)
        if not new[0]:
            inputs[0] = self.tokens[start - 1]
        # An EOS prefix predicts the first token of each independent dialog.
        inputs[new] = self.meta["eos"]
        new[0] = True
        pos = np.arange(n)
        pos -= np.maximum.accumulate(np.where(new, pos, 0))
        seq = new.cumsum(dtype=np.int32) - 1
        weights = np.array([1.0, weight, USER_WEIGHT], dtype=np.float32)[
            self.loss_types[start:stop]
        ]
        return {
            key: torch.from_numpy(value).unsqueeze(0)
            for key, value in dict(
                input_ids=inputs,
                labels=labels,
                position_ids=pos,
                seq_idx=seq,
                weights=weights,
            ).items()
        }
