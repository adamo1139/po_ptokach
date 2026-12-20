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


CONTINUE_MODEL = "RockTheBoat/loopy-pica-1.7B-2000M"
CONTINUE_REVISION = "4998d2378d4f4cc51dd75d09223521fca7a94546"
CONTINUE_CONTEXT = 32768
CONTINUE_REASONING_WEIGHT = 0.3
REASONING_TAIL = 1024
CONTINUE_SEGMENTS = tuple(
    (n // 4, steps // 4, CONTINUE_REASONING_WEIGHT) for n, steps, _ in SEGMENTS
)
CONTINUE_EXPORTS = {400_000_000: "400m", 500_000_000: "final"}
WHOLE = "whole_dialogs_32k_v1"


def schedule(rank, segments=SEGMENTS, context=CONTEXT):
    """Yield (step, reasoning weight, [(target start, length), ...])."""
    if not 0 <= rank < WORKERS:
        raise ValueError(rank)
    base = step = 0
    for tokens, steps, weight in segments:
        per_worker = tokens // WORKERS
        packs = (per_worker + context - 1) // context
        for i in range(steps):
            batch = []
            for j in range(i * packs // steps, (i + 1) * packs // steps):
                length = min(context, per_worker - j * context)
                start = base + j * context * WORKERS + rank * length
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

        self.whole = self.meta.get("packing") == WHOLE
        self.context = CONTINUE_CONTEXT if self.whole else CONTEXT
        if self.whole:
            if (
                self.meta["context"] != self.context
                or self.meta["tokens"] != TOTAL_TOKENS // 4
            ):
                raise ValueError("Unexpected continuation dataset size or context")
            offsets = set(map(int, self.starts))
            for rank in range(WORKERS):
                for _, _, batch in schedule(rank, CONTINUE_SEGMENTS, self.context):
                    if any(start not in offsets for start, _ in batch):
                        raise ValueError("Scheduled window would split a conversation")

    def microblocks(self, blocks, limit):
        """Keep long dialogs alone and greedily group shorter neighbors."""
        for start, n in blocks:
            if not self.whole or n <= limit:
                yield start, n
                continue
            end = start + n
            lo, hi = self.starts.searchsorted([start, end])
            for i in range(lo + 1, hi + 1):
                stop = int(self.starts[i]) if i < hi else end
                previous = int(self.starts[i - 1])
                if stop - start > limit and previous > start:
                    yield start, previous - start
                    start = previous
            yield start, end - start

    def block(self, start, n, weight):
        if not (0 < n <= self.context and 0 <= start <= len(self.tokens) - n):
            raise ValueError((start, n))
        stop = start + n
        lo, hi = self.starts.searchsorted([start, stop])
        if self.whole and (
            lo == len(self.starts)
            or self.starts[lo] != start
            or (
                stop != len(self.tokens)
                and (hi == len(self.starts) or self.starts[hi] != stop)
            )
        ):
            raise ValueError("Block would truncate a conversation")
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
        kinds = self.loss_types[start:stop]
        weights = np.array([1.0, weight, USER_WEIGHT], dtype=np.float32)[kinds]
        if self.whole:
            # Whole-dialog packs contain complete traces. Tags have type 0,
            # so each run covers only the reasoning content of one turn.
            edges = np.flatnonzero(np.diff(kinds == 1, prepend=False, append=False))
            for begin, end in edges.reshape(-1, 2):
                weights[max(begin, end - REASONING_TAIL) : end] = 1.0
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
