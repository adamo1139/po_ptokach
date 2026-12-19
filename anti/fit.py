"""Data-parallel PyTorch FTPO adaptation of Loopy Pica. Input is prefix IDs + one rejected ID."""

from collections import Counter
from contextlib import nullcontext
import argparse
import tempfile
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from safetensors.torch import save_file
import json
from pathlib import Path
import random
import sys

import torch
from torch import nn
from torch.nn import functional as F
from tqdm import tqdm

TARGETS = {"q_proj", "k_proj", "v_proj", "o_proj", "w1", "w2", "w3"}


class Adapter(nn.Module):
    def __init__(self, base, rank=128):
        super().__init__()
        self.base = base
        self.a = nn.Linear(
            base.in_features,
            rank,
            bias=False,
            device=base.weight.device,
            dtype=torch.float32,
        )
        self.b = nn.Linear(
            rank,
            base.out_features,
            bias=False,
            device=base.weight.device,
            dtype=torch.float32,
        )
        nn.init.zeros_(self.b.weight)
        self.enabled = True

    def forward(self, x):
        y = self.base(x)
        if not self.enabled:
            return y
        return y + 0.5 * self.b(self.a(x)).to(y.dtype)


def attach(model):
    model.requires_grad_(False)
    adapters = []
    for parent in list(model.modules()):
        for name, layer in list(parent.named_children()):
            if name in TARGETS and isinstance(layer, nn.Linear):
                adapter = Adapter(layer)
                setattr(parent, name, adapter)
                adapters.append((parent, name, adapter))
    if not adapters:
        raise ValueError("No matching LFM3 projections")
    return adapters


@torch.no_grad()
def merge(adapters):
    for parent, name, adapter in adapters:
        weight = adapter.base.weight
        weight.copy_(weight.float() + 0.5 * (adapter.b.weight @ adapter.a.weight))
        setattr(parent, name, adapter.base)


def ftpo(logits, ref, bad, good):
    delta = logits[good] - logits[bad]
    gap = 2 - delta
    pref = (F.softplus(gap) * (gap / 2).clamp(0, 1)).mean()
    target = torch.zeros_like(logits, dtype=torch.bool)
    target[good] = True
    target[bad] = True
    diff = logits - ref
    loss = (
        pref
        + 0.4 * diff[~target].square().mean()
        + 0.05 * F.relu(diff[target].abs() - 0.5).square().mean()
    )
    return loss, (delta.detach() > 0).float().mean()


def alternatives(ref, bad, excluded):
    scores = ref.clone()
    scores[bad] = -torch.inf
    scores[excluded] = -torch.inf
    values, ids = scores.topk(20)
    return ids[values >= values[0] - 4.60517]


BATCH = 16


def select_rows(rows, world):
    if world < 1 or BATCH % world:
        raise ValueError("GPU count must divide the global batch of 16")
    if len(rows) < 32 or any(not 2 <= len(r) <= 6000 for r in rows):
        raise ValueError("Insufficient or invalid FTPO rows")
    rng = random.Random(3407)
    counts = Counter(r[-1] for r in rows)
    # Weighted sampling without replacement reduces frequent rejected tokens.
    rows.sort(key=lambda r: rng.random() ** (counts[r[-1]] ** 0.3), reverse=True)
    rows = rows[: min(12000, int(len(rows) * 0.7)) // BATCH * BATCH]
    rng.shuffle(rows)
    # Deal by length in alternating directions within each unchanged batch.
    ordered = []
    for offset in range(0, len(rows), BATCH):
        batch = sorted(rows[offset : offset + BATCH], key=len)
        for i in range(0, BATCH, world):
            group = batch[i : i + world]
            ordered.extend(reversed(group) if i // world % 2 else group)
    return ordered


def save_adapter(model, dest, parent, revision):
    dest.mkdir()
    state = {}
    for name, module in model.named_modules():
        if isinstance(module, Adapter):
            for label, part in (("A", module.a), ("B", module.b)):
                state[f"base_model.model.{name}.lora_{label}.weight"] = (
                    part.weight.detach().cpu()
                )
    save_file(state, str(dest / "adapter_model.safetensors"), metadata={"format": "pt"})
    config = dict(
        base_model_name_or_path=parent,
        revision=revision,
        peft_type="LORA",
        task_type="CAUSAL_LM",
        inference_mode=True,
        r=128,
        lora_alpha=64,
        lora_dropout=0.0,
        bias="none",
        target_modules=sorted(TARGETS),
    )
    (dest / "adapter_config.json").write_text(json.dumps(config, indent=2))


def train(model, rows, excluded, rank, world, device):
    model.train()
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    adapters = attach(model)
    if rank == 0:
        print(
            f"{world} workers, {len(adapters)} projections, {len(rows)} examples, {BATCH // world} per worker",
            flush=True,
        )
    policy = (
        DDP(
            model,
            device_ids=[rank] if device.type == "cuda" else None,
            broadcast_buffers=False,
            gradient_as_bucket_view=True,
        )
        if world > 1
        else model
    )
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1.5e-5, weight_decay=0.01)
    steps = len(rows) // BATCH
    window = []
    bar = tqdm(range(steps), disable=rank != 0)
    for step in bar:
        metrics = torch.zeros(2, device=device)
        opt.zero_grad(set_to_none=True)
        for micro in range(BATCH // world):
            row = rows[step * BATCH + micro * world + rank]
            x = row[:-1].to(device=device, dtype=torch.long).unsqueeze(0)
            bad = int(row[-1])
            sync = world == 1 or micro + 1 == BATCH // world
            with nullcontext() if sync else policy.no_sync():
                with torch.autocast(
                    device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
                ):
                    with torch.no_grad():
                        for _, _, m in adapters:
                            m.enabled = False
                        ref = (
                            model(x, use_cache=False, logits_to_keep=1)
                            .logits[0, -1]
                            .float()
                        )
                        for _, _, m in adapters:
                            m.enabled = True
                        good = alternatives(ref, bad, excluded)
                    logits = (
                        policy(x, use_cache=False, logits_to_keep=1)
                        .logits[0, -1]
                        .float()
                    )
                    loss, win = ftpo(logits, ref, bad, good)
                (loss / (BATCH // world)).backward()
            metrics += torch.stack([loss.detach(), win])
        if world > 1:
            dist.all_reduce(metrics)
        mean_loss, win_rate = (metrics / BATCH).tolist()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.param_groups[0]["lr"] = 1.5e-5 * min(1, (step + 1) / max(1, steps // 10))
        opt.step()
        window = (window + [win_rate])[-20:]
        avg = sum(window) / len(window)
        bar.set_postfix(loss=mean_loss, chosen_win=avg)
        if len(window) == 20 and avg >= 0.4:
            break
    model.gradient_checkpointing_disable()
    return adapters, dict(
        steps=step + 1,
        chosen_win=avg,
        world_size=world,
        global_batch=BATCH,
        examples_used=(step + 1) * BATCH,
        loss=mean_loss,
    )


def worker(rank, world, rendezvous, model_id, revision, out, packed, lengths, excluded):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    torch.manual_seed(3407)
    if world > 1:
        dist.init_process_group(
            "nccl",
            init_method=rendezvous,
            rank=rank,
            world_size=world,
            device_id=device,
        )
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            revision=revision,
            dtype=torch.bfloat16,
            device_map={"": rank},
            attn_implementation="sdpa",
        )
        rows = packed.split(lengths)
        adapters, report = train(model, rows, excluded.to(device), rank, world, device)
        if out is None:
            # Compare a complete trainable matrix after two real optimizer updates.
            weight = adapters[0][2].b.weight.detach()
            if world > 1:
                reference = weight.clone()
                dist.broadcast(reference, src=0)
                torch.testing.assert_close(weight, reference, rtol=0, atol=0)
            if not torch.isfinite(weight).all() or not weight.count_nonzero():
                raise RuntimeError("Adapter failed to update")
            if rank == 0:
                print("FTPO smoke passed", report, flush=True)
        elif rank == 0:
            with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
                stage = Path(tmp)
                save_adapter(model, stage / "adapter", model_id, revision)
                merge(adapters)
                model.eval().save_pretrained(stage)
                AutoTokenizer.from_pretrained(
                    model_id, revision=revision
                ).save_pretrained(stage)
                (stage / "ftpo.json").write_text(
                    json.dumps(
                        dict(parent=model_id, revision=revision, **report), indent=2
                    )
                )
                stage.rename(out)
            print("Saved merged model and adapter", out, flush=True)
        if world > 1:
            dist.barrier()
    finally:
        if world > 1:
            dist.destroy_process_group()


def main():
    from transformers import AutoConfig, AutoTokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("revision")
    parser.add_argument("dest")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    model_id, revision, dest = args.model, args.revision, args.dest
    out = Path(dest).resolve()
    if out.exists() and not args.smoke:
        raise FileExistsError(out)
    world = torch.cuda.device_count()
    if not world or BATCH % world:
        raise SystemExit("Expected 1, 2, 4, 8 or 16 visible CUDA devices")
    if args.smoke:
        generator = torch.Generator().manual_seed(3407)
        data = [
            torch.randint(
                100, 30000, (6000 if i % 2 else 256,), generator=generator
            ).tolist()
            for i in range(48)
        ]
    else:
        data = [json.loads(line) for line in sys.stdin]
    rows = select_rows(data, world)
    del data
    lengths = [len(row) for row in rows]
    # One anonymous shared allocation, no prefix files or per-rank copies.
    packed = torch.cat(
        [torch.tensor(r, dtype=torch.int32) for r in rows]
    ).share_memory_()
    del rows
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    special = set(tok.all_special_ids)
    vocab = len(tok)
    size = AutoConfig.from_pretrained(model_id, revision=revision).vocab_size
    excluded = torch.tensor(
        [
            i
            for i in range(size)
            if i >= vocab or i in special or not tok.decode([i]).strip()
        ],
        dtype=torch.long,
    )
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        worker_args = (
            world,
            (Path(tmp) / "init").as_uri(),
            model_id,
            revision,
            None if args.smoke else out,
            packed,
            lengths,
            excluded,
        )
        if world == 1:
            worker(0, *worker_args)
        else:
            mp.spawn(worker, args=worker_args, nprocs=world)


if __name__ == "__main__":
    main()
