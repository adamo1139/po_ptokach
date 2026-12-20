"""Train on an English-only selection of mined FTPO preferences."""

import argparse
from contextlib import nullcontext
from datetime import timedelta
import json
import math
import os
import random
from pathlib import Path
from tempfile import TemporaryDirectory
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import numpy as np
from tqdm import tqdm

from anti.fit import attach, ftpo, merge, save_adapter
from prepare_ftpo import checksum, packed_logits, WEIGHTS
from network import install_packed_conv

BATCH = 64
LR = 1.5e-5


def selection(data, path):
    s = json.loads(path.read_text())
    manifest = json.loads((data / "manifest.json").read_text())
    if (
        s["format"] != "ftpo_english_v2"
        or s["unit"] != "message_or_reasoning_span"
        or manifest["format"] != "ftpo_closure_v2"
        or s["sha256"] != manifest["sha256"]
        or manifest["model_sha256"] != WEIGHTS
    ):
        raise ValueError("Wrong selection, dataset or reference model")
    train, held = s["train"], s["holdout"]
    if (
        not train
        or not held
        or len(set(train + held)) != len(train) + len(held)
        or len(train) + len(held) != s["counts"]["english"]
        or min(train + held) < 0
        or max(train + held) >= manifest["dialogs"]
    ):
        raise ValueError("Invalid or repeated selection IDs")
    return s


def batches(indices, world, rank, batch_size=BATCH):
    # Rebalance a short final batch so every rank has work. Never pad with repeats.
    n = math.ceil(len(indices) / batch_size)
    if len(indices) < world or len(indices) // n < world:
        raise ValueError("Too few records per rank")
    for step in range(n):
        group = indices[step * len(indices) // n : (step + 1) * len(indices) // n]
        yield group[rank::world], len(group)


def epoch_batches(indices, world, rank, batch_size, epochs):
    for epoch in range(epochs):
        order = indices.copy()
        if epoch:
            random.Random(3407 + epoch).shuffle(order)
        for group, n in batches(order, world, rank, batch_size):
            yield epoch + 1, group, n


def microbatches(ids, rows):
    group = []
    size = 0
    for i in ids:
        n = rows[i]["prefix_length"]
        if not 0 < n <= 32768:
            raise ValueError("Bad FTPO prefix")
        if group and size + n > 16384:
            yield group
            size = 0
            group = []
        group.append(i)
        size += n
    if group:
        yield group


class Policy(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.adapters = attach(model)

    def forward(self, inputs):
        targets = [[len(x)] for x in inputs]
        return torch.cat(packed_logits(self.model, inputs, targets)).float()

    @torch.no_grad()
    def reference(self, inputs):
        for _, _, m in self.adapters:
            m.enabled = False
        try:
            return self(inputs)
        finally:
            for _, _, m in self.adapters:
                m.enabled = True


def loss_for_rows(logits, ref, records):
    losses, wins = zip(
        *(
            ftpo(x, y, r["rejected"], r["chosen"])
            for x, y, r in zip(logits, ref, records, strict=True)
        )
    )
    return torch.stack(losses).sum(), torch.stack(wins).sum()


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from train import verify_packing

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/ftpo-50k"))
    parser.add_argument(
        "--selection", type=Path, default=Path("anti/ftpo-english.json")
    )
    parser.add_argument("--out", type=Path, default=Path("runs/ftpo-english"))
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--global-batch", type=int, default=BATCH)
    parser.add_argument("--save-each-epoch", action="store_true")
    args = parser.parse_args()
    if min(args.epochs, args.global_batch) < 1:
        parser.error("Epochs and global batch must be positive")
    if args.out.exists() and not args.smoke:
        raise FileExistsError(args.out)
    if args.save_each_epoch and not args.smoke:
        for epoch in range(1, args.epochs + 1):
            checkpoint = args.out.parent / f"{args.out.name}-epoch-{epoch}"
            if checkpoint.exists():
                raise FileExistsError(checkpoint)
    s = selection(args.data, args.selection)
    rows = [
        json.loads(line)
        for line in (args.data / "pairs.jsonl").read_text().splitlines()
    ]
    tokens = np.memmap(args.data / "tokens.bin", mode="r", dtype="<u4")
    indices = s["train"]
    if args.smoke:
        indices = sorted(indices, key=lambda i: rows[i]["prefix_length"], reverse=True)[
            : 2 * args.global_batch
        ]
    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(minutes=30))
    world = dist.get_world_size()
    torch.manual_seed(3407)
    if rank == 0:
        for name, h in s["sha256"].items():
            if checksum(args.data / name) != h:
                raise ValueError(f"Dataset file changed: {name}")
        if checksum(args.model / "model.safetensors") != WEIGHTS:
            raise ValueError("Expected SFT v2")
    dist.barrier(device_ids=[rank])
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        device_map={"": rank},
    )
    model.config.use_cache = False
    install_packed_conv(model)
    verify_packing(model)
    model.activation_checkpointing_enable(
        activation_checkpointing_kwargs={"use_reentrant": False}
    )
    plain = Policy(model)
    policy = DDP(
        plain, device_ids=[rank], broadcast_buffers=False, gradient_as_bucket_view=True
    )
    params = [p for p in plain.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0)
    epochs = 1 if args.smoke else args.epochs
    steps = math.ceil(len(indices) / args.global_batch) * epochs
    report = dict(
        dataset=s["sha256"],
        selection=checksum(args.selection),
        train=len(indices),
        held_out=len(s["holdout"]),
        steps=steps,
        global_batch=args.global_batch,
        lr=LR,
        rank=128,
        revision=args.revision,
        epochs=epochs,
    )
    run = None
    if rank == 0:
        print(report, flush=True)
        if not args.smoke:
            import wandb

            run = wandb.init(project="loopy pica", job_type="ftpo", config=report)
    for step, (epoch, local, n) in enumerate(
        tqdm(
            epoch_batches(indices, world, rank, args.global_batch, epochs),
            total=steps,
            disable=rank != 0,
        ),
        1,
    ):
        opt.zero_grad(set_to_none=True)
        metrics = torch.zeros(2, device=device)
        groups = list(microbatches(local, rows))
        for j, g in enumerate(groups):
            records = [rows[i] for i in g]
            inputs = [
                tokens[r["offset"] : r["offset"] + r["prefix_length"]] for r in records
            ]
            with nullcontext() if j == len(groups) - 1 else policy.no_sync():
                with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                    ref = plain.reference(inputs)
                    logits = policy(inputs)
                loss, wins = loss_for_rows(logits, ref, records)
                (loss * (world / n)).backward()
                metrics += torch.stack([loss.detach(), wins])
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        lr = LR * min(1, step / max(1, round(steps * 0.1)))
        opt.param_groups[0]["lr"] = lr
        opt.step()
        dist.all_reduce(metrics)
        if rank == 0:
            loss, win = (metrics / n).tolist()
            print(
                f"epoch={epoch}/{epochs} {step}/{steps} loss={loss:.5f} win={win:.3f} grad={norm.item():.4f}",
                flush=True,
            )
            if run is not None:
                run.log(
                    dict(epoch=epoch, loss=loss, win=win, grad_norm=norm.item(), lr=lr),
                    step=step,
                )
        if args.save_each_epoch and not args.smoke and step % (steps // epochs) == 0:
            if rank == 0:
                directory = args.out.parent / f"{args.out.name}-epoch-{epoch}"
                directory.parent.mkdir(parents=True, exist_ok=True)
                with TemporaryDirectory(dir=directory.parent) as tmp:
                    stage = Path(tmp)
                    save_adapter(
                        model,
                        stage / "adapter",
                        "RockTheBoat/loopy-pica-1.7B-SFT-v2",
                        args.revision,
                    )
                    (stage / "ftpo.json").write_text(
                        json.dumps(dict(report, epoch=epoch, step=step))
                    )
                    stage.rename(directory)
                print("Saved", directory, flush=True)
            dist.barrier(device_ids=[rank])
    if args.smoke:
        if not any(bool(m.b.weight.count_nonzero()) for _, _, m in plain.adapters):
            raise RuntimeError("No adapter updates")
        if rank == 0:
            print("Two-step smoke passed. No weights saved.")
    elif rank == 0:
        parent = "RockTheBoat/loopy-pica-1.7B-SFT-v2"
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.out.parent) as tmp:
            stage = Path(tmp)
            save_adapter(model, stage / "adapter", parent, args.revision)
            merge(plain.adapters)
            model.config.use_cache = True
            model.eval().save_pretrained(stage)
            AutoTokenizer.from_pretrained(
                args.model, local_files_only=True
            ).save_pretrained(stage)
            (stage / "ftpo.json").write_text(json.dumps(report, indent=2))
            stage.rename(args.out)
        print("Saved", args.out, flush=True)
        run.finish()
    dist.barrier(device_ids=[rank])
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
