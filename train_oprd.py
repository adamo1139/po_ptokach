"""LFM3 OPRD-Vanilla. Generate on policy, then match every response position."""

import argparse
from contextlib import nullcontext
from collections import Counter
from datetime import timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from anti.fit import attach, merge, save_adapter

TEACHER = "LiquidAI/LFM3-1.7B"
STUDENT = "RockTheBoat/loopy-pica-1.7B-SFT-FTPO-21-12-2026"
REVISION = "d2e83abdf662c2df0b3a21e3de9ffadcd51f7ba3"
SAMPLING = json.loads((Path(__file__).parent / "evaluation/sampling.json").read_text())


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


def states(model, ids, start):
    """Capture post-residual decoder block outputs before final model norm."""
    if not 0 < start < ids.shape[1] or ids.shape[0] != 1:
        raise ValueError("Expected one unpadded trajectory and a nonempty response")
    layers = model.model.layers
    outputs = []

    def capture(module, inputs, hidden):
        outputs.append(hidden[0, start:].clone())

    handles = [layer.register_forward_hook(capture) for layer in layers]
    try:
        model.model(input_ids=ids, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    if len(outputs) != len(layers):
        raise RuntimeError("Missing decoder outputs")
    return outputs


class Policy(torch.nn.Module):
    def __init__(self, student):
        super().__init__()
        self.student = student
        self.adapters = attach(student)

    def forward(self, ids, start, targets):
        outputs = states(self.student, ids, start)
        return torch.stack(
            [ResponseMSE.apply(x, y) for x, y in zip(outputs, targets, strict=True)]
        ).mean()


def index_data(root, verify=True):
    meta = json.loads((root / "manifest.json").read_text())
    if (meta["student"], meta["student_revision"], meta["enable_thinking"]) != (
        STUDENT,
        REVISION,
        True,
    ):
        raise ValueError("Expected reasoning-enabled FTPO collection")
    rows = []
    for lang in ("en", "pl"):
        path = root / f"{lang}.jsonl"
        with path.open("rb") as f:
            if (
                verify
                and hashlib.file_digest(f, "sha256").hexdigest()
                != meta[lang + "_stats"]["sha256"]
            ):
                raise ValueError(f"Bad checksum {path}")
            f.seek(0)
            n = 0
            while True:
                offset = f.tell()
                line = f.readline()
                if not line:
                    break
                rec = json.loads(line)
                turns = [
                    i for i, m in enumerate(rec["messages"]) if m["role"] == "assistant"
                ]
                if (
                    not turns
                    or turns != rec["assistant_indices"]
                    or rec["language"] != lang
                ):
                    raise ValueError(f"Invalid record {path} at {offset}")
                rows.extend((lang, offset, i, len(turns)) for i in turns)
                n += 1
        if n != meta["per_source"]:
            raise ValueError("Incomplete conversation collection")
    return rows, meta


def prompt(files, row, tok):
    lang, offset, turn, _ = row
    f = files[lang]
    f.seek(offset)
    rec = json.loads(f.readline())
    history = rec["messages"][:turn]
    tools = rec.get("tools") or None
    if isinstance(tools, str):
        tools = json.loads(tools)
    for m in history:
        if m.get("tool_calls"):
            for call in m["tool_calls"]:
                fn = call.get("function", call)
                if isinstance(fn.get("arguments"), str):
                    fn["arguments"] = json.loads(fn["arguments"] or "{}")
    text = tok.apply_chat_template(
        history,
        tools=tools,
        tokenize=False,
        enable_thinking=True,
        add_generation_prompt=True,
        preserve_thinking=True,
    )
    if not text.endswith("<think>"):
        raise ValueError(f"Missing reasoning prefill at {row}")
    return tok.encode(text, add_special_tokens=False)


def eligible(rows, lengths, limit):
    # A missing late turn would silently change the intended conversation mix.
    rejected = {
        (lang, offset)
        for (lang, offset, _, _), length in zip(rows, lengths, strict=True)
        if length > limit
    }
    keep = [r for r in rows if r[:2] not in rejected]
    counts = Counter(lang for lang, _ in {r[:2] for r in keep})
    if not counts["pl"] or not counts["en"]:
        raise ValueError("No complete conversations left for one or both languages")
    return keep, dict(counts)


def preflight(rows, files, tok, limit, device, rank, world):
    lengths = [0] * len(rows)
    for i in range(rank, len(rows), world):
        lengths[i] = len(prompt(files, rows[i], tok))
    sizes = torch.tensor(lengths, device=device)
    dist.all_reduce(sizes, op=dist.ReduceOp.MAX)
    lengths = sizes.tolist()
    keep, counts = eligible(rows, lengths, limit)
    return keep, counts, dict(zip(rows, lengths, strict=True))


def trim(tokens, eos):
    for i, t in enumerate(tokens):
        if t in eos:
            return tokens[: i + 1], True
    return tokens, False


@torch.no_grad()
def rollout(student, prompts, config, device):
    student.eval()
    width = max(map(len, prompts))
    ids = torch.full(
        (len(prompts), width), config.pad_token_id, device=device, dtype=torch.long
    )
    mask = torch.zeros_like(ids)
    for i, p in enumerate(prompts):
        ids[i, -len(p) :] = torch.tensor(p, device=device)
        mask[i, -len(p) :] = 1
    generated = student.generate(
        input_ids=ids, attention_mask=mask, generation_config=config, logits_to_keep=1
    )
    eos = config.eos_token_id
    return [
        trim(row, {eos} if isinstance(eos, int) else set(eos))
        for row in generated[:, width:].tolist()
    ]


def objective_weight(row, counts, turns):
    # A uniform draw from turns, reweighted to equal mass per language,
    # then per conversation within that language, then per turn within it.
    return turns / (2 * counts[row[0]] * row[3])


def batches(rows, batch, world, rank, seed, lengths=None):
    # Rebalance the tail without duplicating conversations across ranks.
    order = rows.copy()
    random.Random(seed).shuffle(order)
    n = math.ceil(len(order) / batch)
    if not n or len(order) // n < world:
        raise ValueError("Need at least one rollout per rank per update")
    for step in range(n):
        group = order[step * len(order) // n : (step + 1) * len(order) // n]
        if lengths is None:
            yield group[rank::world], len(group)
            continue
        # Keep the shuffled global batch. Deal the longest prompts first to
        # the least loaded rank with room. Rotate ties for uneven tail batches.
        group.sort(key=lengths.__getitem__, reverse=True)
        slots = [[] for _ in range(world)]
        loads = [0] * world
        capacity = math.ceil(len(group) / world)
        for row in group:
            dest = min(
                range(world),
                key=lambda r: (len(slots[r]) >= capacity, loads[r], (r - step) % world),
            )
            slots[dest].append(row)
            loads[dest] += lengths[row]
        yield slots[rank], len(group)


def load_models(args, device):
    common = dict(
        dtype=torch.bfloat16,
        device_map={"": device},
        attn_implementation="flash_attention_2",
    )
    tok = AutoTokenizer.from_pretrained(STUDENT, revision=REVISION)
    teacher_tok = AutoTokenizer.from_pretrained(TEACHER, revision=args.teacher_revision)
    if tok.get_vocab() != teacher_tok.get_vocab():
        raise ValueError("Teacher and student token IDs differ")
    student = AutoModelForCausalLM.from_pretrained(STUDENT, revision=REVISION, **common)
    if args.teacher_precision == "int8":
        from transformers import BitsAndBytesConfig

        common["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    teacher = AutoModelForCausalLM.from_pretrained(
        TEACHER, revision=args.teacher_revision, **common
    )
    teacher.eval().requires_grad_(False)
    for field in (
        "model_type",
        "hidden_size",
        "num_hidden_layers",
        "layer_types",
        "vocab_size",
    ):
        if getattr(teacher.config, field) != getattr(student.config, field):
            raise ValueError(f"Incompatible {field}")
    student.activation_checkpointing_enable(
        activation_checkpointing_kwargs={"use_reentrant": False}
    )
    return tok, student, teacher


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/opd-40k"))
    parser.add_argument("--out", type=Path, default=Path("runs/oprd-lfm3"))
    parser.add_argument("--teacher-revision", required=True)
    parser.add_argument("--teacher-precision", choices=("int8", "bf16"), default="int8")
    parser.add_argument("--grad-comm", choices=("fp32", "bf16"), default="fp32")
    parser.add_argument("--global-batch", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    parser.add_argument("--context", type=int, default=16384)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(minutes=60))
    world = dist.get_world_size()
    if (
        args.global_batch < world
        or not 0 < args.max_new_tokens < args.context
        or args.lr <= 0
    ):
        parser.error("Invalid batch, token budget or learning rate")
    if args.out.exists() and not args.smoke:
        raise FileExistsError(args.out)
    rows, meta = index_data(args.data, rank == 0)
    torch.manual_seed(args.seed)
    tok, student, teacher = load_models(args, device)
    if args.context > min(m.config.max_position_embeddings for m in (teacher, student)):
        raise ValueError("Context exceeds model capacity")
    files = {lang: (args.data / f"{lang}.jsonl").open("rb") for lang in ("en", "pl")}
    if rank == 0:
        print("Checking prompt lengths and complete conversations...", flush=True)
    rows, counts, lengths = preflight(
        rows, files, tok, args.context - args.max_new_tokens, device, rank, world
    )
    if args.smoke:
        rows = random.Random(args.seed).sample(rows, 2 * args.global_batch)
        args.max_new_tokens = min(32, args.max_new_tokens)
    plain = Policy(student)
    policy = DDP(
        plain, device_ids=[rank], broadcast_buffers=False, gradient_as_bucket_view=True
    )
    if world > 1 and args.grad_comm == "bf16":
        from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import (
            bf16_compress_hook,
        )

        policy.register_comm_hook(dist.group.WORLD, bf16_compress_hook)
    torch.manual_seed(args.seed + rank)
    params = [p for p in student.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0)
    gen = GenerationConfig(
        do_sample=True,
        use_cache=True,
        pad_token_id=tok.pad_token_id,
        eos_token_id=tok.eos_token_id,
        max_new_tokens=args.max_new_tokens,
        **SAMPLING,
    )
    close = tok.convert_tokens_to_ids("</think>")
    steps = math.ceil(len(rows) / args.global_batch)
    report = dict(
        vars(args),
        student=STUDENT,
        revision=REVISION,
        teacher=TEACHER,
        dataset={k: v for k, v in meta.items() if not k.startswith("teacher")},
        sampler=SAMPLING,
        steps=steps,
        turns=len(rows),
        world=world,
        rank_lora=128,
        grad_payload_mib=sum(p.numel() for p in params)
        * (2 if args.grad_comm == "bf16" else 4)
        / 2**20,
        eligible_conversations=counts,
        over_context={k: meta["per_source"] - v for k, v in counts.items()},
    )
    report = json.loads(json.dumps(report, default=str))
    run = None
    if rank == 0:
        print(json.dumps(report, indent=2), flush=True)
        if not args.smoke:
            args.out.mkdir(parents=True)
            (args.out / "oprd.json").write_text(json.dumps(report, indent=2))
            if not args.no_wandb:
                import wandb

                run = wandb.init(project="loopy pica", job_type="oprd", config=report)
    for step, (local, n) in enumerate(
        batches(rows, args.global_batch, world, rank, args.seed, lengths), 1
    ):
        started = time.perf_counter()
        prompts = [prompt(files, row, tok) for row in local]
        if max(map(len, prompts)) + args.max_new_tokens > args.context:
            raise ValueError(
                f"Prompt exceeds context with generation reserve. Increase --context. Rows {local}"
            )
        opt.zero_grad(set_to_none=True)
        # Reuse BF16 casts of the fixed FP32 adapters during autoregressive decode.
        # Exit the autocast context before backprop to discard the detached cache.
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=True):
            responses = rollout(student, prompts, gen, device)
        rollout_seconds = time.perf_counter() - started
        policy.train()
        metrics = torch.zeros(6 + world, device=device)
        metrics[6 + rank] = rollout_seconds
        for j, (p, (response, ended)) in enumerate(
            zip(prompts, responses, strict=True)
        ):
            ids = torch.tensor([p + response], device=device)
            with torch.no_grad():
                targets = states(teacher, ids, len(p))
            with policy.no_sync() if j + 1 < len(local) else nullcontext():
                with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                    loss = policy(ids, len(p), targets)
                # Equal weight per conversation despite different numbers of turns.
                weight = (
                    objective_weight(local[j], counts, len(rows))
                    if not args.smoke
                    else 1.0
                )
                (loss * (world / n) * weight).backward()
            del targets
            metrics[0] += loss.detach()
            metrics[5] += loss.detach() * weight
            metrics[1] += len(response)
            metrics[2] += int(not ended)
            metrics[3] += int(close in response)
            metrics[4] += int(
                close in response
                and bool(
                    tok.decode(
                        response[response.index(close) + 1 :], skip_special_tokens=True
                    ).strip()
                )
            )
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        lr = args.lr * min(1.0, step / min(40, steps))
        opt.param_groups[0]["lr"] = lr
        opt.step()
        dist.reduce(metrics, dst=0)
        if rank == 0:
            log = dict(
                zip(
                    ("mse", "mean_tokens", "capped", "closed", "final", "objective"),
                    (metrics[:6] / n).tolist(),
                )
            )
            times = metrics[6:].tolist()
            elapsed = time.perf_counter() - started
            log.update(
                grad_norm=norm.item(),
                lr=lr,
                step_seconds=elapsed,
                generated_tok_s=n * log["mean_tokens"] / elapsed,
                rollout_max_s=max(times),
                rollout_min_s=min(times),
            )
            print(f"{step}/{steps}", log, flush=True)
            if run:
                run.log(log, step=step)
            if not args.smoke and args.save_every > 0 and step % args.save_every == 0:
                save_adapter(student, args.out / f"step-{step}", STUDENT, REVISION)
    if args.smoke:
        if not any(bool(m.b.weight.count_nonzero()) for _, _, m in plain.adapters):
            raise RuntimeError("No adapter updates")
        if rank == 0:
            print("Two on-policy updates passed. No weights saved.")
    elif rank == 0:
        save_adapter(student, args.out / "adapter", STUDENT, REVISION)
        merge(plain.adapters)
        with TemporaryDirectory(dir=args.out) as tmp:
            student.eval().save_pretrained(tmp)
            tok.save_pretrained(tmp)
            Path(tmp).rename(args.out / "merged")
        if run:
            run.finish()
    dist.barrier(device_ids=[rank])
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
