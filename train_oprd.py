"""LFM3 OPRD-Vanilla. Generate on policy, then match every response position."""

import argparse
from collections import Counter
from datetime import timedelta
import faulthandler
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
from torch.distributed.elastic.multiprocessing.errors import record
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

import oprd_recovery as recovery
from muloco import Local
from oprd_pipeline import Stage, groups, pipeline, clip_pair, refresh, share_samples

TEACHER = "LiquidAI/LFM3-1.7B"
STUDENT = "RockTheBoat/loopy-pica-1.7B-SFT-FTPO-21-12-2026"
REVISION = "d2e83abdf662c2df0b3a21e3de9ffadcd51f7ba3"
WARMUP_STEPS = 15
# Keep on-policy sampling independent of benchmark decoding settings.
SAMPLING = dict(temperature=0.7, top_k=40, top_p=0.95, repetition_penalty=1.0)


def progress(message):
    rank = int(os.environ.get("LOCAL_RANK", 0))
    if rank == 0 or os.environ.get("OPRD_TRACE") == "1":
        print(f"[{time.strftime('%H:%M:%S')} rank {rank}] {message}", flush=True)
    if os.environ.get("OPRD_TRACE") == "1":
        faulthandler.dump_traceback_later(120, repeat=True)


def prefetch(teacher_revision):
    """Populate the shared Hub cache once before creating NCCL groups."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    for repo, revision in ((STUDENT, REVISION), (TEACHER, teacher_revision)):
        progress(f"Checking {repo} @ {revision}")
        options = dict(
            repo_id=repo,
            revision=revision,
            allow_patterns=[
                "*.json",
                "*.jinja",
                "model*.safetensors",
                "*.model",
                "*.txt",
            ],
        )

        try:
            path = Path(snapshot_download(**options, local_files_only=True))
            if all(
                (path / f).is_file()
                for f in (
                    "config.json",
                    "tokenizer.json",
                    "tokenizer_config.json",
                    "model.safetensors",
                )
            ) and (
                (path / "chat_template.jinja").is_file()
                or json.loads((path / "tokenizer_config.json").read_text()).get(
                    "chat_template"
                )
            ):
                continue
        except LocalEntryNotFoundError:
            pass
        progress(f"Downloading missing files for {repo}")
        snapshot_download(**options)


def index_data(root, verify=True, limit=None, languages=("en", "pl")):
    meta = json.loads((root / "manifest.json").read_text())
    if (meta["student"], meta["student_revision"], meta["enable_thinking"]) != (
        STUDENT,
        REVISION,
        True,
    ):
        raise ValueError("Expected reasoning-enabled FTPO collection")
    rows = []
    for lang in languages:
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
            while limit is None or n < limit:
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
        if n != (
            meta["per_source"] if limit is None else min(limit, meta["per_source"])
        ):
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
    if not counts or set(counts) != {row[0] for row in rows}:
        raise ValueError("No complete conversations left for a selected language")
    return keep, dict(counts)


def preflight(rows, files, tok, limit, device, rank, world):
    lengths = [0] * len(rows)
    for i in range(rank, len(rows), world):
        lengths[i] = len(prompt(files, rows[i], tok))
    progress(f"Sharing prompt lengths for {len(rows)} turns")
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
    return turns / (len(counts) * conversation_denominator(row, counts))


def conversation_denominator(row, counts):
    return counts[row[0]] * row[3]


def rollout_layout(backend, world, rank):
    # Stage 1 has more room for persistent rollout weights and the KV cache.
    if backend == "vllm-resident":
        return world // 2, rank // 2, rank % 2 == 1
    return world, rank, True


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


def epoch_batches(rows, batch, world, rank, seed, lengths, epochs):
    for epoch in range(1, epochs + 1):
        for local, n in batches(rows, batch, world, rank, seed + epoch - 1, lengths):
            yield epoch, local, n


def load_models(args, device, tok):
    common = dict(
        dtype=torch.bfloat16,
        device_map={"": device},
        attn_implementation="flash_attention_2",
        local_files_only=True,
    )
    progress("Checking teacher tokenizer")
    teacher_tok = AutoTokenizer.from_pretrained(
        TEACHER, revision=args.teacher_revision, local_files_only=True
    )
    if tok.get_vocab() != teacher_tok.get_vocab():
        raise ValueError("Teacher and student token IDs differ")
    progress(f"Loading student {STUDENT}")
    student = AutoModelForCausalLM.from_pretrained(STUDENT, revision=REVISION, **common)
    progress(f"Student ready, loading teacher {TEACHER}")
    teacher = AutoModelForCausalLM.from_pretrained(
        TEACHER, revision=args.teacher_revision, **common
    )
    progress("Teacher ready")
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
    return student, teacher


@torch.no_grad()
def verify_replicas(student, device, world):
    # Smoke only. Hash all weights one tensor at a time to bound host memory.
    digest = hashlib.sha256()
    for p in student.parameters():
        digest.update(p.detach().cpu().contiguous().view(torch.uint8).numpy())
    local = torch.tensor(list(digest.digest()), dtype=torch.uint8, device=device)
    hashes = torch.empty(world * len(local), dtype=local.dtype, device=device)
    dist.all_gather_into_tensor(hashes, local)
    if not (hashes.view(world, -1) == local).all():
        raise RuntimeError("Student weights diverged across ranks")


def save_model(student, tok, destination):
    with TemporaryDirectory(dir=destination.parent) as tmp:
        student.eval().save_pretrained(tmp)
        tok.save_pretrained(tmp)
        Path(tmp).rename(destination)


@record
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/opd-40k"))
    parser.add_argument("--out", type=Path, default=Path("runs/oprd-full-lfm3"))
    parser.add_argument("--teacher-revision", required=True)
    parser.add_argument("--muon-batch", type=int, default=2)
    parser.add_argument("--language", choices=("both", "en", "pl"), default="both")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--global-batch", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    parser.add_argument("--context", type=int, default=16384)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--recovery-every", type=int, default=10)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from the rolling checkpoint in --out",
    )
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--stress-context",
        action="store_true",
        help="Smoke only: exercise two consecutive maximum-length synthetic trajectories per pair",
    )
    parser.add_argument("--smoke-tokens", type=int, default=32)
    parser.add_argument(
        "--rollout-backend", choices=("vllm", "vllm-resident", "hf"), default="vllm"
    )
    parser.add_argument(
        "--cuda-graphs", action="store_true", help="Capture vLLM decode graphs"
    )
    drafter = parser.add_mutually_exclusive_group()
    drafter.add_argument(
        "--dspark", type=Path, help="Local LFM3 DSpark snapshot (8 proposals)"
    )
    drafter.add_argument(
        "--dflash2", type=Path, help="Local vLLM-format LFM3 DFlash2 drafter directory"
    )
    parser.add_argument("--vllm-kv-mib", type=int, default=2048)
    parser.add_argument("--vllm-python", type=Path, default=Path(".serve/bin/python"))
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args()
    if args.rollout_backend == "hf" and (
        args.cuda_graphs or args.dflash2 or args.dspark
    ):
        parser.error("--cuda-graphs and speculative decoding require vLLM")
    spec = None
    if args.dflash2:
        from oprd_vllm import draft_options

        spec = draft_options(args.dflash2)
    elif args.dspark:
        from oprd_vllm import dspark_options

        spec = dspark_options(args.dspark)
    if args.stress_context and (not args.smoke or args.max_new_tokens < 2):
        parser.error(
            "--stress-context requires --smoke and at least two generated tokens"
        )
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    languages = ("en", "pl") if args.language == "both" else (args.language,)
    epochs = 1 if args.smoke else args.epochs
    rank = int(os.environ["LOCAL_RANK"])
    if int(os.environ["LOCAL_WORLD_SIZE"]) != int(os.environ["WORLD_SIZE"]):
        parser.error("Use a single node for local pipeline pairs")
    device = torch.device("cuda", rank)
    if args.smoke:
        os.environ["OPRD_TRACE"] = "1"
    progress("Initializing CUDA and NCCL")
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(minutes=60))
    world = dist.get_world_size()
    progress("Creating DDP and pipeline groups")
    data_group, pair = groups(rank, world)
    dp = world // 2
    stage = rank % 2
    if (
        args.global_batch < world
        or not 0 < args.max_new_tokens < args.context
        or min(args.smoke_tokens, args.vllm_kv_mib) < 1
        or args.muon_batch < 1
        or args.lr <= 0
    ):
        parser.error("Invalid batch, token budget or learning rate")
    if args.recovery_every < 0 or (args.resume and args.smoke):
        parser.error("Use a nonnegative recovery interval and resume only real runs")
    if args.resume and (args.out / "final").exists():
        raise FileExistsError(args.out / "final")
    prior = recovery.checkpoint(args.out) if args.resume else None
    start = prior["step"] if prior else 0
    if args.out.exists() and not args.smoke and not prior:
        raise FileExistsError(args.out)
    limit = 4 * args.global_batch if args.smoke else None
    progress(
        f"Indexing {limit} conversations per language"
        if args.smoke
        else "Indexing and verifying full dataset"
    )
    rows, meta = index_data(
        args.data, verify=rank == 0 and not args.smoke, limit=limit, languages=languages
    )
    indexed = Counter(lang for lang, _ in {row[:2] for row in rows})
    torch.manual_seed(args.seed)
    progress("Loading student tokenizer")
    tok = AutoTokenizer.from_pretrained(
        STUDENT, revision=REVISION, local_files_only=True
    )
    files = {lang: (args.data / f"{lang}.jsonl").open("rb") for lang in languages}
    progress("Checking prompt lengths and complete conversations")
    rows, counts, lengths = preflight(
        rows, files, tok, args.context - args.max_new_tokens, device, rank, world
    )
    response_limit = args.max_new_tokens
    if args.smoke:
        if len(rows) < 2 * args.global_batch:
            raise ValueError(
                f"Smoke subset has only {len(rows)} usable turns. Reduce --global-batch or increase --context"
            )
        rows = random.Random(args.seed).sample(rows, 2 * args.global_batch)
        args.max_new_tokens = min(args.smoke_tokens, args.max_new_tokens)
    engine = None
    resident = args.rollout_backend == "vllm-resident"
    workers, worker_id, active = rollout_layout(args.rollout_backend, world, rank)
    capacity = math.ceil(args.global_batch / workers)
    if active and args.rollout_backend != "hf":
        from oprd_vllm import Client

        progress("Starting local vLLM worker")
        engine = Client(
            args.vllm_python,
            rank,
            dict(
                student=STUDENT,
                revision=REVISION,
                seed=args.seed + rank + start * world,
                first_step=start + 1,
                context=args.context,
                capacity=capacity,
                resident=resident,
                kv_mib=args.vllm_kv_mib,
                cuda_graphs=args.cuda_graphs,
                speculative_config=spec,
                verify=args.smoke,
                sampler=SAMPLING,
                max_tokens=args.max_new_tokens,
                eos=tok.eos_token_id,
            ),
        )
        progress(f"vLLM {engine.version} ready")
    version = [engine.version if engine else None]
    if resident:
        dist.broadcast_object_list(version, src=1, device=device)
    student, teacher = load_models(args, device, tok)
    if args.context > min(m.config.max_position_embeddings for m in (teacher, student)):
        raise ValueError("Context exceeds model capacity")
    progress("Building pipeline stages")
    student.requires_grad_(False)
    stages = [Stage(student, i) for i in range(2)]
    plain = stages[stage].requires_grad_(True)
    target = Stage(teacher, stage).eval()
    del teacher
    progress(f"Synchronizing DDP stage {stage}")
    policy = DDP(
        plain,
        device_ids=[rank],
        process_group=data_group,
        broadcast_buffers=False,
        gradient_as_bucket_view=True,
    )
    torch.manual_seed(args.seed + rank)
    params = list(plain.parameters())
    progress("Initializing CMuon and AdamW")
    opt = Local(plain, batch_size=args.muon_batch, fused_adam=True, muon_weight_decay=0)
    if args.smoke:
        before = opt.master[-1].clone()
    gen = GenerationConfig(
        do_sample=True,
        use_cache=True,
        pad_token_id=tok.pad_token_id,
        eos_token_id=tok.eos_token_id,
        max_new_tokens=args.max_new_tokens,
        **SAMPLING,
    )
    close = tok.convert_tokens_to_ids("</think>")
    steps_per_epoch = math.ceil(len(rows) / args.global_batch)
    steps = steps_per_epoch * epochs
    report = dict(
        vars(args),
        student=STUDENT,
        revision=REVISION,
        teacher=TEACHER,
        dataset={k: v for k, v in meta.items() if not k.startswith("teacher")},
        sampler=SAMPLING,
        speculative_config=spec,
        vllm_version=version[0],
        rollout_workers=workers,
        steps=steps,
        resumed_step=start,
        warmup_steps=min(WARMUP_STEPS, steps),
        steps_per_epoch=steps_per_epoch,
        turns_per_epoch=len(rows),
        turns=len(rows) * epochs,
        world=world,
        optimizer="CMuon + AdamW",
        teacher_precision="bf16",
        pp=2,
        dp=dp,
        sites=plain.sites,
        stage_grad_mib=[
            sum(p.numel() * p.element_size() for p in module.parameters()) / 2**20
            for module in stages
        ],
        eligible_conversations=counts,
        over_context={k: indexed[k] - v for k, v in counts.items()},
    )
    report = json.loads(json.dumps(report, default=str))
    if prior:
        recovery.restore(args.out, prior, report, stage, plain, opt)
        refresh(stages, pair, rank)
        torch.manual_seed(args.seed + rank + start * world)
        progress(f"Restored weights and optimizer after update {start}")
    run = None
    if rank == 0:
        print(json.dumps(report, indent=2), flush=True)
        if not args.smoke:
            if not prior:
                args.out.mkdir(parents=True)
                (args.out / "oprd.json").write_text(json.dumps(report, indent=2))
            elif args.save_every > 0 and start % args.save_every == 0:
                # A crash can land between rolling publication and HF export.
                destination = args.out / f"step-{start}"
                if not destination.exists():
                    save_model(student, tok, destination)
            if not args.no_wandb:
                import wandb

                run = wandb.init(project="loopy pica", job_type="oprd", config=report)
    for step, (epoch, local, n) in enumerate(
        epoch_batches(
            rows, args.global_batch, workers, worker_id, args.seed, lengths, epochs
        ),
        1,
    ):
        if step <= start:
            continue
        started = time.perf_counter()
        if not active:
            local = []
        prompts = [prompt(files, row, tok) for row in local]
        if max(map(len, prompts), default=0) + args.max_new_tokens > args.context:
            raise ValueError(
                f"Prompt exceeds context with generation reserve. Increase --context. Rows {local}"
            )
        if args.smoke or os.environ.get("OPRD_TRACE") == "1":
            progress("Generating student rollouts")
        if not active:
            responses, engine_times = [], None
        elif engine is None:
            responses = rollout(student, prompts, gen, device)
            engine_times = None
        else:
            responses, engine_times = engine.rollout(student, prompts, device, step)
        rollout_seconds = time.perf_counter() - started
        if args.smoke or os.environ.get("OPRD_TRACE") == "1":
            progress("Exchanging rollouts")
        samples = share_samples(
            [
                (
                    p,
                    response,
                    conversation_denominator(local[j], counts) if not args.smoke else 1,
                )
                for j, (p, (response, _)) in enumerate(
                    zip(prompts, responses, strict=True)
                )
            ],
            pair,
            device,
            capacity,
            args.context,
        )
        samples = [
            (ids, start, len(rows) / (len(counts) * denom) if not args.smoke else 1.0)
            for ids, start, denom in samples
        ]
        if args.stress_context:
            # Exercise the worst-case training shape after a normal short rollout.
            # Replace existing samples so the optimizer and DDP schedules stay intact.
            progress(
                f"Synthetic stress test: {args.context} tokens, {response_limit} response positions"
            )
            first = max(0, len(samples) - 3)
            for j in range(first, min(first + 2, len(samples))):
                ids, _, weight = samples[j]
                ids = ids.repeat(1, math.ceil(args.context / ids.size(1)))[
                    :, : args.context
                ].contiguous()
                samples[j] = (ids, args.context - response_limit, weight)
        policy.train()
        metrics = torch.zeros(11 + world, device=device)
        if engine_times:
            metrics[6:9] = torch.tensor(engine_times[:3], device=device)
            if spec:
                metrics[-2:] = torch.tensor(engine_times[3:], device=device)
        metrics[9 + rank] = rollout_seconds
        # Both stages contribute their share of each loss. Count tokens only once.
        if args.smoke or os.environ.get("OPRD_TRACE") == "1":
            progress("Pipeline forward/backward and DDP")
        metrics[0], metrics[5] = pipeline(policy, target, samples, dp / n, pair, rank)
        for response, ended in responses:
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
        if args.smoke or os.environ.get("OPRD_TRACE") == "1":
            progress("Clipping and optimizer step")
        norm = clip_pair(params, pair)
        lr = args.lr * min(1.0, step / min(WARMUP_STEPS, steps))
        opt.step(lr)
        if args.smoke or os.environ.get("OPRD_TRACE") == "1":
            progress("Refreshing student replicas")
        refresh(stages, pair, rank)
        dist.reduce(metrics, dst=0)
        if rank == 0:
            log = dict(
                zip(
                    ("mse", "mean_tokens", "capped", "closed", "final", "objective"),
                    (metrics[:6] / n).tolist(),
                )
            )
            if args.rollout_backend != "hf":
                log.update(
                    zip(
                        ("weight_sync_mean_s", "vllm_generate_mean_s", "sleep_mean_s"),
                        (metrics[6:9] / workers).tolist(),
                    )
                )
            if spec:
                proposed, accepted = metrics[-2:].tolist()
                log.update(draft_tokens=proposed, draft_accepted=accepted)
                if proposed:
                    log["draft_acceptance"] = accepted / proposed
                else:
                    progress(
                        "No speculative proposals reported. Check drafter activation and vLLM counters."
                    )
            times = metrics[9 : 9 + world].tolist()
            if resident:
                times = times[1::2]
            elapsed = time.perf_counter() - started
            log.update(
                epoch=epoch,
                grad_norm=norm.item(),
                lr=lr,
                step_seconds=elapsed,
                generated_tok_s=n * log["mean_tokens"] / elapsed,
                rollout_tok_s=n * log["mean_tokens"] / max(times),
                rollout_max_s=max(times),
                rollout_min_s=min(times),
            )
            print(f"{step}/{steps}", log, flush=True)
            if run:
                run.log(log, step=step)
        if not args.smoke and args.recovery_every and step % args.recovery_every == 0:
            recovery.save(args.out, step, report, rank, plain, opt)
        if (
            rank == 0
            and not args.smoke
            and args.save_every > 0
            and step % args.save_every == 0
        ):
            destination = args.out / f"step-{step}"
            if not destination.exists():
                save_model(student, tok, destination)
    if engine is not None:
        engine.close()
    if args.smoke:
        if torch.equal(before, opt.master[-1]):
            raise RuntimeError(f"No update detected on stage {stage}")
        if args.smoke or os.environ.get("OPRD_TRACE") == "1":
            progress("Checking full model hashes")
        verify_replicas(student, device, world)
        print(
            f"Rank {rank} peak allocated {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB",
            flush=True,
        )
        if rank == 0:
            print(
                "Two full on-policy updates passed. All student weights match. No weights saved."
            )
    elif rank == 0:
        save_model(student, tok, args.out / "final")
        recovery.clear(args.out)
        if run:
            run.finish()
    dist.barrier(device_ids=[rank])
    dist.destroy_process_group()
    faulthandler.cancel_dump_traceback_later()


if __name__ == "__main__":
    main()
