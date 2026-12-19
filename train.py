"""Full LFM3 MuLoCo run. Launch with torchrun, without DDP."""

import argparse
import json
import os
from pathlib import Path
import time
import math
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist
from transformers import AutoModelForCausalLM, AutoTokenizer
from muloco import Local, Outer
from network import backward, forward, configure_model, fused_loss
from packed import (
    USER_WEIGHT,
    CONTEXT,
    Packed,
    WORKERS,
    SYNC,
    STAGES,
    SEGMENTS,
    TOTAL_TOKENS,
    EXPORTS,
    schedule,
)
from prepare import FILTER, MODEL

# LFM3 technical report, Table 9, first text SFT phase (AdamW).
# SEGMENTS counts global tokens per segment, independent of outer sync frequency.
TOTAL_STEPS = sum(steps for _, steps, _ in SEGMENTS)
MEAN_BATCH_TOKENS = TOTAL_TOKENS / TOTAL_STEPS
DEFAULT_LR = 1.8e-5 * math.sqrt(MEAN_BATCH_TOKENS / 12_600_000)
WARMUP_STEPS = 64
MAX_GRAD_NORM = 3.0


def clip_gradients(model):
    return torch.nn.utils.clip_grad_norm_(
        model.parameters(), MAX_GRAD_NORM, error_if_nonfinite=True
    )


def learning_rate(step, target=DEFAULT_LR):
    """Use the absolute, one-based local optimizer step across both stages."""
    return target * min(step / WARMUP_STEPS, 1.0)


def start_tracking(rank, settings, resume=None, benchmark=0):
    if rank != 0:
        return None
    import wandb

    prior = resume / "wandb_id" if resume and not benchmark else None
    run_id = prior.read_text().strip() if prior and prior.exists() else None
    return wandb.init(
        project="loopy pica",
        job_type="benchmark" if benchmark else "train",
        config=dict(
            **settings,
            workers=WORKERS,
            context=CONTEXT,
            sync_interval=SYNC,
            stages=STAGES,
            optimizer="MuLoCo",
            benchmark_steps=benchmark,
        ),
        id=run_id,
        resume="allow" if run_id else None,
    )


def export_weights(folder, model, tokenizer):
    """Publish a complete HF directory in one rename on the same filesystem."""
    folder.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder.parent, prefix=f".{folder.name}-") as tmp:
        previous = model.config.use_cache
        try:
            model.config.use_cache = True
            model.save_pretrained(tmp)
            tokenizer.save_pretrained(tmp)
        finally:
            model.config.use_cache = previous
        Path(tmp).rename(folder)


def attention_flops(config, positions):
    """QK and AV each cost 2 FLOPs per channel and pair, backward costs twice forward."""
    lengths = positions + 1
    full = config.layer_types.count("full_attention")
    sliding = config.layer_types.count("sliding_attention")
    pairs = full * lengths.sum().item()
    if sliding:
        pairs += sliding * lengths.clamp_max(config.sliding_window).sum().item()
    return 12 * config.num_attention_heads * config.head_dim * pairs


def mfu_percent(flops, seconds, peak_tflops):
    return 100 * flops / (seconds * WORKERS * peak_tflops * 1e12)


def step_estimates(count, params, attention, seconds, peak_tflops):
    """Extrapolate rank zero's work without synchronizing independent workers."""
    throughput = count * WORKERS / seconds
    flops = (6 * params * count + attention) * WORKERS
    return throughput, mfu_percent(flops, seconds, peak_tflops)


def restore(folder, inner, outer, settings):
    state = torch.load(
        folder / f"rank-{outer.rank}.pt",
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )
    if state["settings"] != settings:
        raise ValueError("Checkpoint settings mismatch")
    inner.load_state_dict(state["inner"])
    for key in ("snapshot", "velocity"):
        for dst, src in zip(getattr(outer, key), state[key], strict=True):
            dst.copy_(src)
    if state["rng"] is not None:
        torch.cuda.set_rng_state(state["rng"])
    return state["step"]


@torch.no_grad()
def verify_packing(model):
    # Exercise the actual attention backend and conv path before a long run.
    sample = dict(
        input_ids=torch.tensor([[2, 3, 4, 5, 6, 7, 8, 9]]),
        position_ids=torch.tensor([[0, 1, 2, 3, 0, 1, 2, 3]]),
        seq_idx=torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1]]),
    )
    model.eval()
    out = forward(model, sample)[4:]
    sample["input_ids"][0, :4] = torch.tensor([17, 22, 10, 19])
    torch.testing.assert_close(out, forward(model, sample)[4:], rtol=0.005, atol=0.005)
    model.train()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/2b"))
    parser.add_argument("--out", type=Path, default=Path("runs/base-2b"))
    parser.add_argument(
        "--resume",
        type=Path,
        help="Full-state checkpoint with matching dataset and settings only",
    )
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument(
        "--muon-lr",
        type=float,
        help="Override Muon base before RMS matching (defaults to --lr)",
    )
    parser.add_argument("--outer-lr", type=float, default=0.7)
    parser.add_argument("--momentum", type=float, default=0.6)
    parser.add_argument(
        "--benchmark",
        type=int,
        default=0,
        help="Benchmark this many steps, syncing every 16 steps and at the end, no writes",
    )
    for flag in ("compile", "liger", "fused-loss", "triton-conv", "fused-adam"):
        parser.add_argument(
            "--" + flag, action=argparse.BooleanOptionalAction, default=True
        )
    parser.add_argument(
        "--cuda-graphs",
        action="store_true",
        help="Request CUDA graphs via Inductor reduce-overhead mode",
    )
    parser.add_argument(
        "--cudnn-benchmark",
        action="store_true",
        help="Autotune eligible cuDNN convolutions in the reference path",
    )
    parser.add_argument("--muon-batch", type=int, default=4)
    parser.add_argument(
        "--keep-layers",
        type=int,
        default=0,
        help="Last N layers to retain without activation checkpointing",
    )
    parser.add_argument("--chunk", type=int, default=512)
    parser.add_argument(
        "--peak-tflops",
        type=float,
        default=80.0,
        help="Dense BF16 peak per GPU (default RTX 3090 Ti)",
    )
    args = parser.parse_args()
    if args.muon_lr is None:
        args.muon_lr = args.lr
    if not all(math.isfinite(x) and x > 0 for x in (args.lr, args.muon_lr)):
        parser.error("Learning rates must be finite and positive")
    if min(args.chunk, args.muon_batch) < 1 or args.keep_layers < 0:
        parser.error("Invalid chunk, Muon batch or retained layer count")
    if not math.isfinite(args.peak_tflops) or args.peak_tflops <= 0:
        parser.error("--peak-tflops must be finite and positive")
    if args.cuda_graphs and not args.compile:
        parser.error("--cuda-graphs requires --compile")
    if args.cudnn_benchmark and args.triton_conv:
        parser.error("--cudnn-benchmark requires --no-triton-conv")
    torch.backends.cudnn.benchmark = args.cudnn_benchmark
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    rank = dist.get_rank()
    if dist.get_world_size() != WORKERS:
        raise ValueError("Requires eight GPUs")
    data = Packed(args.data)
    meta = data.meta
    if (
        meta.get("conversation_filter") != FILTER
        or meta["model"] != MODEL
        or meta["tokenizer"] != MODEL
        or meta["model_revision"] != meta["tokenizer_revision"]
        or meta["tokens"] != TOTAL_TOKENS
    ):
        raise ValueError(
            "Expected 2B LFM3 Base targets with reasoning on every assistant turn"
        )
    if args.resume and not (args.resume / "complete").exists():
        raise ValueError("Incomplete checkpoint")
    if not args.benchmark and args.out.exists():
        raise FileExistsError(args.out)
    settings = dict(
        meta=meta,
        compile_blocks=args.compile,
        cuda_graphs=args.cuda_graphs,
        cudnn_benchmark=args.cudnn_benchmark,
        liger=args.liger,
        fused_loss=args.fused_loss,
        triton_conv=args.triton_conv,
        fused_adam=args.fused_adam,
        muon_batch=args.muon_batch,
        inner_optimizer="CMuon",
        muon_split="lfm3_conv_B_C_x",
        keep_layers=args.keep_layers,
        user_weight=USER_WEIGHT,
        lr=args.lr,
        warmup_steps=WARMUP_STEPS,
        lr_schedule="linear_warmup_then_constant",
        outer_lr=args.outer_lr,
        momentum=args.momentum,
    )
    if args.muon_lr != args.lr:
        settings["muon_base_lr"] = args.muon_lr
    torch.manual_seed(42 + rank)
    model = AutoModelForCausalLM.from_pretrained(
        args.resume / "model" if args.resume else MODEL,
        revision=None if args.resume else meta["model_revision"],
        dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
    ).cuda()
    model.config.use_cache = False
    configure_model(
        model,
        triton_conv=args.triton_conv,
        liger=args.liger,
        compile_blocks=args.compile,
        cuda_graphs=args.cuda_graphs,
        keep_layers=args.keep_layers,
    )
    loss_fn = fused_loss() if args.fused_loss else None
    verify_packing(model)
    inner = Local(model, batch_size=args.muon_batch, fused_adam=args.fused_adam)
    outer = Outer(inner, rank, WORKERS)
    start = restore(args.resume, inner, outer, settings) if args.resume else 0
    if start > SEGMENTS[0][1]:
        raise ValueError(
            "Legacy checkpoints after the first stage use incompatible packing boundaries"
        )
    steps = TOTAL_STEPS
    params = sum(p.numel() for p in model.parameters())
    run = start_tracking(
        rank,
        dict(
            settings,
            mean_global_batch_tokens=MEAN_BATCH_TOKENS,
            max_grad_norm=MAX_GRAD_NORM,
            peak_tflops=args.peak_tflops,
            parameters=params,
        ),
        args.resume,
        args.benchmark,
    )
    tokenizer = (
        AutoTokenizer.from_pretrained(MODEL, revision=meta["model_revision"])
        if rank == 0 and not args.benchmark
        else None
    )
    local_attention = 0
    round_loss = torch.zeros((), device="cuda", dtype=torch.float64)
    tokens_seen = 0
    if outer.world > 1:
        dist.barrier()
    torch.cuda.synchronize()
    begin = time.monotonic()
    consumed = 0
    trial = args.benchmark
    for step, weight, blocks in schedule(rank):
        count = sum(n for _, n in blocks)
        tokens_seen += count * WORKERS
        if step <= start:
            continue
        step_begin = time.monotonic()
        step_attention = 0
        consumed += count * WORKERS
        total = torch.zeros((), device="cuda")
        for offset, n in blocks:
            if args.cuda_graphs:
                torch.compiler.cudagraph_mark_step_begin()
            batch = data.block(offset, n, weight)
            step_attention += attention_flops(model.config, batch["position_ids"])
            total += backward(model, batch, count, args.chunk, loss_fn)
        local_attention += step_attention
        norm = clip_gradients(model)
        lr = learning_rate(step, args.lr)
        muon_lr = learning_rate(step, args.muon_lr)
        inner.step(muon_lr, adam_lr=lr)
        round_loss.add_(total.double(), alpha=count)
        metrics = {}
        if rank == 0:
            loss_value, pre_clip = total.item(), norm.item()
            throughput, step_mfu = step_estimates(
                count,
                params,
                step_attention,
                time.monotonic() - step_begin,
                args.peak_tflops,
            )
            metrics = {
                "train/rank0_loss": loss_value,
                "train/rank0_grad_norm": pre_clip,
                "train/estimated_tokens_s": throughput,
                "train/estimated_mfu_pct": step_mfu,
                "train/lr": lr,
                "train/muon_base_lr": muon_lr,
                "train/tokens": tokens_seen,
                "train/batch_tokens": count * WORKERS,
                "train/reasoning_weight": weight,
                "train/user_weight": USER_WEIGHT,
            }
            print(
                f"{step}/{steps} lr={lr:.6g} local_loss={loss_value:.5f} "
                f"grad_norm_pre_clip={pre_clip:.4f} throughput {throughput:,.0f} tok/s MFU {step_mfu:.2f}% (est.)",
                flush=True,
            )
        if step % SYNC == 0 or step - start == trial:
            dist.barrier()
            torch.cuda.synchronize()
            local = time.monotonic() - begin
            outer.sync(args.outer_lr, args.momentum)
            torch.cuda.synchronize()
            elapsed = time.monotonic() - begin
            peak = torch.tensor(torch.cuda.max_memory_allocated(), device="cuda")
            dist.reduce(peak, dst=0, op=dist.ReduceOp.MAX)
            stats = torch.stack((round_loss, round_loss.new_tensor(local_attention)))
            dist.reduce(stats, dst=0)
            if rank == 0:
                loss_sum, attention = stats.tolist()
                flops = 6 * params * consumed + attention
                summary = dict(
                    mfu_pct=mfu_percent(flops, elapsed, args.peak_tflops),
                    local_seconds=local,
                    sync_seconds=elapsed - local,
                    tokens=consumed,
                    tokens_s=consumed / elapsed,
                    max_peak_GiB=peak.item() / 2**30,
                    rank0_peak_GiB=torch.cuda.max_memory_allocated() / 2**30,
                    loss=loss_sum / consumed,
                )
                print(json.dumps(dict(step=step, **summary)), flush=True)
                metrics.update({f"round/{k}": v for k, v in summary.items()})
                run.log(metrics, step=step)
            round_loss.zero_()
            if trial and step - start >= trial:
                break
            if not trial and tokens_seen in EXPORTS:
                if rank == 0:
                    folder = args.out / EXPORTS[tokens_seen]
                    export_weights(folder, model, tokenizer)
                    print(f"Saved {tokens_seen:,} targets to {folder}", flush=True)
                dist.barrier(device_ids=[torch.cuda.current_device()])
                torch.cuda.synchronize()
            local_attention = 0
            begin = time.monotonic()
            consumed = 0
        elif run is not None:
            run.log(metrics, step=step)
    if run is not None:
        run.finish()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
