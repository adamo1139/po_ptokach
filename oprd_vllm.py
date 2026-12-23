"""One persistent, local vLLM rollout engine per rollout GPU, in .serve.

The trainer and vLLM use different Python environments. Only a private inherited
socket carries control messages, tokens and CUDA IPC handles. Model storage
remains owned by the trainer until the receiver finishes the weight update.
"""

import atexit
import json
from multiprocessing.connection import Connection
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import traceback


def draft_options(path):
    """Read an offline vLLM-format DFlash2 checkpoint before starting CUDA."""
    root = Path(path).resolve()
    cfg = json.loads((root / "config.json").read_text())
    if cfg.get("model_type") == "lfm3_dflash2_draft":
        raise ValueError(
            "Native LiquidAI lfm3_dflash2_draft needs conversion to a vLLM "
            "DFlash2DraftModel checkpoint. Renaming the architecture is insufficient."
        )
    if "DFlash2DraftModel" not in cfg.get("architectures", []):
        raise ValueError("Expected a vLLM DFlash2DraftModel checkpoint")
    draft = cfg.get("dflash_config") or {}
    block = draft.get("block_size", cfg.get("block_size"))
    if not isinstance(block, int) or block < 2:
        raise ValueError("Missing or invalid DFlash2 block_size")
    if not list(root.glob("*.safetensors")):
        raise ValueError("Missing DFlash2 safetensors")
    return dict(method="dflash", model=str(root), num_speculative_tokens=block - 1)


def dspark_options(path):
    root = Path(path).resolve()
    if not (root / "config.json").is_file() or not any(root.glob("*.safetensors")):
        raise ValueError(f"Incomplete DSpark snapshot at {root}")
    # vLLM infers the method from the published Speculators checkpoint.
    return dict(model=str(root), num_speculative_tokens=8)


def engine_options(config):
    options = dict(enforce_eager=not config["cuda_graphs"])
    spec = config.get("speculative_config")
    width = 1
    if spec:
        options["speculative_config"] = spec
        options["disable_log_stats"] = False
        width += spec["num_speculative_tokens"]
    if config["cuda_graphs"]:
        # Bound capture memory; sizes count query tokens, including draft verification.
        capacity = config["capacity"]
        sizes = sorted(
            {capacity, *(n for n in (1, 2, 4, 8, 16, 24, 32, 48, 64) if n < capacity)}
        )
        options["compilation_config"] = dict(
            mode=0,
            cudagraph_mode="FULL_DECODE_ONLY",
            cudagraph_capture_sizes=[width * n for n in sizes],
        )
    return options


def sleep_engine(engine, config):
    # Level 2 discards all weights. Only the student is refreshed via IPC.
    if not config.get("resident"):
        engine.sleep(level=1 if config.get("speculative_config") else 2)


def worker_env(rank):
    env = os.environ.copy()
    gpu = env["CUDA_VISIBLE_DEVICES"].split(",")[rank]
    for key in list(env):
        if key.startswith(("TORCHELASTIC_", "PET_", "NCCL_", "TORCH_NCCL_")) or key in {
            "RANK",
            "LOCAL_RANK",
            "WORLD_SIZE",
            "LOCAL_WORLD_SIZE",
            "MASTER_ADDR",
            "MASTER_PORT",
            "GROUP_RANK",
            "ROLE_RANK",
            "ROLE_WORLD_SIZE",
            "GROUP_WORLD_SIZE",
            "ROLE_NAME",
            "VIRTUAL_ENV",
            "PYTHONPATH",
            "PYTORCH_ALLOC_CONF",
            "PYTORCH_CUDA_ALLOC_CONF",
            "VLLM_HOST_IP",
            "VLLM_PORT",
            "VLLM_DP_RANK",
            "VLLM_DP_SIZE",
        }:
            env.pop(key)
    env.update(
        CUDA_VISIBLE_DEVICES=gpu,
        VLLM_ENABLE_V1_MULTIPROCESSING="0",
        VLLM_NO_USAGE_STATS="1",
        HF_HUB_OFFLINE="1",
        VLLM_LOGGING_LEVEL="WARNING",
    )
    return env


def embedding_digest(model):
    # Small, exact check spanning common tokens and the special-token region.
    import hashlib
    import torch

    weight = model.model.embed_tokens.weight.detach()
    # vLLM can warn that ParallelLMHead received no standalone checkpoint
    # weight. Verify the effective output projection after every smoke refresh.
    head = model.lm_head.weight.detach()
    vocab = model.config.vocab_size
    if (
        min(weight.size(0), head.size(0)) < vocab
        or head.dtype != weight.dtype
        or not torch.equal(head[:vocab], weight[:vocab])
    ):
        raise RuntimeError("LFM3 output head differs from tied input embeddings")
    rows = torch.cat([weight[:256], weight[124880:124912]])
    return hashlib.sha256(rows.cpu().contiguous().view(torch.uint8).numpy()).hexdigest()


def export_weights(student, device):
    import torch
    from torch.multiprocessing.reductions import reduce_tensor

    uuid = str(torch.cuda.get_device_properties(device).uuid)
    info = dict(names=[], dtype_names=[], shapes=[], ipc_handles=[])
    # named_parameters deduplicates the tied embedding / LM head.
    # Validate the whole model before creating any IPC references. A failure
    # halfway through export leaves handles that no consumer can release.
    params = list(student.named_parameters())
    for name, p in params:
        if p.device != device or p.dtype != torch.bfloat16 or not p.is_contiguous():
            raise ValueError(
                f"Expected contiguous BF16 parameter {name} on {device}, "
                f"got {p.dtype} on {p.device}, shape={p.shape}, stride={p.stride()}"
            )
    for name, p in params:
        # Undo Transformers' LFM3 checkpoint-to-module rename. vLLM's
        # load_weights consumes checkpoint keys even during IPC updates.
        info["names"].append(
            name.replace(".self_attn.g_proj.", ".self_attn.gate_proj.")
        )
        info["dtype_names"].append("bfloat16")
        info["shapes"].append(list(p.shape))
        info["ipc_handles"].append({uuid: reduce_tensor(p.detach())[1]})
    return info


class Client:
    def __init__(self, python, rank, config):
        self.verify = config["verify"]
        parent, child = socket.socketpair()
        self.conn = Connection(parent.detach())
        with child:
            self.proc = subprocess.Popen(
                [str(python), str(Path(__file__).resolve()), str(child.fileno())],
                pass_fds=(child.fileno(),),
                env=worker_env(rank),
            )
        atexit.register(self.close)
        self.conn.send(config)
        self.version = self.receive()

    def receive(self):
        try:
            status, data = self.conn.recv()
        except EOFError as exc:
            raise RuntimeError(
                f"vLLM worker exited ({self.proc.poll()}). Check preceding GPU logs."
            ) from exc
        if status != "ok":
            raise RuntimeError(f"vLLM worker failed\n{data}")
        return data

    def rollout(self, student, prompts, device, step):
        import torch

        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        info = export_weights(student, device)
        if self.verify or os.getenv("OPRD_TRACE") == "1":
            print(
                f"vLLM step {step} exported {len(info['names'])} IPC handles",
                flush=True,
            )
        digest = embedding_digest(student) if self.verify else None
        self.conn.send((step, info, prompts, digest))
        version, responses, timings = self.receive()
        torch.cuda.ipc_collect()
        if version != step or len(responses) != len(prompts):
            raise RuntimeError("Stale or incomplete vLLM batch")
        return responses, timings

    def close(self):
        if self.conn.closed:
            return
        self.conn.close()
        try:
            self.proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()


def draft_counts(engine):
    totals = [0, 0]
    for metric in engine.get_metrics():
        name = metric.name.removesuffix("_total")
        if name == "vllm:spec_decode_num_draft_tokens":
            totals[0] += metric.value
        elif name == "vllm:spec_decode_num_accepted_tokens":
            totals[1] += metric.value
    return totals


def generate(engine, params_cls, config, step, weights, prompts, digest):
    # The worker RPC interface avoids reliance on version-specific LLM wrappers.
    begin = time.perf_counter()

    def phase(name):
        if config.get("verify") or os.getenv("OPRD_TRACE") == "1":
            print(f"vLLM step {step} {name}", file=sys.stderr, flush=True)

    resident = config.get("resident", False)
    phase("refreshing weights")
    if not resident:
        engine.wake_up(tags=["weights"])
    engine.collective_rpc("start_weight_update")
    engine.collective_rpc("update_weights", kwargs={"update_info": weights})
    engine.collective_rpc("finish_weight_update")
    phase("weights loaded")
    if digest is not None and engine.apply_model(embedding_digest) != [digest]:
        raise RuntimeError(
            f"vLLM embedding mismatch after weight refresh for step {step}"
        )
    if not resident:
        engine.wake_up(tags=["kv_cache"])
    ready = time.perf_counter()
    params = params_cls(
        **config["sampler"],
        max_tokens=config["max_tokens"],
        stop_token_ids=[config["eos"]],
        detokenize=False,
    )
    before = draft_counts(engine) if config.get("speculative_config") else None
    phase("generating")
    results = engine.generate(
        [{"prompt_token_ids": p} for p in prompts], params, use_tqdm=False
    )
    responses = []
    for prompt, result in zip(prompts, results, strict=True):
        if list(result.prompt_token_ids) != prompt or len(result.outputs) != 1:
            raise RuntimeError("vLLM changed a prompt or returned multiple completions")
        out = result.outputs[0]
        ids = list(out.token_ids)
        if (
            not ids
            or len(ids) > config["max_tokens"]
            or out.finish_reason not in ("stop", "length")
        ):
            raise RuntimeError(
                f"Invalid vLLM completion: {out.finish_reason}, {len(ids)} tokens"
            )
        responses.append((ids, ids[-1] == config["eos"]))
    phase("generation complete")
    counters = ()
    if before is not None:
        counters = tuple(
            b - a for a, b in zip(before, draft_counts(engine), strict=True)
        )
    done = time.perf_counter()
    sleep_engine(engine, config)
    return (
        step,
        responses,
        (
            ready - begin,
            done - ready,
            0.0 if resident else time.perf_counter() - done,
            *counters,
        ),
    )


def serve(conn):
    from huggingface_hub import snapshot_download
    import vllm
    from vllm import LLM, SamplingParams

    config = conn.recv()
    spec = config.get("speculative_config")
    if spec:
        from vllm.model_executor.models.lfm3 import Lfm3ForCausalLM

        if spec.get("method") != "dflash" and not getattr(
            Lfm3ForCausalLM, "supports_eagle3", False
        ):
            raise RuntimeError("DSpark requires native LFM3 EAGLE3 support (vLLM 0.35.0)")
    if spec and spec.get("method") == "dflash":
        from oprd_eagle import enable_lfm3_capture

        path = Path(config["speculative_config"]["model"]) / "config.json"
        draft = json.loads(path.read_text())["dflash_config"]
        enable_lfm3_capture(Lfm3ForCausalLM, draft["target_layer_ids"])
    model = snapshot_download(
        config["student"], revision=config["revision"], local_files_only=True
    )
    engine = LLM(
        model=model,
        dtype="bfloat16",
        tensor_parallel_size=1,
        generation_config="vllm",
        seed=config["seed"],
        **engine_options(config),
        enable_sleep_mode=not config["resident"],
        enable_prefix_caching=False,
        max_model_len=config["context"],
        max_num_seqs=config["capacity"],
        max_num_batched_tokens=max(2048, config["capacity"]),
        gpu_memory_utilization=0.35,
        kv_cache_memory_bytes=config["kv_mib"] * 2**20,
        weight_transfer_config={"backend": "ipc"},
    )
    if config["cuda_graphs"]:
        cc = engine.llm_engine.vllm_config.compilation_config
        print(
            f"vLLM graph mode {cc.cudagraph_mode}, capture sizes {cc.cudagraph_capture_sizes}",
            flush=True,
        )
        if (
            not cc.cudagraph_capture_sizes
            or str(cc.cudagraph_mode).split(".")[-1] == "NONE"
        ):
            raise RuntimeError("vLLM disabled requested CUDA graphs")
    engine.collective_rpc("init_weight_transfer_engine", kwargs={"init_info": {}})
    sleep_engine(engine, config)
    conn.send(("ok", vllm.__version__))
    expected = config["first_step"]
    while True:
        try:
            step, weights, prompts, digest = conn.recv()
        except EOFError:
            return
        if step != expected:
            raise RuntimeError(f"Expected policy step {expected}, got {step}")
        conn.send(
            (
                "ok",
                generate(
                    engine, SamplingParams, config, step, weights, prompts, digest
                ),
            )
        )
        expected += 1


if __name__ == "__main__":
    with Connection(int(sys.argv[1])) as channel:
        try:
            serve(channel)
        except Exception:
            error = traceback.format_exc()
            print(error, file=sys.stderr, flush=True)
            channel.send(("error", error))
            raise
