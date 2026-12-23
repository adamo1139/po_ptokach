"""Convert LiquidAI's native text LFM3-1.7B DFlash2 to vLLM's DFlash2DraftModel."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import snapshot_download
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer

DRAFT = "LiquidAI/LFM3-1.7B-DFlash2"
TARGET = "LiquidAI/LFM3-1.7B"
EXPECTED = dict(
    model_type="lfm3_dflash2_draft",
    architectures=["DFlash2DraftLfm3"],
    target_model=TARGET,
    hidden_size=2048,
    num_attention_heads=16,
    num_key_value_heads=4,
    head_dim=128,
    intermediate_size=6144,
    num_hidden_layers=5,
    block_size=16,
    prediction_tokens=15,
    verified_anchor_tokens=1,
    target_layer_ids=[2, 6, 10, 18, 22],
    rope_is_neox_style=False,
    conv_kernel_size=2,
    conv_group_size=16,
    selector_rank=256,
    selector_top_k=16,
    vocab_size=128000,
)


def config_for_vllm(cfg, mask_id):
    for k, v in EXPECTED.items():
        if cfg.get(k) != v:
            raise ValueError(f"Unexpected {k}: {cfg.get(k)!r}, expected {v!r}")
    if not isinstance(mask_id, int) or not 0 <= mask_id < cfg["vocab_size"]:
        raise ValueError("Missing or invalid target pad token")
    draft = {
        k: cfg[k]
        for k in (
            "block_size",
            "target_layer_ids",
            "conv_kernel_size",
            "conv_group_size",
            "selector_rank",
            "selector_top_k",
        )
    }
    # LiquidAI's GGUF conversion notes identify the target pad as the mask.
    # vLLM adds its own +1 offset when selecting post-block hidden states.
    draft.update(mask_token_id=mask_id, use_aux_hidden_state=True, causal=False)
    base = {
        k: cfg[k]
        for k in (
            "hidden_size",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "intermediate_size",
            "num_hidden_layers",
            "max_position_embeddings",
            "vocab_size",
            "rope_theta",
            "torch_dtype",
            "block_size",
        )
    }
    return dict(
        **base,
        model_type="qwen3",
        architectures=["DFlash2DraftModel"],
        dflash_config=draft,
        rms_norm_eps=cfg["norm_eps"],
        hidden_act="silu",
        attention_bias=False,
        is_neox_style=cfg["rope_is_neox_style"],
        rope_parameters={"rope_type": "default", "rope_theta": cfg["rope_theta"]},
        layer_types=["full_attention"] * cfg["num_hidden_layers"],
        tie_word_embeddings=False,
        use_sliding_window=False,
    )


def layout(c):
    h, f, d = c["hidden_size"], c["intermediate_size"], c["head_dim"]
    q, kv = c["num_attention_heads"] * d, c["num_key_value_heads"] * d
    r, k = c["selector_rank"], c["conv_kernel_size"]
    table = (c["vocab_size"], r)
    shared = {
        "candidate_selector.hidden_projection.weight": (r, h),
        "candidate_selector.predecessor_codebook": table,
        "candidate_selector.successor_codebook": table,
        "fc.weight": (h, h * len(c["target_layer_ids"])),
        "hidden_norm.weight": (h,),
        "norm.weight": (h,),
    }
    for name, shape in shared.items():
        yield name, name, shape
    layer = {
        "input_layernorm.weight": (h,),
        "post_attention_layernorm.weight": (h,),
        "self_attn.q_proj.weight": (q, h),
        "self_attn.k_proj.weight": (kv, h),
        "self_attn.v_proj.weight": (kv, h),
        "self_attn.out_proj.weight": (h, q),
        "self_attn.q_layernorm.weight": (d,),
        "self_attn.k_layernorm.weight": (d,),
        "mlp.w1.weight": (f, h),
        "mlp.w2.weight": (h, f),
        "mlp.w3.weight": (f, h),
    }
    for side in ("attention_conv", "mlp_conv"):
        layer[f"{side}.base_kernel"] = (2, k, h)
        layer[f"{side}.kernel_projection.weight"] = (
            2 * k * (h // c["conv_group_size"]),
            h,
        )
    aliases = {
        "self_attn.out_proj.weight": "self_attn.o_proj.weight",
        "self_attn.q_layernorm.weight": "self_attn.q_norm.weight",
        "self_attn.k_layernorm.weight": "self_attn.k_norm.weight",
        "mlp.w1.weight": "mlp.gate_proj.weight",
        "mlp.w2.weight": "mlp.down_proj.weight",
        "mlp.w3.weight": "mlp.up_proj.weight",
    }
    for i in range(c["num_hidden_layers"]):
        prefix = f"layers.{i}."
        for name, shape in layer.items():
            yield prefix + name, prefix + aliases.get(name, name), shape


def remap(weights, cfg):
    result = {}
    for src, dst, shape in layout(cfg):
        if src not in weights or tuple(weights[src].shape) != shape:
            raise ValueError(f"Expected {src} with shape {shape}")
        if not weights[src].is_floating_point() or dst in result:
            raise ValueError(f"Invalid parameter {src}")
        # Interleaved RoPE is selected in config. Preserve Q/K and norm rows.
        result[dst] = weights[src]
    if len(result) != len(weights):
        raise ValueError(
            f"Unexpected tensors: {sorted(set(weights) - {s for s, _, _ in layout(cfg)})}"
        )
    return result


def convert(source, target, out):
    if out.exists():
        raise FileExistsError(out)
    cfg = json.loads((source / "config.json").read_text())
    mask = Tokenizer.from_file(str(target / "tokenizer.json")).token_to_id("<|pad|>")
    model_config = config_for_vllm(cfg, mask)
    weights = remap(load_file(source / "model.safetensors", device="cpu"), cfg)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        path = Path(tmp)
        save_file(weights, path / "model.safetensors", metadata={"format": "pt"})
        (path / "config.json").write_text(json.dumps(model_config, indent=2) + "\n")
        (path / "conversion.json").write_text(
            json.dumps(
                dict(
                    source=DRAFT,
                    source_snapshot=source.name,
                    target=TARGET,
                    target_snapshot=target.name,
                    mask_token_id=mask,
                ),
                indent=2,
            )
            + "\n"
        )
        path.rename(out)
    print(
        f"Converted {len(weights)} tensors, {sum(w.numel() for w in weights.values()):,} parameters, mask ID {mask} -> {out}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--target", type=Path)
    parser.add_argument("--out", type=Path, default=Path("data/lfm3-dflash2-vllm"))
    args = parser.parse_args()
    source = args.source or Path(
        snapshot_download(DRAFT, allow_patterns=["config.json", "model.safetensors"])
    )
    target = args.target or Path(
        snapshot_download(TARGET, allow_patterns=["tokenizer.json"])
    )
    convert(source, target, args.out)
