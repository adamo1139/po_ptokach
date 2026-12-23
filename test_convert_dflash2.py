from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest

import torch
from tokenizers import Tokenizer, models
from transformers import AutoConfig
from safetensors.torch import save_file, load_file

from convert_dflash2 import EXPECTED, layout, remap, convert, config_for_vllm
from oprd_vllm import draft_options

CFG = dict(
    EXPECTED,
    max_position_embeddings=128000,
    rope_theta=1000000.0,
    torch_dtype="bfloat16",
    norm_eps=1e-5,
)


class ConversionTests(unittest.TestCase):
    def test_native_shapes(self):
        weights = {
            name: torch.empty(shape, device="meta", dtype=torch.bfloat16)
            for name, _, shape in layout(CFG)
        }
        converted = remap(weights, CFG)
        self.assertEqual(len(converted), 81)
        self.assertEqual(sum(t.numel() for t in converted.values()), 338797824)
        for old, new in (
            ("mlp.w1", "mlp.gate_proj"),
            ("mlp.w3", "mlp.up_proj"),
            ("mlp.w2", "mlp.down_proj"),
            ("self_attn.q_layernorm", "self_attn.q_norm"),
            ("self_attn.out_proj", "self_attn.o_proj"),
        ):
            self.assertIs(
                converted[f"layers.2.{new}.weight"], weights[f"layers.2.{old}.weight"]
            )
        with self.assertRaisesRegex(ValueError, "Unexpected tensors"):
            remap(dict(weights, extra=weights["norm.weight"]), CFG)
        weights["fc.weight"] = torch.empty(1)
        with self.assertRaisesRegex(ValueError, "fc.weight"):
            remap(weights, CFG)

    def test_config(self):
        with self.assertRaisesRegex(ValueError, "pad"):
            config_for_vllm(CFG, None)
        with self.assertRaisesRegex(ValueError, "neox"):
            config_for_vllm(dict(CFG, rope_is_neox_style=True), 42)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config.json").write_text(json.dumps(config_for_vllm(CFG, 42)))
            cfg = AutoConfig.from_pretrained(root, local_files_only=True)
            self.assertEqual(cfg.dflash_config["mask_token_id"], 42)
            self.assertEqual(cfg.dflash_config["target_layer_ids"], [2, 6, 10, 18, 22])
            self.assertFalse(cfg.is_neox_style)
            self.assertEqual(cfg.rope_parameters["rope_theta"], 1e6)

    def test_small_roundtrip(self):
        from unittest.mock import patch

        tiny = dict(
            CFG,
            hidden_size=16,
            head_dim=4,
            num_attention_heads=4,
            num_key_value_heads=1,
            intermediate_size=32,
            selector_rank=4,
            vocab_size=128,
        )
        with TemporaryDirectory() as tmp, patch("convert_dflash2.EXPECTED", tiny):
            root = Path(tmp)
            (root / "config.json").write_text(json.dumps(tiny))
            Tokenizer(models.WordLevel({"hello": 0, "<|pad|>": 1})).save(
                str(root / "tokenizer.json")
            )
            source = {
                name: torch.randn(shape, dtype=torch.bfloat16)
                for name, _, shape in layout(tiny)
            }
            save_file(source, root / "model.safetensors")
            out = root / "converted"
            convert(root, root, out)
            self.assertEqual(draft_options(out)["num_speculative_tokens"], 15)
            restored = load_file(out / "model.safetensors")
            for src, dst, _ in layout(tiny):
                self.assertTrue(torch.equal(source[src], restored[dst]))
