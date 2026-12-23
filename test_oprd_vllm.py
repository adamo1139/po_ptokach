import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from unittest.mock import Mock, call, patch

import torch
from transformers import Lfm3Config, Lfm3ForCausalLM

from oprd_vllm import (
    draft_options,
    dspark_options,
    engine_options,
    export_weights,
    generate,
    worker_env,
    embedding_digest,
)
from train_oprd import SAMPLING, batches, rollout_layout


class RolloutTests(unittest.TestCase):
    def setUp(self):
        self.engine = Mock()
        self.engine.apply_model.return_value = ["updated"]
        self.prompts = [[1, 3], [1, 4, 5]]
        self.engine.generate.return_value = [
            SimpleNamespace(
                prompt_token_ids=p,
                outputs=[SimpleNamespace(token_ids=t, finish_reason=r)],
            )
            for p, t, r in zip(
                self.prompts, ([11, 2], [9, 9, 9]), ("stop", "length"), strict=True
            )
        ]
        self.config = dict(eos=2, sampler=SAMPLING, max_tokens=3)
        self.params = Mock(return_value="sampler")

    def run_step(self, step=1):
        return generate(
            self.engine,
            self.params,
            self.config,
            step,
            {"names": [str(step)]},
            self.prompts,
            "updated",
        )

    def test_decode_graph_sizes(self):
        cfg = dict(capacity=32, cuda_graphs=False)
        self.assertEqual(engine_options(cfg), dict(enforce_eager=True))
        cfg["cuda_graphs"] = True
        options = engine_options(cfg)
        self.assertFalse(options["enforce_eager"])
        compile_cfg = options["compilation_config"]
        self.assertEqual(compile_cfg["cudagraph_mode"], "FULL_DECODE_ONLY")
        self.assertEqual(
            compile_cfg["cudagraph_capture_sizes"], [1, 2, 4, 8, 16, 24, 32]
        )

    def test_dflash2_config_and_preserved_drafter(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = root / "config.json"
            config.write_text(json.dumps(dict(model_type="lfm3_dflash2_draft")))
            with self.assertRaisesRegex(ValueError, "Native LiquidAI"):
                draft_options(root)
            config.write_text(
                json.dumps(
                    dict(
                        architectures=["DFlash2DraftModel"],
                        dflash_config=dict(block_size=16),
                    )
                )
            )
            with self.assertRaisesRegex(ValueError, "safetensors"):
                draft_options(root)
            (root / "model.safetensors").touch()
            spec = draft_options(root)
            self.assertEqual(
                spec,
                dict(
                    method="dflash",
                    model=str(root.resolve()),
                    num_speculative_tokens=15,
                ),
            )
            self.config.update(speculative_config=spec, cuda_graphs=True, capacity=32)
            opts = engine_options(self.config)
            self.assertEqual(opts["speculative_config"], spec)
            self.assertEqual(
                opts["compilation_config"]["cudagraph_capture_sizes"][-1], 512
            )

            def counters(draft, accepted):
                return [
                    SimpleNamespace(name="vllm:spec_decode_num_" + k, value=v)
                    for k, v in (("draft_tokens", draft), ("accepted_tokens", accepted))
                ]

            self.engine.get_metrics.side_effect = [counters(30, 8), counters(75, 16)]
            _, _, stats = self.run_step()
            self.assertEqual(stats[3:], (45, 8))
            self.engine.sleep.assert_called_once_with(level=1)

    def test_dspark_native_config(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                dspark_options(root)
            (root / "model.safetensors").touch()
            spec = dspark_options(root)
            self.assertEqual(
                spec, dict(model=str(root.resolve()), num_speculative_tokens=8)
            )
            self.config.update(speculative_config=spec, cuda_graphs=True, capacity=32)
            opts = engine_options(self.config)
            self.assertEqual(
                opts["compilation_config"]["cudagraph_capture_sizes"][-1], 288
            )
            self.assertFalse(opts["disable_log_stats"])
            self.engine.get_metrics.return_value = []
            self.run_step()
            self.engine.sleep.assert_called_once_with(level=1)

    def test_two_fresh_batches(self):
        for step in (1, 2):
            version, outputs, timings = self.run_step(step)
            self.assertEqual(step, version)
            self.assertEqual(outputs, [([11, 2], True), ([9, 9, 9], False)])
            self.assertEqual(len(timings), 3)
            self.params.assert_called_with(
                **SAMPLING, max_tokens=3, stop_token_ids=[2], detokenize=False
            )
            self.assertEqual(
                self.engine.method_calls,
                [
                    call.wake_up(tags=["weights"]),
                    call.collective_rpc("start_weight_update"),
                    call.collective_rpc(
                        "update_weights", kwargs={"update_info": {"names": [str(step)]}}
                    ),
                    call.collective_rpc("finish_weight_update"),
                    call.apply_model(embedding_digest),
                    call.wake_up(tags=["kv_cache"]),
                    call.generate(
                        [dict(prompt_token_ids=p) for p in self.prompts],
                        "sampler",
                        use_tqdm=False,
                    ),
                    call.sleep(level=2),
                ],
            )
            self.engine.reset_mock()

    def test_resident_refreshes_without_sleep(self):
        self.config["resident"] = True
        for step in (1, 2):
            _, _, times = self.run_step(step)
            self.assertEqual(times[2], 0)
            self.engine.collective_rpc.assert_any_call(
                "update_weights", kwargs={"update_info": {"names": [str(step)]}}
            )
        self.assertEqual(self.engine.apply_model.call_count, 2)
        self.engine.sleep.assert_not_called()
        self.engine.wake_up.assert_not_called()

    def test_resident_sharding(self):
        rows = list(range(63))
        seen = []
        for rank in range(8):
            workers, worker, active = rollout_layout("vllm-resident", 8, rank)
            self.assertEqual((workers, worker, active), (4, rank // 2, bool(rank % 2)))
            self.assertEqual(rollout_layout("vllm", 8, rank), (8, rank, True))
            if active:
                for local, n in batches(
                    rows, 32, workers, worker, 42, [r + 1 for r in rows]
                ):
                    self.assertIn(n, (31, 32))
                    self.assertTrue(1 <= len(local) <= 8)
                    seen.extend(local)
        self.assertCountEqual(seen, rows)

    def test_mismatch_before_decode(self):
        self.engine.apply_model.return_value = ["stale"]
        with self.assertRaisesRegex(RuntimeError, "embedding mismatch"):
            self.run_step()
        self.engine.generate.assert_not_called()

    def test_prompt_integrity(self):
        self.engine.generate.return_value.reverse()
        with self.assertRaisesRegex(RuntimeError, "prompt"):
            self.run_step()

    def test_stale_output_head_outside_digest_rows(self):
        weight = torch.zeros(512, 2, dtype=torch.bfloat16)
        model = SimpleNamespace(
            config=SimpleNamespace(vocab_size=500),
            model=SimpleNamespace(embed_tokens=SimpleNamespace(weight=weight)),
            lm_head=SimpleNamespace(weight=weight.clone()),
        )
        model.lm_head.weight[500:] = 1  # vLLM padding is outside the vocabulary
        embedding_digest(model)
        weight[499] = 1
        with self.assertRaisesRegex(RuntimeError, "output head"):
            embedding_digest(model)

    def test_lfm3_ipc_uses_checkpoint_gate_names(self):
        student = Lfm3ForCausalLM(
            Lfm3Config(
                vocab_size=128,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=3,
                num_attention_heads=2,
                num_key_value_heads=1,
                head_dim=16,
                layer_types=["conv", "full_attention", "sliding_attention"],
                pad_token_id=0,
                bos_token_id=1,
                eos_token_id=2,
                use_attention_gate=True,
            )
        ).bfloat16()
        with (
            patch(
                "torch.cuda.get_device_properties",
                return_value=SimpleNamespace(uuid="gpu"),
            ),
            patch(
                "torch.multiprocessing.reductions.reduce_tensor",
                side_effect=lambda t: (None, t.data_ptr()),
            ),
        ):
            info = export_weights(student, torch.device("cpu"))
        exported = dict(zip(info["names"], info["ipc_handles"], strict=True))
        expected = dict(student.named_parameters())
        for layer in (1, 2):
            prefix = f"model.layers.{layer}.self_attn."
            expected[prefix + "gate_proj.weight"] = expected.pop(
                prefix + "g_proj.weight"
            )
        self.assertEqual(len(info["names"]), len(expected))
        self.assertEqual(
            exported, {k: {"gpu": p.data_ptr()} for k, p in expected.items()}
        )

    def test_invalid_late_weight_exports_no_handles(self):
        student = torch.nn.Sequential(
            torch.nn.Linear(2, 2, dtype=torch.bfloat16), torch.nn.Linear(2, 2)
        )
        with (
            patch(
                "torch.cuda.get_device_properties",
                return_value=SimpleNamespace(uuid="gpu"),
            ),
            patch("torch.multiprocessing.reductions.reduce_tensor") as reduce,
            self.assertRaisesRegex(ValueError, "1.weight.*float32"),
        ):
            export_weights(student, torch.device("cpu"))
        reduce.assert_not_called()

    def test_isolated_worker(self):
        with patch.dict(
            os.environ,
            dict(
                CUDA_VISIBLE_DEVICES="4,7",
                RANK="1",
                MASTER_PORT="123",
                WORLD_SIZE="2",
                LOCAL_RANK="1",
                PYTORCH_ALLOC_CONF="expandable_segments:True",
            ),
            clear=True,
        ):
            env = worker_env(1)
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "7")
            self.assertFalse(
                {
                    "MASTER_PORT",
                    "RANK",
                    "WORLD_SIZE",
                    "LOCAL_RANK",
                    "PYTORCH_ALLOC_CONF",
                }
                & env.keys()
            )
