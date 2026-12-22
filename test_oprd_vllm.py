import os
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

from oprd_vllm import generate, worker_env, embedding_digest
from train_oprd import SAMPLING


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

    def test_mismatch_before_decode(self):
        self.engine.apply_model.return_value = ["stale"]
        with self.assertRaisesRegex(RuntimeError, "embedding mismatch"):
            self.run_step()
        self.engine.generate.assert_not_called()

    def test_prompt_integrity(self):
        self.engine.generate.return_value.reverse()
        with self.assertRaisesRegex(RuntimeError, "prompt"):
            self.run_step()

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
