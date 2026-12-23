from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from muloco import Local
import oprd_recovery as recovery
from oprd_pipeline import Stage
from test_model import tiny


class RecoveryTests(unittest.TestCase):
    def test_interruption_rotation_and_next_update(self):
        def pair():
            model = tiny(False).bfloat16()
            return [
                (s, Local(s, batch_size=2, fused_adam=True, muon_weight_decay=0))
                for s in (Stage(model, 0), Stage(model, 1))
            ]

        def update(stages):
            torch.manual_seed(42)
            for s, opt in stages:
                for p in s.parameters():
                    p.grad = torch.randn_like(p)
                opt.step(1e-5)

        report = dict(
            steps=212, language="en", save_every=50, resume=False, vllm_version="0.34.0"
        )
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            stages = pair()
            update(stages)
            for i, (s, opt) in enumerate(stages):
                recovery.write_stage(recovery.shard(root, 0, i), 10, i, s, opt)
            recovery.publish(root, 0, 10, report)
            update(stages)
            recovery.write_stage(recovery.shard(root, 1, 0), 20, 0, *stages[0])
            prior = recovery.checkpoint(root)
            self.assertEqual(prior["step"], 10)
            resumed = pair()
            with self.assertRaisesRegex(ValueError, "settings"):
                recovery.restore(
                    root, prior, dict(report, language="pl"), 0, *resumed[0]
                )
            for i, (s, opt) in enumerate(resumed):
                recovery.restore(
                    root,
                    prior,
                    dict(
                        report,
                        resume=True,
                        vllm_version="0.35.0",
                        cuda_graphs=True,
                        dflash2=None,
                        speculative_config=None,
                    ),
                    i,
                    s,
                    opt,
                )
            self.assertEqual(prior["settings"]["vllm_version"], "0.34.0")
            update(resumed)
            for (s, opt), (t, other) in zip(stages, resumed, strict=True):
                torch.testing.assert_close(
                    s.state_dict(), t.state_dict(), rtol=0, atol=0
                )
                torch.testing.assert_close(
                    opt.state_dict(), other.state_dict(), rtol=0, atol=0
                )
            recovery.write_stage(recovery.shard(root, 1, 1), 20, 1, *stages[1])
            recovery.publish(root, 1, 20, report)
            self.assertEqual(recovery.checkpoint(root)["step"], 20)
            self.assertEqual(len(list(root.glob("*.pt"))), 2)
            recovery.clear(root)
            self.assertEqual(list(root.iterdir()), [])
