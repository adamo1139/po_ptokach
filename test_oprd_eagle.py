import unittest

import torch
from torch import nn

from oprd_eagle import enable_lfm3_capture


class CaptureTest(unittest.TestCase):
    def test_capture(self):
        class Block(nn.Module):
            def forward(self, delta, residual):
                return delta, residual.add_(delta)

        class Target(nn.Module):
            def __init__(self):
                super().__init__()
                self.model = nn.Module()
                self.model.layers = nn.ModuleList(Block() for _ in range(24))

            def forward(self, x):
                residual = torch.zeros_like(x)
                for block in self.model.layers:
                    x, residual = block(x, residual)
                return residual

        ids = (2, 6, 10, 18, 22)
        enable_lfm3_capture(Target, ids)
        model = Target()
        self.assertTrue(model.supports_eagle3)
        self.assertFalse(model.has_own_lm_head or model.has_own_embed_tokens)
        self.assertEqual(model(torch.tensor(1)).item(), 24)
        with self.assertRaises(ValueError):
            model.set_aux_hidden_state_layers(ids)
        for n in (1, 2):
            model.set_aux_hidden_state_layers(
                model.get_eagle3_default_aux_hidden_state_layers()
            )
            result, states = model(torch.tensor(n))
            self.assertEqual(result.item(), 24 * n)
            self.assertEqual([x.item() for x in states], [(i + 2) * n for i in ids])
        del model.model.layers[-2:]
        with self.assertRaisesRegex(RuntimeError, "Captured 4"):
            model(torch.tensor(1))
        self.assertEqual(model._oprd_aux, [])
