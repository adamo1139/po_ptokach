"""Small CPU equivalence check for the same update used on rigga."""

import json
from pathlib import Path
import tempfile
import socket
import unittest

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from safetensors.torch import load_file
from transformers import Lfm3Config, Lfm3ForCausalLM

from anti.fit import merge, save_adapter, select_rows, train


def run_rank(rank, world, root):
    torch.set_num_threads(1)
    torch.manual_seed(3407)
    if world > 1:
        dist.init_process_group(
            "gloo",
            init_method=(root / "rendezvous").as_uri(),
            rank=rank,
            world_size=world,
        )
    try:
        config = Lfm3Config(
            vocab_size=64,
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=2,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
            layer_types=["conv", "full_attention"],
        )
        model = Lfm3ForCausalLM(config)
        rows = select_rows(
            [[1] + [3 + i] * (i % 7 + 1) + [i + 4] for i in range(48)], world
        )
        adapters, report = train(
            model,
            list(map(torch.tensor, rows)),
            torch.tensor([0, 1, 2]),
            rank,
            world,
            torch.device("cpu"),
        )
        if rank == 0:
            save_adapter(model, root / f"adapter-{world}", "tiny", "test")
        merge(adapters)
        logits = model(torch.tensor([[1, 4, 5]]), use_cache=False).logits.detach()
        torch.save((logits, report), root / f"{world}-{rank}.pt")
    finally:
        if world > 1:
            dist.destroy_process_group()


class DistributedTest(unittest.TestCase):
    def test_eight_way_split(self):
        rows = [[i] * i for i in range(2, 50)]
        one = select_rows(rows.copy(), 1)
        eight = select_rows(rows.copy(), 8)
        for i in range(0, 32, 16):
            self.assertEqual(sorted(one[i : i + 16]), sorted(eight[i : i + 16]))
            self.assertEqual(len(set(r[0] for r in eight[i : i + 16])), 16)
        with self.assertRaises(ValueError):
            select_rows(rows, 3)

    def test_two_workers_match_one(self):
        try:
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
        except PermissionError:
            self.skipTest("Gloo requires local sockets")

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            run_rank(0, 1, root)
            mp.spawn(run_rank, args=(2, root), nprocs=2)
            ref, metrics = torch.load(root / "1-0.pt", weights_only=True)
            for rank in [0, 1]:
                got, report = torch.load(root / f"2-{rank}.pt", weights_only=True)
                torch.testing.assert_close(got, ref, atol=2e-6, rtol=1e-5)
                self.assertAlmostEqual(
                    report["chosen_win"], metrics["chosen_win"], places=5
                )
                self.assertEqual(report["examples_used"], 32)
            adapter = root / "adapter-2"
            self.assertEqual(
                json.loads((adapter / "adapter_config.json").read_text())["r"], 128
            )
            self.assertEqual(len(load_file(adapter / "adapter_model.safetensors")), 20)
