"""Single-GPU PyTorch FTPO adaptation of Loopy Pica. Input is prefix IDs + one rejected ID."""

from collections import Counter
import json
from pathlib import Path
import random
import sys

import torch
from torch import nn
from torch.nn import functional as F
from tqdm import tqdm

TARGETS = {"q_proj", "k_proj", "v_proj", "o_proj", "w1", "w2", "w3"}


class Adapter(nn.Module):
    def __init__(self, base, rank=128):
        super().__init__()
        self.base = base
        self.a = nn.Linear(
            base.in_features,
            rank,
            bias=False,
            device=base.weight.device,
            dtype=torch.float32,
        )
        self.b = nn.Linear(
            rank,
            base.out_features,
            bias=False,
            device=base.weight.device,
            dtype=torch.float32,
        )
        nn.init.zeros_(self.b.weight)
        self.enabled = True

    def forward(self, x):
        y = self.base(x)
        if not self.enabled:
            return y
        return y + 0.5 * self.b(self.a(x)).to(y.dtype)


def attach(model):
    model.requires_grad_(False)
    adapters = []
    for parent in list(model.modules()):
        for name, layer in list(parent.named_children()):
            if name in TARGETS and isinstance(layer, nn.Linear):
                adapter = Adapter(layer)
                setattr(parent, name, adapter)
                adapters.append((parent, name, adapter))
    if not adapters:
        raise ValueError("No matching LFM3 projections")
    return adapters


@torch.no_grad()
def merge(adapters):
    for parent, name, adapter in adapters:
        weight = adapter.base.weight
        weight.copy_(weight.float() + 0.5 * (adapter.b.weight @ adapter.a.weight))
        setattr(parent, name, adapter.base)


def ftpo(logits, ref, bad, good):
    delta = logits[good] - logits[bad]
    gap = 2 - delta
    pref = (F.softplus(gap) * (gap / 2).clamp(0, 1)).mean()
    target = torch.zeros_like(logits, dtype=torch.bool)
    target[good] = True
    target[bad] = True
    diff = logits - ref
    loss = (
        pref
        + 0.4 * diff[~target].square().mean()
        + 0.05 * F.relu(diff[target].abs() - 0.5).square().mean()
    )
    return loss, (delta.detach() > 0).float().mean()


def alternatives(ref, bad, excluded):
    scores = ref.clone()
    scores[bad] = -torch.inf
    scores[excluded] = -torch.inf
    values, ids = scores.topk(20)
    return ids[values >= values[0] - 4.60517]


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_id, revision, dest = sys.argv[1:]
    out = Path(dest)
    rows = [json.loads(line) for line in sys.stdin]
    if len(rows) < 32 or any(not 2 <= len(r) <= 6000 for r in rows):
        raise ValueError("Insufficient or invalid FTPO rows")
    rng = random.Random(3407)
    torch.manual_seed(3407)
    counts = Counter(r[-1] for r in rows)
    # Weighted sampling without replacement reduces frequent rejected tokens.
    rows.sort(key=lambda r: rng.random() ** (counts[r[-1]] ** 0.3), reverse=True)
    rows = rows[: min(12000, int(len(rows) * 0.7)) // 16 * 16]
    rng.shuffle(rows)
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
    )
    model.train()
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    adapters = attach(model)
    print(f"{len(adapters)} projections, {len(rows)} examples")
    special = set(tok.all_special_ids)
    vocab = len(tok)
    excluded = torch.tensor(
        [
            i
            for i in range(model.config.vocab_size)
            if i >= vocab or i in special or not tok.decode([i]).strip()
        ],
        device="cuda",
    )
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1.5e-5, weight_decay=0.01)
    steps = len(rows) // 16
    window = []
    for step in (bar := tqdm(range(steps))):
        wins = []
        opt.zero_grad(set_to_none=True)
        for row in rows[step * 16 : (step + 1) * 16]:
            x = torch.tensor([row[:-1]], device="cuda")
            bad = row[-1]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                with torch.no_grad():
                    for _, _, m in adapters:
                        m.enabled = False
                    ref = (
                        model(x, use_cache=False, logits_to_keep=1)
                        .logits[0, -1]
                        .float()
                    )
                    for _, _, m in adapters:
                        m.enabled = True
                    good = alternatives(ref, bad, excluded)
                logits = (
                    model(x, use_cache=False, logits_to_keep=1).logits[0, -1].float()
                )
                loss, win = ftpo(logits, ref, bad, good)
            (loss / 16).backward()
            wins.append(win)
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.param_groups[0]["lr"] = 1.5e-5 * min(1, (step + 1) / max(1, steps // 10))
        opt.step()
        window = (window + [torch.stack(wins).mean().item()])[-20:]
        avg = sum(window) / len(window)
        bar.set_postfix(chosen_win=avg)
        if len(window) == 20 and avg >= 0.4:
            break
    model.gradient_checkpointing_disable()
    merge(adapters)
    out.mkdir(parents=True, exist_ok=False)
    model.eval().save_pretrained(out)
    tok.save_pretrained(out)
    (out / "ftpo.json").write_text(
        json.dumps(
            dict(parent=model_id, revision=revision, steps=step + 1, chosen_win=avg)
        )
    )
    print("Saved merged model", out)


if __name__ == "__main__":
    main()
