import json
from pathlib import Path
import tempfile
import unittest

from evaluation import arena as lb

ROOT = Path(__file__).resolve().parents[2]
FAB = ROOT / "benchmarks-fabryka-ai/research/benchmarks"


class Arena(unittest.TestCase):
    @unittest.skipUnless(FAB.exists(), "needs Fabryka checkout")
    def test_reference_artifacts(self):
        for task in ["ifbench", "multi-if"]:
            path = FAB / task / "results"
            samples = lb.rows(path / "lfm3-1.7b.jsonl.gz")
            score = (
                lb.multi_score(samples)
                if task == "multi-if"
                else round(100 * lb.fraction(samples, "score"), 2)
            )
            self.assertEqual(score, lb.read(path / "lfm3-1.7b.json")["score"])

    def test_likelihood(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p = root / "codesota-ftpo-full-1" / "piqa.run"
            p.mkdir(parents=True)
            file = p / "samples.jsonl"
            file.write_text('{"sample_id":1,"scores":{"acc_norm":1},"state":"ok"}\n')
            d = dict(
                model=dict(id=f"local/{lb.MODEL}@123"),
                benchmark=dict(id="piqa"),
                assessment=dict(
                    decision_metric="acc_norm", uncertainty=dict(se=0), evidence="test"
                ),
                observations=[
                    dict(
                        metric="acc_norm",
                        state="ok",
                        results_sha256=lb.digest(file),
                        n_scored=1,
                        value=1,
                        unit="fraction",
                    )
                ],
                protocol=dict(dataset={}, bos="one", num_fewshot=0),
                inference={},
                execution=dict(finished_at="2026-12-21", source_commit="test"),
            )
            (p / "manifest.json").write_text(json.dumps(d))
            self.assertEqual(list(lb.collect(root))[0][1]["score"], 100)
            file.write_text("")
            with self.assertRaisesRegex(ValueError, "checksum"):
                list(lb.collect(root))
            d["benchmark"]["id"] = "wikitext-2"
            (p / "manifest.json").write_text(json.dumps(d))
            self.assertFalse(list(lb.collect(root)))

    def test_entry(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / lb.FINAL
            folder.mkdir()
            lb.dump(root / "config.json", dict(eos_token_id=124900))
            lb.dump(
                root / "ftpo.json", dict(rank=128, train=75018, epochs=3, steps=1761)
            )
            lb.dump(
                folder / "settings.json",
                dict(
                    model=lb.MODEL,
                    task="ifeval",
                    temperature=0.7,
                    top_p=0.95,
                    top_k=40,
                    repetition_penalty=1.05,
                    limit=40000,
                    workers=198,
                    enable_thinking=True,
                ),
            )
            lb.dump(
                folder / "scores.json",
                dict(total=541, prompt_strict=434 / 541, prompt_loose=444 / 541),
            )
            for key, passed in [("strict", 434), ("loose", 444), ("answers", 0)]:
                items = [
                    dict(
                        index=i,
                        prompt=f"private prompt {i}",
                        response=f"answer {i}",
                        finish="stop",
                        follow_instruction_list=[i < passed],
                    )
                    for i in range(541)
                ]
                (folder / f"{key}.jsonl").write_text(
                    "".join(json.dumps(x) + "\n" for x in reversed(items))
                    if key == "answers"
                    else "".join(json.dumps(x) + "\n" for x in items)
                )
            out = root / "export"
            lb.export(
                root,
                root,
                out,
                dict(hf_repo="org/name", revision="a" * 40, params_b=1.73),
                "author",
            )
            entry = lb.read(out / "entry.json")
            self.assertEqual(
                entry["metrics"],
                dict(ifeval=80.22, ifeval_strict=80.22, ifeval_loose=82.07),
            )
            self.assertEqual(entry["sample_output"], "answer 0")
            self.assertEqual(entry["status"], "self-reported")
            self.assertEqual(entry["base_model"], "LiquidAI/LFM3-1.7B-Base")
            compile(entry["inference_code"], "inference", "exec")
            for f in out.glob("*.json"):
                self.assertNotIn("private prompt", f.read_text())

    def test_separate_arc(self):
        reports = {
            "arc": dict(benchmark="arc-challenge", score=87.80),
            "log": dict(benchmark="arc-challenge", score=49.83, observation={}),
        }
        self.assertEqual(
            lb.metrics(reports),
            {"arc_challenge": 49.83, "arc_challenge_generative": 87.80},
        )

    def test_arena_coverage(self):
        reports = {
            name: dict(benchmark=name, observation={}, score=50) for name in lb.LL
        }
        reports.update(
            {
                lb.FINAL: dict(
                    benchmark="IFEval",
                    score=80.22,
                    statistics=dict(prompt_loose=0.8207),
                ),
                "gpqa-thinking-20261221-143625": dict(benchmark=lb.GPQA, score=26.26),
                "multi-if-run": dict(
                    benchmark="Multi-IF",
                    score=60.27,
                    report=dict(
                        other_metrics=dict(
                            turn_1_overall=71.25,
                            turn_2_overall=60.79,
                            turn_3_overall=48.77,
                        )
                    ),
                ),
                "ifstruct-run": dict(benchmark="IFStruct", score=33.85, api_errors=6),
                "blimp": dict(benchmark="blimp", score=81.05),
                "pica": dict(
                    benchmark="IFBench",
                    score=33,
                    settings=dict(
                        max_tokens_per_turn=40000,
                        parser="qwen3",
                        temperature=0.7,
                        top_p=0.95,
                        top_k=40,
                        repetition_penalty=1.05,
                    ),
                    report=dict(other_metrics=dict(prompt_level_loose_acc=36.33)),
                ),
                "other": dict(
                    benchmark="IFBench",
                    score=45,
                    settings=dict(max_tokens_per_turn=32768),
                ),
            }
        )
        values = lb.metrics(reports)
        self.assertEqual(values["ifbench"], 33)
        self.assertEqual(values["ifbench_fabryka"], 45)
        self.assertEqual(values["multi_if_turn_3"], 48.77)
        self.assertEqual(values["multi_if"], 60.27)
        self.assertEqual(values["ifstruct"], 33.85)
        self.assertEqual(values["social_iqa"], 50)
        self.assertNotIn("wikitext", values)
        self.assertNotIn("agent_panel", values)
        index = ROOT / "post-training-arena/index.html"
        if index.exists():
            import re

            for suite, count in [("INSTRUCT", 5), ("CODESOTA", 10)]:
                keys = re.search(
                    rf"const {suite}_KEYS = (\[.*?\]);", index.read_text()
                )[1]
                self.assertEqual(
                    len(values.keys() & set(json.loads(keys.replace("'", '"')))), count
                )
