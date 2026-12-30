"""Raw trajectory to checkpoint, evaluation and causal serving, without an API key."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from tcech.agent import Agent
from tcech.belief import display
from tcech.cache import prepare, read_jsonl, write_jsonl
from tcech.cli import parser, run
from tcech.engine import predict, train
from tcech.examples import cases, toy
from tcech.model import ModelConfig


def cli(*args):
    return run(vars(parser().parse_args(list(map(str, args)))))


class Pipeline(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.train = self.root / "train.jsonl"
        self.test = self.root / "test.jsonl"
        self.cache = self.root / "cache"
        self.out = self.root / "out"
        self.cfg = ModelConfig(hidden=8, layers=1)
        write_jsonl(self.train, toy(0) + toy(1))
        write_jsonl(self.test, toy(2))

    def test_offline_demo(self):
        with patch.object(Agent, "_chat", side_effect=AssertionError):
            result = cli("demo", "--out", self.out)
        self.assertTrue(result["includes_synthetic_demo"])
        self.assertEqual((result["data"]["train"], result["data"]["test"]), (6, 2))
        histories = {}
        for filename in ("train.jsonl", "test.jsonl"):
            for row in read_jsonl(self.out / filename):
                event = (row["problem_id"], row["code"], row["passed"])
                histories.setdefault(row["learner_id"], []).append(event)
        self.assertEqual(len(histories), 8)
        self.assertEqual(len({tuple(events) for events in histories.values()}), 8)
        run = self.out / "run" / "seed-42"
        for path in (run / "metrics.json", self.out / "run" / "summary.json"):
            self.assertTrue(json.loads(path.read_text())["includes_synthetic_demo"])
        self.assertIsNone(json.loads((run / "metrics.json").read_text())["expert"])
        self.assertNotIn("passed", result["forecast"])
        self.assertTrue(result["forecast"]["includes_synthetic_demo"])
        report = cli("evaluate", "--predictions", run / "predictions.jsonl")
        self.assertEqual(report, json.loads((run / "metrics.json").read_text()))
        self.assertTrue((run / "model.pt").is_file())

    def test_demo_flag_follows_history_or_checkpoint(self):
        def unmarked(learner):
            rows = toy(learner)
            for row in rows:
                row.pop("includes_synthetic_demo")
            return rows

        source = self.root / "plain.jsonl"
        write_jsonl(source, unmarked(0) + unmarked(1))
        prepare(source, self.cache, width=16)
        train(self.cache, self.out, config=self.cfg, epochs=1)
        run = self.out / "seed-42"
        rows = read_jsonl(run / "predictions.jsonl")
        self.assertNotIn("includes_synthetic_demo", rows[0])
        self.assertNotIn("includes_synthetic_demo", json.loads((run / "metrics.json").read_text()))
        live = predict(run / "model.pt", self.test, "format")
        self.assertTrue(live["includes_synthetic_demo"])
        rows[-1]["includes_synthetic_demo"] = True
        mixed = self.root / "mixed.jsonl"
        write_jsonl(mixed, rows)
        self.assertTrue(cli("evaluate", "--predictions", mixed)["includes_synthetic_demo"])

    def test_live_replays_every_prefix_with_no_verdict(self):
        cli("prepare", "--data", self.train, "--test-data", self.test, "--out", self.cache)
        result = cli(
            "train",
            "--cache",
            self.cache,
            "--out",
            self.out,
            "--epochs",
            1,
            "--seeds",
            "7,8",
            "--layers",
            1,
            "--hidden",
            8,
        )
        self.assertEqual(result["accuracy"]["n"], 2)
        base = self.out / "seed-7"
        records = read_jsonl(base / "predictions.jsonl")
        self.assertEqual(len(records), len(toy(2)) - 1)
        for i, row in enumerate(records, 1):
            history = self.root / f"history{i}.jsonl"
            write_jsonl(history, toy(2)[:i])
            replay = cli(
                "predict",
                "--checkpoint",
                base / "model.pt",
                "--history",
                history,
                "--problem",
                toy(2)[i]["problem_id"],
            )
            self.assertNotIn("posterior", replay)
            self.assertNotIn("passed", replay)
            self.assertAlmostEqual(replay["p_pass"], row["p_pass"], places=6)
            self.assertLessEqual(
                set(replay["latest_evidence"].values()), {r["submission_id"] for r in toy(2)[:i]}
            )
            self.assertEqual(row["submission_id"], toy(2)[i]["submission_id"])
            self.assertEqual(replay["prior"].keys(), row["prior"].keys())
            for key in replay["prior"]:
                self.assertAlmostEqual(replay["prior"][key], row["prior"][key], places=6)
        # Test the HCER denominator with a fixed set of mock endorsements.
        labels = self.root / "labels.jsonl"
        write_jsonl(
            labels,
            [
                dict(
                    learner_id=row["learner_id"],
                    submission_id=row["submission_id"],
                    endorsements=[["implementation"]] * 5,
                )
                for row in records
            ],
        )
        report = cli(
            "evaluate",
            "--predictions",
            base / "predictions.jsonl",
            "--annotations",
            labels,
            "--hc-threshold",
            0,
        )
        self.assertEqual(report["expert"]["hcer"]["denominator"], len(records))
        self.assertIsNone(json.loads((base / "metrics.json").read_text())["expert"])

    def test_training_only_vocabulary_and_memory(self):
        held = toy(3)
        held[0].update(problem_id="held-only", code="print(1/0)", feedback="Runtime Error")
        source = self.root / "held.jsonl"
        write_jsonl(source, held)
        prepare(self.train, self.cache, test_data=source, width=16)
        meta = json.loads((self.cache / "manifest.json").read_text())
        self.assertNotIn("held-only", meta["problems"])
        self.assertNotIn("runtime", {e["id"] for e in meta["memory"]})
        t = torch.load(self.cache / "test" / "0000000.pt", weights_only=True)
        self.assertEqual(int(t["problem"][0]), 0)
        self.assertNotIn("code", t)
        with self.assertRaises(FileExistsError):
            prepare(self.train, self.cache, test_data=source)

    def test_reject_overlap_before_agent_calls(self):
        with patch.object(Agent, "build", side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, "learner_id"):
                prepare(self.train, self.cache, test_data=self.train)
            duplicate = self.root / "duplicated.jsonl"
            write_jsonl(duplicate, [dict(r, learner_id="new") for r in toy(0)])
            with self.assertRaisesRegex(ValueError, "submission_id"):
                prepare(self.train, self.cache, test_data=duplicate)

    def test_fixed_sample_and_repeated_run(self):
        source = self.root / "samples.jsonl"
        write_jsonl(source, toy(2) + toy(3))
        outputs = []
        for label in ("a", "b"):
            prepare(self.train, self.cache / label, test_data=source, sample_test=1)
            train(self.cache / label, self.out / label, epochs=1, config=self.cfg)
            outputs.append(read_jsonl(self.out / label / "seed-42" / "predictions.jsonl"))
        self.assertEqual(outputs[0], outputs[1])
        self.assertEqual(len({r["learner_id"] for r in outputs[0]}), 1)

    def test_opt_in_llm_and_cached_predictions(self):
        def mock_chat(stage, payload):
            if stage == "induce":
                return {"hypotheses": [{"text": "Local change", "evidence": ["e1"]}]}
            if stage == "canonicalize":
                return {"groups": [["p1"]], "reject": []}
            self.assertEqual(stage, "retrieve")
            return {"candidates": [{"id": "h1", "evidence": [payload["events"][-1]["event_id"]]}]}

        with patch.object(Agent, "_chat", side_effect=mock_chat) as chat:
            prepare(self.train, self.cache, test_data=self.test, backend="llm")
            calls = chat.call_count
            train(self.cache, self.out, epochs=1, config=self.cfg)
            self.assertEqual(calls, chat.call_count)
            cp = self.out / "seed-42" / "model.pt"
            with self.assertRaisesRegex(ValueError, "allow-llm"):
                predict(cp, self.test, "format")
            self.assertEqual(calls, chat.call_count)
            self.assertEqual(predict(cp, self.test, "format", allow_llm=True)["prior"], {"h1": 1.0})

    def test_display_and_cases(self):
        options = dict(high_entropy=0.1, low_gain=0.01, k=1, threshold=0.25)
        view = display({"a": 0.40, "b": 0.35, "c": 0.25}, 0.0, **options)
        self.assertEqual(view["top_k"], ["a"])
        self.assertEqual(view["retained"], ["a", "b", "c"])
        a, b = cases()
        self.assertEqual(a["top1"], ["h1", "h2"])
        self.assertEqual(b["top1"], ["h1", "h3"])
        self.assertEqual(round(a["after_pass"]["h2"], 3), 0.581)
        self.assertEqual(round(b["after_pass"]["h3"], 3), 0.540)
        self.assertEqual([round(r["expected_gain_grouped"], 3) for r in (a, b)], [0.116, 0.156])
        self.assertEqual(
            [round(r["observed_reduction_grouped"], 3) for r in (a, b)], [0.183, 0.103]
        )

    @unittest.skipUnless(importlib.util.find_spec("transformers"), "optional transformers")
    def test_local_encoder_without_downloads(self):
        from transformers import BertConfig, BertModel, BertTokenizerFast

        enc = self.root / "tiny"
        enc.mkdir()
        vocab = enc / "vocab.txt"
        vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nprint\nsum\nformat\n")
        tok = BertTokenizerFast(vocab_file=str(vocab))
        tok.save_pretrained(str(enc))
        model = BertModel(
            BertConfig(
                vocab_size=len(tok),
                hidden_size=8,
                intermediate_size=16,
                num_attention_heads=2,
                num_hidden_layers=1,
            )
        )
        model.save_pretrained(str(enc), safe_serialization=True)
        prepare(
            self.train, self.cache, test_data=self.test, code_model=enc, text_model=enc, width=16
        )
        meta = json.loads((self.cache / "manifest.json").read_text())
        self.assertEqual(meta["input_size"], 32)
        train(self.cache, self.out, config=self.cfg, epochs=1)
        cp = self.out / "seed-42" / "model.pt"
        with self.assertRaisesRegex(ValueError, "encoder"):
            predict(cp, self.test, "format")
        result = predict(cp, self.test, "unseen", code_model=enc)
        self.assertFalse(result["known_problem"])
        self.assertGreater(result["p_pass"], 0)
        (enc / "vocab.txt").write_text(vocab.read_text() + "newword\n")
        with self.assertRaisesRegex(ValueError, "differ"):
            predict(cp, self.test, "format", code_model=enc)
