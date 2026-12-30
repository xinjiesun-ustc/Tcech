"""Tiny synthetic fixtures for split, importer and causal feature checks."""

import csv
import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

from tcech import codenet, data, features


def row(index, user="a", **overrides):
    record = dict(
        learner_id=user,
        submission_id=f"{user}-{index}",
        problem_id="q1",
        timestamp=index,
        language="C",
        code="int x = 1;",
        passed=0,
    )
    return {**record, **overrides}


class DataTests(unittest.TestCase):
    def read(self, *rows):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "input.jsonl"
            path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
            return data.load(path)

    def test_group_and_order_preserve_repeated_attempts(self):
        a, b = self.read(row(3), row(1, "b"), row(2), row(1, timestamp=2))
        self.assertEqual([x["submission_id"] for x in a], ["a-1", "a-2", "a-3"])
        self.assertEqual(b[0]["feedback"], "")
        self.assertEqual(b[0]["description"], "")

    def test_reject_duplicate_or_invalid_rows(self):
        for bad in [
            row(1),
            row(2, passed="0"),
            row(2, passed=2),
            row(2, passed=True),
            row(2, timestamp=1.2),
            row(2, code=None),
            row(2, learner_id=""),
        ]:
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "jsonl:2:"):
                self.read(row(1), bad)

    def test_split_whole_learners_independent_of_input_order(self):
        histories = [[row(1, uid), row(2, uid)] for uid in "abcdef"]
        train, test = data.split(histories)
        self.assertEqual((train, test), data.split(histories[::-1]))
        self.assertEqual((len(train), len(test)), (4, 2))
        self.assertEqual({t[0]["learner_id"] for t in train + test}, set("abcdef"))
        self.assertTrue(all(len(t) == 2 for t in train + test))
        with self.assertRaises(ValueError):
            data.split([histories[0], histories[0]])
        with self.assertRaises(ValueError):
            data.split(histories, 0)


class FeatureTests(unittest.TestCase):
    def test_metadata_and_future_do_not_enter_events(self):
        prefix = [row(1, future_outcome="secret"), row(2, passed=1, feedback="Accepted")]
        history = prefix + [row(3, problem_id="q2", feedback="not visible at t=2")]
        encoded = features.events(history)
        self.assertEqual(encoded[:2], features.events(prefix))
        self.assertEqual(
            set(encoded[0]),
            {
                "event_id",
                "problem_id",
                "code",
                "language",
                "feedback",
                "passed",
                "changes",
                "description",
            },
        )
        self.assertIn("verdict:0->1", encoded[1]["changes"])
        self.assertIn("feedback:changed", encoded[1]["changes"])
        self.assertIn("problem_switch", encoded[2]["changes"])
        self.assertIn("change:code:unchanged", features.tokens(encoded[1]))
        self.assertEqual(encoded[2]["event_id"], "e3")

    def test_lexical_delta_preserves_case(self):
        events = features.events([row(1, code='print("stable")'), row(2, code='print("Stable")')])
        self.assertIn("token-:stable", events[1]["changes"])
        self.assertIn("token+:Stable", events[1]["changes"])
        self.assertNotIn("ast+", events[1]["changes"])
        with self.assertRaises(ValueError):
            features.events([], parser="unknown")

    @unittest.skipUnless(
        all(
            find_spec(name)
            for name in (
                "tree_sitter",
                "tree_sitter_c",
                "tree_sitter_java",
                "tree_sitter_python",
                "tree_sitter_javascript",
            )
        ),
        "optional grammars missing",
    )
    def test_tree_sitter_grammars_and_operator_change(self):
        for lang, code in {
            "C": "int main(){return 1 < 3;}",
            "Java": "class A { boolean x = 1 < 3; }",
            "Python": "x = 1 < 3",
            "JavaScript": "let x = 1 < 3;",
        }.items():
            with self.subTest(language=lang):
                a = row(1, language=lang, code=code)
                b = row(2, language=lang, code=code.replace("<", "<="))
                first, second = features.events([a, b], parser="tree_sitter")
                self.assertEqual(first, features.events([a], parser="tree_sitter")[0])
                self.assertIn("parse:ok", second["changes"])
                self.assertRegex(second["changes"], r"ast\+:\S*/<=")
        broken = features.events([row(1, code="int main(){")], parser="tree_sitter")
        self.assertIn("parse:error", broken[0]["changes"])


class CodeNetTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name) / "raw"
        self.meta = self.root / "metadata"
        self.meta.mkdir(parents=True)
        self.output = self.root.parent / "out.jsonl"
        (self.meta / "problem_list.csv").write_text(
            "id,name,dataset\np00001,Counting,AIZU\np00002,Other,AtCoder\n", encoding="utf-8"
        )

    def make_rows(self, lang="JavaScript", n=21):
        ext = "js" if lang == "JavaScript" else "c"
        folder = self.root / "data" / "p00001" / lang
        folder.mkdir(parents=True)
        rows = []
        for i in range(n):
            sid = f"s{i:09}"
            (folder / f"{sid}.{ext}").write_text("/* data */", encoding="utf-8")
            status = "Wrong Answer" if i else "Accepted"
            rows.append([sid, "p00001", "u000000001", i, lang, ext, status])
        return rows

    def write_rows(self, rows):
        with (self.meta / "p00001.csv").open("w", encoding="utf-8", newline="") as datafile:
            writer = csv.writer(datafile)
            writer.writerow(
                "submission_id problem_id user_id date language filename_ext status".split()
            )
            writer.writerows(rows)

    def test_javascript_filter_and_verdict_handling(self):
        rows = self.make_rows()
        # Second learner has exactly 20 judged submissions and one pending verdict.
        rows.extend(
            [
                f"s{100 + i:09}",
                "p00001",
                "u000000002",
                i,
                "JavaScript",
                "js",
                "Accepted" if i < 20 else "Waiting for Judging",
            ]
            for i in range(21)
        )
        rows.append(["", "p00001", "u000000002", 0, "JavaScript", "js", "Accepted"])
        self.write_rows(rows)
        result = codenet.convert(self.root, "JavaScript", self.output)
        self.assertEqual(result["submissions"], 21)
        self.assertEqual(result["passes"], 1)
        self.assertEqual(result["skipped"], {"unjudged": 1, "missing_id": 1})
        self.assertEqual(result["excluded_short_histories"], 1)
        self.assertEqual(data.load(self.output)[0][0]["description"], "Counting")
        with self.assertRaises(FileExistsError):
            codenet.convert(self.root, "JavaScript", self.output)

    def test_c_filter_is_strict(self):
        rows = self.make_rows(lang="C", n=101)
        self.write_rows(rows[:-1])
        with self.assertRaisesRegex(ValueError, "more than 100"):
            codenet.convert(self.root, "C", self.output)
        self.write_rows(rows)
        self.assertEqual(codenet.convert(self.root, "C", self.output)["submissions"], 101)

    def test_reject_bad_metadata_and_partial_output(self):
        rows = self.make_rows()
        for index, value in ((0, "../s1"), (1, "p00002"), (5, "../js"), (6, "unknown")):
            changed = [r.copy() for r in rows]
            changed[-1][index] = value
            self.write_rows(changed)
            with self.assertRaises(ValueError):
                codenet.convert(self.root, "JavaScript", self.output)
        self.write_rows(rows)
        (self.root / "data/p00001/JavaScript/s000000020.js").unlink()
        with self.assertRaises(ValueError):
            codenet.convert(self.root, "JavaScript", self.output)
        self.assertFalse(self.output.exists())
