import json
import math
import unittest

from tcech.metrics import evaluate


def prediction(index, p, y):
    return {
        "learner_id": "u",
        "problem_id": "p",
        "submission_id": str(index),
        "p_pass": p,
        "passed": y,
    }


def annotated(index, before, after, gain, votes):
    def h(values):
        return -sum(x * math.log(x) for x in values if x)

    row = prediction(index, 0.5, 0)
    row.update(
        prior=dict(zip("abcd", before, strict=False)),
        posterior=dict(zip("abcd", after, strict=False)),
        expected_gain=gain,
        observed_reduction=h(before) - h(after),
    )
    return row, {"learner_id": "u", "submission_id": str(index), "endorsements": votes}


class OutcomeTests(unittest.TestCase):
    def test_ties_half_win_and_rightmost_bin(self):
        rows = [prediction(i, p, int(i > 1)) for i, p in enumerate([0, 0.5, 0.5, 1])]
        report = evaluate(rows, bins=2)
        self.assertEqual(report["auc"], 0.875)
        self.assertEqual(report["accuracy"], 0.75)
        self.assertEqual(report["brier"], 0.125)
        self.assertAlmostEqual(report["nll"], math.log(2) / 2)
        self.assertEqual([b["n"] for b in report["calibration"]], [1, 3])
        self.assertAlmostEqual(report["ece"], 0)
        self.assertIsNone(report["expert"])

    def test_single_class_and_zero_likelihood(self):
        report = evaluate([prediction(1, 0.0, 1), prediction(2, 0.8, 1)])
        self.assertIsNone(report["auc"])
        self.assertAlmostEqual(report["ece"], 0.6)
        self.assertIsNone(report["calibration"][3]["pass_rate"])
        self.assertTrue(math.isfinite(report["nll"]))
        json.dumps(report, allow_nan=False)

    def test_bad_inputs(self):
        row = prediction(1, 0.3, 1)
        for rows in [
            [],
            [row, row],
            [dict(row, p_pass=float("nan"))],
            [dict(row, p_pass=1.01)],
            [dict(row, passed=2)],
        ]:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                evaluate(rows)
        for options in [{"bins": 0}, {"bins": 1.5}, {"hc_threshold": -0.1}]:
            with self.subTest(options=options), self.assertRaises(ValueError):
                evaluate([row], **options)


class ExpertTests(unittest.TestCase):
    def test_paired_directions_rescue_hcer_and_quartiles(self):
        examples = [
            annotated(1, [0.6, 0.4], [0.3, 0.7], 0.04, [["b"]]),
            annotated(2, [0.8, 0.2], [0.2, 0.8], 0.20, [["a"]]),
            annotated(3, [0.5, 0.5], [0.5, 0.5], 0.00, [["a"]]),
            annotated(4, [0.4, 0.3, 0.2, 0.1], [0.37, 0.28, 0.2, 0.15], 0.07, [["d"]]),
        ]
        rows, labels = (list(items) for items in zip(*examples, strict=True))
        rows.append(prediction(5, 0.7, 1))  # Not annotated.
        result = evaluate(rows, labels[::-1], hc_threshold=0.6)
        self.assertEqual(result, evaluate(rows[::-1], labels, hc_threshold=0.6))
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["n"], 5)
        expert = result["expert"]
        self.assertEqual(expert["n"], 4)
        self.assertEqual(expert["before"]["top1"], 0.5)
        self.assertEqual(expert["before"]["top3"], 0.75)
        self.assertEqual(expert["before"]["rescue"], 0.5)
        self.assertEqual(expert["after"]["top1"], 0.5)
        self.assertEqual(
            expert["paired"]["top1"]["counts"],
            {"improved": 1, "unchanged": 2, "worsened": 1},
        )
        self.assertEqual(
            expert["paired"]["mass"]["rates"],
            {"improved": 0.5, "unchanged": 0.25, "worsened": 0.25},
        )
        self.assertEqual(
            expert["hcer"],
            {"threshold": 0.6, "denominator": 2, "errors": 1, "rate": 0.5},
        )
        quartiles = expert["gain_quartiles"]
        self.assertEqual([g["expected_gain"] for g in quartiles.values()], [0, 0.04, 0.07, 0.20])
        self.assertLess(quartiles["Q3"]["observed_reduction"], 0)
        self.assertEqual(expert["ambiguity_groups"]["medium"]["n"], 4)

    def test_multi_endorsement_without_renormalization(self):
        row, label = annotated(
            1, [0.5, 0.5], [0.5, 0.5], 0, [["a", "b", "b", "unretrieved"], ["b"]]
        )
        report = evaluate([row], [label])["expert"]
        # Supports 0.5, 1.0, 0.5. An unretrieved explanation contributes to
        # ambiguity but its model mass is zero. The two retrieved IDs sum to 1.
        group = report["ambiguity_groups"]["medium"]
        self.assertAlmostEqual(group["mean_ambiguity"], math.log(2))
        self.assertEqual(group["mass"], 1)
        self.assertEqual(group["bootstrap_95"]["mass"], [1.0, 1.0])
        self.assertIsNone(group["rescue"])
        self.assertIsNone(report["hcer"]["rate"])
        self.assertIsNone(report["hcer"]["denominator"])

    def test_absent_hypothesis_ties_and_empty_confident_subset(self):
        row, label = annotated(1, [0.5, 0.5], [0.5, 0.5], 0, [["a"]])
        row["prior"] = {"b": 0.5, "a": 0.5}
        report = evaluate([row], [label], hc_threshold=0.9)["expert"]
        self.assertEqual(report["before"]["top1"], 1)  # ID breaks a probability tie.
        self.assertIsNone(report["hcer"]["rate"])
        self.assertEqual(report["hcer"]["denominator"], 0)
        label["endorsements"] = [["absent"]]
        before = evaluate([row], [label])["expert"]["before"]
        self.assertEqual(before["mass"], 0.0)
        self.assertEqual(before["top3"], 0.0)

    def test_reject_ambiguous_joins_and_inconsistent_rows(self):
        row, label = annotated(1, [0.6, 0.4], [0.5, 0.5], 0.1, [["b"]])
        for labels in [
            [dict(label, learner_id="other")],
            [label, label],
            [dict(label, endorsements=[])],
            [dict(label, endorsements=["b"])],
        ]:
            with self.subTest(annotations=labels), self.assertRaises(ValueError):
                evaluate([row], labels)
        for change in [
            {"posterior": {"b": 1}},
            {"prior": {"a": 0.5, "b": 0.9}},
            {"observed_reduction": 0.8},
            {"expected_gain": 1.8},
        ]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                evaluate([dict(row, **change)], [label])


if __name__ == "__main__":
    unittest.main()
