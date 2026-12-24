from math import exp
import unittest

from evoflex_mem.evaluation import bleu1, evidence_ids, metrics


class EvaluationTests(unittest.TestCase):
    def test_evidence_annotation(self):
        ids = ["D8:6", "D9:17"]
        self.assertEqual(evidence_ids(["D8:6; D9:17", "D8:6"], ids), ids)
        self.assertEqual(evidence_ids([], ids), [])
        with self.assertRaises(ValueError):
            evidence_ids(["D99:1"], ids)

    def test_bleu_clipping_and_brevity(self):
        self.assertEqual(bleu1("Blue blue", "blue"), 0.5)
        self.assertEqual(bleu1("blue", "dark blue"), exp(-1))
        self.assertEqual(bleu1("", "blue"), 0)

    def test_missing_labels_only_affect_evidence_metrics(self):
        base = dict(final="May", gold="May", f1=1, category=2, prompt_tokens=3799)
        rows = [dict(base, judge=dict(label=True), targets=[], shown=[]),
                dict(base, judge=dict(label=False), targets=["a", "b"], shown=["b", "b"])]
        scores = metrics(rows)
        self.assertEqual(scores["accuracy"], 0.5)
        self.assertEqual(scores["annotated"], 1)
        self.assertEqual(scores["hits"], 1)
        self.assertEqual(scores["recall"], 0.5)
        self.assertIsNone(metrics(rows[:1])["recall"])

    def test_pairing_checks_item_identity_and_direction(self):
        from evoflex_mem.evaluation import paired_outcomes

        def row(i, label):
            return dict(qid=str(i), question="query", category=1, gold="answer", targets=["D1:1"],
                        judge=dict(label=label))

        a = [row(0, True), row(1, False)]
        b = [row(0, False), row(1, True)]
        counts = paired_outcomes(a, b)
        self.assertEqual(counts["evo_only"], ["0"])
        self.assertEqual(counts["baseline_only"], ["1"])
        for other in (b[::-1], b[:1], [dict(b[0], gold="different"), b[1]]):
            with self.assertRaises(ValueError):
                paired_outcomes(a, other)
        with self.assertRaises(ValueError):
            paired_outcomes(a+a, b+b)
