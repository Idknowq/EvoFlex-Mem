import unittest

from evoflex_mem.locomo import evaluation_view


class LoCoMoScopeTests(unittest.TestCase):
    def test_filter_preserves_source_ids_and_aligns_gold_and_guard(self):
        questions = [
            dict(qid=f"c_q{i}", category=category, question=f"text{i}")
            for i, category in enumerate([1, 5, 2, 3, 4])
        ]
        source = dict(questions=questions, gold={q["qid"]: i for i, q in enumerate(questions)},
                      guard=tuple(q["question"] for q in questions))
        view = evaluation_view(source)
        self.assertEqual([q["qid"] for q in view["questions"]], ["c_q0", "c_q2", "c_q3", "c_q4"])
        self.assertEqual(view["gold"], {"c_q0": 0, "c_q2": 2, "c_q3": 3, "c_q4": 4})
        self.assertEqual(view["guard"], ("text0", "text2", "text3", "text4"))
        self.assertEqual(len(source["questions"]), 5)
        self.assertIn("c_q1", source["gold"])
