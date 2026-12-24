import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from evoflex_mem.config import MemoryConfig
from evoflex_mem.engine import MemoryEngine
from evoflex_mem.memory.records import Chunk, Turn, Fields
from evoflex_mem.retrieval.index import Index
from evoflex_mem.retrieval.ranking import rrf
from evoflex_mem.retrieval.router import Router


def encode(text):
    return [1, 0] if "apple" in text else [0, 1]


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.call = Mock()
        self.log = Mock()
        self.router = Router(self.call, "test", self.log)
        self.engine = self.open()
        self.intent("exact_fact")

    def open(self, name="run", **kw):
        # Single-document BM25 scores are below 1 even for an exact match.
        kw.setdefault("min_bm25", 0.0)
        return MemoryEngine(self.root / name, encode=encode, router=self.router,
                            writer=lambda chunk: Fields(short=chunk.raw),
                            config=MemoryConfig(min_cosine=0.3, seed_count=1, **kw))

    def intent(self, name):
        self.call.side_effect = None
        self.call.return_value = (json.dumps({"intent": name, "reason": "test"}), 10, 5)

    def add(self, text, user="u"):
        store = self.engine.store
        i = str(len(store.notes(user)))
        return self.engine.offline(user, [Chunk("s", (Turn(i, "user", text),))])[0]

    def link(self, a, b, kind="similarity"):
        with self.engine.store.connection(True) as db:
            db.execute("INSERT INTO edges VALUES(?,?,?,?)", ("u", a, b, kind))

    def test_prompt_versions_keep_classifier_inputs_isolated(self):
        self.assertEqual(self.router.version, "intent-v2")
        for version in ("intent-v1", "intent-v2"):
            router = Router(self.call, "test", version=version)
            route = router.classify(MemoryConfig(), "Which activities?", [])
            self.assertEqual(route.prompt_version, version)
            messages = self.call.call_args.args[0]
            self.assertEqual(json.loads(messages[1]["content"]), {"query": "Which activities?"})
            self.assertEqual("lists, counts" in messages[0]["content"], version == "intent-v2")
        with self.assertRaises(KeyError):
            Router(self.call, "test", version="unknown")

    def test_classifier_boundary_and_skip(self):
        self.intent("chitchat")
        self.engine.append("u", "online", Turn("1", "assistant", "recent"))
        self.engine.append("other", "online", Turn("1", "user", "private"))
        self.add("hidden")
        result = self.engine.retrieve("u", "hello", session="online")
        self.assertEqual(result.memory, "")
        self.assertIn("recent", result.prompt)
        self.assertNotIn("private", result.prompt)
        self.call.assert_called_once()
        payload = json.loads(self.call.call_args.args[0][1]["content"])
        self.assertEqual(payload, {"query": "hello", "recent": [{"role": "assistant", "content": "recent"}]})
        self.engine.retrieve("u", "offline")
        self.assertEqual(json.loads(self.call.call_args.args[0][1]["content"]), {"query": "offline"})
        self.assertEqual(result.total_input_tokens, result.prompt_tokens + 10)

    def test_invalid_output_and_timeout(self):
        self.add("apple")
        for value in ("{", '{"intent":"database","reason":"bad"}', '{"intent":"history"}'):
            self.call.return_value = (value, 10, 5)
            r = self.engine.retrieve("u", "apple")
            self.assertTrue(r.route.fallback)
            self.assertEqual(r.route.mode, "piece")
            self.assertTrue(r.hits)
        self.call.side_effect = TimeoutError
        r = self.engine.retrieve("u", "apple")
        self.assertEqual(r.route.fallback, "TimeoutError")
        self.assertEqual(self.log.call_args.kwargs["mode"], "piece")

    def test_forced_modes_bypass_classifier(self):
        for mode in ("unit", "piece", "timeline", "skip", "fusion"):
            engine = self.open(mode, mode=mode)
            self.assertEqual(engine.retrieve("u", "abc").route.mode, mode)
        self.assertEqual(self.open("off", routing=False).retrieve("u", "x").route.mode, "piece")
        self.call.assert_not_called()
        self.intent("multi_hop")
        self.assertEqual(self.open("nofusion", fusion=False).retrieve("u", "x").route.mode, "piece")

    def test_history_and_current_isolation(self):
        old = self.add("apple Shanghai")
        new = self.add("apple Beijing")
        archived = self.add("apple secret")
        self.add("apple private", "other")
        self.link(old, new, "evolution")
        self.link(new, archived)
        self.engine.store.status("u", old, "outdated")
        self.engine.store.status("u", archived, "archived")
        self.intent("history")
        hist = self.engine.retrieve("u", "apple")
        self.assertEqual(hist.evolution, ((old, new),))
        self.assertEqual(hist.timeline_ids, (old, new))
        self.assertFalse(hist.hits)  # Version details already included in the chain.
        self.assertIn("Shanghai", hist.memory)
        self.assertNotIn("secret", hist.memory)
        for name in ("current_state", "multi_hop", "exact_fact"):
            self.intent(name)
            result = self.engine.retrieve("u", "apple")
            self.assertIn("Beijing", result.memory)
            for text in ("Shanghai", "secret", "private"):
                self.assertNotIn(text, result.memory)

    def test_rrf_one_hop_and_duplicate_suppression(self):
        self.assertAlmostEqual(rrf([["a", "a", "b"], ["b"]], 2)["b"], 1/4 + 1/3)
        a = self.add("apple")
        b = self.add("neighbor")
        c = self.add("remote")
        self.add("apple")
        self.link(a, b)
        self.link(b, c)
        self.intent("multi_hop")
        result = self.engine.retrieve("u", "apple", answer_id="test")
        self.assertEqual([h.note for h in result.hits], [a, b])
        self.assertAlmostEqual(result.hits[0].score, 2/61)
        self.assertNotIn("remote", result.memory)
        self.assertEqual([r["access_count"] for r in self.engine.store.notes("u")], [1, 1, 0, 0])

    def test_separate_rrf_constants(self):
        index = Mock()
        index.raw = {key: key for key in "abcdefg"}
        index.notes.search.return_value = [(key, 1) for key in "abcd"]
        index.nearest.return_value = [(key, 1) for key in "efgd"]
        for gate, retrieval, first in [(1, 60, "a"), (60, 1, "d")]:
            self.engine = self.open(str(gate), gate_rrf_k=gate, retrieval_rrf_k=retrieval)
            candidates = Index.candidates(index, "apple", [1, 0], self.engine.config)
            self.assertEqual(next(iter(candidates)), first)
            self.add("apple")
            self.intent("multi_hop")
            result = self.engine.retrieve("u", "apple")
            self.assertAlmostEqual(result.hits[0].score, 2 / (retrieval + 1))

    def test_default_bm25_cutoff_on_small_corpus(self):
        self.engine = self.open("cutoff", min_bm25=MemoryConfig().min_bm25)
        self.add("apple")
        self.assertFalse(self.engine.retrieve("u", "apple").hits)
        for word in ("pear", "grape", "plum"):
            self.add(word)
        self.assertTrue(self.engine.retrieve("u", "apple").hits)

    def test_threshold_and_budget(self):
        self.add("apple")
        self.intent("multi_hop")
        self.assertFalse(self.engine.retrieve("u", "unrelated").memory)
        self.intent("exact_fact")
        result = self.engine.retrieve("u", "apple", allowance=20, prompt=lambda m: "reader " + m)
        self.assertLessEqual(result.memory_tokens, 20)
        self.assertTrue(result.hits)
        almost_full = " word" * 3792
        result = self.engine.retrieve("u", "apple", prompt=lambda m: almost_full + m)
        self.assertLessEqual(result.prompt_tokens, 3800)
        self.assertFalse(result.hits)
        with self.assertRaises(ValueError):
            self.engine.retrieve("u", "apple", prompt=lambda m: " word" * 3800)
