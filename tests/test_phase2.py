import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from evoflex_mem.config import MemoryConfig
from evoflex_mem.engine import MemoryEngine
from evoflex_mem.memory.records import Turn, Chunk, Fields, pooled


def encode(text):
    return [1, 0] if "apple" in text else [0, 1]


def writer(chunk):
    return Fields(short="summary", keywords=["fruit"], importance=4)


class Phase2Test(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.a = Turn("1", "user", "apple")
        self.b = Turn("2", "assistant", "pear")
        self.engine = self.open()
        self.store = self.engine.store

    def open(self, **opts):
        return MemoryEngine(self.path, config=MemoryConfig(window_tokens=5),
                            encode=encode, writer=opts.get("writer", writer))

    def test_legacy_config(self):
        path = self.path / "memory-config.json"
        old = json.loads(path.read_text())
        for key in ("gate_rrf_k", "retrieval_rrf_k", "seed_count"):
            del old[key]
        old.update(version=1, rrf_k=42, half_life_days=90.0)
        path.write_text(json.dumps(old))
        config = MemoryConfig.from_snapshot(self.path)
        self.assertEqual((config.gate_rrf_k, config.retrieval_rrf_k), (42, 42))
        self.assertEqual((config.seed_count, config.half_life_days), (10, 90))
        self.assertFalse(config.adaptive_decay)
        config.snapshot(self.path)
        self.assertEqual(json.loads(path.read_text()), old)

    def test_v2_replays_fixed_decay(self):
        path = self.path / "memory-config.json"
        old = json.loads(path.read_text())
        for key in ("adaptive_decay", "importance_sensitivity", "initial_importance_weighting"):
            del old[key]
        old["version"] = 2
        path.write_text(json.dumps(old))
        self.assertEqual(MemoryConfig.from_snapshot(self.path),
                         MemoryConfig(window_tokens=5, adaptive_decay=False))
        with self.assertRaises(ValueError):
            MemoryConfig(window_tokens=5).snapshot(self.path)

    def test_config(self):
        for invalid in (dict(window_tokens=3800), dict(budget=0), dict(gating=1),
                        dict(candidates=2), dict(mode="fusion", fusion=False), dict(typo=True)):
            with self.assertRaises(ValueError):
                MemoryConfig(**invalid)
        snap = json.loads((self.path / "memory-config.json").read_text())
        self.assertEqual(snap["version"], 3)
        with self.assertRaises(ValueError):
            MemoryConfig().snapshot(self.path)
        with self.store.connection() as db:
            self.assertEqual(db.execute("PRAGMA journal_mode").fetchone()[0], "wal")
            self.assertEqual(db.execute("PRAGMA user_version").fetchone()[0], 3)

    def test_eviction_switch_restart_and_retries(self):
        self.assertFalse(self.engine.append("u", "s", self.a))
        engine = self.open()
        self.assertEqual(engine.store.recent("u", "s"), [self.a])
        engine.append("u", "s", self.b)
        self.assertEqual(self.store.recent("u", "s"), [self.b])
        self.assertEqual(self.store.notes("u")[0]["raw"], self.a.line)
        engine.switch("u", "t")
        engine.append("u", "t", self.a)
        engine.append("u", "s", self.a)
        self.assertEqual(engine.store.recent("u", "t"), [self.a])
        self.assertFalse(engine.flush("u", "s"))
        self.assertEqual(len(self.store.notes("u")), 2)
        with self.assertRaises(ValueError):
            engine.append("u", "s", Turn("1", "user", "conflict"))

    def test_durable_pending_after_failure(self):
        def fail(chunk):
            raise RuntimeError("interrupted")
        engine = self.open(writer=fail)
        engine.append("u", "s", self.a)
        with self.assertRaises(RuntimeError):
            engine.flush("u", "s")
        self.assertEqual(len(self.open().drain("u")), 1)
        self.assertFalse(self.engine.flush("u", "s"))

    def test_concurrent_writers(self):
        engines = [self.open() for _ in range(4)]

        def insert(i):
            engine = engines[i % 4]
            engine.offline("u", [Chunk("s", (Turn(str(i % 9), "user", "apple"),))])

        with ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(insert, range(36)))
        self.assertEqual(len(self.store.notes("u")), 9)
        self.assertEqual(len(self.store.search("u", "apple", 20)), 9)

    def test_user_and_cache_isolation(self):
        engine = self.engine
        ids = {}
        for user in ("a", "b"):
            ids[user], = engine.offline(user, [Chunk("s", (self.a,))])
            self.store.cache(user, "active", "key", user, {ids[user]: 1})
        other = self.open().store
        for user in ids:
            self.assertEqual(other.search(user, "apple")[0][0], ids[user])
            self.assertEqual(other.cached(user, "active", "key"), user)
            self.assertIsNone(other.cached(user, "history", "key"))
            self.assertEqual(other.nearest(user, [1, 0]), [(ids[user], 1)])
            self.assertEqual(other.nearest(user, [1, 0], raw=False), [(ids[user], 0)])
        self.assertFalse(other.pieces("a", ids["b"]))
        self.store.delete("a", ids["b"])
        self.store.status("a", ids["a"], "outdated", "changed")
        self.assertFalse(other.search("a", "apple"))
        self.assertFalse(other.nearest("a", [1, 0]))
        self.assertIsNone(other.cached("a", "active", "key"))
        self.assertEqual(other.cached("b", "active", "key"), "b")
        self.assertTrue(other.search("b", "apple"))
        with self.assertRaises(ValueError):
            other.cache("a", "active", "key", "stale", {ids["a"]: 1})

    def test_edit_delete_and_stale_revision(self):
        note, = self.engine.offline("u", [Chunk("s", (self.a,))])
        other = self.open().store
        self.assertTrue(other.search("u", "apple", pieces=True))
        self.store.cache("u", "active", "key", "old", {note: 1})
        self.engine.edit("u", note, 1, Chunk("s", (self.b,)), Fields(short="pear"))
        self.assertIsNone(other.cached("u", "active", "key"))
        self.assertFalse(other.search("u", "apple", pieces=True))
        self.assertTrue(other.search("u", "pear"))
        self.assertEqual(other.nearest("u", [0, 1]), [(note, 1)])
        with self.assertRaises(ValueError):
            self.engine.edit("u", note, 1, Chunk("s", (self.a,)), Fields(short="old"))
        self.store.cache("u", "active", "key", "new", {note: 2})
        self.store.delete("u", note)
        self.assertIsNone(other.cached("u", "active", "key"))
        self.assertFalse(other.search("u", "pear"))
        self.assertFalse(other.pieces("u", note))
        self.assertFalse(self.engine.offline("u", [Chunk("s", (self.a,))]))

    def test_piece_boundaries_and_pooling(self):
        turn = Turn("D1:1", "user", "记忆🍎 " * 200)
        note, = self.engine.offline("u", [Chunk("s", (turn,))])
        pieces = self.store.pieces("u", note)
        self.assertEqual("".join(p["text"] for p in pieces), turn.line)
        self.assertTrue(all(p["source_id"] == turn.source_id and
                            len(self.engine.tokenizer.encode_ordinary(p["text"])) <= 150 for p in pieces))
        vec = pooled("ab", list, lambda parts: [[1, 0], [0, 1]])
        np.testing.assert_allclose(vec, [2**-0.5]*2)
