from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from evoflex_mem.config import MemoryConfig
from evoflex_mem.engine import MemoryEngine
from evoflex_mem.memory.records import Chunk, Turn
from evoflex_mem.storage.store import StaleDecision


def reply(op="ADD", targets=(), **changes):
    fields = dict(short="New record", keywords=["topic"], tags=["test"], desc="detail", importance=4)
    return json.dumps(dict(operation=op, targets=targets, reason="newer fact",
                           note=None if op == "NOOP" else {**fields, **changes}))


class GateTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.complete = Mock(return_value=reply())
        self.engine = self.open()
        self.store = self.engine.store

    def open(self, **settings):
        return MemoryEngine(self.root, complete=self.complete, config=MemoryConfig(**settings),
                            encode=lambda text: [1, 0], encode_raw=lambda text: [0, 1])

    def write(self, source, text, response=None, user="u"):
        if response is not None:
            self.complete.return_value = response
        return self.engine.offline(user, [Chunk("s", (Turn(source, "user", text),))])

    def test_concurrent_retries_share_one_decision(self):
        engines = [self.open() for _ in range(4)]
        chunk = Chunk("s", (Turn("1", "user", "one fact"),))
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(lambda engine: engine.offline("u", [chunk]), engines))
        self.assertEqual(self.complete.call_count, 1)
        self.assertEqual(len(self.store.notes("u")), 1)

    def test_noop_and_retry(self):
        self.write("1", "Shanghai")
        for i, text in [("2", "Shanghai"), ("3", "thanks")]:
            self.assertFalse(self.write(i, text, reply("NOOP")))
            self.assertFalse(self.write(i, text))
        self.assertEqual(self.complete.call_count, 3)
        self.assertEqual(len(self.store.notes("u")), 1)
        self.assertEqual([r["operation"] for r in self.store.decisions("u")], ["ADD", "NOOP", "NOOP"])
        self.assertFalse(list(self.store.pending("u")))

    def test_successive_corrections_and_collateral_loss(self):
        a, = self.write("1", "Shanghai violin")
        self.store.cache("u", "active", "timeline", "old", {a: 1})
        self.assertTrue(self.store.search("u", "violin"))
        b, = self.write("2", "Hangzhou", reply("UPDATE", [a]))
        self.assertIsNone(self.store.cached("u", "active", "timeline"))
        self.assertFalse(self.store.search("u", "violin", pieces=True))
        c, = self.write("3", "Beijing", reply("UPDATE", [b]))
        self.assertEqual(self.store.edges("u", "evolution"), [(a, b), (b, c)])
        notes = self.open().store.notes("u")
        self.assertEqual([n["status"] for n in notes], ["outdated", "outdated", "active"])
        self.assertEqual(notes[0]["raw"], "user: Shanghai violin")
        self.assertEqual(notes[0]["outdated_reason"], "newer fact")
        self.assertEqual(self.candidates(), {b: "user: Hangzhou"})

    def candidates(self):
        return json.loads(self.complete.call_args.args[0][1]["content"])["candidates"]

    def test_hybrid_top_k_and_links(self):
        foreign, = self.write("x", "rare", user="other")
        ids = [self.write(str(i), f"item {i}")[0] for i in range(6)]
        self.store.status("u", ids[0], "archived")
        rare, = self.write("r", "rare")
        last, = self.write("7", "rare")
        candidates = self.candidates()
        self.assertEqual(len(candidates), 5)
        self.assertIn(rare, candidates)
        self.assertNotIn(foreign, candidates)
        self.assertNotIn(ids[0], candidates)
        links = self.store.edges("u", "similarity")
        self.assertEqual(sum(a == last for a, _ in links), 3)
        self.assertTrue(all((b, a) in links for a, b in links))

    def test_invalid_output_cannot_overwrite(self):
        a, = self.write("1", "home")
        foreign, = self.write("x", "elsewhere", user="other")
        for i, bad in enumerate(["{", reply("UPDATE", [foreign]), reply("UPDATE", [a, a]),
                                 reply("UPDATE", []), reply(importance=6), reply("INVALID")]):
            with self.assertLogs("evoflex_mem.memory.gate", "WARNING"):
                note, = self.write(str(i+2), "fallback", bad)
            self.assertEqual(self.store.notes("u")[-1]["id"], note)
            self.assertEqual(self.store.notes("u")[-1]["short"], "user: fallback")
        self.assertFalse(self.store.edges("u", "evolution"))
        self.assertEqual(self.store.notes("u")[0]["status"], "active")
        self.assertEqual(self.store.notes("other")[0]["status"], "active")

    def test_atomic_rollback_and_retry(self):
        a, = self.write("1", "city")
        b, = self.write("2", "job")
        self.store.cache("u", "active", "key", "cached", {a: 1, b: 1})
        with self.store.connection(True) as db:
            db.execute("""CREATE TRIGGER fail_edge BEFORE INSERT ON edges
                          WHEN NEW.kind='evolution' AND EXISTS(SELECT 1 FROM edges WHERE kind='evolution')
                          BEGIN SELECT RAISE(ABORT, 'injected'); END""")
        with self.assertRaises(sqlite3.IntegrityError):
            self.write("3", "moved and changed jobs", reply("UPDATE", [a, b]))
        self.assertEqual([n["status"] for n in self.store.notes("u")], ["active", "active"])
        self.assertEqual(self.store.cached("u", "active", "key"), "cached")
        self.assertFalse(self.store.edges("u", "evolution"))
        with self.store.connection(True) as db:
            db.execute("DROP TRIGGER fail_edge")
        c, = self.engine.drain("u")
        self.assertEqual(self.store.edges("u", "evolution"), [(a, c), (b, c)])

    def test_stale_inference_and_transport_failure(self):
        a, = self.write("1", "city")

        def race(messages):
            self.store.status("u", a, "archived")
            return reply("UPDATE", [a])

        self.complete.side_effect = race
        with self.assertRaises(StaleDecision):
            self.write("2", "new city")
        self.complete.side_effect = TimeoutError
        with self.assertRaises(TimeoutError):
            self.engine.drain("u")
        self.assertEqual(len(list(self.store.pending("u"))), 1)
        self.assertFalse(self.store.edges("u", "evolution"))

    def test_ablation_flags(self):
        self.root /= "soft-off"
        self.engine = self.open(soft_updates=False)
        a, = self.write("1", "first")
        self.write("2", "second", reply("UPDATE", [a]))
        self.assertEqual([r["status"] for r in self.engine.store.notes("u")], ["active"]*2)
        self.root /= "gate-off"
        self.engine = self.open(gating=False)
        self.write("1", "first", reply())
        self.write("2", "second")
        self.assertEqual(self.candidates(), {})
