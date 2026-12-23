from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from evoflex_mem.config import MemoryConfig
from evoflex_mem.engine import MemoryEngine
from evoflex_mem.memory.lifecycle import DAY, SimulatedClock, activity, effective_half_life, session_time
from evoflex_mem.memory.records import Chunk, Turn, Fields


def fixed_merge(records):
    return "merge " + sha256(records.encode()).hexdigest()[:10]


def chunk(i, stamp=""):
    return Chunk("s" + str(i), (Turn(str(i), "user", "record " + str(i)),), stamp)


class MaintenanceTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.clock = SimulatedClock(0)
        self.engine = self.open()
        self.store = self.engine.store

    def open(self, name="demo", **config):
        return MemoryEngine(self.path / name, clock=self.clock, source_time=session_time,
                            writer=lambda c: Fields(short=c.raw, importance=5 if "VIP" in c.raw else 1),
                            encode=lambda _: [1, 0], merge=fixed_merge, merge_namespace="fixed-v1",
                            config=MemoryConfig(half_life_days=7, archive_threshold=0.1, **config))

    def test_effective_half_lives(self):
        cfg = MemoryConfig()
        for i, expected in enumerate([15, 30 / 2**0.5, 30, 30 * 2**0.5, 60], 1):
            self.assertAlmostEqual(effective_half_life(i, cfg), expected)
            note = dict(importance=i, created_at=0, last_access_time=None, access_count=0)
            self.assertAlmostEqual(activity(note, expected * DAY, cfg), i / 10)
            for fixed in (MemoryConfig(adaptive_decay=False), MemoryConfig(importance_sensitivity=0)):
                self.assertEqual(activity(note, 30 * DAY, fixed), i / 10)
        for invalid in (-1, float("nan"), 1000):
            with self.assertRaises(ValueError):
                MemoryConfig(importance_sensitivity=invalid)

    def test_decay_ablation(self):
        # After six days with a seven-day base, only combined decay archives the weak note.
        for label, options, expected in [
            ("fixed", dict(adaptive_decay=False), (True, True)),
            ("rate", dict(initial_importance_weighting=False), (True, True)),
            ("combined", {}, (False, True)),
            ("disabled", dict(decay=False), (True, True)),
        ]:
            engine = self.open(label, **options)
            with self.subTest(label=label):
                self.clock.now = 0
                engine.offline("u", [chunk(1), chunk("VIP")])
                notes = engine.store.notes("u")
                if label == "rate":
                    self.assertEqual([activity(n, 0, engine.config) for n in notes], [0.6, 0.6])
                    self.assertLess(activity(notes[0], DAY, engine.config),
                                    activity(notes[1], DAY, engine.config))
                self.clock.advance(6)
                engine.maintain("u")
                self.assertEqual(tuple(n["status"] == "active" for n in engine.store.notes("u")), expected)

    def test_boundary_and_retention(self):
        weak, strong, old = self.engine.offline("u", [chunk(1), chunk("VIP"), chunk(3)])
        self.store.status("u", old, "outdated", "changed")
        self.clock.advance(3.5)
        self.assertEqual(self.engine.maintain("u"), [])
        self.assertEqual(activity(self.store.notes("u")[0], self.clock(), self.engine.config), 0.1)
        self.clock.advance(1)
        self.assertEqual(self.engine.maintain("u"), [weak])
        self.assertTrue(self.store.pieces("u", weak))
        self.assertEqual(self.engine.timeline("u", 300).note_ids, (strong,))
        self.assertEqual(self.engine.timeline("u", 300, history=True).note_ids, (strong, old))
        self.assertEqual(self.store.nearest("u", [1, 0]), [(strong, 1)])
        self.assertEqual(self.store.notes("u")[2]["outdated_reason"], "changed")

    def test_detail_counts_and_days(self):
        a, b, c = self.engine.offline("u", [chunk("VIP1"), chunk("VIP2"), chunk("VIP3")])
        self.clock.advance(7)
        self.store.search("u", "record")
        self.engine.timeline("u", 500)
        self.assertTrue(all(n["access_count"] == 0 for n in self.store.notes("u")))
        self.assertEqual(self.store.record_details("u", "a1", [a, a, b]), [a, b])
        self.assertFalse(self.open().store.record_details("u", "a1", [a]))
        self.assertFalse(self.store.record_details("other", "a1", [c]))
        self.store.record_details("u", "a2", [a])
        scores = [activity(n, self.clock(), self.engine.config) for n in self.store.notes("u")]
        self.assertGreater(scores[0], scores[1])
        self.assertGreater(scores[1], scores[2])
        self.clock.advance(40)
        self.assertEqual(self.clock(), 47 * DAY)
        self.assertEqual(self.engine.maintain("u"), [c])
        self.assertEqual(self.store.notes("u")[0]["access_count"], 2)
        self.assertFalse(self.store.record_details("u", "a3", [c]))

    def test_decay_off_and_question_isolation(self):
        engine = self.open("off", decay=False)
        note, = engine.offline("u", [chunk(1)])
        self.clock.advance(30)
        self.assertFalse(engine.maintain("u"))
        for _ in range(2):
            with engine.independent_question() as q:
                self.assertEqual(q.store.notes("u")[0]["access_count"], 0)
                self.assertEqual(q.store.record_details("u", "same", [note]), [note])
                q.store.status("u", note, "archived")
        self.assertEqual(engine.store.notes("u")[0]["status"], "active")

    def test_hierarchical_cache_invalidation(self):
        ids = self.engine.offline("u", [chunk(i) for i in range(12)])
        def build(**kw):
            return self.engine.timeline("u", 11, **kw)
        first = build()
        self.assertEqual(first.merges, 4)
        self.assertEqual(build().hits, 4)
        self.assertEqual(build(history=True).hits, 0)
        for change in (lambda: self.engine.edit("u", ids[0], 1, chunk(0), Fields(short="edited")),
                       lambda: self.store.status("u", ids[1], "outdated"),
                       lambda: self.store.delete("u", ids[2])):
            change()
            result = build()
            self.assertEqual(result.hits, 2)
            self.assertEqual(result.text, build(cache=False).text)
            self.assertEqual(result.note_ids, build(cache=False).note_ids)
            self.assertLessEqual(result.tokens, 11)
            self.assertEqual(build(history=True).text, build(history=True, cache=False).text)
        self.assertEqual(self.open().timeline("u", 11).text, result.text)
        self.assertEqual(build().merges, 0)

    def test_decay_invalidates_cache(self):
        a, b, c = self.engine.offline("u", [chunk(1), chunk("VIP1"), chunk("VIP2")])
        self.engine.timeline("u", 15)
        self.clock.advance(8)
        result = self.engine.timeline("u", 15)
        self.assertEqual(result.note_ids, (b, c))
        self.assertEqual(result.merges, 1)
        self.assertEqual(result.text, self.engine.timeline("u", 15, cache=False).text)
        self.assertFalse(self.store.search("u", "1"))

    def test_source_dates_and_budget(self):
        self.clock.now = session_time("7:55 pm on 9 June, 2023")
        late, early = self.engine.offline("u", [chunk(1, "7:55 pm on 9 June, 2023"),
                                              chunk(2, "7:55 pm on 8 June, 2023")])
        self.assertEqual(self.engine.timeline("u", 300).note_ids, (early, late))
        for limit in (0, 1, 2, 5, 50):
            self.assertLessEqual(self.engine.timeline("u", limit).tokens, limit)
        with self.assertRaises(ValueError):
            self.clock.advance(-1)

    def test_concurrent_change_prevents_stale_render(self):
        from evoflex_mem.storage.store import StaleDecision
        ids = self.engine.offline("u", [chunk(i) for i in range(5)])

        def change_during_merge(records):
            self.store.status("u", ids[-1], "outdated")
            return fixed_merge(records)

        self.engine.merge = change_during_merge
        with self.assertRaises(StaleDecision):
            self.engine.timeline("u", 40)
        self.engine.merge = fixed_merge
        self.assertNotIn(ids[-1], self.engine.timeline("u", 40).note_ids)

    def test_isolated_simulated_clock(self):
        self.engine.offline("u", [chunk(1)])
        with self.engine.independent_question() as q:
            q.store.clock.advance(30)
            self.assertEqual(len(q.maintain("u")), 1)
        self.assertEqual(self.clock(), 0)
        self.assertEqual(len(self.engine.timeline("u", 500).note_ids), 1)
