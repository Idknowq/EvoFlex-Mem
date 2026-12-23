"""Offline LoCoMo lifecycle check. Never mutate the Phase 2 source database."""
import json
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evoflex_mem.config import MemoryConfig
from evoflex_mem.engine import MemoryEngine
from evoflex_mem.memory.lifecycle import DAY, SimulatedClock, session_time
from evoflex_mem.storage.schema import migrate


def copy_fixture(source, target, user):
    with sqlite3.connect(source.as_uri() + "?mode=ro", uri=True) as original, sqlite3.connect(target) as db:
        original.backup(db)
        migrate(db)
        # Phase 2 recorded wall-clock ingestion time. Rebase only this scratch copy.
        rows = db.execute("SELECT b.id,s.stamp FROM batches b JOIN sessions s USING(user,session) "
                          "WHERE b.user=? AND b.done=1", (user,)).fetchall()
        stamps = [(session_time(stamp), user, note) for note, stamp in rows]
        db.executemany("UPDATE notes SET created_at=? WHERE user=? AND id=?", stamps)
        db.executemany("UPDATE batches SET event_time=? WHERE user=? AND id=?", stamps)
        db.execute("DELETE FROM timeline WHERE user=?", (user,))
        db.execute("DELETE FROM dependencies WHERE user=?", (user,))
    return max(t for t, _, _ in stamps)


def main():
    source = ROOT / "artifacts/phase2/memory.sqlite"
    out = ROOT / "artifacts/phase4"
    user = "conv-26"
    # Keep the original conservative cache regression fixture reproducible.
    config = (MemoryConfig.from_snapshot(out) if (out / "memory-config.json").exists()
              else MemoryConfig(adaptive_decay=False, half_life_days=365.0, archive_threshold=0.05))
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "fixture.sqlite"
        start = copy_fixture(source, path, user)
        clock = SimulatedClock(start)
        engine = MemoryEngine(out, writer=reject_write, database=path, clock=clock,
                              source_time=session_time, config=config)
        budget = 1000
        first = engine.timeline(user, budget)
        warm = engine.timeline(user, budget)
        assert first.merges and warm.hits == first.merges and warm.merges == 0
        assert first.text == warm.text
        assert len(first.note_ids) == 19
        cases = []
        for days in (0, 7, 30):
            with engine.independent_question(clock=SimulatedClock(start + days * DAY)) as q:
                assert not any(n["access_count"] for n in q.store.notes(user))
                result = q.timeline(user, budget)
                assert result.text == q.timeline(user, budget, cache=False).text
                q.store.record_details(user, "answer", result.note_ids[:1])
                cases.append(dict(days=days, active=len(result.note_ids), tokens=result.tokens))
        with engine.independent_question() as q:
            q.store.status(user, first.note_ids[0], "outdated", "synthetic state change")
            changed = q.timeline(user, budget)
            clean = q.timeline(user, budget, cache=False)
            assert first.note_ids[0] not in changed.note_ids
            assert changed.text == clean.text and changed.note_ids == clean.note_ids
            assert changed.hits and changed.merges
        report = dict(user=user, evaluation_time=start, summary_mode=engine.merge_namespace,
                      cold_merges=first.merges, warm_hits=warm.hits, after_change_merges=changed.merges,
                      after_change_hits=changed.hits, clean_equals_incremental=True, cases=cases)
        (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
        print(report)


def reject_write(_):
    raise AssertionError("The evaluation fixture is read-only")


if __name__ == "__main__":
    main()
