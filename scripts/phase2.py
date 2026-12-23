"""Offline storage smoke test using cached Phase 1 notes and the local MiniLM encoder."""
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT.parent / "Flex-Amem/src")]
os.environ["HF_HUB_OFFLINE"] = "1"

from flexamem.bench.locomo import data
from flexamem.llm import embed, ledger
from flexamem.memory.store import NoteStore
from evoflex_mem.config import MemoryConfig
from evoflex_mem.locomo import evaluation_view
from evoflex_mem.engine import MemoryEngine
from evoflex_mem.memory.offline import locomo_chunks
from evoflex_mem.memory.records import Fields


def main():
    phase1 = ROOT / "artifacts/phase1"
    out = ROOT / "artifacts/phase2"
    ledger.set_ledger(out / "ledger.jsonl")
    data.DATA = Path(os.getenv("LOCOMO_DATA", ROOT.parent / "AgenticMemory/data/locomo10.json"))
    sample = data._raw()[0]
    cid = sample["sample_id"]
    build = json.loads((phase1 / "results.json").read_text())["manifest"]["build_ids"]["flow_noevo"]
    for path in (phase1 / "builds").glob(f"*/flow_noevo/{cid}.json.gz"):
        store, info = NoteStore.load(path)
        if info["build_id"] == build:
            break
    else:
        raise RuntimeError("Missing Phase 1 build")
    units = list(locomo_chunks(sample))
    original = [store.notes[key] for key in store.order]
    assert [u.raw for u in units] == [n.raw for n in original]
    by_raw = {n.raw: n for n in original}

    def writer(chunk):
        n = by_raw[chunk.raw]
        return Fields(short=n.short, keywords=n.keywords, tags=n.tags, desc=n.desc)

    config = MemoryConfig.from_snapshot(out) if (out / "memory-config.json").exists() else MemoryConfig()

    def engine():
        return MemoryEngine(out, writer=writer, config=config)

    first = engine()
    first.offline(cid, units)
    query = evaluation_view(data.load([cid])[0])["questions"][0]["question"]
    vector = embed.embed_one(query)
    before = [first.store.nearest(cid, vector, raw=raw) for raw in (True, False)]
    keywords = first.store.search(cid, query)
    assert all(before) and keywords
    second = engine()
    duplicates = second.offline(cid, units)
    assert not duplicates
    notes = second.store.notes(cid)
    turns = set()
    for row, old in zip(notes, original, strict=True):
        assert row["raw"] == old.raw
        np.testing.assert_allclose(np.frombuffer(row["emb"], np.float32), old.emb, atol=1e-5)
        assert np.isclose(np.linalg.norm(np.frombuffer(row["raw_emb"], np.float32)), 1)
        turns.update(p["source_id"] for p in second.store.pieces(cid, row["id"]))
    assert turns == {t.source_id for u in units for t in u.turns}
    assert before == [second.store.nearest(cid, vector, raw=raw) for raw in (True, False)]
    assert keywords == second.store.search(cid, query)
    result = dict(cid=cid, build=build, notes=len(notes), turns=len(turns),
                  dimensions=len(vector), duplicate_writes=len(duplicates))
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    main()
