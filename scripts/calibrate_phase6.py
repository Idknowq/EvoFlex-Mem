"""Offline retrieval sensitivity on conv-26. Reuse saved intents and exact cached merges."""
from functools import lru_cache
import json
import os
from pathlib import Path
import sqlite3
from statistics import mean
from tempfile import TemporaryDirectory

from phase6 import (OUT, MemoryConfig, MemoryEngine, SimulatedClock, flex_merge, ledger, prompts,
                    reader, save, session_time)
from phase1 import Flash
from evoflex_mem.retrieval.router import Router
from evoflex_mem.retrieval.ranking import rank

DEST = OUT / "calibration"
SWEEP = dict(retrieval_rrf_k=[10, 30, 100], seed_count=[3, 10], link_discount=[0.3, 0.7],
             min_cosine=[0.2, 0.3, 0.35], min_bm25=[0.5, 1.5, 2], timeline_share=[0, 0.2, 0.4],
             mode=["piece", "fusion"])


def scores(rows):
    labeled = [r for r in rows if r["total"]]
    return dict(n=len(rows), hits=sum(r["matched"] > 0 for r in labeled),
                complete=sum(r["matched"] == r["total"] for r in labeled),
                recall=mean(r["matched"]/r["total"] for r in labeled),
                mean_input=mean(r["tokens"] for r in rows))


def main():
    rows = json.loads((OUT / "results.json").read_text())
    assert len(rows) == 152 and all(r["cid"] == "conv-26" and not r["route"]["fallback"] for r in rows)
    base = MemoryConfig.from_snapshot(OUT)
    cfg = json.loads((OUT / "manifest.json").read_text())["models"]
    os.environ["DEEPSEEK_API_KEY"] = "offline"
    summary = {}
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        ledger.set_ledger(root / "offline.jsonl")
        for name in ["llm.sqlite", "memory.sqlite"]:
            with sqlite3.connect((OUT/name).as_uri()+"?mode=ro", uri=True) as src, sqlite3.connect(root/name) as dst:
                src.backup(dst)
        llm = Flash(dict(cfg, base_url="http://localhost:1"), cache_path=root/"llm.sqlite")
        llm.replay = True
        routes = {r["question"]: r["route"] for r in rows}
        def replay(messages):
            route = routes[json.loads(messages[-1]["content"])["query"]]
            return json.dumps(dict(intent=route["intent"], reason=route["reason"])), 0, 0

        engine = MemoryEngine(root, config=base, clock=SimulatedClock(session_time(rows[0]["question_date"])),
                              writer=lambda chunk: None, router=Router(replay, "offline", version="intent-v1"),
                              merge=flex_merge(llm, cache=True), merge_namespace="flash-flow-v1")
        engine.encode = lru_cache(maxsize=152)(engine.encode)
        user = rows[0]["cid"]
        assert not engine.maintain(user)
        def evaluate(row, reference):
            q = row["question"]
            result = engine.retrieve(user, q, allowance=reader.history_allowance(row, 3800),
                                     prompt=lambda text: prompts.reader_prompt(row, text))
            targets = set(row["targets"])
            shown = {hit.source_id for hit in result.hits}
            if reference:
                old = json.loads((OUT / "retrieval" / (row["qid"] + ".json")).read_text())
                assert old["prompt"] == result.prompt and set(row["shown"]) == shown
            index = engine.store.retrieval_index(user, history=result.route.mode == "history")
            candidates, _, _ = rank(index, result.route.mode, q, engine.encode, engine.config,
                                    lambda kind: engine.store.edges(user, kind))
            ranked = {h.source_id for h in candidates}
            return dict(qid=row["qid"], category=row["category"], total=len(targets),
                        matched=len(targets & shown), tokens=result.prompt_tokens,
                        absent=sorted(targets-ranked), excluded=sorted((targets & ranked)-shown))

        for change in [{}, *[{key: v} for key, values in SWEEP.items() for v in values]]:
            name = next((f"{k}={v}" for k, v in change.items()), "reference")
            engine.config = MemoryConfig(**{**base.model_dump(), **change})
            checks, missing = [], []
            for row in rows:
                try:
                    checks.append(evaluate(row, not change))
                except RuntimeError as exc:
                    if not change or "Replay cache miss" not in str(exc):
                        raise
                    missing.append(row["qid"])
            save(DEST / f"{name}.json", dict(rows=checks, missing=missing))
            # Never compare mismatched subsets when a new timeline summary would be required.
            summary[name] = (dict(missing=len(missing)) if missing else
                             dict(overall=scores(checks), multi=scores([r for r in checks if r["category"] == 1])))
            print(name, summary[name], flush=True)
            save(DEST / "summary.json", summary)


if __name__ == "__main__":
    main()
