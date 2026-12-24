"""Check routing with labeled inputs, then retrieve on the isolated LoCoMo fixture."""
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
import argparse

import openai
from dotenv import dotenv_values
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT.parent / "Flex-Amem/src")]
os.environ["HF_HUB_OFFLINE"] = "1"
from evoflex_mem.locomo import evaluation_view
from evoflex_mem.config import MemoryConfig
from evoflex_mem.memory.records import Turn
from evoflex_mem.retrieval.router import Router, deepseek_router
from flexamem.llm import ledger

OUT = ROOT / "artifacts/phase5"
CFG = yaml.safe_load((ROOT / "configs/phase5.yaml").read_text())


def router_for(out):
    env = dotenv_values(ROOT / ".env")
    client = openai.OpenAI(api_key=env["DEEPSEEK_API_KEY"], base_url=env["BASE_URL"])
    return deepseek_router(client, CFG["roles"]["router"], ledger.set_ledger(out / "ledger.jsonl"),
                           version="intent-v1")


def labeled(out, router):
    cases = json.loads((ROOT / "configs/intent_cases.json").read_text())
    results = []
    for i, (label, query, context) in enumerate(cases):
        recent = [Turn(str(j), "user", t) for j, t in enumerate(context)]
        with ledger.ledger_context(case=i):
            route = router.classify(MemoryConfig(), query, recent)
        print(i, label, route.intent, route.fallback, flush=True)
        results.append(dict(expected=label, **asdict(route)))
    (out / "labeled.json").write_text(json.dumps(results, indent=2))
    return results


def restore_links(engine, user):
    """The Phase 2 import stored raw notes. Restore the corresponding upstream similarity graph."""
    import gzip
    build = json.loads((ROOT / "artifacts/phase2/summary.json").read_text())["build"]
    for path in (ROOT / "artifacts/phase1/builds").glob(f"*/flow_noevo/{user}.json.gz"):
        with gzip.open(path) as f:
            data = json.load(f)
        if data["extra"]["build_id"] == build:
            break
    else:
        raise FileNotFoundError("Missing corresponding Phase 1 graph")
    ids = {}
    for old, new in zip(data["notes"], engine.store.notes(user), strict=True):
        assert old["raw"] == new["raw"]
        ids[old["uid"]] = new["id"]
    with engine.store.connection(True) as db:
        db.executemany("INSERT OR IGNORE INTO edges VALUES(?,?,?,'similarity')",
                       [(user, ids[n["uid"]], ids[dst]) for n in data["notes"] for dst in n["links"]])


def locomo(out, router, settings):
    from tempfile import TemporaryDirectory
    from phase4 import copy_fixture, reject_write
    from evoflex_mem.engine import MemoryEngine
    from evoflex_mem.memory.lifecycle import SimulatedClock
    from flexamem.bench.locomo import data, reader, prompts
    from flexamem.llm.tokens import count_messages

    data.DATA = Path(os.getenv("LOCOMO_DATA", ROOT.parent / "AgenticMemory/data/locomo10.json"))
    conv = evaluation_view(data.load()[0])
    user = conv["cid"]
    qids = json.loads((ROOT / "artifacts/phase1/results.json").read_text())["manifest"]["questions"]
    config = MemoryConfig(**settings)
    cap = int(config.budget * 0.95)
    results = []
    with TemporaryDirectory() as tmp:
        db = Path(tmp) / "eval.sqlite"
        clock = SimulatedClock(copy_fixture(ROOT / "artifacts/phase2/memory.sqlite", db, user))
        engine = MemoryEngine(out, writer=reject_write, database=db, clock=clock, router=router, config=config)
        restore_links(engine, user)
        for q in conv["questions"]:
            qid = q["qid"]
            if qid not in qids:
                continue
            with ledger.ledger_context(qid=qid), engine.independent_question() as isolated:
                result = isolated.retrieve(user, q["question"], answer_id=qid,
                                           allowance=reader.history_allowance(q, cap),
                                           prompt=lambda text: prompts.reader_prompt(q, text))
            assert count_messages([dict(role="user", content=result.prompt)]) == result.prompt_tokens <= cap
            targets = set(conv["gold"][qid]["evidence"])
            recovered = sorted(targets.intersection(h.source_id for h in result.hits))
            results.append(dict(qid=qid, recovered=recovered, **asdict(result)))
            print(qid, result.route.mode, result.prompt_tokens, recovered, flush=True)
            (out / "retrieval.json").write_text(json.dumps(results, indent=2))
    assert len(results) == len(qids)
    return results


def report(out, labeled_rows, rows):
    routes = [r["route"] for r in rows]
    summary = dict(
        labeled=len(labeled_rows),
        correct=sum(r["intent"] == r["expected"] for r in labeled_rows),
        labeled_fallbacks=sum(bool(r["fallback"]) for r in labeled_rows),
        locomo=len(rows), locomo_fallbacks=sum(bool(r["fallback"]) for r in routes),
        evidence_hits=sum(bool(r["recovered"]) for r in rows),
        max_reader_input=max(r["prompt_tokens"] for r in rows),
        router_input=sum(r["prompt_tokens"] for r in routes),
        router_output=sum(r["completion_tokens"] for r in routes),
        reader_input=sum(r["prompt_tokens"] for r in rows),
        total_input=sum(r["prompt_tokens"] + r["route"]["prompt_tokens"] for r in rows),
        mean_router_s=sum(r["latency_s"] for r in routes)/len(rows),
        mean_retrieval_including_router_s=sum(r["elapsed_s"] for r in rows)/len(rows))
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


def sweep(directory):
    """Compare thresholds with fixed intent predictions and no new model calls."""
    original = json.loads((directory / "retrieval.json").read_text())
    predictions = {r["qid"]: r["route"] for r in original}

    def replay(messages):
        route = predictions[ledger.current_context()["qid"]]
        if route["fallback"]:
            raise ValueError("Cannot calibrate from failed classifications")
        return json.dumps(dict(intent=route["intent"], reason=route["reason"])), 0, 0

    # Preserve prior sweeps when replaying a run with the new policy.
    directory = directory / f"sweep-v{MemoryConfig().version}"
    results = []
    for cosine, bm25 in [(0.25, 1.0), (0.25, 3.0), (0.25, 5.0), (0.45, 1.0),
                         (0.35, 3.0), (0.45, 5.0), (0.5, 7.0)]:
        out = directory / f"sweep-{cosine}-{bm25}"
        ledger.set_ledger(out / "ledger.jsonl")
        settings = dict(CFG["retrieval"], min_cosine=cosine, min_bm25=bm25)
        rows = locomo(out, Router(replay, "offline", version="intent-v1"), settings)
        results.append(dict(cosine=cosine, bm25=bm25,
                            hits=sum(bool(r["recovered"]) for r in rows),
                            recovered=sum(len(r["recovered"]) for r in rows),
                            mean_input=sum(r["prompt_tokens"] for r in rows)/len(rows),
                            mean_scope=sum(len(r["timeline_ids"]) for r in rows)/len(rows)))
    (directory / "sweep.json").write_text(json.dumps(results, indent=2) + "\n")
    print(results)


if __name__ == "__main__":
    from uuid import uuid4
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep", type=Path, help="Reuse a completed run directory offline")
    args = parser.parse_args()
    if args.sweep:
        sweep(args.sweep)
    else:
        directory = OUT / uuid4().hex[:12]
        print(directory, flush=True)
        classifier = router_for(directory)
        report(directory, labeled(directory, classifier), locomo(directory, classifier, CFG["retrieval"]))
