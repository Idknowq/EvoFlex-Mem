"""Rebuild conv-26 and run the development evaluation. Resume in the same directory."""
import argparse
from collections import Counter
from dataclasses import asdict
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter

from dotenv import dotenv_values
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT.parent / "Flex-Amem/src")]
os.environ["HF_HUB_OFFLINE"] = "1"

from evoflex_mem.config import MemoryConfig
from evoflex_mem.engine import MemoryEngine
from evoflex_mem.evaluation import evidence_ids
from evoflex_mem.locomo import evaluation_view
from evoflex_mem.memory.lifecycle import SimulatedClock, session_time
from evoflex_mem.memory.offline import locomo_chunks
from evoflex_mem.render.timeline import flex_merge
from evoflex_mem.retrieval.router import deepseek_router
from flexamem.bench.locomo import data, judge, prompts, reader
from flexamem.llm import client, ledger
from flexamem.llm.tokens import count_messages
from phase1 import REV, UPSTREAM
from phase3 import JsonWriter

OUT = ROOT / "artifacts/phase6/conv-26"


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def setup():
    rev = subprocess.check_output(["git", "-C", UPSTREAM, "rev-parse", "HEAD"], text=True).strip()
    if rev != REV or subprocess.call(["git", "-C", UPSTREAM, "diff", "--quiet", "HEAD", "--", "src"]):
        raise RuntimeError(f"Expected clean FlexA-Mem revision {REV}")
    OUT.mkdir(parents=True, exist_ok=True)
    data.DATA = Path(os.getenv("LOCOMO_DATA", ROOT.parent / "AgenticMemory/data/locomo10.json"))
    conv = evaluation_view(data.load()[0])
    chunks = list(locomo_chunks(data._raw()[0]))
    assert conv["cid"] == "conv-26" and len(conv["questions"]) == 152
    assert len(chunks) == 19 and len({t.source_id for c in chunks for t in c.turns}) == 419
    settings = yaml.safe_load((ROOT / "configs/phase5.yaml").read_text())
    cfg = yaml.safe_load((ROOT / "configs/phase1.yaml").read_text())
    policy = MemoryConfig(**settings["retrieval"])
    policy.snapshot(OUT)
    manifest = dict(models=cfg, router=settings["roles"]["router"], dataset=data.SHA256,
                    questions=[q["qid"] for q in conv["questions"]])
    path = OUT / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("Run parameters changed")
    save(path, manifest)
    env = dotenv_values(ROOT / ".env")
    os.environ["DEEPSEEK_API_KEY"] = env["DEEPSEEK_API_KEY"]
    cfg["base_url"] = env["BASE_URL"]
    log = ledger.set_ledger(OUT / "ledger.jsonl")
    writer = JsonWriter(cfg, cache_path=OUT / "writer.sqlite")
    llm = client._LLM = client.LLM(cfg, cache_path=OUT / "llm.sqlite")
    clock = SimulatedClock(session_time(chunks[-1].timestamp))
    engine = MemoryEngine(OUT, config=policy, clock=clock, source_time=session_time,
                          complete=lambda msgs: writer.call("memory", msgs, phase="write",
                                                            cache=True, allow_empty=True),
                          router=deepseek_router(llm.client, settings["roles"]["router"], log, version="intent-v1"),
                          merge=flex_merge(llm, cache=True), merge_namespace="flash-flow-v1")
    return engine, conv, chunks


def build(engine, conv, chunks, *, out=OUT):
    user = conv["cid"]
    store = engine.store
    completed = store.decisions(user)
    assert [r["session"] for r in completed] == [c.session for c in chunks[:len(completed)]]
    with client.forbid_text(conv["guard"]):
        for i, chunk in enumerate(chunks[len(completed):], len(completed)+1):
            store.clock.now = session_time(chunk.timestamp)
            start = perf_counter()
            with ledger.ledger_context(stage="build", session=chunk.session):
                engine.offline(user, [chunk])
            row = store.decisions(user)[-1]
            assert row["session"] == chunk.session
            save(out / "writes" / f"{i}.json", dict(**row, elapsed_s=perf_counter()-start))
            print(i, chunk.session, row["operation"], flush=True)
    engine.maintain(user)
    notes = store.notes(user)
    decisions = store.decisions(user)
    assert len(decisions) == len(chunks)
    assert all(n["created_at"] == session_time(n["stamp"]) for n in notes)
    summary = dict(turns=sum(len(c.turns) for c in chunks), notes=len(notes),
                   operations=Counter(d["operation"] for d in decisions),
                   fallbacks=sum(d["reason"] == "Invalid decision fallback" for d in decisions),
                   importance=Counter(n["importance"] for n in notes),
                   status=Counter(n["status"] for n in notes),
                   pieces=sum(len(store.pieces(user, n["id"])) for n in notes),
                   similarity=len(store.edges(user, "similarity")),
                   evolution=len(store.edges(user, "evolution")))
    save(out / "build.json", summary)
    print(summary, flush=True)


def evaluate(engine, conv, chunks, *, out=OUT):
    user = conv["cid"]
    cap = int(engine.config.budget * 0.95)
    assert cap == 3800
    assert len(engine.store.decisions(user)) == len(chunks)
    assert not any(n["access_count"] for n in engine.store.notes(user))
    source = {t.source_id: t for chunk in chunks for t in chunk.turns}
    with engine.store.connection() as db:
        actual = {r["source_id"]: (r["role"], r["text"]) for r in db.execute("SELECT * FROM messages")}
        assert actual == {key: (t.role, t.text) for key, t in source.items()}
    targets = {}
    for q in conv["questions"]:
        evidence = conv["gold"][q["qid"]]["evidence"]
        targets[q["qid"]] = evidence_ids(evidence, source)

    def answer(q):
        qid = q["qid"]
        path = out / "answers" / f"{qid}.json"
        if path.exists():
            return json.loads(path.read_text())
        with ledger.ledger_context(qid=qid, stage="evaluation", budget=engine.config.budget):
            checkpoint = out / "retrieval" / f"{qid}.json"
            if not checkpoint.exists():
                with engine.independent_question() as isolated:
                    result = isolated.retrieve(user, q["question"], answer_id=qid,
                                               allowance=reader.history_allowance(q, cap),
                                               prompt=lambda text: prompts.reader_prompt(q, text))
                    save(checkpoint, asdict(result))
            result = json.loads(checkpoint.read_text())
            assert result["prompt"] == prompts.reader_prompt(q, result["memory"])
            assert count_messages([dict(role="user", content=result["prompt"])]) == result["prompt_tokens"] <= cap
            start = perf_counter()
            prediction, tokens = reader.read(q, result["memory"], cap)
            read_s = perf_counter() - start
            gold = conv["gold"][qid]["answer"]
            verdict = judge.judge("judge_locomo", q, gold, prediction)
            if not re.search(r"\b(CORRECT|WRONG)\b", verdict["raw"].upper()):
                raise ValueError(f"Missing verdict {qid}")
            shown = list(dict.fromkeys(hit["source_id"] for hit in result["hits"]))
            assert set(shown) <= source.keys()
            row = dict(**q, gold=gold, prediction=prediction, final=judge.final_line(prediction),
                       judge=verdict, f1=judge.f1(prediction, gold, q["category"]),
                       targets=targets[qid], shown=shown, route=result["route"], prompt_tokens=tokens,
                       retrieval_s=result["elapsed_s"], read_s=read_s)
            save(path, row)
            print(qid, result["route"]["mode"], tokens, verdict["label"], flush=True)
            return row

    questions = conv["questions"]
    # Check one full route, reader and judge call before concurrent execution.
    answer(questions[0])
    rows = ledger.pmap(answer, questions, workers=client.get_llm().cfg["max_concurrency"])
    assert not any(n["access_count"] for n in engine.store.notes(user))
    assert len({r["qid"] for r in rows}) == len(rows) == len(questions)
    save(out / "results.json", rows)
    print("Scored", len(rows), "correct", sum(r["judge"]["label"] for r in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-only", action="store_true")
    args = parser.parse_args()
    engine, conv, chunks = setup()
    build(engine, conv, chunks)
    if not args.build_only:
        evaluate(engine, conv, chunks)
