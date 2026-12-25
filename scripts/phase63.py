"""Paired development baseline QA. Reuse the frozen Phase 1 memory and merge cache."""
import argparse
import json
import os
import re
import sqlite3
import subprocess
from pathlib import Path
from time import perf_counter

from dotenv import dotenv_values
import yaml

from phase6 import OUT as EVO, ROOT, REV, UPSTREAM, count_messages, save
from phase1 import (OUT as FIRST, Flash, FreshRun, MODES, BUDGET, client, data, ledger,
                    runner, evidence, reader, judge, prompts, evaluation_view)
from evoflex_mem.evaluation import evidence_ids, metrics

OUT = EVO / "baselines"
NAMES = dict(zip(MODES, ("unit", "piece"), strict=True))


def prepare():
    rev = subprocess.check_output(["git", "-C", UPSTREAM, "rev-parse", "HEAD"], text=True).strip()
    if rev != REV or subprocess.call(["git", "-C", UPSTREAM, "diff", "--quiet", "HEAD", "--", "src"]):
        raise RuntimeError(f"Expected clean upstream revision {REV}")
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((ROOT / "configs/phase1.yaml").read_text())
    original = json.loads((FIRST / "results.json").read_text())
    evo = json.loads((EVO / "manifest.json").read_text())
    data.DATA = Path(os.getenv("LOCOMO_DATA", ROOT.parent / "AgenticMemory/data/locomo10.json"))
    conv = evaluation_view(data.load()[0])
    qids = [q["qid"] for q in conv["questions"]]
    assert conv["cid"] == "conv-26" and len(set(qids)) == 152 and qids == evo["questions"]
    assert cfg == evo["models"] == original["manifest"]["model_config"]
    assert data.SHA256 == evo["dataset"] == original["manifest"]["data_sha256"]
    assert BUDGET == json.loads((EVO / "memory-config.json").read_text())["budget"] == 4000
    cap = int(BUDGET * runner.RESERVE)
    assert cap == 3800
    ledger.set_ledger(OUT / "render-ledger.jsonl")
    cache = OUT / "render.sqlite"
    if not cache.exists():
        with sqlite3.connect((FIRST / "llm.sqlite").as_uri()+"?mode=ro", uri=True) as src, sqlite3.connect(cache) as dst:
            src.backup(dst)
    os.environ["DEEPSEEK_API_KEY"] = "offline"
    client._LLM = Flash(dict(cfg, base_url="http://localhost:1"), cache_path=cache)
    client._LLM.replay = True
    p = runner.prepare(conv, MODES, [BUDGET], FreshRun(), "phase63",
                       FIRST / "builds" / runner.locomo_build_version())
    assert not p.failed and p.build_ids == original["manifest"]["build_ids"]
    sessions = data._raw()[0]["conversation"]
    source = {t["dia_id"] for k, v in sessions.items() if k.startswith("session_") and isinstance(v, list) for t in v}
    smoke = {(r["method"], r["qid"]): r for r in original["rows"]}
    jobs = []
    for q, method, budget in p.todo:
        qid = q["qid"]
        start = perf_counter()
        history, _ = runner._render(p, q, method, cap, "phase63", budget, "render")
        render_s = perf_counter() - start
        prompt = prompts.reader_prompt(q, history)
        n = count_messages([dict(role="user", content=prompt)])
        assert n <= cap
        shown = list(dict.fromkeys(evidence(history, sessions)))
        if (method, qid) in smoke:
            assert prompt == smoke[method, qid]["prompt"]
        gold = conv["gold"][qid]
        jobs.append((q, method, history, dict(**q, method=method, prompt=prompt, prompt_tokens=n,
                     render_s=render_s, gold=gold["answer"], shown=shown,
                     targets=evidence_ids(gold["evidence"], source))))
    assert len(jobs) == 304
    print("Prepared", len(jobs), "max input", max(j[-1]["prompt_tokens"] for j in jobs), flush=True)
    save(OUT / "manifest.json", {**original["manifest"], "questions": qids})
    return cfg, jobs, cap


def run(offline):
    cfg, jobs, cap = prepare()
    if offline:
        return
    score(cfg, jobs, cap, OUT, 152)


def score(cfg, jobs, cap, out, expected, limit=None):
    ledger.set_ledger(out / "ledger.jsonl")
    env = dotenv_values(ROOT / ".env")
    os.environ["DEEPSEEK_API_KEY"] = env["DEEPSEEK_API_KEY"]
    client._LLM = client.LLM(dict(cfg, base_url=env["BASE_URL"]), cache_path=out / "qa.sqlite")
    if limit is not None:
        client._LLM._sem = limit

    def answer(job):
        q, method, history, row = job
        qid = q["qid"]
        path = out / NAMES[method] / f"{qid}.json"
        if path.exists():
            cached = json.loads(path.read_text())
            assert all(cached[k] == v for k, v in row.items() if k != "render_s")
            return cached
        with ledger.ledger_context(qid=qid, method=method, budget=BUDGET):
            start = perf_counter()
            prediction, tokens = reader.read(q, history, cap)
            assert tokens == row["prompt_tokens"]
            read_s = perf_counter() - start
            verdict = judge.judge("judge_locomo", q, row["gold"], prediction)
            if not re.search(r"\b(CORRECT|WRONG)\b", verdict["raw"].upper()):
                raise ValueError(f"Invalid verdict {qid}")
            row.update(prediction=prediction, final=judge.final_line(prediction), judge=verdict,
                       f1=judge.f1(prediction, row["gold"], q["category"]), read_s=read_s)
            save(path, row)
            print(qid, NAMES[method], tokens, verdict["label"], flush=True)
            return row

    rows = ledger.pmap(answer, jobs, workers=cfg["max_concurrency"])
    for method, name in NAMES.items():
        group = [r for r in rows if r["method"] == method]
        assert len(group) == expected
        save(out / f"{name}.json", group)
        print(name, metrics(group))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true", help="Verify renders without any API calls")
    run(parser.parse_args().preflight)
