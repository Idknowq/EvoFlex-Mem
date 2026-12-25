"""Run paired upstream Unit and Piece Recovery on the frozen held-out split."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
import os
import subprocess
from time import perf_counter

import yaml
from dotenv import dotenv_values
from heldout import DEST, PROFILE, SPLIT, inputs
from phase6 import REV, ROOT, UPSTREAM, client, count_messages, data, evidence_ids, ledger, prompts, save
from phase1 import BUDGET, MODES, Flash, FreshRun, evidence, runner
from phase63 import score

OUT = DEST / "baselines"
CAP = int(BUDGET * runner.RESERVE)


def check(cid):
    cfg = yaml.safe_load(PROFILE.read_text())
    assert cfg["models"] == yaml.safe_load((ROOT / "configs/phase1.yaml").read_text())
    assert cfg["memory"]["budget"] == BUDGET == 4000 and CAP == 3800
    conv, chunks, invalid = inputs(cid)
    src = {t.source_id for c in chunks for t in c.turns}
    prior = json.loads((DEST / cid / "manifest.json").read_text())
    assert prior["profile"] == cfg and prior["invalid_evidence"] == invalid
    assert prior["dataset"] == data.SHA256 and prior["upstream"] == REV
    rows = json.loads((DEST / cid / "results.json").read_text())
    for q, row in zip(conv["questions"], rows, strict=True):
        gold = conv["gold"][q["qid"]]
        assert all(row[k] == v for k, v in q.items())
        assert row["gold"] == gold["answer"] and row["targets"] == evidence_ids(gold["evidence"], src)
    return conv, cfg["models"], src


def init(limit):
    global shared
    shared = limit


def run(cid):
    conv, cfg, src = check(cid)
    out = OUT / cid
    out.mkdir(parents=True, exist_ok=True)
    env = dotenv_values(ROOT / ".env")
    os.environ["DEEPSEEK_API_KEY"] = env["DEEPSEEK_API_KEY"]
    ledger.set_ledger(out / "build-render.jsonl")
    client._LLM = Flash(dict(cfg, base_url=env["BASE_URL"]), cache_path=out / "llm.sqlite")
    client._LLM.replay = False
    client._LLM._sem = shared
    sessions = next(x["conversation"] for x in data._raw() if x["sample_id"] == cid)
    version = runner.locomo_build_version()
    manifest = dict(cid=cid, models=cfg, dataset=data.SHA256, upstream=REV, methods=list(MODES),
                    budget=BUDGET, cap=CAP, version=version, questions=[q["qid"] for q in conv["questions"]])
    path = out / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("Mismatched baseline checkpoint")
    save(path, manifest)
    start = perf_counter()
    p = runner.prepare(conv, MODES, [BUDGET], FreshRun(), "heldout", out / "builds" / version)
    if p.failed:
        raise RuntimeError(p.failed)
    if not (out / "build.json").exists():
        save(out / "build.json", dict(ids=p.build_ids, units=len(p.units), seconds=perf_counter()-start))
    assert json.loads((out / "build.json").read_text())["ids"] == p.build_ids
    print(cid, "built", len(p.units), flush=True)
    jobs = []
    for q, method, budget in p.todo:
        qid = q["qid"]
        start = perf_counter()
        history, _ = runner._render(p, q, method, CAP, "heldout", budget, "render")
        elapsed = perf_counter() - start
        prompt = prompts.reader_prompt(q, history)
        n = count_messages([dict(role="user", content=prompt)])
        assert n <= CAP
        shown = list(dict.fromkeys(evidence(history, sessions)))
        assert set(shown) <= src
        gold = conv["gold"][qid]
        row = dict(**q, method=method, prompt=prompt, prompt_tokens=n, render_s=elapsed,
                   gold=gold["answer"], shown=shown, targets=evidence_ids(gold["evidence"], src))
        jobs.append((q, method, history, row))
    assert len(jobs) == 2 * SPLIT[cid][2]
    print(cid, "rendered", len(jobs), flush=True)
    score(cfg, jobs, CAP, out, SPLIT[cid][2], shared)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--cid", choices=SPLIT, action="append")
    args = parser.parse_args()
    ids = list(dict.fromkeys(args.cid or SPLIT))
    assert subprocess.check_output(["git", "-C", UPSTREAM, "rev-parse", "HEAD"], text=True).strip() == REV
    subprocess.run(["git", "-C", UPSTREAM, "diff", "--quiet", "HEAD", "--", "src"], check=True)
    for cid in ids:
        conv, cfg, src = check(cid)
        print(cid, len(src), len(conv["questions"]), flush=True)
    if not args.preflight:
        ctx = multiprocessing.get_context("spawn")
        limit = ctx.BoundedSemaphore(cfg["max_concurrency"])
        with ProcessPoolExecutor(len(ids), mp_context=ctx, initializer=init, initargs=(limit,)) as pool:
            futures = {pool.submit(run, cid): cid for cid in ids}
            for future in as_completed(futures):
                future.result()
                print("Completed", futures[future], flush=True)
