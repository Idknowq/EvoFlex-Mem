"""Frozen EvoFlex-Mem LoCoMo holdout. Run one chronological build per process."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import multiprocessing
import os
from pathlib import Path
import subprocess
from traceback import print_exc

import yaml
from dotenv import dotenv_values

from phase6 import (ROOT, UPSTREAM, REV, JsonWriter, MemoryConfig, MemoryEngine, SimulatedClock,
                    build, client, data, deepseek_router, evaluate, evaluation_view, evidence_ids,
                    flex_merge, ledger, locomo_chunks, save, session_time)
from evoflex_mem.retrieval.router import PROMPTS

SPLIT = {"conv-30": (19, 369, 81), "conv-41": (32, 663, 152),
         "conv-42": (29, 629, 199), "conv-43": (29, 680, 178)}
DEST = ROOT / "artifacts/heldout"
PROFILE = ROOT / "configs/phase6_frozen.yaml"


def inputs(cid):
    data.DATA = Path(os.getenv("LOCOMO_DATA", ROOT.parent / "AgenticMemory/data/locomo10.json"))
    conv = evaluation_view(data.load([cid])[0])
    raw = next(r for r in data._raw() if r["sample_id"] == cid)
    chunks = list(locomo_chunks(raw))
    ids = {t.source_id for chunk in chunks for t in chunk.turns}
    times = [session_time(c.timestamp) for c in chunks]
    assert times == sorted(times)
    assert (len(chunks), len(ids), len(conv["questions"])) == SPLIT[cid]
    assert len(ids) == sum(len(c.turns) for c in chunks)
    # Preserve the raw dataset and answers. Exclude incomplete evidence sets as a whole.
    invalid = {}
    for qid, gold in conv["gold"].items():
        try:
            evidence_ids(gold["evidence"], ids)
        except ValueError as exc:
            invalid[qid] = dict(raw=gold["evidence"], error=str(exc))
            gold["evidence"] = []
    return conv, chunks, invalid


def init_worker(limit):
    global shared_limit
    shared_limit = limit


def worker(cid):
    import json
    out = DEST / cid
    out.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(PROFILE.read_text())
    policy = MemoryConfig(**cfg["memory"])
    policy.snapshot(out)
    version = cfg["router_version"]
    assert sha256(PROMPTS[version].encode()).hexdigest() == cfg["router_prompt_sha256"]
    assert policy.budget == 4000 and cid != cfg["development_id"]
    conv, chunks, invalid = inputs(cid)
    manifest = dict(profile=cfg, dataset=data.SHA256, upstream=REV, cid=cid,
                    questions=[q["qid"] for q in conv["questions"]], invalid_evidence=invalid)
    path = out / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("Run inputs differ from the held-out checkpoint")
    save(path, manifest)
    env = dotenv_values(ROOT / ".env")
    os.environ["DEEPSEEK_API_KEY"] = env["DEEPSEEK_API_KEY"]
    models = dict(cfg["models"], base_url=env["BASE_URL"])
    log = ledger.set_ledger(out / "ledger.jsonl")
    writer = JsonWriter(models, cache_path=out / "writer.sqlite")
    llm = client._LLM = client.LLM(models, cache_path=out / "llm.sqlite")
    writer._sem = llm._sem = shared_limit
    router = deepseek_router(llm.client, cfg["router"], log, version=version)
    classify = router.complete

    def limited(messages):
        with shared_limit:
            return classify(messages)
    router.complete = limited
    engine = MemoryEngine(out, config=policy, clock=SimulatedClock(session_time(chunks[-1].timestamp)),
                          source_time=session_time, router=router, merge=flex_merge(llm, cache=True),
                          merge_namespace="flash-flow-v1",
                          complete=lambda msgs: writer.call("memory", msgs, phase="write",
                                                            cache=True, allow_empty=True))
    print("Starting", cid, SPLIT[cid], flush=True)
    build(engine, conv, chunks, out=out)
    evaluate(engine, conv, chunks, out=out)
    return cid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--cid", choices=SPLIT, action="append")
    args = parser.parse_args()
    ids = list(dict.fromkeys(args.cid or SPLIT))
    pinned = subprocess.check_output(["git", "show", "7c9d01c:configs/phase6_frozen.yaml"], cwd=ROOT)
    if pinned != PROFILE.read_bytes():
        raise ValueError("The frozen configuration has changed")
    rev = subprocess.check_output(["git", "-C", UPSTREAM, "rev-parse", "HEAD"], text=True).strip()
    if rev != REV or subprocess.call(["git", "-C", UPSTREAM, "diff", "--quiet", "HEAD", "--", "src"]):
        raise RuntimeError("Expected pinned, clean FlexA-Mem sources")
    for cid in ids:
        conv, chunks, invalid = inputs(cid)
        print(cid, SPLIT[cid], "excluded evidence", list(invalid), flush=True)
    if args.preflight:
        return
    context = multiprocessing.get_context("spawn")
    limit = context.BoundedSemaphore(yaml.safe_load(pinned)["models"]["max_concurrency"])
    failed = []
    with ProcessPoolExecutor(max_workers=len(ids), mp_context=context, initializer=init_worker,
                             initargs=(limit,)) as pool:
        jobs = {pool.submit(worker, cid): cid for cid in ids}
        for job in as_completed(jobs):
            try:
                print("Completed", job.result(), flush=True)
            except Exception:
                failed.append(jobs[job])
                print_exc()
    if failed:
        raise RuntimeError(f"Resume failed conversations: {failed}")


if __name__ == "__main__":
    main()
