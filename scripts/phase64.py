"""End-to-end development selection against the frozen Phase 6.2 memory."""
import argparse
import json
import os
from pathlib import Path
import sqlite3
import subprocess
from tempfile import TemporaryDirectory

from dotenv import dotenv_values

from phase6 import (ROOT, OUT, REV, UPSTREAM, MemoryConfig, MemoryEngine, SimulatedClock,
                    client, data, deepseek_router, evaluate, evaluation_view, flex_merge,
                    ledger, locomo_chunks, save, session_time)
from evoflex_mem.retrieval.router import PROMPTS, Route

DEST = OUT / "selection"
ARMS = {
    "rrf10": ("intent-v1", {"retrieval_rrf_k": 10}),
    "fusion": ("intent-v1", {"mode": "fusion"}),
    "revised": ("intent-v2", {}),
    "combined": ("intent-v2", {"retrieval_rrf_k": 10}),
}


class SavedRouter:
    """Keep intent fixed for the RRF comparison, including the original token usage."""
    def __init__(self, source):
        if not (source / "results.json").exists():
            raise ValueError(f"Run the parent arm first: {source}")
        self.rows = {r["qid"]: r for r in json.loads((source / "results.json").read_text())}

    def classify(self, config, query, recent):
        saved = self.rows[ledger.current_context()["qid"]]
        assert not recent and saved["question"] == query and not saved["route"]["fallback"]
        return Route(**saved["route"])


def backup(src, dst):
    with sqlite3.connect(src.as_uri() + "?mode=ro", uri=True) as db, sqlite3.connect(dst) as copy:
        db.backup(copy)


def run(arms):
    rev = subprocess.check_output(["git", "-C", UPSTREAM, "rev-parse", "HEAD"], text=True).strip()
    if rev != REV or subprocess.call(["git", "-C", UPSTREAM, "diff", "--quiet", "HEAD", "--", "src"]):
        raise RuntimeError("Upstream revision mismatch")
    data.DATA = Path(os.getenv("LOCOMO_DATA", ROOT.parent / "AgenticMemory/data/locomo10.json"))
    conv = evaluation_view(data.load()[0])
    chunks = list(locomo_chunks(data._raw()[0]))
    base = MemoryConfig.from_snapshot(OUT)
    manifest = json.loads((OUT / "manifest.json").read_text())
    assert manifest["dataset"] == data.SHA256 and conv["cid"] == "conv-26"
    assert [q["qid"] for q in conv["questions"]] == manifest["questions"]
    assert len(conv["questions"]) == 152 and base.budget == 4000
    DEST.mkdir(exist_ok=True)
    cache = DEST / "llm.sqlite"
    if not cache.exists():
        backup(OUT / "llm.sqlite", cache)
    env = dotenv_values(ROOT / ".env")
    os.environ["DEEPSEEK_API_KEY"] = env["DEEPSEEK_API_KEY"]
    cfg = dict(manifest["models"], base_url=env["BASE_URL"])
    llm = client._LLM = client.LLM(cfg, cache_path=cache)
    for name in arms:
        version, changes = ARMS[name]
        out = DEST / name
        config = MemoryConfig(**{**base.model_dump(), **changes})
        config.snapshot(out)
        spec = dict(**manifest, prompt_version=version, system_prompt=PROMPTS[version])
        path = out / "manifest.json"
        if path.exists() and json.loads(path.read_text()) != spec:
            raise ValueError(f"Changed model or router prompt for {name}")
        save(path, spec)
        log = ledger.set_ledger(out / "ledger.jsonl")
        if name in ("rrf10", "combined"):
            router = SavedRouter(OUT if name == "rrf10" else DEST / "revised")
        else:
            router = deepseek_router(llm.client, manifest["router"], log, version=version)
        print("Starting", name, flush=True)
        with TemporaryDirectory() as tmp:
            db = Path(tmp) / "memory.sqlite"
            backup(OUT / "memory.sqlite", db)
            engine = MemoryEngine(out, database=db, config=config, writer=lambda _: None,
                                  clock=SimulatedClock(session_time(chunks[-1].timestamp)),
                                  router=router, merge=flex_merge(llm, cache=True),
                                  merge_namespace="flash-flow-v1")
            evaluate(engine, conv, chunks, out=out)


def check_intents():
    """Run the same bilingual smoke set as Phase 5, outside the QA ledger."""
    from phase5 import labeled
    import openai

    directory = DEST / "intents"
    if (directory / "labeled.json").exists():
        return
    env = dotenv_values(ROOT / ".env")
    api = openai.OpenAI(api_key=env["DEEPSEEK_API_KEY"], base_url=env["BASE_URL"])
    spec = json.loads((OUT / "manifest.json").read_text())["router"]
    log = ledger.set_ledger(directory / "ledger.jsonl")
    labeled(directory, deepseek_router(api, spec, log, version="intent-v2"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, action="append")
    args = parser.parse_args()
    arms = args.arm or list(ARMS)
    if "combined" in arms and not (DEST / "revised/results.json").exists():
        arms = ["revised"] + [name for name in arms if name != "revised"]
    run(arms)
    if not args.arm or "combined" in args.arm:
        check_intents()
