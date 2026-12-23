"""Paired LoCoMo smoke test against an unmodified FlexA-Mem checkout."""
import argparse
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
UPSTREAM = ROOT.parent / "Flex-Amem"
REV = "37ba0ce2b4d14f6746e819b6a2d728ad74c364f2"
OUT = ROOT / "artifacts/phase1"
MODES = ("flow_s30_ld50_noevo_zoom", "flow_s30_ld50_noevo_bm25")
BUDGET = 4000
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(UPSTREAM / "src"))
from flexamem.bench.locomo import data, judge, prompts, reader, runner
from flexamem.llm import client, embed, ledger
from evoflex_mem.locomo import CATEGORIES, evaluation_view
from evoflex_mem.baseline import Baseline


class Flash(client.LLM):
    """Use JSON object mode for writer prompts. Keep upstream parsing, cache and ledger."""
    def _request(self, spec, messages, schema, max_tokens=None, *args):
        if self.replay:
            raise RuntimeError("Replay cache miss; network calls disabled")
        return super()._request(spec, messages, None, max_tokens,
                                response_format={"type": "json_object"} if schema else None)


def prepare(replay=False):
    rev = subprocess.check_output(["git", "-C", UPSTREAM, "rev-parse", "HEAD"], text=True).strip()
    if rev != REV or subprocess.call(["git", "-C", UPSTREAM, "diff", "--quiet", "HEAD", "--", "src"]):
        raise RuntimeError(f"Expected clean FlexA-Mem revision {REV}")
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((ROOT / "configs/phase1.yaml").read_text())
    if replay:
        os.environ["DEEPSEEK_API_KEY"] = "offline"
        cfg["base_url"] = "http://localhost:1"
    else:
        env = dotenv_values(ROOT / ".env")
        os.environ["DEEPSEEK_API_KEY"] = env["DEEPSEEK_API_KEY"]
        cfg["base_url"] = env["BASE_URL"]
    ledger.set_ledger(OUT / ("replay-ledger.jsonl" if replay else "ledger.jsonl"))
    client._LLM = Flash(cfg, cache_path=OUT / "llm.sqlite")
    client._LLM.replay = replay
    data.DATA = Path(os.getenv("LOCOMO_DATA", ROOT.parent / "AgenticMemory/data/locomo10.json"))
    conv = evaluation_view(data.load()[0])
    conv["questions"] = [q for cat in CATEGORIES
                         for q in [x for x in conv["questions"] if x["category"] == cat][:2]]
    assert conv["cid"] == "conv-26" and len(conv["questions"]) == 8
    print(conv["cid"], [q["qid"] for q in conv["questions"]], flush=True)
    start = perf_counter()
    prepared = runner.prepare(conv, MODES, [BUDGET], FreshRun(), "phase1",
                              OUT / "builds" / runner.locomo_build_version())
    if prepared.failed:
        raise RuntimeError(prepared.failed)
    return prepared, perf_counter() - start


def evidence(history, sessions):
    """Match verbatim passages within their source spans, excluding summary-only mentions."""
    ids = []
    for block in history.split("\n\n"):
        header, _, body = block.partition("\n")
        match = re.search(r"session s(\d+), turns (\d+)-(\d+) · (?:excerpt|full record)\]", header)
        if not match:
            continue
        sid, start, end = map(int, match.groups())
        lines = body.splitlines()
        for turn in sessions[f"session_{sid}"][start - 1:end]:
            text = f"{turn['speaker']}: {data._content(turn).strip()}"
            if text in lines:
                ids.append(turn["dia_id"])
    if not ids:
        raise ValueError("No verbatim evidence found. Check upstream formatting.")
    return ids


def evaluate(p, replay):
    cap = int(BUDGET * runner.RESERVE)
    sessions = data._raw()[0]["conversation"]
    if replay:
        unit = Baseline("unit")
        with client.forbid_text(p.conv["guard"]), ledger.ledger_context(stage="rebuild"):
            unit.write(p.units)
        adapters = {MODES[0]: unit, MODES[1]: Baseline("piece", unit.store)}
    jobs = []
    for q, method, budget in p.todo:
        start = perf_counter()
        if replay:
            allowance = reader.history_allowance(q, cap)
            with ledger.ledger_context(stage="render", method=method, qid=q["qid"]):
                rendered = adapters[method].render(p.queries[q["qid"]], allowance)
            history, stats = rendered.text, {**rendered.stats, "allowance": allowance}
        else:
            history, stats = runner._render(p, q, method, cap, "phase1", budget, "live")
        render_s = perf_counter() - start
        jobs.append((q, method, history, stats, render_s))
        print("Rendered", q["qid"], method, flush=True)

    def answer(job):
        q, method, history, stats, render_s = job
        gold = p.conv["gold"][q["qid"]]
        ids = evidence(history, sessions)
        with ledger.ledger_context(qid=q["qid"], method=method, budget=BUDGET):
            start = perf_counter()
            prediction, tokens = reader.read(q, history, cap)
            read_s = perf_counter() - start
            verdict = judge.judge("judge_locomo", q, gold["answer"], prediction)
        if not re.search(r"\b(CORRECT|WRONG)\b", verdict["raw"].upper()):
            raise ValueError("Invalid judge response")
        print(q["qid"], method, tokens, verdict["label"], flush=True)
        return {**q, "method": method, "gold": gold, "prediction": prediction,
                "judge": verdict, "f1": judge.f1(prediction, gold["answer"], q["category"]),
                "prompt": prompts.reader_prompt(q, history), "prompt_tokens": tokens,
                "evidence_ids": ids, "render": stats, "render_s": render_s, "read_s": read_s}

    return ledger.pmap(answer, jobs, workers=4)


class FreshRun:
    def has(self, **key):
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true", help="Require cached LLM replies")
    replay = parser.parse_args().replay
    target = OUT / "results.json"
    if target.exists() and not replay:
        parser.error("Results exist. Use --replay or move the entire artifacts/phase1 directory first.")
    previous = json.loads(target.read_text()) if replay else None
    p, seconds = prepare(replay)
    cfg = yaml.safe_load((ROOT / "configs/phase1.yaml").read_text())
    manifest = dict(upstream=REV, data_sha256=data.SHA256, model_config=cfg,
                    encoder=embed.NAME, encoder_revision=embed.REVISION, budget=BUDGET,
                    cap=int(BUDGET * runner.RESERVE), tokenizer="o200k_base", methods=MODES,
                    cid=p.conv["cid"], units=len(p.units), build_ids=p.build_ids,
                    questions=[q["qid"] for q in p.conv["questions"]])
    if replay and json.loads(json.dumps(manifest)) != previous["manifest"]:
        raise ValueError("Replay configuration differs from the saved run")
    rows = evaluate(p, replay)
    result = dict(manifest=manifest, prepare_s=seconds, rows=rows)
    if replay:
        fields = ("qid", "method", "prompt", "prompt_tokens", "evidence_ids", "prediction", "judge")
        if any(a[k] != b[k] for a, b in zip(rows, previous["rows"], strict=True) for k in fields):
            raise ValueError("Replay mismatch")
        print(f"Verified {len(rows)} cached results")
        target = OUT / "replay.json"
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    for method in MODES:
        group = [r for r in rows if r["method"] == method]
        print(method, "correct", sum(r["judge"]["label"] for r in group),
              "F1", sum(r["f1"] for r in group) / len(group),
              "mean prompt", sum(r["prompt_tokens"] for r in group) / len(group))


if __name__ == "__main__":
    main()
