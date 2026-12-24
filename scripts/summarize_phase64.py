"""Audit the Phase 6.4 paired runs and account for identical reader/grade requests."""
from collections import Counter
import csv
from hashlib import sha256
import json

import yaml

from phase64 import ARMS, DEST, OUT, PROMPTS, MemoryConfig, save
from summarize_phase6 import audit, usage, latency
from evoflex_mem.evaluation import metrics, paired_outcomes


def load(path):
    return json.loads(path.read_text())


def ledger_rows(directory):
    return [json.loads(line) for line in (directory / "ledger.jsonl").read_text().splitlines()]


def summarize():
    base = MemoryConfig.from_snapshot(OUT)
    original = load(OUT / "results.json")
    by_arm, scores, prompts, verdicts = {}, {}, {}, {}
    incremental = []
    for name, directory in {"original": OUT, **{n: DEST/n for n in ARMS}}.items():
        rows = by_arm[name] = load(directory / "results.json")
        audit(rows, directory)
        if name in ARMS:
            version, changes = ARMS[name]
            assert MemoryConfig.from_snapshot(directory) == MemoryConfig(**{**base.model_dump(), **changes})
            manifest = load(directory / "manifest.json")
            assert manifest["system_prompt"] == PROMPTS[version]
            assert manifest["models"] == load(OUT / "manifest.json")["models"]
        log = ledger_rows(directory)
        if name != "original":
            incremental.extend([c for c in log if c["phase"] != "embed" and c.get("model")])
        reads = {c["qid"]: c for c in log if c["phase"] == "reader"}
        assert len(reads) == 152
        assert all(c.get("ok", True) for c in log if c["phase"] in ("reader", "judge"))
        times = []
        changed = 0
        for i, r in enumerate(rows):
            qid, route = r["qid"], r["route"]
            if name in ("rrf10", "combined"):
                assert route == by_arm["original" if name == "rrf10" else "revised"][i]["route"]
            elif name == "fusion":
                assert route["mode"] == "fusion" and route["prompt_tokens"] == 0
            elif name == "revised":
                assert route["prompt_version"] == "intent-v2"
            prompt = load(directory / "retrieval" / f"{qid}.json")["prompt"]
            changed += prompt != load(OUT / "retrieval" / f"{qid}.json")["prompt"]
            # A cache hit has no live latency. Use the first observed identical reader call.
            if not reads[qid]["cache_hit"]:
                prompts[prompt] = (r["prediction"], reads[qid]["latency_s"])
            assert prompts[prompt][0] == r["prediction"]
            key = (qid, r["prediction"])
            assert verdicts.setdefault(key, r["judge"]) == r["judge"]
            times.append(prompts[prompt][1] + route["latency_s"])
        # Normalize provider discounts and local hits away for a like-for-like QA estimate.
        pt = sum(c["prompt_tokens"] for c in reads.values()) + sum(r["route"]["prompt_tokens"] for r in rows)
        ct = sum(c["completion_tokens"] for c in reads.values()) + sum(r["route"]["completion_tokens"] for r in rows)
        scores[name] = dict(overall=metrics(rows), by_type={kind: metrics([r for r in rows if r["qtype"] == kind])
                            for kind in sorted({r["qtype"] for r in rows})},
                            paired=paired_outcomes(rows, original), changed_prompts=changed,
                            route_counts=Counter(r["route"]["mode"] for r in rows),
                            fallbacks=sum(bool(r["route"]["fallback"]) for r in rows),
                            provider_max=max(c["prompt_tokens"] for c in reads.values()),
                            model_seconds=latency(times), model_input=pt, model_output=ct,
                            normalized_usd=(pt * 0.30 + ct * 1.20) / 1e6)
    labeled = load(DEST / "intents/labeled.json")
    incremental.extend(ledger_rows(DEST / "intents"))
    correct = sum(r["intent"] == r["expected"] for r in labeled)
    cost = usage(incremental)
    winner = max((n for n in scores if n != "fusion"),
                 key=lambda n: (scores[n]["overall"]["correct"], scores[n]["overall"]["f1"]))
    selected = OUT if winner == "original" else DEST / winner
    source = load(selected / "manifest.json")
    version = source.get("prompt_version", "intent-v1")
    profile = dict(development_id="conv-26", selected=winner,
                   router_version=version, router_prompt_sha256=sha256(PROMPTS[version].encode()).hexdigest(),
                   models=source["models"], router=source["router"],
                   memory=MemoryConfig.from_snapshot(selected).model_dump())
    (DEST / "selected.yaml").write_text(yaml.safe_dump(profile, sort_keys=False))
    save(DEST / "summary.json", dict(scores=scores, adaptive_choice=winner, incremental=cost,
                                    intent_smoke=dict(correct=correct, n=len(labeled))))
    lines = ["# Phase 6.4 · conv-26 development selection", "",
             "DeepSeek Flash, 152 paired questions, 150 with turn annotations. Each arm uses the same 19 notes, "
             "fixed clock and original reader and grading templates. The full reader input is capped at 3,800 "
             "o200k_base tokens within a 4,000-token budget.", "",
             "| Arm | Correct | Accuracy | F1 | BLEU-1 | Recall | Gains / losses vs original | Changed prompts |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, s in scores.items():
        g, p = s["overall"], s["paired"]
        lines.append(f"| {name} | {g['correct']}/152 | {g['accuracy']:.2%} | {g['f1']:.4f} | "
                     f"{g['bleu1']:.4f} | {g['recall']:.2%} | {len(p['evo_only'])} / {len(p['baseline_only'])} "
                     f"| {s['changed_prompts']} |")
    lines += ["", "Original uses intent-v1 and retrieval RRF 60. rrf10 changes retrieval RRF alone. "
              "Fusion forces dual retrieval at 60. Revised uses intent-v2 at 60. Combined uses intent-v2 at 10. "
              "The write gate keeps RRF 60 throughout.", "",
              f"Adaptive choice by judge accuracy, breaking ties by F1: **{winner}**. Forced Fusion bypasses "
              "intent routing and is a control. These results cover one development conversation only.", "",
              "| Arm | Multi-hop | Temporal | Single-hop | Open-domain | Fusion calls | Fallbacks |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for name, s in scores.items():
        values = [s["by_type"][k] for k in ("multi-hop", "temporal", "single-hop", "open-domain")]
        lines.append(f"| {name} | " + " | ".join(f"{v['correct']}/{v['n']}" for v in values)
                     + f" | {s['route_counts'].get('fusion',0)} | {s['fallbacks']} |")
    lines += ["", f"Revised router smoke test: {correct}/{len(labeled)} on the bilingual Phase 5 cases.",
              "", "## Reader budget and estimated model overhead", "",
              "| Arm | Mean prompt | Max prompt | Provider max | p50 (s) | p95 (s) | Normalized USD |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for name, s in scores.items():
        g, t = s["overall"], s["model_seconds"]
        lines.append(f"| {name} | {g['mean_prompt']:.1f} | {g['max_prompt']} | {s['provider_max']} | "
                     f"{t['p50']:.2f} | {t['p95']:.2f} | {s['normalized_usd']:.4f} |")
    lines += ["", "Timings estimate router plus reader API time from the recorded call for each identical "
              "request. Local retrieval, merging, grading and checkpoint overhead are excluded. Normalized "
              "cost covers router and reader without discounts at USD 0.30/M input and 1.20/M output.",
              "", f"Incremental experiment usage including grading, new merges and smoke tests: {cost['calls']} "
              f"uncached model calls, {cost['input']:,} input and {cost['output']:,} output tokens. "
              f"Estimated USD {cost['estimated_usd']:.4f} using the previous planning rates and USD 0.006/M "
              "for reported cached input. The original run is excluded."]
    (DEST / "summary.md").write_text("\n".join(lines) + "\n")
    with (DEST / "paired.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["qid", "type", "question", "gold"] + [f"{name} {col}" for name in scores
                   for col in ("mode", "answer", "correct", "f1", "evidence")])
        for i, r in enumerate(original):
            cells = [r[k] for k in ("qid", "qtype", "question", "gold")]
            for rows in by_arm.values():
                x = rows[i]
                cells.extend([x["route"]["mode"], x["final"], int(x["judge"]["label"]), x["f1"],
                              " ".join(sorted(set(x["shown"]) & set(x["targets"])))])
            w.writerow(cells)


if __name__ == "__main__":
    summarize()
