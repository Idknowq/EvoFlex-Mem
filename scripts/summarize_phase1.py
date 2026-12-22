"""Validate paired results and write a local Markdown report without conversation text."""
import json
from pathlib import Path
from statistics import mean, median

OUT = Path(__file__).resolve().parents[1] / "artifacts/phase1"


def summarize():
    run = json.loads((OUT / "results.json").read_text())
    replay = json.loads((OUT / "replay.json").read_text())
    cfg = run["manifest"]
    rows = run["rows"]
    expected = {(m, q) for m in cfg["methods"] for q in cfg["questions"]}
    assert len(expected) == len(rows) == 16
    assert expected == {(r["method"], r["qid"]) for r in rows}
    assert cfg == replay["manifest"]
    for live, cached in zip(rows, replay["rows"], strict=True):
        assert live["prompt_tokens"] <= cfg["cap"]
        assert live["gold"]["evidence"]
        for key in ("method", "qid", "prompt_tokens", "prompt", "prediction", "judge", "evidence_ids"):
            assert live[key] == cached[key], (live["qid"], key)

    report = [
        "# FlexA-Mem · LoCoMo conv-26",
        "",
        "DeepSeek Flash · first two questions per category (1–4) · category 5 excluded.",
        "19 units shared by both methods. Budget 4,000 tokens, upstream o200k_base cap 3,800.",
        "All 16 cached replays matched the original prompts, counts, verbatim evidence IDs, answers and judgments.",
        "",
        "| Recovery | Judge | Mean F1 | Evidence hit | Mean prompt | Max prompt | Median render (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    names = dict(zip(cfg["methods"], ("Unit", "Piece"), strict=True))
    for method, name in names.items():
        group = [r for r in rows if r["method"] == method]
        hits = sum(bool(set(r["gold"]["evidence"]) & set(r["evidence_ids"])) for r in group)
        tokens = [r["prompt_tokens"] for r in group]
        correct = sum(r["judge"]["label"] for r in group)
        report.append(f"| {name} | {correct}/8 | {mean(r['f1'] for r in group):.3f} | {hits}/8 | "
                      f"{mean(tokens):.1f} | {max(tokens)} | {1000*median(r['render_s'] for r in group):.1f} |")
    report.extend(["", "A hit requires at least one annotated turn verbatim in the prompt. Summary mentions are excluded.",
                   "Render timings mix cold and cached work. Unit ran first and paid the initial timeline merge cost.",
                   "This is a smoke test on development data, not a ranking of the methods.", "",
                   "| Question | Type | Mode | Judge | F1 | Gold turns recovered | Prompt tokens |",
                   "|---|---|---|---|---:|---|---:|"])
    for r in rows:
        matched = sorted(set(r["gold"]["evidence"]) & set(r["evidence_ids"]))
        report.append(f"| {r['qid']} | {r['qtype']} | {names[r['method']]} | {int(r['judge']['label'])} | "
                      f"{r['f1']:.3f} | {', '.join(matched) or '—'} | {r['prompt_tokens']} |")
    calls = [json.loads(line) for line in (OUT / "ledger.jsonl").read_text().splitlines()]
    report.extend(["", "## Upstream ledger", "", "Local cache hits and embedding batches excluded. "
                   "Provider-reported tokens include reasoning and may differ from the budget tokenizer.", "",
                   "| Phase | Calls | Input | Output | Reasoning within output |",
                   "|---|---:|---:|---:|---:|"])
    for phase in ("write", "merge", "reader", "judge", "total"):
        billed = [c for c in calls if c.get("cache_hit") is False and phase in ("total", c["phase"])]
        sums = [sum(c[k] for c in billed) for k in ("prompt_tokens", "completion_tokens", "reasoning_tokens")]
        report.append(f"| {phase} | {len(billed)} | " + " | ".join(map(str, sums)) + " |")
    merges = [c for c in calls if c["phase"] == "merge"]
    cold = [c for c in merges if not c["cache_hit"]]
    reads = [c["prompt_tokens"] for c in calls if c["phase"] == "reader"]
    report.extend(["", f"Cold timeline merges: {len(cold)} calls, {sum(c['latency_s'] for c in cold):.2f} s in total. "
                   f"Local merge cache hits: {len(merges)-len(cold)}.",
                   f"Maximum provider-reported reader input: {max(reads)} tokens."])
    (OUT / "summary.md").write_text("\n".join(report) + "\n")


if __name__ == "__main__":
    summarize()
