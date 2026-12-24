"""Audit and summarize saved Phase 6.1/6.2 results without calling any model."""
import csv
import json
from collections import Counter
from math import ceil
import os
from pathlib import Path
from statistics import median

from phase6 import OUT, ROOT, REV, data, evaluation_view, evidence_ids, judge, prompts, count_messages
from evoflex_mem.evaluation import metrics


def load(path):
    return json.loads((OUT / path).read_text())


def audit(rows, directory=OUT, *, conv=None, source=None):
    def read(name):
        return json.loads((directory / name).read_text())

    if conv is None:
        data.DATA = Path(os.getenv("LOCOMO_DATA", ROOT.parent / "AgenticMemory/data/locomo10.json"))
        conv = evaluation_view(data.load()[0])
        source = {t["dia_id"] for key, session in data._raw()[0]["conversation"].items()
                  if key.startswith("session_") and isinstance(session, list) for t in session}
        assert len(rows) == 152
    expected = [q["qid"] for q in conv["questions"]]
    assert len(rows) == len(set(expected)) == len(expected)
    assert expected == read("manifest.json")["questions"] == [row["qid"] for row in rows]
    assert read("memory-config.json")["budget"] == 4000
    for q, row in zip(conv["questions"], rows, strict=True):
        qid = q["qid"]
        assert row == read(f"answers/{qid}.json")
        assert all(row[k] == v for k, v in q.items())
        gold = conv["gold"][qid]
        assert row["gold"] == gold["answer"]
        assert row["targets"] == evidence_ids(gold["evidence"], source)
        ret = read(f"retrieval/{qid}.json")
        assert row["route"] == ret["route"]
        assert row["shown"] == list(dict.fromkeys(h["source_id"] for h in ret["hits"]))
        assert set(row["shown"]) <= source
        assert ret["prompt"] == prompts.reader_prompt(q, ret["memory"])
        n = count_messages([{"role": "user", "content": ret["prompt"]}])
        assert n == row["prompt_tokens"] == ret["prompt_tokens"] <= 3800
        assert judge.final_line(row["prediction"]) == row["final"]
        assert judge.f1(row["prediction"], row["gold"], row["category"]) == row["f1"]
        assert prompts.verdict(row["judge"]["raw"]) == row["judge"]["label"]


def usage(calls):
    # Fixed comparison assumptions from AgenticMemory/compare_locomo.py, not an invoice.
    billed = [r for r in calls if not r.get("cache_hit")]
    pt = sum(r["prompt_tokens"] for r in billed)
    ct = sum(r["completion_tokens"] for r in billed)
    cached = sum(r.get("cached_tokens", 0) for r in billed)
    usd = ((pt-cached)*0.30 + cached*0.006 + ct*1.20) / 1_000_000
    return dict(calls=len(billed), local_hits=len(calls)-len(billed), input=pt, output=ct,
                provider_cached=cached, reasoning=sum(r.get("reasoning_tokens", 0) for r in billed),
                estimated_usd=usd)


def latency(values):
    return dict(p50=median(values), p95=sorted(values)[ceil(.95*len(values))-1])


def summarize():
    rows = load("results.json")
    audit(rows)
    calls = [json.loads(line) for line in (OUT / "ledger.jsonl").read_text().splitlines()]
    phases = ["write", "merge", "routing", "reader", "judge"]
    for phase in ("routing", "reader", "judge"):
        assert {r["qid"] for r in rows} == {c["qid"] for c in calls if c["phase"] == phase}
    by_phase = {p: usage([c for c in calls if c["phase"] == p]) for p in phases}
    by_phase["total"] = usage([c for c in calls if c["phase"] in phases])
    times = dict(write=[load(f"writes/{i}.json")["elapsed_s"] for i in range(1, 20)],
                 route=[r["route"]["latency_s"] for r in rows],
                 retrieval_including_route=[r["retrieval_s"] for r in rows],
                 reader=[r["read_s"] for r in rows],
                 retrieval_plus_reader=[r["retrieval_s"] + r["read_s"] for r in rows])
    groups = {"overall": metrics(rows)}
    for key in ("qtype", "mode"):
        def label(r):
            return r["route"]["mode"] if key == "mode" else r[key]
        for name in sorted({label(r) for r in rows}):
            groups[f"{key}/{name}"] = metrics([r for r in rows if label(r) == name])
    evidence = {name: Counter() for name in ("all", "partial", "none", "unannotated")}
    for r in rows:
        targets = set(r["targets"])
        matched = targets.intersection(r["shown"])
        group = ("unannotated" if not targets else "all" if matched == targets
                 else "partial" if matched else "none")
        evidence[group]["correct" if r["judge"]["label"] else "wrong"] += 1
    build = load("build.json")
    summary = dict(upstream=REV, build=build, evidence=evidence, groups=groups, usage=by_phase,
                   latency_seconds={k: latency(v) for k, v in times.items()},
                   router_fallbacks=sum(bool(r["route"]["fallback"]) for r in rows),
                   unannotated=[r["qid"] for r in rows if not r["targets"]],
                   provider_reader_over_4000=sum(c["prompt_tokens"] > 4000 for c in calls if c["phase"] == "reader"),
                   provider_reader_max=max(c["prompt_tokens"] for c in calls if c["phase"] == "reader"),
                   memory_bytes=(OUT / "memory.sqlite").stat().st_size,
                   write_s=sum(times["write"]), failed_responses=sum(c.get("ok") is False for c in calls))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    lines = ["# EvoFlex-Mem · conv-26 development evaluation", "",
             "DeepSeek Flash · one conversation · 19 sessions · 419 turns · 152 eligible questions. "
             "Excluded all 47 adversarial questions. No held-out comparisons were run.", "",
             f"Write operations: {build['operations']}. Importance counts: {build['importance']}. "
             f"Final states: {build['status']}. Write fallbacks: {build['fallbacks']}. "
             f"Routing fallbacks: {summary['router_fallbacks']}.", "",
             "| Group | Judge | Accuracy | F1 | BLEU-1 | Evidence hit | Mean recall | Mean input | Max input |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, g in groups.items():
        recall = f"{g['recall']:.1%}" if g['annotated'] else "—"
        lines.append(f"| {name} | {g['correct']}/{g['n']} | {g['accuracy']:.1%} | {g['f1']:.3f} | "
                     f"{g['bleu1']:.3f} | {g['hits']}/{g['annotated']} | {recall} | "
                     f"{g['mean_prompt']:.1f} | {g['max_prompt']} |")
    lines.extend(["", "F1 uses the upstream final-answer extractor and category rules. BLEU-1 is mean "
                  "unsmoothed sentence precision with brevity penalty, lowercase words and separate punctuation, "
                  "using the first reference clause for open-domain questions. Evidence counts distinct rendered "
                  "piece IDs only, excluding summaries and version-chain blocks. Recall averages the fraction "
                  "of labeled turns recovered per annotated question, across the entire reader input. "
                  "q30 and q46 lack annotations. q37 has two IDs joined with a semicolon.", "",
                  "The reader budget uses o200k_base and includes the complete prompt. "
                  "A 5% reserve leaves 3,800 of 4,000 tokens. Provider counts can differ. Other model calls "
                  f"are tracked separately. The provider reported a maximum reader input of "
                  f"{summary['provider_reader_max']:,} tokens and {summary['provider_reader_over_4000']} over 4,000.",
                  "", "## Annotated turns in rendered pieces", "",
                  "| Coverage | Judged correct | Judged wrong |", "|---|---:|---:|"])
    for name, counts in evidence.items():
        lines.append(f"| {name} | {counts['correct']} | {counts['wrong']} |")
    lines.extend(["", "A wrong answer with full coverage warrants reader and judge review. "
                  "A missing labeled turn does not rule out equivalent information in a summary or another turn.",
                  "", "## API usage", "",
                  "| Stage | Calls | Local cache hits | Input | Output | Est. USD |",
                  "|---|---:|---:|---:|---:|---:|"])
    for stage, u in by_phase.items():
        lines.append(f"| {stage} | {u['calls']} | {u['local_hits']} | {u['input']:,} | "
                     f"{u['output']:,} | {u['estimated_usd']:.4f} |")
    lines.extend(["", "Planning estimate using the earlier local comparison rates of $0.30 uncached input, "
                  "$0.006 provider-cached input and $1.20 output per million tokens. Router cache discounts "
                  "are unknown and treated as zero. Local cache hits and embeddings are excluded.", "",
                  "## Measured latency", "", "| Stage | p50 (s) | p95 (s) |", "|---|---:|---:|"])
    for name, t in summary["latency_seconds"].items():
        lines.append(f"| {name} | {t['p50']:.3f} | {t['p95']:.3f} |")
    lines.extend(["", f"Serial session writes took {summary['write_s']:.1f} s including encoder startup. "
                  "QA used up to four concurrent workers. Retrieval includes routing and timeline merges. "
                  "Retrieval plus reader excludes snapshot copying, checkpoint I/O and grading."])
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    with (OUT / "questions.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["qid", "type", "route", "question", "gold", "final", "correct", "f1",
                         "prompt_tokens", "target_turns", "matched_turns"])
        for r in rows:
            writer.writerow([r["qid"], r["qtype"], r["route"]["mode"], r["question"], r["gold"],
                             r["final"], int(r["judge"]["label"]), r["f1"], r["prompt_tokens"],
                             " ".join(r["targets"]), " ".join(sorted(set(r["shown"]) & set(r["targets"])))])
    print(groups["overall"])


if __name__ == "__main__":
    summarize()
