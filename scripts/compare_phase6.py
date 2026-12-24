"""Verify the paired conv-26 runs and export scores and discordant cases offline."""
import csv
import json

from phase63 import OUT, EVO, NAMES, prepare, save
from summarize_phase6 import audit, usage
from evoflex_mem.evaluation import metrics, paired_outcomes
from flexamem.bench.locomo import judge, prompts


def load(path):
    return json.loads(path.read_text())


def verify(arms):
    audit(arms["EvoFlex"])
    rendered_indices = {r["qid"]: i for i, r in enumerate(arms["EvoFlex"])}
    _, jobs, _ = prepare()
    for q, method, _, rendered in jobs:
        saved = load(OUT / NAMES[method] / (q["qid"] + ".json"))
        assert all(saved[k] == v for k, v in rendered.items() if k != "render_s")
        assert saved["judge"]["label"] == prompts.verdict(saved["judge"]["raw"])
        assert saved["final"] == judge.final_line(saved["prediction"])
        assert saved["f1"] == judge.f1(saved["prediction"], saved["gold"], saved["category"])
        assert arms[NAMES[method]][rendered_indices[q["qid"]]] == saved


def compare():
    arms = {name: load(OUT / (name + ".json")) for name in NAMES.values()}
    evo = arms["EvoFlex"] = load(EVO / "results.json")
    verify(arms)
    groups = {}
    lines = ["# LoCoMo · conv-26 paired development results", "",
             "DeepSeek Flash, temperature 0, 4,000-token reader budget with 5% reserve. Both original "
             "FlexA-Mem modes use the frozen Phase 1 build and merge cache. The baseline answers use a new "
             "QA cache and the same reader and judge templates as the earlier EvoFlex run. "
             "All 152 eligible questions are paired by ID, question, category, gold answer and evidence.",
             "", "## Answer and evidence quality", "",
             "| Type | Method | Judge | Accuracy | F1 | BLEU-1 | Evidence hit | Mean recall | Mean input | Max input |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for kind in ["overall", "multi-hop", "temporal", "open-domain", "single-hop"]:
        groups[kind] = {}
        for name, rows in arms.items():
            group = [r for r in rows if kind == "overall" or r["qtype"] == kind]
            g = groups[kind][name] = metrics(group)
            lines.append(f"| {kind} | {name} | {g['correct']}/{g['n']} | {g['accuracy']:.2%} | "
                         f"{g['f1']:.3f} | {g['bleu1']:.3f} | {g['hits']}/{g['annotated']} | "
                         f"{g['recall']:.1%} | {g['mean_prompt']:.1f} | {g['max_prompt']} |")
    lines += ["", "Evidence recall averages the fraction of annotated turns shown verbatim per labeled question. "
              "q30 and q46 lack evidence. Summary paraphrases do not count. The judge uses the upstream "
              "generous grading instructions. F1 follows the upstream final-line scorer and BLEU-1 is the "
              "mean unsmoothed sentence score.", "", "## Paired judgments", "",
              "| Baseline | Both correct | EvoFlex only | Baseline only | Both wrong | EvoFlex delta (pp) |",
              "|---|---:|---:|---:|---:|---:|"]
    pairs = {}
    for name in NAMES.values():
        paired = pairs[name] = paired_outcomes(evo, arms[name])
        delta = 100 * (len(paired["evo_only"]) - len(paired["baseline_only"])) / len(evo)
        lines.append(f"| {name} | " + " | ".join(str(len(ids)) for ids in paired.values()) + f" | {delta:+.2f} |")
    calls = [json.loads(line) for line in (OUT / "ledger.jsonl").read_text().splitlines()]
    qa = [c for c in calls if c["phase"] in ("reader", "judge")]
    for method in NAMES:
        for phase in ("reader", "judge"):
            assert {c["qid"] for c in qa if c["method"] == method and c["phase"] == phase} == {r["qid"] for r in evo}
    costs = usage(qa)
    assert all(c.get("ok", True) for c in qa)
    assert len(qa) >= 608
    maximum = max(c["prompt_tokens"] for c in qa if c["phase"] == "reader")
    lines += ["", f"Baseline QA reused {costs['local_hits']} cached requests and used {costs['calls']} uncached calls, {costs['input']:,} input and "
              f"{costs['output']:,} output tokens. Maximum provider reader input was {maximum:,}. "
              f"Estimated incremental cost was USD {costs['estimated_usd']:.4f} at the Phase 6 planning rates. "
              "Prior build and merge costs are excluded.", "",
              "## Where EvoFlex loses evidence", "",
              "| Group | Gold turns | Shown | Outside candidate set | Ranked but omitted |",
              "|---|---:|---:|---:|---:|"]
    calibration = EVO / "calibration"
    reference = load(calibration / "reference.json")["rows"]
    for name, subset in (("All", reference), ("Multi-hop", [r for r in reference if r["category"] == 1])):
        lines.append(f"| {name} | {sum(r['total'] for r in subset)} | {sum(r['matched'] for r in subset)} | "
                     f"{sum(len(r['absent']) for r in subset)} | {sum(len(r['excluded']) for r in subset)} |")
    lines += ["", "Ranked omissions include budget packing and duplicate suppression. These observations do "
              "not establish why a judge rejected an answer.", "", "## Offline calibration", "",
              "One setting changes at a time. Forced modes bypass the router. Other profiles retain the "
              "recorded intents. Only full replays enter the table. No new answers or judgments were generated "
              "during calibration.", "", "| Setting | Any hit / 150 | Full / 150 | Recall | Multi-hop recall | Mean input |",
              "|---|---:|---:|---:|---:|---:|"]
    sweep = load(calibration / "summary.json")
    missing = []
    for name, result in sweep.items():
        if "missing" in result:
            missing.append(f"{name} ({result['missing']})")
            continue
        s = result["overall"]
        lines.append(f"| {name} | {s['hits']} | {s['complete']} | {s['recall']:.2%} | "
                     f"{result['multi']['recall']:.2%} | {s['mean_input']:.1f} |")
    if missing:
        lines += ["", "Excluded settings with uncached timeline requests (question counts in parentheses) — "
                  + ", ".join(missing) + "."]
    lines += ["", "All results use one development conversation. Questions share the same history. "
              "Use held-out conversations to assess generalization after freezing the configuration."]
    save(OUT / "comparison.json", dict(groups=groups, pairs=pairs, usage=costs, provider_max=maximum, sweep=sweep))
    (OUT / "comparison.md").write_text("\n".join(lines) + "\n")
    with (OUT / "paired.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["qid", "type", "question", "gold", "EvoFlex route", "annotated turns"] +
                        [f"{name} {field}" for name in arms for field in ("answer", "correct", "F1", "matched turns")])
        for i, r in enumerate(evo):
            cells = [r["qid"], r["qtype"], r["question"], r["gold"], r["route"]["mode"], " ".join(r["targets"])]
            for rows in arms.values():
                row = rows[i]
                cells.extend([row["final"], int(row["judge"]["label"]), row["f1"],
                              " ".join(sorted(set(row["targets"]) & set(row["shown"])))])
            writer.writerow(cells)
    print(groups["overall"])


if __name__ == "__main__":
    compare()
