"""Audit paired held-out results from the existing stores without API access."""
import csv
import json
import os

from heldout_baselines import (BUDGET, CAP, MODES, DEST, OUT, SPLIT, Flash, FreshRun,
                               check, client, count_messages, data, evidence, ledger, prompts, runner, save)
from phase63 import NAMES, judge
from summarize_phase6 import usage, latency
from evoflex_mem.evaluation import metrics, paired_outcomes


def read(path):
    return json.loads(path.read_text())


def verify(cid):
    conv, cfg, source = check(cid)
    path = OUT / cid
    sessions = next(x["conversation"] for x in data._raw() if x["sample_id"] == cid)
    os.environ["DEEPSEEK_API_KEY"] = "offline"
    ledger.set_ledger(path / "audit.jsonl")
    client._LLM = Flash(dict(cfg, base_url="http://localhost:1"), cache_path=path / "llm.sqlite")
    client._LLM.replay = True
    version = runner.locomo_build_version()
    p = runner.prepare(conv, MODES, [BUDGET], FreshRun(), "audit", path / "builds" / version)
    assert not p.failed and p.build_ids == read(path / "build.json")["ids"]
    rows = {name: [] for name in NAMES.values()}
    rows["EvoFlex"] = read(DEST / cid / "results.json")
    for q, method, budget in p.todo:
        name = NAMES[method]
        row = read(path / name / (q["qid"] + ".json"))
        assert row["method"] == method and all(row[k] == v for k, v in q.items())
        history, _ = runner._render(p, q, method, CAP, "audit", budget, "replay")
        assert row["prompt"] == prompts.reader_prompt(q, history)
        assert row["prompt_tokens"] == count_messages([dict(role="user", content=row["prompt"])]) <= CAP
        assert row["shown"] == list(dict.fromkeys(evidence(history, sessions)))
        assert set(row["shown"]) <= source
        assert row["judge"]["label"] == prompts.verdict(row["judge"]["raw"])
        assert row["final"] == judge.final_line(row["prediction"])
        assert row["f1"] == judge.f1(row["prediction"], row["gold"], row["category"])
        rows[name].append(row)
    calls = [json.loads(line) for f in ("build-render.jsonl", "ledger.jsonl")
             for line in (path / f).read_text().splitlines() if line.strip()]
    for method, name in NAMES.items():
        assert rows[name] == read(path / (name + ".json"))
        paired_outcomes(rows["EvoFlex"], rows[name])
        for phase in ("reader", "judge"):
            assert {c["qid"] for c in calls if c["phase"] == phase and c["method"] == method} == {
                r["qid"] for r in rows[name]}
    print("Verified", cid, flush=True)
    return rows, [c for c in calls if c["phase"] != "embed"]


def compare():
    arms = {name: [] for name in (*NAMES.values(), "EvoFlex")}
    log = []
    for cid in SPLIT:
        part, calls = verify(cid)
        log.extend(calls)
        for name in arms:
            arms[name].extend(part[name])
    groups = {}
    lines = ["# Paired LoCoMo holdout", "",
             "DeepSeek Flash at temperature zero. All methods use a 4,000-token reader budget "
             "with a 5% reserve. Unit and Piece share the same original FlexA-Mem store per conversation. "
             "EvoFlex uses the frozen run. Three malformed annotations are excluded only from evidence metrics.",
             "", "| Group | Method | Correct | Accuracy | F1 | BLEU-1 | Evidence hits | Mean recall | Mean input |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for group in ["overall", *SPLIT, "multi-hop", "temporal", "open-domain", "single-hop"]:
        groups[group] = {}
        for name, rows in arms.items():
            g = groups[group][name] = metrics([r for r in rows if group in ("overall", r["cid"], r["qtype"])])
            lines.append(f"| {group} | {name} | {g['correct']}/{g['n']} | {g['accuracy']:.2%} | "
                         f"{g['f1']:.4f} | {g['bleu1']:.4f} | {g['hits']}/{g['annotated']} | "
                         f"{g['recall']:.2%} | {g['mean_prompt']:.1f} |")
    assert all(g["n"] == 610 and g["annotated"] == 607 for g in groups["overall"].values())
    with (DEST / "questions.csv").open(encoding="utf-8-sig", newline="") as f:
        eligibility = {}
        for r in csv.DictReader(f):
            if r["targets"]:
                states = r["target_states"].split()
                eligibility[r["qid"]] = "active" in states or (
                    "outdated" in states and r["route"] == "history")
    assert len(eligibility) == 607
    lines += ["", "## Eligibility of annotated turns in the frozen EvoFlex store", "",
              "This exploratory split uses EvoFlex note status and route before ranking. It excludes "
              "three malformed annotations. Repeated facts can appear elsewhere. A controlled ablation "
              "is needed to attribute differences to lifecycle decisions.", "",
              "| Eligible turns | Unit | Piece | EvoFlex |", "|---|---:|---:|---:|"]
    for flag, label in [(False, "None"), (True, "At least one")]:
        section = groups[label] = {}
        for name, rows in arms.items():
            section[name] = metrics([r for r in rows if eligibility.get(r["qid"]) is flag])
        lines.append(f"| {label} | " + " | ".join(f"{g['correct']}/{g['n']}" for g in section.values()) + " |")
    lines += ["", "## Paired judgments", "", "| Comparison | Both correct | First only | Second only | Both wrong |",
              "|---|---:|---:|---:|---:|"]
    pairs = {}
    for a, b in [("EvoFlex", "unit"), ("EvoFlex", "piece"), ("piece", "unit")]:
        key = a + " vs " + b
        result = pairs[key] = paired_outcomes(arms[a], arms[b])
        lines.append(f"| {key} | " + " | ".join(str(len(v)) for v in result.values()) + " |")
    lines += ["", "## Incremental baseline usage", "",
              "| Stage | Calls | Local hits | Input | Output | Estimated USD |",
              "|---|---:|---:|---:|---:|---:|"]
    costs = {}
    for c in log:
        if c["phase"] in ("judge", "reader"):
            c["phase"] = NAMES[c["method"]] + " " + c["phase"]
    for stage in sorted({c["phase"] for c in log}) + ["total"]:
        u = costs[stage] = usage([c for c in log if stage in ("total", c["phase"])])
        lines.append(f"| {stage} | {u['calls']} | {u['local_hits']} | {u['input']:,} | "
                     f"{u['output']:,} | {u['estimated_usd']:.4f} |")
    provider = [c["prompt_tokens"] for c in log if c["phase"].endswith(" reader")]
    lines += ["", f"Provider reader maximum {max(provider):,} tokens. Requests over 4,000 "
              f"tokens {sum(n > 4000 for n in provider)}. Planning rates per million tokens are USD 0.30 "
              "for uncached input, 0.006 for cached input and 1.20 for output. Shared costs are counted once.",
              "", "## Observed latency in seconds", "",
              "| Method | Render p50 | Render p95 | Reader p50 | Reader p95 |", "|---|---:|---:|---:|---:|"]
    timings = {}
    for name in NAMES.values():
        t = timings[name] = {key: latency([r[key] for r in arms[name]]) for key in ("render_s", "read_s")}
        lines.append(f"| {name} | " + " | ".join(f"{v:.3f}" for d in t.values() for v in d.values()) + " |")
    lines += ["", "Render times include shared timeline cache effects. Unit renders first. Reader latency "
              "includes queueing and local cache hits. These timings are workload-specific."]
    save(OUT / "comparison.json", dict(groups=groups, pairs=pairs, costs=costs, latency=timings,
                                      provider_max=max(provider), over_budget=sum(n > 4000 for n in provider)))
    (OUT / "comparison.md").write_text("\n".join(lines) + "\n")
    with (OUT / "paired.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        keys = ("final", "f1", "prompt_tokens")
        w.writerow(["qid", "type", "question", "gold", "targets"] +
                   [name+"_"+k for name in arms for k in (*keys, "correct", "matched")])
        for records in zip(*arms.values(), strict=True):
            r = records[0]
            cells = [r["qid"], r["qtype"], r["question"], r["gold"], " ".join(r["targets"])]
            for row in records:
                cells.extend(row[k] for k in keys)
                cells.extend([int(row["judge"]["label"]), " ".join(sorted(set(row["targets"]) & set(row["shown"])))])
            w.writerow(cells)


if __name__ == "__main__":
    compare()
