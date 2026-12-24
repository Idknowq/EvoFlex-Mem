"""Validate frozen holdout checkpoints and export all question and conversation metrics offline."""
from collections import Counter
import csv
import json
import sqlite3
from statistics import mean

import yaml

from heldout import DEST, PROFILE, SPLIT, inputs, save
from summarize_phase6 import audit, latency, metrics, usage


def read(path):
    return json.loads(path.read_text())


def verify(cid, profile):
    path = DEST / cid
    conv, chunks, invalid = inputs(cid)
    manifest = read(path / "manifest.json")
    assert manifest["profile"] == profile and manifest["invalid_evidence"] == invalid
    assert read(path / "memory-config.json") == profile["memory"]
    rows = read(path / "results.json")
    turns = {t.source_id: (t.role, t.text) for unit in chunks for t in unit.turns}
    audit(rows, path, conv=conv, source=set(turns))
    assert all(r["route"]["prompt_version"] == profile["router_version"] for r in rows)
    with sqlite3.connect((path / "memory.sqlite").as_uri()+"?mode=ro", uri=True) as db:
        assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        assert not db.execute("SELECT 1 FROM notes WHERE access_count != 0").fetchone()
        assert turns == {k: (role, text) for k, role, text in db.execute("SELECT source_id,role,text FROM messages")}
        assert db.execute("SELECT count(*) FROM batches WHERE done=1").fetchone()[0] == len(chunks)
        assert db.execute("PRAGMA foreign_key_check").fetchone() is None
        states = dict(db.execute("SELECT id,status FROM notes"))
        source_states = dict(db.execute("""
            SELECT m.source_id, coalesce(n.status,b.operation)
            FROM messages m JOIN batches b ON b.id=m.batch LEFT JOIN notes n ON m.batch=n.id
        """))
        assert set(source_states.values()) <= {"active", "outdated", "archived", "NOOP"}
        links = db.execute("SELECT src,dst FROM edges WHERE kind='evolution'").fetchall()
        assert {a for a, b in links} == {k for k, state in states.items() if state == "outdated"}
        assert {b for a, b in links} == {k for k, in db.execute("SELECT id FROM batches WHERE operation='UPDATE'")}
        assert all(a != b and b in states for a, b in links)
        for r in rows:
            ret = read(path / "retrieval" / (r["qid"] + ".json"))
            visible = {"active", "outdated"} if r["route"]["mode"] == "history" else {"active"}
            r["target_states"] = [source_states[t] for t in r["targets"]]
            assert all(states[h["note"]] in visible for h in ret["hits"])
            assert all(states[k] in visible for k in ret["timeline_ids"])
            assert all(tuple(edge) in links for edge in ret["evolution"])
    calls = [json.loads(l) for l in (path / "ledger.jsonl").read_text().splitlines()]
    for phase in ("routing", "reader", "judge"):
        assert {c["qid"] for c in calls if c["phase"] == phase} == set(manifest["questions"])
    return rows, [c for c in calls if c["phase"] != "embed"]


def summarize():
    profile = yaml.safe_load(PROFILE.read_text())
    rows, calls, builds, groups, invalid = [], [], {}, {}, {}
    for cid in SPLIT:
        part, log = verify(cid, profile)
        rows.extend(part)
        calls.extend(log)
        builds[cid] = read(DEST / cid / "build.json")
        invalid.update(read(DEST / cid / "manifest.json")["invalid_evidence"])
        groups[cid] = metrics(part)
    assert len(rows) == len({r["qid"] for r in rows}) == 610
    assert len(invalid) == 3
    macro = {k: mean(g[k] for g in groups.values()) for k in ("accuracy", "f1", "bleu1", "recall")}
    groups["pooled"] = metrics(rows)
    for kind in sorted({r["qtype"] for r in rows}):
        groups[kind] = metrics([r for r in rows if r["qtype"] == kind])
    # Structural visibility only. Ranking, truncation and paraphrased evidence are separate.
    blocked = [r for r in rows if r["targets"] and "active" not in r["target_states"]
               and not ("outdated" in r["target_states"] and r["route"]["mode"] == "history")]
    assert not any(set(r["targets"]) & set(r["shown"]) for r in blocked)
    visibility = {cid: metrics(part) for cid in SPLIT
                  if (part := [r for r in blocked if r["cid"] == cid])}
    visibility["pooled"] = metrics(blocked)
    phase_usage = {p: usage([c for c in calls if c["phase"] == p]) for p in sorted({c["phase"] for c in calls})}
    phase_usage["total"] = usage(calls)
    provider = [c["prompt_tokens"] for c in calls if c["phase"] == "reader"]
    times = dict(write=[read(f)["elapsed_s"] for cid in SPLIT for f in (DEST/cid/"writes").glob("*.json")],
                 routing=[r["route"]["latency_s"] for r in rows],
                 retrieval_including_routing=[r["retrieval_s"] for r in rows],
                 reader=[r["read_s"] for r in rows],
                 retrieval_plus_reader=[r["retrieval_s"]+r["read_s"] for r in rows])
    summary = dict(groups=groups, no_visible_source=visibility, conversation_mean=macro, invalid_evidence=invalid, builds=builds,
                   routes=Counter(r["route"]["mode"] for r in rows),
                   router_fallbacks=sum(bool(r["route"]["fallback"]) for r in rows),
                   failed_attempts=sum(c.get("ok") is False for c in calls),
                   usage=phase_usage, provider_max=max(provider), provider_over_4000=sum(n>4000 for n in provider),
                   latency_s={name: latency(v) for name, v in times.items()},
                   storage_bytes={cid:(DEST/cid/"memory.sqlite").stat().st_size for cid in SPLIT})
    save(DEST / "summary.json", summary)
    report = ["# EvoFlex-Mem · LoCoMo held-out evaluation", "",
              "Frozen intent-v2 · DeepSeek Flash · 4,000 reader tokens with 5% reserve · categories 1–4. "
              "This run evaluates EvoFlex-Mem alone. No development questions are included.", "",
              "| Group | Correct | Accuracy | F1 | BLEU-1 | Evidence hits | Mean evidence recall | Mean input | Max input |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for label, g in groups.items():
        report.append(f"| {label} | {g['correct']}/{g['n']} | {g['accuracy']:.2%} | {g['f1']:.4f} | "
                      f"{g['bleu1']:.4f} | {g['hits']}/{g['annotated']} | {g['recall']:.2%} | "
                      f"{g['mean_prompt']:.1f} | {g['max_prompt']} |")
    report.extend(["", f"The pooled row weights each question equally. Equal-weight mean accuracy across "
                   f"conversations is {macro['accuracy']:.2%}. The judge uses the upstream binary rubric. "
                   "BLEU-1 averages unsmoothed sentence scores. Evidence recall averages the fraction of "
                   "annotated source turns in rendered pieces. Summary paraphrases and version blocks are excluded.",
                   "", "Three questions retained for answer scores have invalid evidence IDs. They are excluded "
                   "from evidence denominators."])
    for qid, detail in invalid.items():
        report.append(f"- {qid} — {detail['error']}")
    report.extend(["", "## Memory construction", "",
                   "| Conversation | Turns | ADD | UPDATE | NOOP | Active | Outdated | Archived | Fallbacks |",
                   "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for cid, b in builds.items():
        ops = [b["operations"].get(k, 0) for k in ("ADD", "UPDATE", "NOOP")]
        states = [b["status"].get(k, 0) for k in ("active", "outdated", "archived")]
        report.append(f"| {cid} | {b['turns']} | " + " | ".join(map(str, ops+states+[b["fallbacks"]])) + " |")
    report.extend(["", "## Questions with no eligible annotated turn", "",
                   "All annotated turns are in NOOP sessions, archived notes or outdated notes outside "
                   "History. Related facts can still occur elsewhere. This breakdown does not measure "
                   "the causal effect of the gate or decay.", "",
                   "| Group | Questions | Correct | Wrong |", "|---|---:|---:|---:|"])
    for label, g in visibility.items():
        report.append(f"| {label} | {g['n']} | {g['correct']} | {g['n']-g['correct']} |")
    report.extend(["", "## Model usage", "", "| Stage | Calls | Local hits | Input | Output | Estimated USD |",
                   "|---|---:|---:|---:|---:|---:|"])
    for phase, u in phase_usage.items():
        report.append(f"| {phase} | {u['calls']} | {u['local_hits']} | {u['input']:,} | "
                      f"{u['output']:,} | {u['estimated_usd']:.4f} |")
    report.extend(["", "The input cap uses o200k_base. Provider tokenization differs. "
                   f"Provider maximum reader input was {max(provider):,} and {summary['provider_over_4000']} "
                   "reader requests exceeded 4,000 provider tokens. Costs use Phase 6 planning rates of "
                   "USD 0.30/M uncached input, 0.006/M provider-cached input and 1.20/M output. "
                   "Unknown router discounts are treated as zero.", "",
                   f"Router fallbacks: {summary['router_fallbacks']}. Failed model attempts logged: "
                   f"{summary['failed_attempts']}.",
                   "", "## Wall time per operation under shared concurrency", "",
                   "| Operation | p50 (s) | p95 (s) |", "|---|---:|---:|"])
    for name, t in summary["latency_s"].items():
        report.append(f"| {name} | {t['p50']:.2f} | {t['p95']:.2f} |")
    report += ["", "Four processes shared four model request slots. Times include queueing. Retrieval includes "
               "routing and timeline merges. Retrieval plus reader excludes snapshot copying and judging."]
    (DEST / "summary.md").write_text("\n".join(report)+"\n")
    with (DEST / "questions.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["qid", "type", "route", "question", "gold", "final", "correct", "f1", "prompt_tokens",
                    "evidence_status", "targets", "target_states", "matched"])
        for r in rows:
            w.writerow([r["qid"],r["qtype"],r["route"]["mode"],r["question"],r["gold"],r["final"],
                        int(r["judge"]["label"]),r["f1"],r["prompt_tokens"],
                        "invalid" if r["qid"] in invalid else "ok", " ".join(r["targets"]), " ".join(r["target_states"]),
                        " ".join(sorted(set(r["targets"]) & set(r["shown"])))])
    print(groups["pooled"])


if __name__ == "__main__":
    summarize()
