"""Development metrics on saved LoCoMo predictions. No model or API dependencies."""
from collections import Counter
from math import exp
import re
from statistics import mean


def evidence_ids(annotations, source):
    """Some LoCoMo labels store multiple turn IDs in a single string."""
    ids = {s.strip() for item in annotations for s in item.split(";") if s.strip()}
    unknown = ids.difference(source)
    if unknown:
        raise ValueError(f"Unknown evidence IDs: {sorted(unknown)}")
    return sorted(ids)


def bleu1(answer, reference):
    """Unsmoothed sentence BLEU-1, lowercase words and separate punctuation."""
    pred, ref = (re.findall(r"\w+|[^\w\s]", text.lower()) for text in (answer, reference))
    if not pred or not ref:
        return 0.0
    matches = (Counter(pred) & Counter(ref)).total()
    return matches / len(pred) * exp(min(0, 1 - len(ref) / len(pred)))


def metrics(rows):
    annotated = [r for r in rows if r["targets"]]
    recalls = [len(set(r["targets"]).intersection(r["shown"])) / len(r["targets"])
               for r in annotated]
    correct = sum(r["judge"]["label"] for r in rows)
    return dict(n=len(rows), correct=correct, accuracy=correct / len(rows),
                f1=mean(r["f1"] for r in rows),
                bleu1=mean(bleu1(r["final"], r["gold"].split(";")[0] if r["category"] == 3
                                 else r["gold"]) for r in rows),
                annotated=len(annotated), hits=sum(v > 0 for v in recalls),
                recall=mean(recalls) if recalls else None,
                mean_prompt=mean(r["prompt_tokens"] for r in rows),
                max_prompt=max(r["prompt_tokens"] for r in rows))


def paired_outcomes(evo, baseline):
    """Count discordant judgments on the same ordered items, retaining IDs for review."""
    groups = {name: [] for name in ("both_correct", "evo_only", "baseline_only", "both_wrong")}
    seen = set()
    for a, b in zip(evo, baseline, strict=True):
        if a["qid"] in seen or any(a[k] != b[k] for k in ("qid", "question", "category", "gold", "targets")):
            raise ValueError("Unmatched or repeated question")
        seen.add(a["qid"])
        left, right = a["judge"]["label"], b["judge"]["label"]
        group = ("both_correct" if left and right else "evo_only" if left
                 else "baseline_only" if right else "both_wrong")
        groups[group].append(a["qid"])
    return groups
