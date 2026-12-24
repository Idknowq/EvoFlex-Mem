"""Budgeted four-way timeline tree. Every cached node owns all its leaf dependencies."""
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json


@dataclass(frozen=True)
class Timeline:
    text: str
    tokens: int
    note_ids: tuple[str, ...]
    merges: int
    hits: int


@dataclass
class Block:
    text: str
    versions: dict[str, int]


def render(store, user, allowance, tokenizer, merge, namespace, *, history=False, cache=True, include=None):
    if allowance < 0:
        raise ValueError("Negative timeline allowance")
    if not allowance:
        return Timeline("", 0, (), 0, 0)
    policy = "history" if history else "active"
    visible = {"active", "outdated"} if history else {"active"}
    blocks = []
    revision, slots = store.timeline_slots(user)
    for row in slots:
        if row["status"] not in visible or (include is not None and row["id"] not in include):
            blocks.append(None)
            continue
        stamp = row["stamp"] or datetime.fromtimestamp(row["created_at"], timezone.utc).isoformat()
        label = f"{stamp} · {row['status']}" if history else stamp
        blocks.append(Block(f"[{label}] {row['short']}", {row["id"]: row["version"]}))

    def join(items):
        return "\n\n".join(b.text for b in items if b)

    def fits(items):
        return len(tokenizer.encode_ordinary(join(items))) <= allowance

    merges = hits = 0
    while len(blocks) > 1 and not fits(blocks):
        parents = []
        for offset in range(0, len(blocks), 4):
            children = [b for b in blocks[offset:offset + 4] if b]
            if len(children) <= 1:
                parents.append(children[0] if children else None)
                continue
            versions = {k: v for child in children for k, v in child.versions.items()}
            records = join(children)
            key = sha256(json.dumps([namespace, list(versions.items()), records]).encode()).hexdigest()
            summary = store.cached(user, policy, key) if cache else None
            if summary is None:
                summary = merge(records).strip()
                if not summary:
                    raise ValueError("Empty timeline summary")
                merges += 1
                if cache:
                    store.cache(user, policy, key, summary, versions)
            else:
                hits += 1
            parents.append(Block(summary, versions))
            # Stop as soon as the oldest merges free enough space.
            partial = parents + blocks[offset + 4:]
            if fits(partial):
                parents = partial
                break
        blocks = parents

    text = join(blocks)
    tokens = tokenizer.encode_ordinary(text)
    if len(tokens) > allowance:
        # A single overlong record or a verbose merger must still respect the budget.
        text = tokenizer.decode(tokens[:allowance], errors="ignore")
        while len(tokenizer.encode_ordinary(text)) > allowance:
            text = text[:-1]
    ids = tuple(key for block in blocks if block for key in block.versions) if text else ()
    store.check_revision(user, revision)
    return Timeline(text, len(tokenizer.encode_ordinary(text)), ids, merges, hits)


def flex_merge(llm, *, cache=False):
    """Bind the upstream merge prompt to a configured client and its ledger."""
    from flexamem.memory.merge import MAX_WORDS, MERGE_WORDS
    from flexamem.memory.prompts import FLOW_MERGE

    def summarize(records):
        prompt = FLOW_MERGE.format(records=records, words=MERGE_WORDS)
        text = llm.call("memory", prompt, phase="merge", cache=cache).strip()
        words = text.split()
        return " ".join(words[:MAX_WORDS]) + " …" if len(words) > MAX_WORDS else text

    return summarize
