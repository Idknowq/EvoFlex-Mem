"""Build the reader's final single-user-message prompt under the shared o200k budget."""
from dataclasses import dataclass
from time import perf_counter

from evoflex_mem.render.timeline import render
from evoflex_mem.retrieval.ranking import Hit, rank
from evoflex_mem.retrieval.router import Route, Router


@dataclass(frozen=True)
class Retrieval:
    route: Route
    prompt: str
    memory: str
    prompt_tokens: int
    memory_tokens: int
    allowance: int
    hits: tuple[Hit, ...]
    timeline_ids: tuple[str, ...]
    evolution: tuple[tuple[str, str], ...]
    elapsed_s: float

    @property
    def total_input_tokens(self):
        return self.prompt_tokens + self.route.prompt_tokens


def retrieve(engine, user, query, *, session=None, answer_id=None, allowance=None, prompt=None):
    """A custom prompt(memory) owns the complete reader template including any recent turns."""
    start = perf_counter()
    config, store = engine.config, engine.store
    recent = store.recent(user, session) if session is not None else []
    if prompt is None:
        context = "\n".join(turn.line for turn in recent)
        def prompt(memory):
            return f"Memory:\n{memory}\nRecent conversation:\n{context}\nQuestion: {query}"

    def count(text):
        return len(engine.tokenizer.encode_ordinary(text))

    cap = int(config.budget * 0.95)
    # One user message and reply priming cost 4 + 3 tokens in the upstream counter.
    available = cap - count(prompt("")) - 7
    if available < 0:
        raise ValueError("Fixed reader prompt exceeds the configured cap")
    room = available if allowance is None else min(available, max(0, allowance))
    if engine.router is None and config.routing and config.mode == "auto":
        raise ValueError("Automatic routing needs a configured classifier")
    route = (engine.router or Router(None, None)).classify(config, query, recent)
    mode = route.mode
    memory = ""
    selected, links, timeline_ids = [], [], ()
    if mode != "skip" and room:
        engine.maintain(user)
        history = mode == "history"
        index = store.retrieval_index(user, history=history)
        # Supply the previous user turn for references in online follow-ups.
        previous = next((t.text for t in reversed(recent) if t.role == "user" and t.text != query), "")
        search = f"{query}\n{previous}".strip()
        hits, scope, evolution = rank(index, mode, search, engine.encode, config,
                                      lambda kind: store.edges(user, kind))

        def append(block):
            nonlocal memory
            candidate = memory + "\n\n" + block if memory else block
            if count(candidate) > room or count(prompt(candidate)) + 7 > cap:
                return False
            memory = candidate
            return True

        seen = set()
        if scope:
            share = 1.0 if mode in ("timeline", "history") else config.timeline_share
            timeline = render(store, user, int(room * share), engine.tokenizer, engine.merge,
                              engine.merge_namespace, history=history, include=scope)
            if timeline.text and append(timeline.text):
                timeline_ids = timeline.note_ids
            # Render each version once, even if it occurs in two adjacent edges.
            labels = {note: i for i, note in enumerate(index.ids, 1)}
            described = set()
            for old, new in evolution:
                parts = [f"Version {labels[old]} -> {labels[new]}"]
                for note in (old, new):
                    if note not in described:
                        parts.append(f"{labels[note]} ({index.info[note][2]}): {index.raw[note]}")
                if append("\n".join(parts)):
                    links.append((old, new))
                    described.update((old, new))
            for piece in index.passages.values() if described else ():
                if piece["note"] in described:
                    seen.add(" ".join(piece["text"].split()).casefold())
        for hit in hits:
            if room - count(memory) < 5:
                break
            piece = index.passages[hit.piece]
            text = piece["text"]
            # Unit and global rankings share the same non-overlapping piece boundaries.
            fingerprint = " ".join(text.split()).casefold()
            if fingerprint in seen:
                continue
            _, stamp, status = index.info[hit.note]
            label = " · ".join(x for x in (stamp, hit.source_id, status if history else "") if x)
            if append(f"[{label}] {text}"):
                selected.append(hit)
                seen.add(fingerprint)
        store.check_revision(user, index.revision)
    final = prompt(memory)
    tokens = count(final) + 7
    if tokens > cap:
        raise ValueError("Final reader prompt exceeds the configured cap")
    if answer_id:
        details = {hit.note for hit in selected}
        details.update(n for pair in links for n in pair)
        if details:
            store.record_details(user, answer_id, details)
    return Retrieval(route, final, memory, tokens, count(memory), room, tuple(selected),
                     timeline_ids, tuple(links), perf_counter() - start)
