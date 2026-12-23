"""Select evidence from a single revision of a user's visible notes."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import islice

from evoflex_mem.retrieval.index import BM25


@dataclass(frozen=True)
class Hit:
    piece: str
    note: str
    session: str
    source_id: str
    score: float
    bm25: float
    semantic: float | None


def rrf(rankings, k):
    scores = Counter()
    for ranking in rankings:
        for rank, key in enumerate(dict.fromkeys(ranking), 1):
            scores[key] += 1 / (k + rank)
    return dict(scores.most_common())


def rank(index, mode, query, encode, config, edges):
    """Return scored pieces, timeline scope and directed evolution links."""
    lexical = {key: score for key, score in index.pieces.search(query, None)
               if score >= config.min_bm25}
    passages = index.passages
    scope = {passages[key]["note"] for key in lexical}
    parents = {}
    links = []
    scores = lexical
    if mode != "piece" and index.ids:
        cosine = dict(index.nearest(encode(query), len(index.ids), raw=False))
        eligible = ((n, s) for n, s in cosine.items() if s >= config.min_cosine)
        seeds = dict(islice(eligible, config.seed_count))
        parents.update(seeds)
        if mode in ("unit", "fusion"):
            # Only expand direct seeds, never neighbors discovered in this loop.
            for src, dst in edges("similarity"):
                if src in seeds and dst in cosine and dst not in seeds:
                    propagated = seeds[src] * config.link_discount
                    if max(cosine[dst], propagated) >= config.min_cosine:
                        parents[dst] = max(parents.get(dst, -1), propagated)
            groups = defaultdict(list)
            for key, p in passages.items():
                if p["note"] in parents:
                    groups[p["note"]].append((key, p["text"]))
            semantic = []
            for note in sorted(parents, key=parents.get, reverse=True):
                local = dict(BM25(groups[note]).search(query, None))
                semantic.extend(sorted((k for k, _ in groups[note]), key=lambda k: -local.get(k, 0)))
            scores = rrf([semantic, lexical] if mode == "fusion" else [semantic], config.retrieval_rrf_k)
        scope.update(parents)
        if mode == "history":
            # Traverse each relevant version chain in both directions, retaining edge direction.
            graph = defaultdict(set)
            visible = [(a, b) for a, b in edges("evolution") if a in cosine and b in cosine]
            for a, b in visible:
                graph[a].add(b)
                graph[b].add(a)
            pending = list(scope)
            while pending:
                unseen = graph[pending.pop()] - scope
                scope.update(unseen)
                pending.extend(unseen)
            links = [(a, b) for a, b in visible if a in scope]
    hits = []
    for key, score in scores.items():
        p = passages[key]
        note = p["note"]
        hits.append(Hit(key, note, index.info[note][0], p["source_id"], float(score),
                        lexical.get(key, 0.0), parents.get(note)))
    return hits, scope, links
