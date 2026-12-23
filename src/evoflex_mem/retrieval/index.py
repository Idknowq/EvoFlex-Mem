"""Per-user search over active notes and their source pieces."""
from collections import Counter, defaultdict
from math import log1p
import re

import numpy as np

from evoflex_mem.memory.records import normalized


def terms(text):
    return re.findall(r"[\u3400-\u9fff]|[^\W_\u3400-\u9fff]+", text.casefold())


class BM25:
    def __init__(self, docs):
        self.length = {}
        self.postings = defaultdict(dict)
        for key, text in docs:
            words = terms(text)
            self.length[key] = len(words)
            for word, count in Counter(words).items():
                self.postings[word][key] = count
        self.avg = sum(self.length.values()) / max(1, len(self.length))

    def search(self, query, k):
        scores = Counter()
        for word in sorted(set(terms(query))):
            matches = self.postings.get(word, {})
            idf = log1p((len(self.length) - len(matches) + 0.5) / (len(matches) + 0.5))
            for key, tf in matches.items():
                norm = 0.25 + 0.75 * self.length[key] / self.avg
                scores[key] += idf * tf * 2.2 / (tf + 1.2 * norm)
        return scores.most_common(k)


class Index:
    def __init__(self, notes, pieces, revision=0):
        self.revision = revision
        self.raw = {n["id"]: n["raw"] for n in notes}
        self.ids = [n["id"] for n in notes]
        self.notes = BM25((n["id"], n["raw"]) for n in notes)
        self.info = {n["id"]: (n["session"], n["stamp"], n["status"]) for n in notes}
        self.passages = {p["id"]: dict(p) for p in pieces}
        self.pieces = BM25((key, p["text"]) for key, p in self.passages.items())
        self.vectors = {field: np.array([np.frombuffer(n[field], np.float32) for n in notes])
                        for field in ("raw_emb", "emb")}

    def nearest(self, vector, k, raw):
        if not self.ids:
            return []
        scores = self.vectors["raw_emb" if raw else "emb"] @ normalized(vector)
        return [(self.ids[i], float(scores[i])) for i in np.argsort(-scores, kind="stable")[:k]]

    def candidates(self, query, vector, config):
        """Fuse the top lexical and raw-vector matches by reciprocal rank."""
        k = config.candidates
        scores = Counter()
        for matches in (self.notes.search(query, k), self.nearest(vector, k, raw=True)):
            for rank, (key, _) in enumerate(matches, 1):
                scores[key] += 1 / (config.gate_rrf_k + rank)
        return {key: self.raw[key] for key, _ in scores.most_common(k)}
