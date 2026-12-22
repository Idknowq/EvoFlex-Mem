"""Durable online and offline ingestion. The writer and encoder are injectable."""
import os
import sqlite3
import time
from contextlib import contextmanager
from copy import copy
from pathlib import Path
from tempfile import TemporaryDirectory

import tiktoken

from evoflex_mem.config import MemoryConfig
from evoflex_mem.llm.vectors import metadata_vector, raw_vector
from evoflex_mem.memory.gate import decide
from evoflex_mem.memory.records import Chunk, Fields, Turn, normalized
from evoflex_mem.render.timeline import render
from evoflex_mem.retrieval.pipeline import retrieve
from evoflex_mem.storage.store import Store


class MemoryEngine:
    def __init__(self, run_dir, *, writer=None, complete=None, encode=None, encode_raw=None,
                 config=MemoryConfig(), database=None, clock=time.time, source_time=None,
                 merge=None, merge_namespace=None, router=None):
        self.router = router
        if (writer is None) == (complete is None):
            raise ValueError("Supply either a precomputed writer or a gate completion function")
        self.complete = complete
        directory = Path(run_dir)
        config.snapshot(directory)
        self.config = config
        self.store = Store(database or directory / "memory.sqlite", clock=clock, source_time=source_time)
        if merge is not None and not merge_namespace:
            raise ValueError("Specify a model/prompt version for timeline caching")
        self.merge = merge or self._summarize
        self.merge_namespace = merge_namespace or "extractive-v1"
        self.encode = encode or metadata_vector
        self.encode_raw = encode_raw or encode or raw_vector
        self.writer = writer
        os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(Path.home() / ".cache/tiktoken"))
        self.tokenizer = tiktoken.get_encoding("o200k_base")

    def _cost(self, turn):
        # Match the upstream 4-token per-message overhead. Reply priming belongs to the prompt.
        return 4 + len(self.tokenizer.encode_ordinary(turn.text))

    def append(self, user, session, turn: Turn):
        self.store.append(user, Chunk(session, (turn,)), [self._cost(turn)], window=self.config.window_tokens)
        return self.drain(user)

    def switch(self, user, session):
        self.store.append(user, Chunk(session, ()), [], window=self.config.window_tokens)
        return self.drain(user)

    def flush(self, user, session):
        self.store.flush(user, session)
        return self.drain(user)

    def offline(self, user, chunks):
        for chunk in chunks:
            self.store.append(user, chunk, [self._cost(t) for t in chunk.turns])
        return self.drain(user)

    def drain(self, user):
        if self.complete is None:
            return self._drain(user)
        with self.store.writer_lock(user):
            return self._drain(user)

    def _drain(self, user):
        written = []
        for batch, chunk in list(self.store.pending(user)):
            if self.writer is not None:
                # Phase 2 imports already-extracted notes without model calls.
                if self._save(user, batch, chunk, self.writer(chunk)):
                    written.append(batch)
                continue
            self.maintain(user)
            raw_emb = normalized(self.encode_raw(chunk.raw))
            revision, candidates = self.store.candidates(user, chunk.raw, raw_emb, self.config)
            decision = decide(self.complete, chunk, candidates, self.config)
            if decision.operation == "NOOP":
                self.store.skip(user, batch, chunk.session, revision, decision)
                continue
            if self._save(user, batch, chunk, decision.note, raw_emb=raw_emb,
                          revision=revision, decision=decision):
                written.append(batch)
        return written

    def edit(self, user, note, version, chunk: Chunk, fields: Fields):
        """Explicit edits change the note and pieces but preserve original messages."""
        return self._save(user, note, chunk, fields, version)

    def _save(self, user, batch, chunk, fields, version=None, *, raw_emb=None,
              revision=None, decision=None):
        if not chunk.turns:
            raise ValueError("Empty note")
        pieces = [(t.source_id, p) for t in chunk.turns for p in self._split(t.line)]
        emb = normalized(self.encode(fields.metadata))
        if raw_emb is None:
            raw_emb = normalized(self.encode_raw(chunk.raw))
        neighbors = []
        if decision:
            matches = self.store.nearest(user, emb, 3 + len(decision.targets), raw=False)
            neighbors = [key for key, _ in matches if key not in decision.targets][:3]
        return self.store.save(user, batch, chunk, fields, emb, raw_emb, pieces, edit_version=version,
                               revision=revision, decision=decision, neighbors=neighbors)

    def _split(self, line):
        # Split within a turn at Unicode boundaries, preferring whitespace.
        while len(self.tokenizer.encode_ordinary(line)) > 150:
            left, right = 0, len(line)
            while left + 1 < right:
                mid = (left + right) // 2
                if len(self.tokenizer.encode_ordinary(line[:mid])) <= 150:
                    left = mid
                else:
                    right = mid
            cut = line.rfind(" ", 0, left) + 1 or left
            yield line[:cut]
            line = line[cut:]
        if line:
            yield line

    def _summarize(self, records):
        # Offline fallback. Keep a prefix of each child when no LLM merger is configured.
        return " | ".join(self.tokenizer.decode(self.tokenizer.encode_ordinary(line)[:32], errors="ignore")
                          for line in records.split("\n\n"))

    def retrieve(self, user, query, *, session=None, answer_id=None, allowance=None, prompt=None):
        return retrieve(self, user, query, session=session, answer_id=answer_id,
                        allowance=allowance, prompt=prompt)

    def maintain(self, user):
        return self.store.maintain(user, self.config)

    def timeline(self, user, allowance, *, history=False, cache=True):
        self.maintain(user)
        return render(self.store, user, allowance, self.tokenizer, self.merge, self.merge_namespace,
                      history=history, cache=cache)

    @contextmanager
    def independent_question(self, *, clock=None):
        """Run one evaluation question on a private backup, including the access log."""
        with TemporaryDirectory() as directory:
            path = Path(directory) / "question.sqlite"
            with self.store.connection() as source:
                target = sqlite3.connect(path)
                try:
                    source.backup(target)
                finally:
                    target.close()
            question = copy(self)
            question.store = Store(path, clock=clock or copy(self.store.clock), source_time=self.store.source_time)
            yield question
