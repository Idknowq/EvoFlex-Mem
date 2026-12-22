"""Durable online and offline ingestion. The writer and encoder are injectable."""
import os
from pathlib import Path

import tiktoken

from evoflex_mem.config import MemoryConfig
from evoflex_mem.llm.vectors import metadata_vector, raw_vector
from evoflex_mem.memory.gate import decide
from evoflex_mem.memory.records import Chunk, Fields, Turn, normalized
from evoflex_mem.storage.store import Store


class MemoryEngine:
    def __init__(self, run_dir, *, writer=None, complete=None, encode=None, encode_raw=None,
                 config=MemoryConfig(), database=None):
        if (writer is None) == (complete is None):
            raise ValueError("Supply either a precomputed writer or a gate completion function")
        self.complete = complete
        directory = Path(run_dir)
        config.snapshot(directory)
        self.config = config
        self.store = Store(database or directory / "memory.sqlite")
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
