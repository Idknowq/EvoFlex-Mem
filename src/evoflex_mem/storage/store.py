"""SQLite owns the data. User revisions also detect commits from other processes."""
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from threading import RLock
import time
from uuid import uuid4

from evoflex_mem.memory.lifecycle import activity
from evoflex_mem.memory.records import Chunk, Turn
from evoflex_mem.retrieval.index import Index
from evoflex_mem.storage.schema import migrate


class StaleDecision(RuntimeError):
    """The user's memory changed while the writer was running. Retry the pending batch."""


class Store:
    def __init__(self, path, *, clock=time.time, source_time=None):
        self.clock = clock
        self.source_time = source_time
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._indexes = {}
        self._lock = RLock()
        with self.connection() as db:
            migrate(db)
        with self.connection() as db:
            for row in db.execute("SELECT user FROM users"):
                self._index(row[0])

    @contextmanager
    def connection(self, write=False):
        db = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA foreign_keys=ON")
            if write:
                db.execute("BEGIN IMMEDIATE")
            yield db
            db.commit()
        finally:
            db.close()  # uncommitted writes roll back on errors

    def _index(self, user, *, history=False):
        with self._lock, self.connection() as db:
            db.execute("BEGIN")
            row = db.execute("SELECT revision FROM users WHERE user=?", (user,)).fetchone()
            if not row:
                return Index([], [])
            revision = row[0]
            cached = self._indexes.get(user)
            if not history and cached and cached[0] == revision:
                return cached[1]
            # Historical queries use a separate view and never replace the active index.
            status = "n.status!='archived'" if history else "n.status='active'"
            notes = db.execute(
                "SELECT n.id,n.raw,n.emb,n.raw_emb,n.status,b.session,s.stamp FROM notes n "
                "JOIN batches b USING(user,id) JOIN sessions s USING(user,session) "
                f"WHERE n.user=? AND {status} ORDER BY b.event_time,b.rowid", (user,)).fetchall()
            pieces = db.execute(
                "SELECT p.id,p.note,p.source_id,p.text FROM pieces p JOIN notes n "
                f"ON p.user=n.user AND p.note=n.id WHERE p.user=? AND {status} ORDER BY p.rowid", (user,))
            index = Index(notes, pieces, revision)
            if not history:
                self._indexes[user] = revision, index
            return index

    def retrieval_index(self, user, *, history=False):
        return self._index(user, history=history)

    def candidates(self, user, query, vector, config):
        index = self._index(user)
        return index.revision, index.candidates(query, vector, config) if config.gating else {}

    def edges(self, user, kind):
        with self.connection() as db:
            return [tuple(row) for row in db.execute(
                "SELECT src,dst FROM edges WHERE user=? AND kind=? ORDER BY rowid", (user, kind))]

    def decisions(self, user):
        with self.connection() as db:
            return [dict(row) for row in db.execute(
                "SELECT id,session,operation,reason FROM batches WHERE user=? AND done=1 ORDER BY rowid", (user,))]

    def search(self, user, query, k=5, *, pieces=False):
        index = self._index(user)
        return (index.pieces if pieces else index.notes).search(query, k)

    def nearest(self, user, vector, k=5, *, raw=True):
        return self._index(user).nearest(vector, k, raw)

    def notes(self, user):
        with self.connection() as db:
            rows = db.execute("SELECT n.*,b.session,s.stamp FROM notes n JOIN batches b USING(user,id) "
                              "JOIN sessions s USING(user,session) WHERE user=? ORDER BY b.rowid", (user,))
            return [dict(r) for r in rows]

    def pieces(self, user, note):
        with self.connection() as db:
            return [dict(r) for r in db.execute("SELECT * FROM pieces WHERE user=? AND note=? ORDER BY rowid",
                                                (user, note))]

    @staticmethod
    def _turn(row):
        return Turn(row["source_id"], row["role"], row["text"])

    def recent(self, user, session):
        with self.connection() as db:
            return [self._turn(r) for r in db.execute(
                "SELECT * FROM messages WHERE user=? AND session=? AND batch IS NULL ORDER BY seq",
                (user, session))]

    @staticmethod
    def _queue(db, user, session, rows):
        if not rows:
            return
        batch = uuid4().hex
        db.execute("INSERT INTO batches(user,id,session) VALUES(?,?,?)", (user, batch, session))
        db.executemany("UPDATE messages SET batch=? WHERE user=? AND seq=?",
                       [(batch, user, r["seq"]) for r in rows])

    def append(self, user, chunk, costs, *, window=None):
        """Atomically enqueue one offline unit or advance the durable online window."""
        session = chunk.session
        if not user or not session or len(costs) != len(chunk.turns):
            raise ValueError("Invalid user, session or turn costs")
        if len({t.source_id for t in chunk.turns}) != len(chunk.turns):
            raise ValueError("Duplicate source IDs within one chunk")
        with self.connection(True) as db:
            db.execute("INSERT OR IGNORE INTO users(user) VALUES(?)", (user,))
            db.execute("INSERT OR IGNORE INTO sessions VALUES(?,?,?)", (user, session, chunk.timestamp))
            fresh = []
            for turn, cost in zip(chunk.turns, costs):
                key = (user, session, turn.source_id)
                old = db.execute("SELECT * FROM messages WHERE user=? AND session=? AND source_id=?", key).fetchone()
                if old:
                    if self._turn(old) != turn:
                        raise ValueError("Source ID reused for different content")
                    continue
                inserted = db.execute("INSERT INTO messages(user,session,source_id,role,text,tokens) VALUES(?,?,?,?,?,?)",
                           (*key, turn.role, turn.text, cost))
                fresh.append({"seq": inserted.lastrowid})
            if window is None:
                if fresh and len(fresh) != len(chunk.turns):
                    raise ValueError("Overlapping offline units")
                self._queue(db, user, session, fresh)
                return
            if chunk.turns and not fresh:
                return  # a retried message must not switch sessions
            old = db.execute("SELECT current_session FROM users WHERE user=?", (user,)).fetchone()[0]
            if old and old != session:
                self._evict(db, user, old, 0)
            db.execute("UPDATE users SET current_session=? WHERE user=?", (session, user))
            self._evict(db, user, session, window)

    def _evict(self, db, user, session, window):
        rows = db.execute("SELECT seq,tokens FROM messages WHERE user=? AND session=? AND batch IS NULL "
                          "ORDER BY seq", (user, session)).fetchall()
        remaining = sum(r["tokens"] for r in rows)
        cut = 0
        while remaining > window:
            remaining -= rows[cut]["tokens"]
            cut += 1
        self._queue(db, user, session, rows[:cut])

    def flush(self, user, session):
        with self.connection(True) as db:
            self._evict(db, user, session, 0)

    @contextmanager
    def writer_lock(self, user):
        """Serialize inference per database/user without holding SQLite's write lock."""
        import fcntl

        directory = self.path.parent / ".writer-locks"
        directory.mkdir(exist_ok=True)
        key = sha256(json.dumps([self.path.name, user]).encode()).hexdigest()
        with (directory / key).open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    def pending(self, user):
        with self.connection() as db:
            db.execute("BEGIN")
            batches = db.execute("SELECT b.id,b.session,s.stamp FROM batches b JOIN sessions s USING(user,session) "
                                 "WHERE user=? AND done=0 ORDER BY b.rowid", (user,))
            for batch, session, stamp in batches:
                rows = db.execute("SELECT * FROM messages WHERE user=? AND batch=? ORDER BY seq", (user, batch))
                yield batch, Chunk(session, tuple(self._turn(r) for r in rows), stamp)

    @staticmethod
    def _invalidate(db, user, note):
        db.execute("DELETE FROM timeline WHERE user=? AND (policy,key) IN "
                   "(SELECT policy,key FROM dependencies WHERE user=? AND note=?)", (user, user, note))
        db.execute("UPDATE users SET revision=revision+1 WHERE user=?", (user,))

    @staticmethod
    def _claim(db, user, batch, session, revision, decision):
        claimed = db.execute("UPDATE batches SET done=1,operation=?,reason=? "
                             "WHERE user=? AND id=? AND session=? AND done=0",
                             (decision.operation if decision else "ADD", decision.reason if decision else None,
                              user, batch, session))
        if not claimed.rowcount:
            return False
        if revision is not None:
            current = Store._revision(db, user)
            if current != revision:
                raise StaleDecision("Memory changed during inference")
        return True

    def skip(self, user, batch, session, revision, decision):
        if decision.operation != "NOOP":
            raise ValueError("Only NOOP may skip storage")
        with self.connection(True) as db:
            self._claim(db, user, batch, session, revision, decision)

    def save(self, user, batch, chunk, fields, emb, raw_emb, pieces, *, edit_version=None,
             revision=None, decision=None, neighbors=()):
        """An idempotent consumer. A competing worker may already have committed the batch."""
        if emb.shape != raw_emb.shape:
            raise ValueError("Embedding dimensions differ")
        with self.connection(True) as db:
            if edit_version is not None and not db.execute(
                    "SELECT 1 FROM batches WHERE user=? AND id=? AND session=?",
                    (user, batch, chunk.session)).fetchone():
                raise ValueError("Note does not belong to this session")
            if edit_version is None:
                if not self._claim(db, user, batch, chunk.session, revision, decision):
                    return False
            dim = db.execute("SELECT dimension FROM users WHERE user=?", (user,)).fetchone()
            if not dim or dim[0] not in (None, len(emb)):
                raise ValueError("Embedding dimension mismatch")
            db.execute("UPDATE users SET dimension=? WHERE user=?", (len(emb), user))
            values = (chunk.raw, fields.short, json.dumps(fields.keywords), json.dumps(fields.tags),
                      fields.desc, emb.tobytes(), raw_emb.tobytes(), fields.importance)
            if edit_version is None:
                created = self.source_time(chunk.timestamp) if self.source_time and chunk.timestamp else self.clock()
                db.execute("UPDATE batches SET event_time=? WHERE user=? AND id=?", (created, user, batch))
                db.execute("INSERT INTO notes(raw,short,keywords,tags,desc,emb,raw_emb,importance,user,id,created_at)"
                           " VALUES(?,?,?,?,?,?,?,?,?,?,?)", (*values, user, batch, created))
            else:
                updated = db.execute("UPDATE notes SET raw=?,short=?,keywords=?,tags=?,desc=?,emb=?,raw_emb=?,"
                                     "importance=?,version=version+1 WHERE user=? AND id=? AND version=?",
                                     (*values, user, batch, edit_version))
                if not updated.rowcount:
                    raise ValueError("Missing or stale note")
                db.execute("DELETE FROM pieces WHERE user=? AND note=?", (user, batch))
            db.executemany("INSERT INTO pieces VALUES(?,?,?,?,?)",
                           [(user, f"{batch}:{i}", batch, source, text)
                            for i, (source, text) in enumerate(pieces)])
            if decision:
                for target in decision.targets:
                    updated = db.execute(
                        "UPDATE notes SET status='outdated', outdated_reason=?, version=version+1 "
                        "WHERE user=? AND id=? AND status='active'", (decision.reason, user, target))
                    if not updated.rowcount:
                        raise StaleDecision("Target is no longer active")
                    db.execute("INSERT INTO edges VALUES(?,?,?,'evolution')", (user, target, batch))
                    self._invalidate(db, user, target)
            for other in neighbors:
                db.executemany("INSERT INTO edges VALUES(?,?,?,'similarity')",
                               [(user, batch, other), (user, other, batch)])
            self._invalidate(db, user, batch)
        return True

    def delete(self, user, note):
        with self.connection(True) as db:
            self._invalidate(db, user, note)
            db.execute("DELETE FROM notes WHERE user=? AND id=?", (user, note))

    def status(self, user, note, status, reason=None):
        with self.connection(True) as db:
            updated = db.execute("UPDATE notes SET status=?,outdated_reason=?,version=version+1 WHERE user=? AND id=?",
                                 (status, reason, user, note))
            if not updated.rowcount:
                raise KeyError(note)
            self._invalidate(db, user, note)

    def cache(self, user, policy, key, summary, versions):
        """Pass all leaf versions, including leaves inherited from nested merges."""
        if not versions:
            raise ValueError("Missing timeline dependencies")
        with self.connection(True) as db:
            db.execute("INSERT OR REPLACE INTO timeline VALUES(?,?,?,?)", (user, policy, key, summary))
            for note, version in versions.items():
                row = db.execute("SELECT version FROM notes WHERE user=? AND id=?", (user, note)).fetchone()
                if not row or row[0] != version:
                    raise ValueError("Stale timeline dependency")
                db.execute("INSERT INTO dependencies VALUES(?,?,?,?,?)", (user, policy, key, note, version))

    def cached(self, user, policy, key):
        with self.connection() as db:
            row = db.execute("SELECT summary FROM timeline WHERE user=? AND policy=? AND key=?",
                             (user, policy, key)).fetchone()
            return row[0] if row else None

    def record_details(self, user, answer, note_ids):
        """Call only with final, displayed details. Repeated delivery is idempotent."""
        if not answer:
            raise ValueError("A stable answer ID is required")
        counted = []
        with self.connection(True) as db:
            now = self.clock()
            for note in dict.fromkeys(note_ids):
                event = db.execute(
                    "INSERT OR IGNORE INTO detail_access SELECT user,?,id FROM notes "
                    "WHERE user=? AND id=? AND status!='archived'", (answer, user, note))
                if event.rowcount:
                    db.execute("UPDATE notes SET access_count=access_count+1,last_access_time=? "
                               "WHERE user=? AND id=?", (now, user, note))
                    counted.append(note)
        return counted

    def maintain(self, user, config):
        """Score and archive in the same transaction as dependency invalidation."""
        if not config.decay:
            return []
        with self.connection(True) as db:
            now = self.clock()
            rows = db.execute("SELECT id,importance,access_count,last_access_time,created_at "
                              "FROM notes WHERE user=? AND status='active' ORDER BY rowid", (user,))
            expired = [r["id"] for r in rows if activity(r, now, config.half_life_days) < config.archive_threshold]
            for note in expired:
                db.execute("UPDATE notes SET status='archived',version=version+1 WHERE user=? AND id=?",
                           (user, note))
                self._invalidate(db, user, note)
        return expired

    def timeline_slots(self, user):
        # Retain positions of removed notes so later groups keep their cache keys.
        with self.connection() as db:
            db.execute("BEGIN")
            revision = self._revision(db, user)
            return revision, db.execute(
                "SELECT n.id,n.short,n.version,n.status,n.created_at,s.stamp "
                "FROM batches b JOIN sessions s USING(user,session) LEFT JOIN notes n USING(user,id) "
                "WHERE b.user=? AND b.operation IN ('ADD','UPDATE') ORDER BY b.event_time,b.rowid", (user,)).fetchall()

    @staticmethod
    def _revision(db, user):
        row = db.execute("SELECT revision FROM users WHERE user=?", (user,)).fetchone()
        return row[0] if row else 0

    def check_revision(self, user, revision):
        with self.connection() as db:
            if self._revision(db, user) != revision:
                raise StaleDecision("Memory changed while rendering the timeline")
