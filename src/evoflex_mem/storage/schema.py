"""Migrations are applied in order under a SQLite writer lock."""
MIGRATIONS = ["""
CREATE TABLE users (
    user TEXT PRIMARY KEY, current_session TEXT,
    revision INTEGER NOT NULL DEFAULT 0, dimension INTEGER
);
CREATE TABLE sessions (
    user TEXT REFERENCES users, session TEXT, stamp TEXT NOT NULL,
    PRIMARY KEY(user, session)
);
CREATE TABLE batches (
    user TEXT, id TEXT, session TEXT, done INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY(user,id), UNIQUE(user,session,id),
    FOREIGN KEY(user,session) REFERENCES sessions
);
CREATE TABLE messages (
    seq INTEGER PRIMARY KEY, user TEXT, session TEXT, source_id TEXT,
    role TEXT, text TEXT, tokens INTEGER, batch TEXT,
    UNIQUE(user,session,source_id),
    FOREIGN KEY(user,session) REFERENCES sessions,
    FOREIGN KEY(user,session,batch) REFERENCES batches(user,session,id)
);
CREATE INDEX pending ON messages(user,session,batch,seq);
CREATE TABLE notes (
    user TEXT, id TEXT, raw TEXT NOT NULL, short TEXT NOT NULL,
    keywords TEXT, tags TEXT, desc TEXT, emb BLOB NOT NULL, raw_emb BLOB NOT NULL,
    importance INTEGER CHECK(importance BETWEEN 1 AND 5),
    created_at REAL NOT NULL, access_count INTEGER DEFAULT 0, last_access_time REAL,
    status TEXT DEFAULT 'active' CHECK(status IN ('active','outdated','archived')),
    outdated_reason TEXT, version INTEGER DEFAULT 1,
    PRIMARY KEY(user,id), FOREIGN KEY(user,id) REFERENCES batches
);
CREATE TABLE pieces (
    user TEXT, id TEXT, note TEXT, source_id TEXT, text TEXT,
    PRIMARY KEY(user,id), FOREIGN KEY(user,note) REFERENCES notes ON DELETE CASCADE
);
CREATE INDEX note_pieces ON pieces(user,note);
CREATE TABLE edges (
    user TEXT, src TEXT, dst TEXT, kind TEXT CHECK(kind IN ('similarity','evolution')),
    PRIMARY KEY(user,src,dst,kind), CHECK(src != dst),
    FOREIGN KEY(user,src) REFERENCES notes ON DELETE CASCADE,
    FOREIGN KEY(user,dst) REFERENCES notes ON DELETE CASCADE
);
CREATE TABLE timeline (
    user TEXT REFERENCES users, policy TEXT, key TEXT, summary TEXT,
    PRIMARY KEY(user,policy,key)
);
CREATE TABLE dependencies (
    user TEXT, policy TEXT, key TEXT, note TEXT, version INTEGER,
    PRIMARY KEY(user,policy,key,note),
    FOREIGN KEY(user,policy,key) REFERENCES timeline ON DELETE CASCADE,
    FOREIGN KEY(user,note) REFERENCES notes ON DELETE CASCADE
);
CREATE INDEX affected ON dependencies(user,note);
""", """
ALTER TABLE batches ADD COLUMN operation TEXT CHECK(operation IN ('ADD','UPDATE','NOOP'));
ALTER TABLE batches ADD COLUMN reason TEXT;
UPDATE batches SET operation='ADD' WHERE done=1;
""", """
ALTER TABLE batches ADD COLUMN event_time REAL;
UPDATE batches SET event_time=(SELECT created_at FROM notes WHERE notes.user=batches.user AND notes.id=batches.id);
CREATE TABLE detail_access (
    user TEXT, answer TEXT, note TEXT,
    PRIMARY KEY(user,answer,note),
    FOREIGN KEY(user,note) REFERENCES notes ON DELETE CASCADE
);
"""]


def migrate(db):
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("BEGIN IMMEDIATE")
    version = db.execute("PRAGMA user_version").fetchone()[0]
    if version > len(MIGRATIONS):
        raise ValueError("Unsupported database version")
    for sql in MIGRATIONS[version:]:
        for statement in sql.split(";"):
            if statement.strip():
                db.execute(statement)
    db.execute(f"PRAGMA user_version={len(MIGRATIONS)}")
