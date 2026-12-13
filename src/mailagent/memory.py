"""Local SQLite memory.

v1 kept no memory. v2 stores, per email:
* which Gmail thread it belongs to (Gmail's own threadId, so replies from other
  people stay in the same conversation),
* every action the agent took and whether it worked,
* how many times processing failed, so a broken email is escalated instead of
  being retried forever.
"""
import sqlite3
from datetime import datetime, timezone

SCHEMA = """
CREATE TABLE IF NOT EXISTS messages (
    message_id   TEXT PRIMARY KEY,
    thread_id    TEXT NOT NULL,
    sender       TEXT,
    subject      TEXT,
    received_at  TEXT,
    body         TEXT,
    first_seen   TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_thread ON messages(thread_id);

CREATE TABLE IF NOT EXISTS actions (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    message_id  TEXT NOT NULL,
    action      TEXT NOT NULL,
    ok          INTEGER NOT NULL,
    detail      TEXT,
    at          TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS attempts (
    message_id  TEXT PRIMARY KEY,
    failures    INTEGER NOT NULL DEFAULT 0
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Memory:
    def __init__(self, path: str = "mailagent.db"):
        self.conn = sqlite3.connect(path)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)

    def close(self):
        self.conn.close()

    # ---- messages ----
    def remember(self, email) -> None:
        self.conn.execute(
            "INSERT OR IGNORE INTO messages VALUES (?,?,?,?,?,?,?)",
            (email.id, email.thread_id, email.sender, email.subject,
             email.received_at.isoformat(), email.body[:4000], _now()),
        )
        self.conn.commit()

    def thread_messages(self, thread_id: str, exclude_id: str | None = None) -> list[sqlite3.Row]:
        rows = self.conn.execute(
            "SELECT * FROM messages WHERE thread_id=? ORDER BY received_at", (thread_id,)
        ).fetchall()
        return [r for r in rows if r["message_id"] != exclude_id]

    # ---- actions ----
    def log_action(self, message_id: str, action: str, ok: bool, detail: str = "") -> None:
        self.conn.execute(
            "INSERT INTO actions (message_id, action, ok, detail, at) VALUES (?,?,?,?,?)",
            (message_id, action, int(ok), detail[:500], _now()),
        )
        self.conn.commit()

    def actions_for(self, message_id: str) -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT * FROM actions WHERE message_id=? ORDER BY id", (message_id,)
        ).fetchall()

    # ---- retry counting ----
    def failures(self, message_id: str) -> int:
        row = self.conn.execute("SELECT failures FROM attempts WHERE message_id=?", (message_id,)).fetchone()
        return row["failures"] if row else 0

    def record_failure(self, message_id: str) -> int:
        self.conn.execute(
            "INSERT INTO attempts (message_id, failures) VALUES (?, 1) "
            "ON CONFLICT(message_id) DO UPDATE SET failures = failures + 1",
            (message_id,),
        )
        self.conn.commit()
        return self.failures(message_id)
