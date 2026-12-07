"""SQLite batch manifest: one row per input clip, updated as processing progresses.

SQLite commits are atomic, so an interrupted batch (Ctrl+C, crash, power loss) leaves
every row in a consistent state; rows stuck in 'running' are simply retried.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS clips (
    input_path      TEXT PRIMARY KEY,
    output_path     TEXT NOT NULL,
    status          TEXT NOT NULL,          -- running | done | failed
    fingerprint     TEXT,
    settings_json   TEXT,
    started_at      REAL,
    finished_at     REAL,
    duration_s      REAL,
    error           TEXT,
    validation_json TEXT
);
"""

FINGERPRINT_BYTES = 4 * 1024 * 1024


def fingerprint(path: Path) -> str:
    """Cheap but robust source identity: size, mtime and hashes of the first/last 4 MiB."""
    st = path.stat()
    h = hashlib.sha1()
    h.update(f"{st.st_size}:{st.st_mtime_ns}".encode())
    with open(path, "rb") as f:
        h.update(f.read(FINGERPRINT_BYTES))
        if st.st_size > FINGERPRINT_BYTES:
            f.seek(max(FINGERPRINT_BYTES, st.st_size - FINGERPRINT_BYTES))
            h.update(f.read(FINGERPRINT_BYTES))
    return h.hexdigest()


class Manifest:
    def __init__(self, path: Path | None):
        self.path = path
        self.db: sqlite3.Connection | None = None
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            self.db = sqlite3.connect(str(path))
            self.db.execute("PRAGMA journal_mode=WAL")
            self.db.executescript(SCHEMA)
            self.db.commit()

    def get(self, input_path: Path) -> dict[str, Any] | None:
        if self.db is None:
            return None
        cur = self.db.execute("SELECT * FROM clips WHERE input_path = ?", (str(input_path),))
        row = cur.fetchone()
        if row is None:
            return None
        return dict(zip([d[0] for d in cur.description], row, strict=True))

    def start(self, input_path: Path, output_path: Path, fp: str, settings: dict) -> None:
        if self.db is None:
            return
        self.db.execute(
            "INSERT OR REPLACE INTO clips (input_path, output_path, status, fingerprint, settings_json, "
            "started_at, finished_at, duration_s, error, validation_json) VALUES (?,?,?,?,?,?,NULL,NULL,NULL,NULL)",
            (str(input_path), str(output_path), "running", fp, json.dumps(settings, sort_keys=True), time.time()),
        )
        self.db.commit()

    def finish(self, input_path: Path, status: str, duration_s: float, error: str | None = None,
               validation: dict | None = None) -> None:
        if self.db is None:
            return
        self.db.execute(
            "UPDATE clips SET status=?, finished_at=?, duration_s=?, error=?, validation_json=? WHERE input_path=?",
            (status, time.time(), round(duration_s, 2), error,
             json.dumps(validation, default=str) if validation is not None else None, str(input_path)),
        )
        self.db.commit()

    def close(self) -> None:
        if self.db is not None:
            self.db.close()
            self.db = None
