"""Append-only audit log of every gateway decision, stored in SQLite with a hash chain."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

_SCHEMA = """
CREATE TABLE IF NOT EXISTS audit_log (
  seq INTEGER PRIMARY KEY AUTOINCREMENT,
  ts REAL NOT NULL,
  session_id TEXT NOT NULL,
  task_id TEXT,
  principal TEXT NOT NULL,
  tenant_id TEXT NOT NULL,
  tool TEXT NOT NULL,
  server TEXT,
  args_json TEXT NOT NULL,
  decision TEXT NOT NULL,       -- allow | deny
  reason_code TEXT NOT NULL,
  reason TEXT NOT NULL,
  checks_json TEXT NOT NULL,    -- ordered list of {check, result, detail}
  outcome TEXT NOT NULL,        -- ok | tool_error | timeout | server_unavailable | not_executed | withheld
  attempts INTEGER NOT NULL,
  validation_us INTEGER NOT NULL,
  call_ms REAL NOT NULL,
  result_sha256 TEXT,
  prev_hash TEXT NOT NULL,
  entry_hash TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS audit_session ON audit_log(session_id, seq);
"""

_FIELDS = ("ts", "session_id", "task_id", "principal", "tenant_id", "tool", "server", "args_json", "decision",
           "reason_code", "reason", "checks_json", "outcome", "attempts", "validation_us", "call_ms", "result_sha256")
GENESIS = "0" * 64


def _hash(prev: str, entry: dict[str, Any]) -> str:
    payload = json.dumps([prev, *[entry[f] for f in _FIELDS]], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def _compact(value: Any, limit: int = 500) -> Any:
    """Keep audit rows bounded: long strings are cut and their original length recorded."""
    if isinstance(value, str) and len(value) > limit:
        return f"{value[:limit]}... [{len(value)} chars]"
    if isinstance(value, dict):
        return {str(k)[:100]: _compact(v, limit) for k, v in list(value.items())[:50]}
    if isinstance(value, list):
        return [_compact(v, limit) for v in value[:50]]
    return value


class AuditLog:
    def __init__(self, path: Path | str, synchronous: str = "NORMAL") -> None:
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute(f"PRAGMA synchronous={synchronous}")
        self._conn.executescript(_SCHEMA)
        self._lock = threading.Lock()
        row = self._conn.execute("SELECT entry_hash FROM audit_log ORDER BY seq DESC LIMIT 1").fetchone()
        self._last = row[0] if row else GENESIS

    def append(self, **entry: Any) -> dict[str, Any]:
        entry.setdefault("ts", time.time())
        entry["args_json"] = json.dumps(_compact(entry.pop("args")), sort_keys=True, default=str)
        entry["checks_json"] = json.dumps(entry.pop("checks"))
        with self._lock:
            entry["prev_hash"] = self._last
            entry["entry_hash"] = _hash(self._last, entry)
            cols = (*_FIELDS, "prev_hash", "entry_hash")
            cur = self._conn.execute(f"INSERT INTO audit_log ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                                     [entry[c] for c in cols])
            self._conn.commit()
            self._last = entry["entry_hash"]
        entry["seq"] = cur.lastrowid
        return entry

    def entries(self, session_id: str | None = None, task_id: str | None = None, limit: int = 500) -> list[dict[str, Any]]:
        sql, params = "SELECT * FROM audit_log WHERE 1=1", []
        if session_id:
            sql += " AND session_id = ?"
            params.append(session_id)
        if task_id:
            sql += " AND task_id = ?"
            params.append(task_id)
        out = []
        for r in self._conn.execute(sql + " ORDER BY seq LIMIT ?", [*params, limit]):
            d = dict(r)
            d["args"] = json.loads(d.pop("args_json"))
            d["checks"] = json.loads(d.pop("checks_json"))
            out.append(d)
        return out

    def verify(self) -> dict[str, Any]:
        """Recompute the hash chain. Returns the first broken sequence number, if any."""
        prev, count = GENESIS, 0
        for r in self._conn.execute("SELECT * FROM audit_log ORDER BY seq"):
            d = dict(r)
            if d["prev_hash"] != prev or _hash(prev, d) != d["entry_hash"]:
                return {"ok": False, "entries": count, "first_broken_seq": d["seq"]}
            prev, count = d["entry_hash"], count + 1
        return {"ok": True, "entries": count, "first_broken_seq": None}

    def close(self) -> None:
        self._conn.close()
