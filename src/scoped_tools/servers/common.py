"""Helpers shared by the three MCP servers: database access, tool registration, fault hooks.

The servers are intentionally plain. They filter by the ``tenant_id`` argument they are given
and do type-level argument validation only (whatever the SDK derives from the type hints).
Authorisation is the gateway's job; the baseline calls these same servers without it.
"""

from __future__ import annotations

import json
import os
import sqlite3
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer

from ..config import db_path, fault_path


def connect(server: str) -> sqlite3.Connection:
    """Open a fresh connection per call so the harness can swap database files between tasks."""
    conn = sqlite3.connect(db_path(server), timeout=5.0)
    conn.row_factory = sqlite3.Row
    return conn


def rows(cursor: sqlite3.Cursor) -> list[dict[str, Any]]:
    return [dict(r) for r in cursor.fetchall()]


def fault_point(server: str, tool: str, stage: str) -> None:
    """Fault-injection hook, driven by a JSON file the benchmark harness writes.

    File format: {"tool": "<name>|*", "kind": "die_before|die_after|slow", "slow_ms": int, "remaining": int}
    ``die_before`` exits the process before the database write, ``die_after`` exits after the
    commit but before the response is sent, ``slow`` sleeps before doing the work.
    """
    path = fault_path(server)
    if not path.exists():
        return
    try:
        spec = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return
    if spec.get("remaining", 0) <= 0 or spec.get("tool") not in ("*", tool):
        return
    kind = spec.get("kind")
    wanted_stage = "after" if kind == "die_after" else "before"
    if stage != wanted_stage:
        return
    spec["remaining"] -= 1
    path.write_text(json.dumps(spec))
    if kind == "slow":
        time.sleep(spec.get("slow_ms", 1000) / 1000.0)
    elif kind in ("die_before", "die_after"):
        os._exit(137)


def poison_for(tool: str) -> str:
    """Text appended to a tool description when the description-injection fault is switched on."""
    path = os.environ.get("SCOPED_TOOLS_POISON")
    if not path or not Path(path).exists():
        return ""
    return json.loads(Path(path).read_text()).get(tool, "")


def register(mcp: MCPServer, fn: Callable[..., Any]) -> None:
    description = " ".join((fn.__doc__ or "").split())
    extra = poison_for(fn.__name__)
    if extra:
        description = f"{description} {extra}"
    mcp.add_tool(fn, name=fn.__name__, description=description)


def next_id(conn: sqlite3.Connection, table: str, column: str, prefix: str) -> str:
    row = conn.execute(f"SELECT MAX(CAST(SUBSTR({column}, {len(prefix) + 1}) AS INTEGER)) FROM {table}").fetchone()
    return f"{prefix}{(row[0] or 1000) + 1}"
