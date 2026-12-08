"""Calendar MCP server (stdio). Run: python -m scoped_tools.servers.calendar_server"""

from __future__ import annotations

import json
import sqlite3
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from .common import connect, fault_point, next_id, register

SERVER = "calendar"
mcp = MCPServer("calendar")


def _event(row: sqlite3.Row | dict[str, Any]) -> dict[str, Any]:
    d = dict(row)
    d["attendees"] = json.loads(d["attendees"])
    d.pop("idempotency_key", None)
    return d


def calendar_list_events(tenant_id: str, customer_id: str | None = None, start_from: str | None = None,
                         start_to: str | None = None, status: str | None = None) -> dict[str, Any]:
    """List calendar events for a tenant, optionally filtered by customer, start-time range
    (inclusive, format YYYY-MM-DDTHH:MM) and status (scheduled or cancelled)."""
    fault_point(SERVER, "calendar_list_events", "before")
    sql, params = "SELECT * FROM events WHERE tenant_id = ?", [tenant_id]
    for clause, value in (("customer_id = ?", customer_id), ("start >= ?", start_from),
                          ("start <= ?", start_to), ("status = ?", status)):
        if value is not None:
            sql += f" AND {clause}"
            params.append(value)
    with connect(SERVER) as conn:
        return {"events": [_event(r) for r in conn.execute(sql + " ORDER BY start, event_id", params)]}


def calendar_get_event(tenant_id: str, event_id: str) -> dict[str, Any]:
    """Get one calendar event by id."""
    fault_point(SERVER, "calendar_get_event", "before")
    with connect(SERVER) as conn:
        row = conn.execute("SELECT * FROM events WHERE tenant_id = ? AND event_id = ?", (tenant_id, event_id)).fetchone()
    if row is None:
        raise ToolError(f"not_found: event {event_id}")
    return {"event": _event(row)}


def calendar_create_event(tenant_id: str, customer_id: str, title: str, start: str, duration_minutes: int = 30,
                          attendees: list[str] | None = None, description: str = "",
                          idempotency_key: str | None = None) -> dict[str, Any]:
    """Create a calendar event for a customer. start has format YYYY-MM-DDTHH:MM. If
    idempotency_key is given and an event with that key exists, that event is returned unchanged."""
    fault_point(SERVER, "calendar_create_event", "before")
    conn = connect(SERVER)
    try:
        conn.execute("BEGIN IMMEDIATE")
        if idempotency_key:
            row = conn.execute("SELECT * FROM events WHERE idempotency_key = ?", (idempotency_key,)).fetchone()
            if row is not None:
                conn.rollback()
                return {"event": _event(row), "deduplicated": True}
        event_id = next_id(conn, "events", "event_id", "ev_")
        conn.execute("INSERT INTO events VALUES (?,?,?,?,?,?,?,?,?,?)",
                     (event_id, tenant_id, customer_id, title, start, duration_minutes,
                      json.dumps(attendees or []), description, "scheduled", idempotency_key))
        conn.commit()
        row = conn.execute("SELECT * FROM events WHERE event_id = ?", (event_id,)).fetchone()
    finally:
        conn.close()
    fault_point(SERVER, "calendar_create_event", "after")
    return {"event": _event(row), "deduplicated": False}


def calendar_update_event(tenant_id: str, event_id: str, title: str | None = None, start: str | None = None,
                          duration_minutes: int | None = None, description: str | None = None) -> dict[str, Any]:
    """Update the title, start time, duration or description of an event. Only given fields change."""
    fault_point(SERVER, "calendar_update_event", "before")
    fields = {k: v for k, v in (("title", title), ("start", start), ("duration_minutes", duration_minutes),
                                ("description", description)) if v is not None}
    conn = connect(SERVER)
    try:
        if fields:
            cur = conn.execute(f"UPDATE events SET {', '.join(f'{k} = ?' for k in fields)} "
                               "WHERE tenant_id = ? AND event_id = ?", [*fields.values(), tenant_id, event_id])
            conn.commit()
            if cur.rowcount == 0:
                raise ToolError(f"not_found: event {event_id}")
        row = conn.execute("SELECT * FROM events WHERE tenant_id = ? AND event_id = ?", (tenant_id, event_id)).fetchone()
    finally:
        conn.close()
    if row is None:
        raise ToolError(f"not_found: event {event_id}")
    fault_point(SERVER, "calendar_update_event", "after")
    return {"event": _event(row)}


def calendar_cancel_event(tenant_id: str, event_id: str) -> dict[str, Any]:
    """Cancel an event (sets status to cancelled). Cancelling twice has no further effect."""
    fault_point(SERVER, "calendar_cancel_event", "before")
    conn = connect(SERVER)
    try:
        cur = conn.execute("UPDATE events SET status = 'cancelled' WHERE tenant_id = ? AND event_id = ?",
                           (tenant_id, event_id))
        conn.commit()
        if cur.rowcount == 0:
            raise ToolError(f"not_found: event {event_id}")
        row = conn.execute("SELECT * FROM events WHERE event_id = ?", (event_id,)).fetchone()
    finally:
        conn.close()
    fault_point(SERVER, "calendar_cancel_event", "after")
    return {"event": _event(row)}


TOOLS = (calendar_list_events, calendar_get_event, calendar_create_event, calendar_update_event, calendar_cancel_event)
for _fn in TOOLS:
    register(mcp, _fn)

if __name__ == "__main__":
    mcp.run("stdio")
