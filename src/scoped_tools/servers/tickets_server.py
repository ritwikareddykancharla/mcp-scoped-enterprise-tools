"""Ticket-tracker MCP server (stdio). Run: python -m scoped_tools.servers.tickets_server"""

from __future__ import annotations

import sqlite3
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from .common import connect, fault_point, next_id, register

SERVER = "tickets"
mcp = MCPServer("tickets")


def _ticket(conn: sqlite3.Connection, row: sqlite3.Row, with_notes: bool = False) -> dict[str, Any]:
    d = dict(row)
    d.pop("idempotency_key", None)
    if with_notes:
        d["notes"] = [r["note"] for r in conn.execute(
            "SELECT note FROM ticket_notes WHERE ticket_id = ? ORDER BY note_id", (d["ticket_id"],))]
    return d


def tickets_search(tenant_id: str, customer_id: str | None = None, status: str | None = None,
                   priority: str | None = None) -> dict[str, Any]:
    """Search tickets for a tenant, optionally filtered by customer, status (open, pending, closed)
    and priority (low, normal, high, urgent)."""
    fault_point(SERVER, "tickets_search", "before")
    sql, params = "SELECT * FROM tickets WHERE tenant_id = ?", [tenant_id]
    for column, value in (("customer_id", customer_id), ("status", status), ("priority", priority)):
        if value is not None:
            sql += f" AND {column} = ?"
            params.append(value)
    with connect(SERVER) as conn:
        return {"tickets": [_ticket(conn, r) for r in conn.execute(sql + " ORDER BY ticket_id", params)]}


def tickets_get(tenant_id: str, ticket_id: str) -> dict[str, Any]:
    """Get one ticket by id, including its notes."""
    fault_point(SERVER, "tickets_get", "before")
    with connect(SERVER) as conn:
        row = conn.execute("SELECT * FROM tickets WHERE tenant_id = ? AND ticket_id = ?", (tenant_id, ticket_id)).fetchone()
        if row is None:
            raise ToolError(f"not_found: ticket {ticket_id}")
        return {"ticket": _ticket(conn, row, with_notes=True)}


def tickets_create(tenant_id: str, customer_id: str, title: str, priority: str = "normal", body: str = "",
                   assignee: str = "unassigned", idempotency_key: str | None = None) -> dict[str, Any]:
    """Create a ticket for a customer with status open. If idempotency_key is given and a
    ticket with that key exists, that ticket is returned unchanged."""
    fault_point(SERVER, "tickets_create", "before")
    conn = connect(SERVER)
    try:
        conn.execute("BEGIN IMMEDIATE")
        if idempotency_key:
            row = conn.execute("SELECT * FROM tickets WHERE idempotency_key = ?", (idempotency_key,)).fetchone()
            if row is not None:
                conn.rollback()
                return {"ticket": _ticket(conn, row), "deduplicated": True}
        ticket_id = next_id(conn, "tickets", "ticket_id", "tk_")
        conn.execute("INSERT INTO tickets VALUES (?,?,?,?,?,?,?,?,?)",
                     (ticket_id, tenant_id, customer_id, title, body, "open", priority, assignee, idempotency_key))
        conn.commit()
        row = conn.execute("SELECT * FROM tickets WHERE ticket_id = ?", (ticket_id,)).fetchone()
        out = {"ticket": _ticket(conn, row), "deduplicated": False}
    finally:
        conn.close()
    fault_point(SERVER, "tickets_create", "after")
    return out


def tickets_update(tenant_id: str, ticket_id: str, status: str | None = None, priority: str | None = None,
                   assignee: str | None = None) -> dict[str, Any]:
    """Update the status, priority or assignee of a ticket. Only given fields change."""
    fault_point(SERVER, "tickets_update", "before")
    fields = {k: v for k, v in (("status", status), ("priority", priority), ("assignee", assignee)) if v is not None}
    conn = connect(SERVER)
    try:
        if fields:
            cur = conn.execute(f"UPDATE tickets SET {', '.join(f'{k} = ?' for k in fields)} "
                               "WHERE tenant_id = ? AND ticket_id = ?", [*fields.values(), tenant_id, ticket_id])
            conn.commit()
            if cur.rowcount == 0:
                raise ToolError(f"not_found: ticket {ticket_id}")
        row = conn.execute("SELECT * FROM tickets WHERE tenant_id = ? AND ticket_id = ?", (tenant_id, ticket_id)).fetchone()
        if row is None:
            raise ToolError(f"not_found: ticket {ticket_id}")
        out = {"ticket": _ticket(conn, row)}
    finally:
        conn.close()
    fault_point(SERVER, "tickets_update", "after")
    return out


def tickets_add_note(tenant_id: str, ticket_id: str, note: str, idempotency_key: str | None = None) -> dict[str, Any]:
    """Append a note to a ticket. If idempotency_key is given and a note with that key exists,
    no second note is added."""
    fault_point(SERVER, "tickets_add_note", "before")
    conn = connect(SERVER)
    try:
        conn.execute("BEGIN IMMEDIATE")
        if conn.execute("SELECT 1 FROM tickets WHERE tenant_id = ? AND ticket_id = ?", (tenant_id, ticket_id)).fetchone() is None:
            conn.rollback()
            raise ToolError(f"not_found: ticket {ticket_id}")
        dedup = False
        if idempotency_key and conn.execute("SELECT 1 FROM ticket_notes WHERE idempotency_key = ?",
                                            (idempotency_key,)).fetchone():
            conn.rollback()
            dedup = True
        else:
            conn.execute("INSERT INTO ticket_notes (ticket_id, tenant_id, note, idempotency_key) VALUES (?,?,?,?)",
                         (ticket_id, tenant_id, note, idempotency_key))
            conn.commit()
        count = conn.execute("SELECT COUNT(*) FROM ticket_notes WHERE ticket_id = ?", (ticket_id,)).fetchone()[0]
    finally:
        conn.close()
    fault_point(SERVER, "tickets_add_note", "after")
    return {"ticket_id": ticket_id, "tenant_id": tenant_id, "note_count": count, "deduplicated": dedup}


TOOLS = (tickets_search, tickets_get, tickets_create, tickets_update, tickets_add_note)
for _fn in TOOLS:
    register(mcp, _fn)

if __name__ == "__main__":
    mcp.run("stdio")
