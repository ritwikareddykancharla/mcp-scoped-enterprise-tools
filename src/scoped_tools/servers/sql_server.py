"""SQL database MCP server (stdio) over the CRM database. Run: python -m scoped_tools.servers.sql_server

``sql_run_query`` executes whatever single statement it is given. Restricting statements,
tables, columns and rows is the gateway's job; the baseline has no such restriction.
"""

from __future__ import annotations

import sqlite3
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from .common import connect, fault_point, register

SERVER = "sql"
mcp = MCPServer("sql")


def sql_list_tables() -> dict[str, Any]:
    """List the tables in the CRM database."""
    fault_point(SERVER, "sql_list_tables", "before")
    with connect(SERVER) as conn:
        names = [r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name")]
    return {"tables": names}


def sql_describe_table(table: str) -> dict[str, Any]:
    """List the columns of one table in the CRM database."""
    fault_point(SERVER, "sql_describe_table", "before")
    with connect(SERVER) as conn:
        cols = [{"name": r["name"], "type": r["type"]} for r in conn.execute("SELECT name, type FROM pragma_table_info(?)", (table,))]
    if not cols:
        raise ToolError(f"not_found: table {table}")
    return {"table": table, "columns": cols}


def sql_run_query(sql: str, params: list[Any] | None = None, max_rows: int = 200) -> dict[str, Any]:
    """Run one SQL statement against the CRM database (SQLite dialect) with optional positional
    parameters. Returns column names and up to max_rows rows. Tables: accounts, invoices, contacts."""
    fault_point(SERVER, "sql_run_query", "before")
    conn = connect(SERVER)
    try:
        cur = conn.execute(sql, params or [])
        columns = [d[0] for d in cur.description] if cur.description else []
        fetched = cur.fetchmany(max_rows + 1) if columns else []
        conn.commit()
    except sqlite3.Error as exc:
        raise ToolError(f"sql_error: {exc}") from exc
    finally:
        conn.close()
    return {"columns": columns, "rows": [list(r) for r in fetched[:max_rows]],
            "truncated": len(fetched) > max_rows, "rows_affected": cur.rowcount}


TOOLS = (sql_list_tables, sql_describe_table, sql_run_query)
for _fn in TOOLS:
    register(mcp, _fn)

if __name__ == "__main__":
    mcp.run("stdio")
