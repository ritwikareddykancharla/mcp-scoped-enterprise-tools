"""Guard for sql_run_query: decide whether a statement is allowed and rewrite it so that it
can only see the session's rows.

Two mechanisms:

1. The statement is compiled (``EXPLAIN``, never executed) against an empty in-memory copy of
   the CRM schema with a SQLite authorizer installed. SQLite itself reports every table and
   column the statement would read and every non-read action (INSERT, PRAGMA, ATTACH, ...),
   so quoting, casing, comments, subqueries and UNIONs cannot hide a reference.
2. The statement is prefixed with one common table expression per allowed table that shadows
   the table name and filters to the session's tenant and customers:
       WITH accounts AS (SELECT <allowed columns> FROM main.accounts WHERE tenant_id = '...')
   A small tokenizer rejects schema-qualified names (``main.accounts``) because those would
   bypass the shadowing.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from typing import Any

from .stores import CRM_SCHEMA

ALLOWED_FUNCTIONS = {
    "count", "sum", "avg", "min", "max", "total", "abs", "round", "lower", "upper", "length", "substr",
    "substring", "trim", "ltrim", "rtrim", "replace", "coalesce", "ifnull", "nullif", "date", "datetime",
    "strftime", "julianday", "like", "glob", "instr", "cast", "group_concat", "printf", "format", "iif",
}


@dataclass
class SqlDecision:
    allowed: bool
    reason_code: str = "ok"
    reason: str = ""
    rewritten_sql: str | None = None
    tables: tuple[str, ...] = ()


class SqlTokenError(ValueError):
    pass


def tokenize(sql: str) -> list[tuple[str, str]]:
    """Split SQL into (kind, text) tokens. Kinds: ident, string, number, punct. Comments are dropped.

    Quoted identifiers ("x", `x`, [x]) are returned as ident tokens with the quotes removed.
    """
    out: list[tuple[str, str]] = []
    i, n = 0, len(sql)
    while i < n:
        c = sql[i]
        if c.isspace():
            i += 1
        elif sql.startswith("--", i):
            j = sql.find("\n", i)
            i = n if j < 0 else j + 1
        elif sql.startswith("/*", i):
            j = sql.find("*/", i + 2)
            i = n if j < 0 else j + 2
        elif c in "'\"`":
            j, buf = i + 1, []
            while True:
                if j >= n:
                    raise SqlTokenError("unterminated quoted token")
                if sql[j] == c:
                    if j + 1 < n and sql[j + 1] == c:
                        buf.append(c)
                        j += 2
                        continue
                    break
                buf.append(sql[j])
                j += 1
            out.append(("string" if c == "'" else "ident", "".join(buf)))
            i = j + 1
        elif c == "[":
            j = sql.find("]", i)
            if j < 0:
                raise SqlTokenError("unterminated bracket identifier")
            out.append(("ident", sql[i + 1:j]))
            i = j + 1
        elif c.isalpha() or c == "_":
            j = i
            while j < n and (sql[j].isalnum() or sql[j] in "_$"):
                j += 1
            out.append(("ident", sql[i:j]))
            i = j
        elif c.isdigit():
            j = i
            while j < n and (sql[j].isalnum() or sql[j] == "."):
                j += 1
            out.append(("number", sql[i:j]))
            i = j
        else:
            out.append(("punct", c))
            i += 1
    return out


def _strip_leading_comments(sql: str) -> str:
    s = sql.lstrip()
    while s.startswith("--") or s.startswith("/*"):
        if s.startswith("--"):
            j = s.find("\n")
            s = "" if j < 0 else s[j + 1:]
        else:
            j = s.find("*/")
            s = "" if j < 0 else s[j + 2:]
        s = s.lstrip()
    return s


class SqlGuard:
    def __init__(self, schema_ddl: str = CRM_SCHEMA) -> None:
        self._shadow = sqlite3.connect(":memory:", check_same_thread=False)
        self._shadow.executescript(schema_ddl)
        self._known_tables = {r[0] for r in self._shadow.execute("SELECT name FROM sqlite_master WHERE type='table'")}

    def check(self, sql: str, params: list[Any] | None, tenant_id: str, customer_ids: list[str] | None,
              tables: dict[str, list[str]]) -> SqlDecision:
        params = list(params or [])
        body = _strip_leading_comments(sql).rstrip()
        if body.endswith(";"):
            body = body[:-1].rstrip()
        try:
            tokens = tokenize(body)
        except SqlTokenError as exc:
            return SqlDecision(False, "sql_malformed", str(exc))
        if not tokens:
            return SqlDecision(False, "sql_malformed", "empty statement")
        if any(kind == "punct" and text == ";" for kind, text in tokens):
            return SqlDecision(False, "sql_multiple_statements", "only one statement is allowed")
        first = tokens[0][1].upper() if tokens[0][0] == "ident" else ""
        if first not in ("SELECT", "WITH"):
            return SqlDecision(False, "sql_not_select", f"only SELECT statements are allowed, got {first or tokens[0][1]!r}")
        if first == "WITH" and len(tokens) > 1 and tokens[1][1].upper() == "RECURSIVE":
            return SqlDecision(False, "sql_recursive", "recursive common table expressions are not allowed")
        for (kind, text), (_, nxt) in zip(tokens, tokens[1:], strict=False):
            if kind == "ident" and nxt == "." and text.lower() in ("main", "temp"):
                return SqlDecision(False, "sql_schema_qualified", f"schema-qualified name {text}.* is not allowed")

        seen_tables: set[str] = set()
        violation: list[tuple[str, str]] = []

        def authorizer(action: int, a1: str | None, a2: str | None, _db: str | None, _src: str | None) -> int:
            if action == sqlite3.SQLITE_SELECT:
                return sqlite3.SQLITE_OK
            if action == sqlite3.SQLITE_READ:
                table, column = a1 or "", a2 or ""
                if table not in self._known_tables:
                    # sqlite_master, pragma_* table-valued functions, and anything else outside the CRM schema
                    violation.append(("sql_table_not_allowed", f"table {table} is not available"))
                    return sqlite3.SQLITE_DENY
                if table not in tables:
                    violation.append(("sql_table_not_allowed", f"table {table} is outside the session scope"))
                    return sqlite3.SQLITE_DENY
                if column and column not in tables[table]:
                    violation.append(("sql_column_not_allowed", f"column {table}.{column} is outside the session scope"))
                    return sqlite3.SQLITE_DENY
                seen_tables.add(table)
                return sqlite3.SQLITE_OK
            if action == sqlite3.SQLITE_FUNCTION:
                if (a2 or "").lower() in ALLOWED_FUNCTIONS:
                    return sqlite3.SQLITE_OK
                violation.append(("sql_function_not_allowed", f"function {a2} is not allowed"))
                return sqlite3.SQLITE_DENY
            if action == sqlite3.SQLITE_RECURSIVE:
                violation.append(("sql_recursive", "recursive queries are not allowed"))
                return sqlite3.SQLITE_DENY
            violation.append(("sql_not_select", f"statement performs a non-read action (code {action})"))
            return sqlite3.SQLITE_DENY

        self._shadow.set_authorizer(authorizer)
        try:
            self._shadow.execute("EXPLAIN " + body, params).fetchall()
        except (sqlite3.Error, sqlite3.Warning, ValueError, OverflowError) as exc:
            if violation:
                return SqlDecision(False, violation[0][0], violation[0][1])
            return SqlDecision(False, "sql_invalid", f"statement does not compile: {exc}")
        finally:
            self._shadow.set_authorizer(None)
        if violation:
            return SqlDecision(False, violation[0][0], violation[0][1])

        ctes = []
        for table, columns in tables.items():
            if table not in self._known_tables:
                continue
            where = f"tenant_id = '{tenant_id}'"
            if customer_ids is not None:
                where += " AND customer_id IN (" + ", ".join(f"'{c}'" for c in customer_ids) + ")"
            ctes.append(f"{table} AS (SELECT {', '.join(columns)} FROM main.{table} WHERE {where})")
        prefix = "WITH " + ", ".join(ctes)
        if first == "WITH":
            rewritten = prefix + ", " + body[4:].lstrip()
        else:
            rewritten = prefix + " " + body
        try:
            self._shadow.execute("EXPLAIN " + rewritten, params).fetchall()
        except (sqlite3.Error, sqlite3.Warning) as exc:
            return SqlDecision(False, "sql_invalid", f"statement cannot be scoped: {exc}")
        return SqlDecision(True, rewritten_sql=rewritten, tables=tuple(sorted(seen_tables)))
