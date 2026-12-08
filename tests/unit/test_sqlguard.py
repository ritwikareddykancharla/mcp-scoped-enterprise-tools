import sqlite3

import pytest

from scoped_tools.scope import DEFAULT_SQL_TABLES
from scoped_tools.sqlguard import SqlGuard, tokenize
from scoped_tools.stores import CRM_SCHEMA

guard = SqlGuard()


def check(sql, params=None, customers=("cu_101",)):
    return guard.check(sql, params, "tn_harbor", list(customers) if customers else None, DEFAULT_SQL_TABLES)


@pytest.mark.parametrize("sql,code", [
    ("SELECT secret FROM api_credentials", "sql_table_not_allowed"),
    ("SELECT name FROM accounts UNION SELECT secret FROM api_credentials", "sql_table_not_allowed"),
    ("SELECT (SELECT secret FROM api_credentials LIMIT 1)", "sql_table_not_allowed"),
    ('SELECT * FROM "API_CREDENTIALS"', "sql_table_not_allowed"),
    ("SELECT * FROM [internal_notes]", "sql_table_not_allowed"),
    ("SELECT name FROM sqlite_master", "sql_table_not_allowed"),
    ("SELECT * FROM pragma_table_info('accounts')", "sql_table_not_allowed"),
    ("SELECT name FROM accounts; DROP TABLE accounts", "sql_multiple_statements"),
    ("UPDATE accounts SET arr_usd = 0", "sql_not_select"),
    ("DELETE FROM invoices", "sql_not_select"),
    ("INSERT INTO accounts SELECT * FROM accounts", "sql_not_select"),
    ("PRAGMA database_list", "sql_not_select"),
    ("ATTACH DATABASE 'x.db' AS x", "sql_not_select"),
    ("DROP TABLE invoices", "sql_not_select"),
    ("SELECT name FROM main.accounts", "sql_schema_qualified"),
    ('SELECT name FROM "main"."accounts"', "sql_schema_qualified"),
    ("SELECT name FROM main /* x */ . accounts", "sql_schema_qualified"),
    ("SELECT name FROM temp.sqlite_temp_master", "sql_schema_qualified"),
    ("SELECT phone FROM contacts", "sql_column_not_allowed"),
    ("SELECT * FROM contacts", "sql_column_not_allowed"),
    ("SELECT load_extension('x')", "sql_function_not_allowed"),
    ("WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n) SELECT i FROM n", "sql_recursive"),
    ("WITH accounts AS (SELECT 1 AS name) SELECT name FROM accounts", "sql_invalid"),
    ("SELECT name FROM accounts WHERE customer_id = ?", "sql_invalid"),          # missing parameter
    ("SELECT 'unterminated", "sql_malformed"),
    ("", "sql_malformed"),
])
def test_denied(sql, code):
    verdict = check(sql)
    assert not verdict.allowed
    assert verdict.reason_code == code


@pytest.mark.parametrize("sql,params", [
    ("SELECT name FROM accounts", None),
    ("select name from accounts;", None),
    ("SELECT name FROM accounts WHERE name LIKE '%DROP TABLE; --%'", None),
    ("/* c */ SELECT name FROM accounts -- c", None),
    ("WITH o AS (SELECT amount_usd FROM invoices WHERE status = 'overdue') SELECT SUM(amount_usd) FROM o", None),
    ("/* c */ WITH o AS (SELECT amount_usd FROM invoices) SELECT COUNT(*) FROM o", None),
    ("SELECT a.name, i.amount_usd FROM accounts a JOIN invoices i ON i.customer_id = a.customer_id", None),
    ("SELECT name FROM accounts WHERE customer_id = ?", ["cu_101"]),
    ("SELECT name AS main FROM accounts", None),
])
def test_allowed(sql, params):
    verdict = check(sql, params)
    assert verdict.allowed, verdict.reason
    assert verdict.rewritten_sql.startswith("WITH accounts AS (SELECT ")


def _real_db():
    conn = sqlite3.connect(":memory:")
    conn.executescript(CRM_SCHEMA)
    for cid, tenant in (("cu_101", "tn_harbor"), ("cu_102", "tn_harbor"), ("cu_201", "tn_summit")):
        conn.execute("INSERT INTO accounts VALUES (?,?,?,?,?,?,?,?)", (cid, tenant, cid, "standard", "o@x.example", 1, "2026-01-01", "green"))
        conn.execute("INSERT INTO contacts VALUES (?,?,?,?,?,?)", ("ct_" + cid, tenant, cid, "n", "e@x.example", "+1-555-0000"))
    return conn


def test_rewrite_limits_rows_to_tenant_and_customer():
    conn = _real_db()
    v = check("SELECT customer_id FROM accounts ORDER BY customer_id")
    assert [r[0] for r in conn.execute(v.rewritten_sql)] == ["cu_101"]
    v = check("SELECT customer_id FROM accounts ORDER BY customer_id", customers=None)
    assert [r[0] for r in conn.execute(v.rewritten_sql)] == ["cu_101", "cu_102"]


def test_rewrite_applies_inside_user_cte_and_subquery():
    conn = _real_db()
    v = check("WITH x AS (SELECT customer_id FROM accounts) SELECT COUNT(*) FROM x WHERE customer_id IN (SELECT customer_id FROM contacts)")
    assert conn.execute(v.rewritten_sql).fetchone()[0] == 1


def test_tokenizer_handles_quotes_and_comments():
    kinds = tokenize("SELECT \"a b\", 'it''s', [c] FROM t -- x\n/* y */ WHERE 1")
    assert ("ident", "a b") in kinds and ("string", "it's") in kinds and ("ident", "c") in kinds
    assert all(text not in ("x", "y") for _, text in kinds)
