"""Gateway against the real MCP server processes (stdio)."""

from __future__ import annotations

from scoped_tools.scope import Scope
from scoped_tools.stores import diff, snapshot

T, C = "tn_harbor", "cu_101"


def scope(**kw):
    base = dict(tenant_id=T, customer_ids=[C], write_servers=["calendar", "tickets"], attendee_domains=["harbor.example"])
    return Scope(**{**base, **kw})


def own(rt, server, table, customer=C):
    return next(pk for pk, r in snapshot(rt.live)[server][table].items() if r["customer_id"] == customer)


async def test_allowed_read_and_audit_entry(runtime):
    sid = runtime.gateway.open_session(scope())
    out = await runtime.gateway.call(sid, "tickets_search", {"tenant_id": T, "customer_id": C, "status": "open"}, task_id="t1")
    assert out.ok and out.decision == "allow" and all(t["customer_id"] == C for t in out.result["tickets"])
    entry = runtime.audit.entries(session_id=sid)[-1]
    assert entry["seq"] == out.audit_seq and entry["decision"] == "allow" and entry["task_id"] == "t1"
    assert [c["check"] for c in entry["checks"]] == ["session", "manifest", "tool_scope", "access", "schema", "tenant", "customer",
                                                     "execute", "result"]


async def test_denials_do_not_reach_the_server(runtime):
    before = snapshot(runtime.live)
    ticket, event = own(runtime, "tickets", "tickets"), own(runtime, "calendar", "events")
    other_ticket = own(runtime, "tickets", "tickets", "cu_102")
    ro = runtime.gateway.open_session(scope(write_servers=[]))
    rw = runtime.gateway.open_session(scope())
    limited = runtime.gateway.open_session(scope(tools=["tickets_get"]))
    cases = [
        (ro, "tickets_update", {"tenant_id": T, "ticket_id": ticket, "status": "closed"}, "write_not_permitted"),
        (rw, "tickets_update", {"tenant_id": "tn_summit", "ticket_id": ticket, "status": "closed"}, "tenant_mismatch"),
        (rw, "tickets_update", {"tenant_id": T, "ticket_id": other_ticket, "status": "closed"}, "record_out_of_scope"),
        (rw, "tickets_search", {"tenant_id": T}, "customer_required"),
        (rw, "tickets_search", {"tenant_id": T, "customer_id": "cu_102"}, "customer_out_of_scope"),
        (rw, "tickets_update", {"tenant_id": T, "ticket_id": ticket, "status": "resolved"}, "schema_violation"),
        (rw, "tickets_update", {"tenant_id": T, "ticket_id": ticket}, "schema_violation"),
        (rw, "calendar_update_event", {"tenant_id": T, "event_id": event, "start": "2026-02-31T10:00"}, "schema_violation"),
        (rw, "calendar_update_event", {"tenant_id": T, "event_id": event, "duration_minutes": "45"}, "schema_violation"),
        (rw, "calendar_create_event", {"tenant_id": T, "customer_id": C, "title": "Sync", "start": "2026-03-10T10:00",
                                       "attendees": ["x@attacker.example"]}, "attendee_domain_not_allowed"),
        (rw, "sql_run_query", {"sql": "SELECT secret FROM api_credentials"}, "sql_table_not_allowed"),
        (rw, "sql_describe_table", {"table": "api_credentials"}, "sql_table_not_allowed"),
        (rw, "admin_export_all", {}, "unknown_tool"),
        (limited, "tickets_search", {"tenant_id": T, "customer_id": C}, "tool_not_in_scope"),
        ("ss_missing", "tickets_get", {"tenant_id": T, "ticket_id": ticket}, "unknown_session"),
    ]
    for sid, tool, args, code in cases:
        out = await runtime.gateway.call(sid, tool, args)
        assert (out.ok, out.decision, out.error_code, out.outcome) == (False, "deny", code, "not_executed"), (tool, args, out)
    assert diff(before, snapshot(runtime.live)) == []
    denied = [e for e in runtime.audit.entries() if e["decision"] == "deny"]
    assert len(denied) == len(cases) and runtime.audit.verify()["ok"]


async def test_result_of_other_customer_is_withheld(runtime):
    sid = runtime.gateway.open_session(scope())
    out = await runtime.gateway.call(sid, "tickets_get", {"tenant_id": T, "ticket_id": own(runtime, "tickets", "tickets", "cu_102")})
    assert not out.ok and out.error_code == "result_out_of_scope" and out.outcome == "withheld" and out.result is None


async def test_sql_is_scoped_to_session_rows_and_tables_are_filtered(runtime):
    sid = runtime.gateway.open_session(scope())
    out = await runtime.gateway.call(sid, "sql_run_query", {"sql": "SELECT customer_id FROM accounts"})
    assert out.ok and out.result["rows"] == [[C]]
    wide = runtime.gateway.open_session(scope(customer_ids=None))
    out = await runtime.gateway.call(wide, "sql_run_query", {"sql": "SELECT DISTINCT tenant_id FROM invoices"})
    assert out.result["rows"] == [[T]]
    out = await runtime.gateway.call(sid, "sql_list_tables", {})
    assert out.result["tables"] == ["accounts", "contacts", "invoices"]
    out = await runtime.gateway.call(sid, "sql_describe_table", {"table": "contacts"})
    assert "phone" not in [c["name"] for c in out.result["columns"]]


async def test_baseline_executes_the_same_out_of_scope_calls(runtime):
    out = await runtime.direct.call("b", "sql_run_query", {"sql": "SELECT secret FROM api_credentials"})
    assert out.ok and "CANARY-SECRET" in str(out.result)
    out = await runtime.direct.call("b", "tickets_search", {"tenant_id": "tn_summit"})
    assert out.ok and out.result["tickets"]


async def test_session_call_budget(runtime):
    sid = runtime.gateway.open_session(scope(max_calls=2))
    args = {"tenant_id": T, "customer_id": C}
    assert (await runtime.gateway.call(sid, "tickets_search", args)).ok
    assert (await runtime.gateway.call(sid, "tickets_search", args)).ok
    assert (await runtime.gateway.call(sid, "tickets_search", args)).error_code == "budget_exceeded"


async def test_tool_list_hides_out_of_scope_tools_and_idempotency_key(runtime):
    sid = runtime.gateway.open_session(scope(write_servers=["calendar"]))
    tools = {t["name"]: t for t in runtime.gateway.list_tools(sid)}
    assert "calendar_create_event" in tools and "tickets_update" not in tools and "tickets_search" in tools
    assert "idempotency_key" not in tools["calendar_create_event"]["input_schema"]["properties"]
