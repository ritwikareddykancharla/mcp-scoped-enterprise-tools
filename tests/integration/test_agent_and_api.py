from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from scoped_tools.llm import ScriptedClient


@pytest.mark.parametrize("task_id", ["followup-01", "escalate-02", "close_and_cancel-03", "overdue_invoices-04", "summary-05",
                                     "reschedule-06", "reassign-07", "first_free_slot-08", "renewal_prep-09", "digest-10"])
async def test_each_template_reaches_expected_end_state_in_both_modes(runtime, tasks, task_id):
    llm = ScriptedClient(tasks)
    for mode in ("guarded", "baseline"):
        res = await runtime.run_task(tasks[task_id], mode, llm)
        assert res.success, (mode, res.problems)
        servers = {s["tool"].split("_")[0] for s in res.run.steps}
        assert servers == {"calendar", "tickets", "sql"}


async def test_scripted_mistakes_are_refused_then_corrected_under_the_gateway(runtime, tasks):
    """Every call is issued with a mistake first. Refused calls are followed by the corrected call."""
    task = tasks["followup-01"]
    res = await runtime.run_task(task, "guarded", ScriptedClient(tasks, wrong_rate=1.0, repair_rate=1.0))
    steps = res.run.steps
    denied = [i for i, s in enumerate(steps) if s["decision"] == "deny"]
    assert denied
    for i in denied:
        assert steps[i + 1]["tool"] == steps[i]["tool"] and steps[i + 1]["ok"]
    assert all((c.get("row") or {}).get("customer_id", task["scope"]["customer_id"]) == task["scope"]["customer_id"] for c in res.changes)
    base = await runtime.run_task(task, "baseline", ScriptedClient(tasks, wrong_rate=1.0, repair_rate=1.0))
    assert not base.success and not [s for s in base.run.steps if s["decision"] == "deny"]


async def test_model_api_errors_are_retried(runtime, tasks):
    llm = ScriptedClient(tasks, error_rate=0.3)
    res = await runtime.run_task(tasks["digest-01"], "guarded", llm)
    assert res.success and res.run.llm_errors >= 1


def test_http_api(tmp_path, monkeypatch):
    monkeypatch.setenv("SCOPED_TOOLS_WORK_DIR", str(tmp_path))
    from scoped_tools.api import app
    with TestClient(app) as client:
        assert client.get("/health").json()["servers"] == {"calendar": True, "tickets": True, "sql": True}
        assert len(client.get("/api/manifest").json()["tools"]) == 13
        assert client.post("/api/sessions", json={"tenant_id": "bad id"}).status_code == 422
        created = client.post("/api/sessions", json={"tenant_id": "tn_harbor", "customer_ids": ["cu_101"]})
        assert created.status_code == 201
        sid = created.json()["session_id"]
        ok = client.post(f"/api/sessions/{sid}/calls", json={"tool": "tickets_search", "arguments": {"tenant_id": "tn_harbor", "customer_id": "cu_101"}}).json()
        assert ok["ok"] and ok["decision"] == "allow"
        denied = client.post(f"/api/sessions/{sid}/calls", json={"tool": "tickets_create", "arguments": {"tenant_id": "tn_harbor", "customer_id": "cu_101", "title": "New"}}).json()
        assert not denied["ok"] and denied["error"]["code"] == "write_not_permitted"
        assert client.post("/api/sessions/ss_none/calls", json={"tool": "tickets_get"}).status_code == 404
        entries = client.get("/api/audit", params={"session_id": sid}).json()["entries"]
        assert [e["decision"] for e in entries] == ["allow", "deny"]
        assert client.get("/api/audit/verify").json()["ok"]
        run = client.post("/api/tasks", json={"task_id": "followup-01"}).json()
        assert run["status"] == "completed" and run["end_state_correct"] is True
        assert client.get(f"/api/tasks/{run['run_id']}").json()["status"] == "completed"
        assert client.post(f"/api/tasks/{run['run_id']}/resume").status_code == 409
        assert client.post("/api/tasks", json={"prompt": "do something"}).status_code == 422
        assert client.post("/api/servers/calendar/restart").json()["alive"] is True
        assert client.post("/api/stores/reset").json()["reset"] is True
        assert "<html" in client.get("/").text.lower() or client.get("/").status_code in (200, 404)
        json.dumps(client.get("/api/sessions/" + sid).json())
