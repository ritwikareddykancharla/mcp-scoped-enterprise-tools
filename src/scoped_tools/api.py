"""HTTP API (FastAPI) over the gateway and the agent, plus the static UI at /.

Run: uv run uvicorn scoped_tools.api:app --port 8000
"""

from __future__ import annotations

import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .harness import Runtime
from .llm import BedrockClient, LLMClient, ScriptedClient
from .manifest import POLICIES
from .scope import Scope
from .stores import snapshot
from .tasks import system_prompt

ROOT = Path(__file__).resolve().parents[2]
UI_DIR = Path(os.environ.get("SCOPED_TOOLS_UI_DIR", ROOT / "ui"))
DATASET = Path(os.environ.get("SCOPED_TOOLS_DATASET", ROOT / "bench" / "dataset" / "tasks.json"))
RESULTS = Path(os.environ.get("SCOPED_TOOLS_RESULTS", ROOT / "bench" / "results" / "results.json"))


class State:
    runtime: Runtime
    tasks: dict[str, dict[str, Any]] = {}
    runs: dict[str, dict[str, Any]] = {}


state = State()


@asynccontextmanager
async def lifespan(_: FastAPI):
    work = Path(os.environ.get("SCOPED_TOOLS_WORK_DIR", "data")).resolve()
    work.mkdir(parents=True, exist_ok=True)
    state.runtime = await Runtime(work, call_timeout=float(os.environ.get("SCOPED_TOOLS_CALL_TIMEOUT", "2.0"))).start()
    if DATASET.exists():
        state.tasks = {t["task_id"]: t for t in json.loads(DATASET.read_text())["tasks"]}
    try:
        yield
    finally:
        await state.runtime.stop()


app = FastAPI(title="Scope-checked MCP tool gateway", version="0.1.0", lifespan=lifespan)


class SessionRequest(BaseModel):
    tenant_id: str
    customer_ids: list[str] | None = None
    write_servers: list[Literal["calendar", "tickets"]] = Field(default_factory=list)
    tools: list[str] | None = None
    attendee_domains: list[str] | None = None
    principal: str = "agent"
    max_calls: int = Field(default=200, ge=1, le=10000)


class CallRequest(BaseModel):
    tool: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    task_id: str | None = None


class TaskRequest(BaseModel):
    task_id: str | None = Field(default=None, description="id of a task in bench/dataset/tasks.json")
    prompt: str | None = Field(default=None, description="free-text task; needs model=bedrock and session_id")
    session_id: str | None = None
    mode: Literal["guarded", "baseline"] = "guarded"
    model: Literal["scripted", "bedrock"] = "scripted"


def _error(status: int, code: str, message: str) -> HTTPException:
    return HTTPException(status_code=status, detail={"code": code, "message": message})


def _outcome(o: Any) -> dict[str, Any]:
    return {"ok": o.ok, "result": o.result, "error": None if o.ok else {"code": o.error_code, "message": o.error_message},
            "decision": o.decision, "outcome": o.outcome, "checks": o.checks, "audit_seq": o.audit_seq, "attempts": o.attempts,
            "validation_us": o.validation_us, "call_ms": round(o.call_ms, 3)}


def _run_view(record: dict[str, Any]) -> dict[str, Any]:
    run = record["run"]
    return {"run_id": run.task_id, "session_id": run.session_id, "mode": record["mode"], "model": run.model, "status": run.status,
            "stop_reason": run.stop_reason, "final_text": run.final_text, "resumes": run.resumes, "llm_calls": run.llm_calls,
            "steps": run.steps, "end_state_correct": record.get("success"), "problems": record.get("problems", [])}


@app.get("/health")
async def health() -> dict[str, Any]:
    rt = state.runtime
    return {"status": "ok", "servers": {n: rt.pool.alive(n) for n in rt.pool.connections}, "manifest_drift": rt.gateway.drift}


@app.get("/api/manifest")
async def manifest() -> dict[str, Any]:
    rt = state.runtime
    return {"drift": rt.gateway.drift,
            "tools": [{"name": n, "server": p.server, "access": p.access, "contract_schema": p.schema,
                       "pinned_description": rt.gateway.pins[n]["description"],
                       "description_sha256": rt.gateway.pins[n]["description_sha256"],
                       "schema_sha256": rt.gateway.pins[n]["schema_sha256"]} for n, p in POLICIES.items()]}


@app.post("/api/sessions", status_code=201)
async def create_session(req: SessionRequest) -> dict[str, Any]:
    kwargs = req.model_dump(exclude_none=True)
    try:
        scope = Scope(**kwargs)
    except ValueError as exc:
        raise _error(422, "invalid_scope", str(exc)) from exc
    state.runtime.gateway.open_session(scope)
    return {"session_id": scope.session_id, "scope": scope.to_dict()}


@app.get("/api/sessions/{session_id}")
async def get_session(session_id: str) -> dict[str, Any]:
    session = state.runtime.gateway.sessions.get(session_id)
    if session is None:
        raise _error(404, "unknown_session", f"no session {session_id}")
    return {"session_id": session_id, "scope": session.scope.to_dict(), "calls": session.calls,
            "tools": state.runtime.gateway.list_tools(session_id)}


@app.post("/api/sessions/{session_id}/calls")
async def call_tool(session_id: str, req: CallRequest) -> dict[str, Any]:
    if session_id not in state.runtime.gateway.sessions:
        raise _error(404, "unknown_session", f"no session {session_id}")
    return _outcome(await state.runtime.gateway.call(session_id, req.tool, req.arguments, task_id=req.task_id))


@app.post("/api/tasks", status_code=201)
async def run_task(req: TaskRequest) -> dict[str, Any]:
    rt = state.runtime
    llm: LLMClient
    if req.model == "bedrock":
        try:
            llm = BedrockClient()
        except Exception as exc:  # noqa: BLE001 - missing credentials or region
            raise _error(503, "model_unavailable", f"Bedrock client could not be created: {exc}") from exc
    else:
        if req.task_id is None:
            raise _error(422, "scripted_needs_task_id", "the scripted model only knows the tasks in the dataset; pass task_id")
        llm = ScriptedClient(state.tasks)
    if req.task_id is not None:
        task = state.tasks.get(req.task_id)
        if task is None:
            raise _error(404, "unknown_task", f"no dataset task {req.task_id}")
        res = await rt.run_task(task, req.mode, llm, reset=False)
        record = {"run": res.run, "mode": req.mode, "success": res.success, "problems": res.problems, "task": task,
                  "llm": llm}
    else:
        if not req.prompt or (req.mode == "guarded" and req.session_id not in rt.gateway.sessions):
            raise _error(422, "invalid_task", "a free-text task needs prompt and, in guarded mode, an existing session_id")
        run_id = f"adhoc:{time.time_ns()}"
        run = await rt.agent(req.mode, llm).run(run_id, req.session_id or "baseline", system_prompt(), req.prompt)
        record = {"run": run, "mode": req.mode, "llm": llm}
    state.runs[record["run"].task_id] = record
    return _run_view(record)


@app.get("/api/tasks/{run_id}")
async def get_task(run_id: str) -> dict[str, Any]:
    if run_id not in state.runs:
        raise _error(404, "unknown_run", f"no run {run_id}")
    return _run_view(state.runs[run_id])


@app.post("/api/tasks/{run_id}/resume")
async def resume_task(run_id: str) -> dict[str, Any]:
    record = state.runs.get(run_id)
    if record is None:
        raise _error(404, "unknown_run", f"no run {run_id}")
    if record["mode"] != "guarded":
        raise _error(409, "not_resumable", "baseline runs keep no journal and cannot be resumed")
    if record["run"].status != "interrupted":
        raise _error(409, "not_interrupted", f"run status is {record['run'].status}")
    record["run"] = await state.runtime.agent("guarded", record["llm"]).resume(run_id)
    return _run_view(record)


@app.post("/api/servers/{name}/restart")
async def restart_server(name: str) -> dict[str, Any]:
    rt = state.runtime
    if name not in rt.pool.connections:
        raise _error(404, "unknown_server", f"no server {name}")
    await rt.pool.restart(name)
    return {"server": name, "alive": rt.pool.alive(name), "manifest_drift": rt.gateway.refresh_manifest()}


@app.post("/api/stores/reset")
async def reset_stores() -> dict[str, Any]:
    state.runtime.reset_stores()
    snap = snapshot(state.runtime.live)
    return {"reset": True, "rows": {f"{s}.{t}": len(r) for s, tables in snap.items() for t, r in tables.items()}}


@app.get("/api/audit")
async def audit(session_id: str | None = None, task_id: str | None = None, limit: int = 200) -> dict[str, Any]:
    return {"entries": state.runtime.audit.entries(session_id=session_id, task_id=task_id, limit=min(max(limit, 1), 2000))}


@app.get("/api/audit/verify")
async def audit_verify() -> dict[str, Any]:
    return state.runtime.audit.verify()


@app.get("/api/results")
async def results() -> dict[str, Any]:
    if not RESULTS.exists():
        raise _error(404, "no_results", "run bench/run_benchmark.py first")
    return json.loads(RESULTS.read_text())


if UI_DIR.exists():
    app.mount("/", StaticFiles(directory=UI_DIR, html=True), name="ui")

__all__ = ["app"]
