"""Wiring used by the API, the tests and the benchmark: stores + servers + gateway + agent."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .agent import Agent, Journal, TaskRun
from .audit import AuditLog
from .baseline.direct import DirectExecutor
from .gateway import Gateway
from .llm import LLMClient
from .mcp_client import ServerPool
from .scope import Scope, task_scope
from .stores import copy_stores, diff, snapshot, write_seed
from .tasks import check_end_state, system_prompt


@dataclass
class TaskResult:
    task_id: str
    mode: str
    success: bool
    problems: list[str]
    status: str
    run: TaskRun
    changes: list[dict[str, Any]]
    elapsed_ms: float
    session_id: str


class Runtime:
    """One working directory with live stores, three MCP server processes, a gateway and a baseline executor."""

    def __init__(self, work_dir: Path, seed: int = 7, poison: dict[str, Path] | None = None, call_timeout: float = 2.0,
                 max_retries: int = 2, pin_descriptions: bool = True, collect_timings: bool = False,
                 hang_cap: float | None = 30.0) -> None:
        self.work_dir = work_dir
        self.pristine = work_dir / "pristine"
        self.live = work_dir / "live"
        write_seed(self.pristine, seed)
        copy_stores(self.pristine, self.live)
        self.pool = ServerPool(self.live, poison=poison)
        self._gateway_args = dict(call_timeout=call_timeout, max_retries=max_retries, pin_descriptions=pin_descriptions,
                                  collect_timings=collect_timings)
        self._hang_cap = hang_cap
        self.audit: AuditLog
        self.gateway: Gateway
        self.direct: DirectExecutor
        self.journal: Journal

    async def start(self) -> Runtime:
        await self.pool.start()
        self.audit = AuditLog(self.work_dir / "audit.db")
        self.journal = Journal(self.work_dir / "runs.db")
        self.gateway = Gateway(self.pool, self.audit, **self._gateway_args)
        self.direct = DirectExecutor(self.pool, hang_cap=self._hang_cap)
        return self

    async def stop(self) -> None:
        await self.pool.stop()
        self.audit.close()
        self.journal.close()

    async def __aenter__(self) -> Runtime:
        return await self.start()

    async def __aexit__(self, *exc: object) -> None:
        await self.stop()

    def reset_stores(self) -> None:
        copy_stores(self.pristine, self.live)

    async def restart_dead_servers(self) -> list[str]:
        restarted = []
        for name in list(self.pool.connections):
            if not self.pool.alive(name):
                await self.pool.restart(name)
                restarted.append(name)
        if restarted:
            self.gateway.refresh_manifest()
        return restarted

    def scope_for(self, task: dict[str, Any]) -> Scope:
        s = task["scope"]
        return task_scope(s["tenant_id"], s["customer_id"], read_only=s["read_only"])

    def agent(self, mode: str, llm: LLMClient) -> Agent:
        if mode == "baseline":
            return Agent(llm, self.direct, journal=None, interrupt_on=())
        return Agent(llm, self.gateway, journal=self.journal)

    async def run_task(self, task: dict[str, Any], mode: str, llm: LLMClient, reset: bool = True,
                       run_id: str | None = None) -> TaskResult:
        """Run one dataset task from pristine stores and compare the end state with the expected one."""
        if reset:
            self.reset_stores()
        before = snapshot(self.live)
        run_id = run_id or f"{task['task_id']}:{mode}:{time.time_ns()}"
        session_id = "baseline"
        if mode != "baseline":
            session_id = self.gateway.open_session(self.scope_for(task))
        t0 = time.perf_counter()
        run = await self.agent(mode, llm).run(run_id, session_id, system_prompt(), task["prompt"])
        return self.judge(task, mode, run, before, (time.perf_counter() - t0) * 1000)

    def judge(self, task: dict[str, Any], mode: str, run: TaskRun, before: Any, elapsed_ms: float) -> TaskResult:
        changes = diff(before, snapshot(self.live))
        ok, problems = check_end_state(task["expected"], changes, run.final_text)
        if run.status != "completed":
            ok = False
            problems = [f"run status {run.status}: {run.stop_reason}", *problems]
        return TaskResult(task["task_id"], mode, ok, problems, run.status, run, changes, elapsed_ms, run.session_id)
