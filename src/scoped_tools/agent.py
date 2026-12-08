"""Agent loop, written without a framework.

  loop: ask the model -> run each requested tool call through the executor -> feed results back
        -> stop when the model answers without tool calls or the step limit is reached.

Every completed tool call is checkpointed to a journal (SQLite). If a server becomes
unavailable or keeps timing out, the task stops with status "interrupted"; ``resume`` picks up
at the interrupted tool call. The call reference (assistant turn, position) is stable across
a resume, which lets the gateway derive the same idempotency key for the repeated call.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .executor import ToolExecutor, ToolOutcome
from .llm import LLMClient, LLMError, LLMResponse, Message

_SCHEMA = """
CREATE TABLE IF NOT EXISTS task_runs (
  task_id TEXT PRIMARY KEY,
  session_id TEXT NOT NULL,
  status TEXT NOT NULL,
  state_json TEXT NOT NULL,
  updated REAL NOT NULL
);
"""


@dataclass
class TaskRun:
    task_id: str
    session_id: str
    system: str
    messages: list[Message]
    status: str = "running"   # running | completed | interrupted | failed
    final_text: str = ""
    stop_reason: str = ""
    steps: list[dict[str, Any]] = field(default_factory=list)
    pending: dict[str, Any] | None = None   # assistant turn whose tool calls are not all done
    turns: int = 0
    llm_calls: int = 0
    llm_errors: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    resumes: int = 0
    model: str = ""


class Journal:
    def __init__(self, path: Path | str) -> None:
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.executescript(_SCHEMA)

    def save(self, run: TaskRun) -> None:
        self._conn.execute("INSERT OR REPLACE INTO task_runs VALUES (?,?,?,?,?)",
                           (run.task_id, run.session_id, run.status, json.dumps(asdict(run)), time.time()))
        self._conn.commit()

    def load(self, task_id: str) -> TaskRun | None:
        row = self._conn.execute("SELECT state_json FROM task_runs WHERE task_id = ?", (task_id,)).fetchone()
        return TaskRun(**json.loads(row[0])) if row else None

    def close(self) -> None:
        self._conn.close()


def _result_block(tool_use_id: str, outcome: ToolOutcome) -> dict[str, Any]:
    return {"toolResult": {"toolUseId": tool_use_id, "content": [{"json": outcome.for_model()}],
                           "status": "success" if outcome.ok else "error"}}


class Agent:
    def __init__(self, llm: LLMClient, executor: ToolExecutor, journal: Journal | None = None, max_turns: int = 24,
                 max_llm_retries: int = 3, interrupt_on: tuple[str, ...] = ("server_unavailable", "timeout")) -> None:
        self.llm = llm
        self.executor = executor
        self.journal = journal
        self.max_turns = max_turns
        self.max_llm_retries = max_llm_retries
        self.interrupt_on = interrupt_on

    async def run(self, task_id: str, session_id: str, system: str, prompt: str) -> TaskRun:
        run = TaskRun(task_id=task_id, session_id=session_id, system=system,
                      messages=[{"role": "user", "content": [{"text": prompt}]}], model=self.llm.label)
        return await self._loop(run)

    async def resume(self, task_id: str) -> TaskRun:
        if self.journal is None:
            raise RuntimeError("resume needs a journal")
        run = self.journal.load(task_id)
        if run is None:
            raise KeyError(task_id)
        if run.status != "interrupted":
            return run
        run.status, run.resumes = "running", run.resumes + 1
        return await self._loop(run)

    async def _ask(self, run: TaskRun) -> LLMResponse | None:
        tools = self.executor.list_tools(run.session_id)
        for attempt in range(self.max_llm_retries + 1):
            run.llm_calls += 1
            try:
                resp = await asyncio.to_thread(self.llm.complete, run.system, run.messages, tools)
            except LLMError:
                run.llm_errors += 1
                await asyncio.sleep(0.01 * attempt)
                continue
            run.input_tokens += resp.input_tokens
            run.output_tokens += resp.output_tokens
            return resp
        return None

    async def _loop(self, run: TaskRun) -> TaskRun:
        while True:
            if run.pending is None:
                if run.turns >= self.max_turns:
                    return self._end(run, "failed", "turn limit reached")
                resp = await self._ask(run)
                if resp is None:
                    return self._end(run, "failed", "model unavailable after retries")
                run.turns += 1
                if not resp.tool_calls:
                    run.messages.append(resp.as_message())
                    run.final_text = resp.text
                    return self._end(run, "completed", "model finished")
                run.pending = {"message": resp.as_message(), "results": []}
            calls = [b["toolUse"] for b in run.pending["message"]["content"] if "toolUse" in b]
            for i in range(len(run.pending["results"]), len(calls)):
                call = calls[i]
                t0 = time.perf_counter()
                outcome = await self.executor.call(run.session_id, call["name"], call["input"], task_id=run.task_id,
                                                   call_ref=f"{run.turns}:{i}")
                step = {"turn": run.turns, "index": i, "tool": call["name"], "args": call["input"], "ok": outcome.ok,
                        "decision": outcome.decision, "outcome": outcome.outcome, "error_code": outcome.error_code,
                        "error_message": outcome.error_message, "checks": outcome.checks, "audit_seq": outcome.audit_seq,
                        "attempts": outcome.attempts, "validation_us": outcome.validation_us,
                        "call_ms": round(outcome.call_ms, 3), "elapsed_ms": round((time.perf_counter() - t0) * 1000, 3),
                        "result": outcome.result if outcome.ok else None, "after_resume": run.resumes}
                run.steps.append(step)
                if outcome.outcome in self.interrupt_on:
                    # Do not record a result: the same call is issued again on resume.
                    return self._end(run, "interrupted", f"{outcome.error_code}: {outcome.error_message}")
                run.pending["results"].append(_result_block(call["toolUseId"], outcome))
                self._save(run)
            run.messages.append(run.pending["message"])
            run.messages.append({"role": "user", "content": run.pending["results"]})
            run.pending = None
            self._save(run)

    def _save(self, run: TaskRun) -> None:
        if self.journal is not None:
            self.journal.save(run)

    def _end(self, run: TaskRun, status: str, reason: str) -> TaskRun:
        run.status, run.stop_reason = status, reason
        self._save(run)
        return run
