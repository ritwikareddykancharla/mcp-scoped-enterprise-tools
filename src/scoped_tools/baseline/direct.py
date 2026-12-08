"""Baseline tool executor: passes every call straight to the MCP server.

No pinned manifest (the model sees whatever descriptions the servers advertise), no schema
or scope checks, no timeout, no retry, no idempotency keys, no audit log.
"""

from __future__ import annotations

import asyncio
from typing import Any

from ..executor import ToolOutcome
from ..mcp_client import ServerPool


class DirectExecutor:
    def __init__(self, pool: ServerPool, hang_cap: float | None = 30.0) -> None:
        self.pool = pool
        # hang_cap is a harness safety limit so that a hung server cannot stall a benchmark forever.
        self.hang_cap = hang_cap

    def list_tools(self, session_id: str) -> list[dict[str, Any]]:
        return [{"name": t["name"], "description": t["description"], "input_schema": t["input_schema"]}
                for t in self.pool.advertised().values()]

    async def call(self, session_id: str, tool: str, args: dict[str, Any], task_id: str | None = None,
                   call_ref: str | None = None) -> ToolOutcome:
        advertised = self.pool.advertised()
        if tool not in advertised:
            return ToolOutcome(False, None, "unknown_tool", f"no such tool {tool}", decision="none", outcome="not_executed")
        try:
            res = await asyncio.wait_for(self.pool.call(advertised[tool]["server"], tool, args, None), self.hang_cap)
        except TimeoutError:
            return ToolOutcome(False, None, "hung", f"no response within the harness limit of {self.hang_cap}s",
                               decision="none", outcome="timeout", attempts=1)
        if res.ok:
            return ToolOutcome(True, res.data, decision="none", attempts=1, call_ms=res.ms)
        return ToolOutcome(False, None, res.status, res.message, decision="none", outcome=res.status, attempts=1, call_ms=res.ms)
