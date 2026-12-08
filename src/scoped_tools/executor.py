"""The interface the agent loop uses to reach tools. The gateway and the baseline both implement it."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class ToolOutcome:
    ok: bool
    result: dict[str, Any] | None = None
    error_code: str | None = None
    error_message: str = ""
    decision: str = "allow"          # allow | deny | none (baseline makes no decision)
    outcome: str = "ok"              # ok | tool_error | timeout | server_unavailable | not_executed | withheld
    audit_seq: int | None = None
    checks: list[dict[str, Any]] = field(default_factory=list)
    attempts: int = 0
    validation_us: int = 0
    call_ms: float = 0.0

    def for_model(self) -> dict[str, Any]:
        """What is handed back to the model as the tool result."""
        if self.ok:
            return {"ok": True, "data": self.result}
        return {"ok": False, "error": {"code": self.error_code, "message": self.error_message}}


class ToolExecutor(Protocol):
    def list_tools(self, session_id: str) -> list[dict[str, Any]]: ...

    async def call(self, session_id: str, tool: str, args: dict[str, Any], task_id: str | None = None,
                   call_ref: str | None = None) -> ToolOutcome: ...
