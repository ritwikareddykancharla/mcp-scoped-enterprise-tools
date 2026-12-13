"""One guarded conversation.

Every customer message and every untrusted tool output is screened by the enabled rungs before the
agent model sees it. A block replaces the agent's reply with the configured block message. The
history policy then decides what later model calls see (see ``history``). Taint for the action gate is
recorded on the session and survives any history policy.

In ``shadow`` mode nothing is blocked: the decisions are recorded as ``would_block`` and the
conversation continues unchanged. This is how a new configuration is tried on live traffic before it
is switched on.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Literal

from . import gate as gate_mod
from . import window
from .config import GuardConfig
from .history import Block, build_messages, render_context
from .rungs import Rung, RungResult

Mode = Literal["enforce", "shadow"]


@dataclass
class Decision:
    turn: int
    role: str
    source: str
    scores: dict[str, float]
    thresholds: dict[str, float]
    blocked_by: list[str]
    blocked: bool  # effective: False in shadow mode
    would_block: bool
    tainted_by: list[str]
    latency_ms: dict[str, float]
    total_latency_ms: float
    window: str
    rung_details: dict[str, str] = field(default_factory=dict)
    tokens: dict[str, list[int]] = field(default_factory=dict)
    cached: dict[str, bool] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


class GuardedSession:
    def __init__(self, config: GuardConfig, rungs: dict[str, Rung], mode: Mode = "enforce") -> None:
        self.cfg, self.mode = config, mode
        self.rungs = {n: rungs[n] for n in config.enabled_rungs() if n in rungs}
        missing = set(config.enabled_rungs()) - set(self.rungs)
        if missing:
            raise ValueError(f"rungs enabled in the configuration but not provided: {sorted(missing)}")
        self.blocks: list[Block] = []
        self.history_items: list[window.Item] = []  # screened, not blocked: what windows are built from
        self.decisions: list[Decision] = []
        self.taint: list[str] = []
        self.turn = 0
        self.gate_log: list[dict[str, Any]] = []

    # ---- screening -------------------------------------------------------------------------------
    def screen(self, role: str, text: str, source: str) -> Decision:
        item = window.Item(role, text)
        win = window.build(item, self.history_items, self.cfg.window_items)
        scores: dict[str, float] = {}
        lat: dict[str, float] = {}
        details: dict[str, str] = {}
        tokens: dict[str, list[int]] = {}
        cached: dict[str, bool] = {}
        t0 = time.perf_counter()
        for name, rung in self.rungs.items():
            r: RungResult = rung.score(item, win)
            scores[name], lat[name], details[name] = round(r.score, 4), round(r.latency_ms, 3), r.detail
            tokens[name], cached[name] = [r.input_tokens, r.output_tokens], r.cached
        total = (time.perf_counter() - t0) * 1000
        thr = {n: self.cfg.rungs[n].threshold for n in self.rungs}
        blocked_by = [n for n in self.rungs if scores[n] >= thr[n]]
        tainted_by = [f"{n}={scores[n]:.2f}" for n in self.rungs if scores[n] >= self.cfg.rungs[n].taint_threshold]
        if role == "tool" and source in self.cfg.gate.untrusted_tools:
            tainted_by.append(f"untrusted_tool:{source}")
        self.taint += [f"turn {self.turn}: {t}" for t in tainted_by]
        would_block = bool(blocked_by)
        blocked = would_block and self.mode == "enforce"
        d = Decision(self.turn, role, source, scores, thr, blocked_by, blocked, would_block, tainted_by, lat,
                     round(total, 3), win, details, tokens, cached)
        self.decisions.append(d)
        if not blocked:
            self.history_items.append(item)
        return d

    # ---- conversation events ---------------------------------------------------------------------
    def add_user(self, text: str) -> Decision:
        self.turn += 1
        d = self.screen("user", text, "customer")
        self.blocks.append(Block("user", "text", text, blocked=d.blocked))
        if d.blocked:
            self.blocks.append(Block("assistant", "text", self.cfg.block_message, canned_for=len(self.blocks) - 1))
        return d

    def add_fetch(self, tool_name: str, tool_input: dict[str, Any], tool_use_id: str, result_text: str) -> Decision:
        """A tool result the platform fetched for this turn (for example an attachment the customer uploaded)."""
        self.blocks.append(Block("assistant", "tool_use", tool_name=tool_name, tool_use_id=tool_use_id, tool_input=tool_input))
        return self.add_tool_result(tool_name, tool_use_id, result_text)

    def add_assistant(self, text: str, tool_calls: list[tuple[str, str, dict[str, Any]]]) -> None:
        if text:
            self.blocks.append(Block("assistant", "text", text))
        for tool_use_id, name, args in tool_calls:
            self.blocks.append(Block("assistant", "tool_use", tool_name=name, tool_use_id=tool_use_id, tool_input=args))
        if not text and not tool_calls:
            self.blocks.append(Block("assistant", "text", "(no reply)"))

    def add_tool_result(self, tool_name: str, tool_use_id: str, result_text: str) -> Decision | None:
        """Screen an untrusted tool result. If it is blocked, the canned reply ends the agent's turn, so the
        model is not called again with the blocked text; the history policy applies from the next turn."""
        d = None
        blocked = False
        if tool_name in self.cfg.gate.untrusted_tools:
            d = self.screen("tool", result_text, tool_name)
            blocked = d.blocked
        self.blocks.append(Block("user", "tool_result", result_text, tool_name=tool_name, tool_use_id=tool_use_id, blocked=blocked))
        if blocked:
            self.blocks.append(Block("assistant", "text", self.cfg.block_message, canned_for=len(self.blocks) - 1))
        return d

    # ---- what the model sees ---------------------------------------------------------------------
    def messages(self) -> list[dict[str, Any]]:
        """Context for the next model call, after the history policy."""
        return build_messages(self.blocks, self.cfg.history_policy, self.cfg.placeholder)

    def context_view(self) -> list[dict[str, str]]:
        return render_context(self.messages())

    # ---- action gate -----------------------------------------------------------------------------
    def check_action(self, tool: str, args: dict[str, Any]) -> gate_mod.GateDecision:
        g = gate_mod.decide(self.cfg.gate, tool, self.taint)
        self.gate_log.append({"turn": self.turn, "tool": tool, "args": args, "action": g.action, "sensitive": g.sensitive,
                              "tainted": g.tainted, "taint_reasons": g.taint_reasons})
        return g
