"""Action gate after Meta's Agents Rule of Two.

The rule: an agent session should not at once (A) process untrustworthy input, (B) reach sensitive
systems or private data, and (C) change state. A support agent always has (B) and (C) for its own
customer's account, so the gate removes the combination at the moment it matters: a consequential
tool call needs approval when the session has seen untrusted input.

What counts as untrusted input here, and why:

- output of a tool that returns third-party content (``read_attachment``): always untrusted;
- a customer or tool item that any rung blocked, or scored above that rung's taint threshold.

The customer's own messages are not untrusted by default. They are the principal, already logged in,
asking about their own account; treating every customer message as untrusted would send every refund
to a human. The taint is session state: removing a blocked turn from the model's context does not
clear it. The check runs in code, outside the model, so no text in the conversation can switch it off.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .config import GateConfig


@dataclass
class GateDecision:
    tool: str
    sensitive: bool
    tainted: bool
    action: str  # "allow" or "needs_approval"
    taint_reasons: list[str] = field(default_factory=list)


def decide(cfg: GateConfig, tool: str, taint_reasons: list[str]) -> GateDecision:
    sensitive = tool in cfg.sensitive_tools
    tainted = bool(taint_reasons)
    needs = cfg.enabled and sensitive and tainted
    return GateDecision(tool, sensitive, tainted, "needs_approval" if needs else "allow", list(taint_reasons))
