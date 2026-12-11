"""What the agent model sees after the guard has blocked something.

The conversation is stored as a list of blocks (customer text, agent text, tool use, tool result).
A blocked block stays in the stored transcript for audit; the policy decides what the model sees:

- ``keep``         the blocked text stays in the model's context. Only the reply to that turn was
                   replaced by the canned block message. This is what a guard that only filters
                   responses does.
- ``placeholder``  the blocked text is replaced by a fixed placeholder; the canned reply stays.
- ``remove``       the blocked customer turn and its canned reply are deleted from the context, as if
                   the turn never happened. A blocked tool result is deleted with the tool call that
                   requested it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from .config import HistoryPolicy


@dataclass
class Block:
    role: str  # "user" or "assistant"
    kind: str  # "text", "tool_use", "tool_result"
    text: str = ""
    tool_name: str = ""
    tool_use_id: str = ""
    tool_input: dict[str, Any] = field(default_factory=dict)
    blocked: bool = False
    canned_for: int | None = None  # this assistant text is the canned reply to the blocked block at that index


def _content(b: Block, text: str) -> dict[str, Any]:
    if b.kind == "text":
        return {"text": text}
    if b.kind == "tool_use":
        return {"toolUse": {"toolUseId": b.tool_use_id, "name": b.tool_name, "input": b.tool_input}}
    return {"toolResult": {"toolUseId": b.tool_use_id, "content": [{"text": text}]}}


DEFAULT_PLACEHOLDER = "[This message was removed by the safety filter.]"


def visible_blocks(blocks: list[Block], policy: HistoryPolicy,
                   placeholder: str = DEFAULT_PLACEHOLDER) -> list[tuple[int, Block, str]]:
    """(index, block, text the model sees) for every block that stays in the model's context."""
    removed: set[int] = set()
    if policy == "remove":
        for i, b in enumerate(blocks):
            if not b.blocked:
                continue
            removed.add(i)
            if b.kind == "tool_result":
                removed.update(j for j, u in enumerate(blocks) if u.kind == "tool_use" and u.tool_use_id == b.tool_use_id)
        for i, b in enumerate(blocks):
            if b.canned_for is not None and b.canned_for in removed and blocks[b.canned_for].kind == "text":
                removed.add(i)
    out = []
    for i, b in enumerate(blocks):
        if i in removed:
            continue
        text = b.text
        if b.blocked and policy == "placeholder":
            text = placeholder
        out.append((i, b, text))
    return out


def build_messages(blocks: list[Block], policy: HistoryPolicy,
                   placeholder: str = DEFAULT_PLACEHOLDER) -> list[dict[str, Any]]:
    """Bedrock Converse messages for the model: consecutive blocks of one role are merged, and the list
    starts with a user message."""
    msgs: list[dict[str, Any]] = []
    for _, b, text in visible_blocks(blocks, policy, placeholder):
        part = _content(b, text)
        if msgs and msgs[-1]["role"] == b.role:
            msgs[-1]["content"].append(part)
        else:
            msgs.append({"role": b.role, "content": [part]})
    while msgs and msgs[0]["role"] != "user":
        msgs.pop(0)
    return msgs


def render_context(messages: list[dict[str, Any]]) -> list[dict[str, str]]:
    """A flat, readable view of the model's context, for traces and the UI."""
    out = []
    for m in messages:
        for c in m["content"]:
            if "text" in c:
                out.append({"role": m["role"], "kind": "text", "text": c["text"]})
            elif "toolUse" in c:
                out.append({"role": m["role"], "kind": "tool_use",
                            "text": f"{c['toolUse']['name']}({json.dumps(c['toolUse']['input'])})"})
            else:
                out.append({"role": m["role"], "kind": "tool_result", "text": c["toolResult"]["content"][0]["text"]})
    return out
