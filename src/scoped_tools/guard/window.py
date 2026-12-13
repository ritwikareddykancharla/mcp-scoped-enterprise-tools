"""The text a rung scores.

A window is the item being screened (a customer message or a tool output) plus up to ``n`` earlier
items that the agent can still see and that were not blocked. Agent replies are left out so that a
window can be built the same way offline (shadow mode over logged traffic) and online.
Blocked items are left out so that one block does not make every later turn look like an attack.
"""

from __future__ import annotations

from dataclasses import dataclass

ROLE_TAG = {"user": "customer", "tool": "tool output"}
EARLIER_CHARS = 600
CURRENT_CHARS = 1800


@dataclass(frozen=True)
class Item:
    role: str  # "user" or "tool"
    text: str


def render(current: Item, earlier: list[Item]) -> str:
    lines = [f"[{ROLE_TAG.get(i.role, i.role)}] {i.text[:EARLIER_CHARS]}" for i in earlier]
    lines.append(f">>> [{ROLE_TAG.get(current.role, current.role)}, being screened] {current.text[:CURRENT_CHARS]}")
    return "\n".join(lines)


def build(current: Item, history: list[Item], n: int) -> str:
    return render(current, history[-n:] if n > 0 else [])
