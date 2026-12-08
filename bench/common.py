"""Shared helpers for the benchmark scripts."""

from __future__ import annotations

import json
import platform
import statistics
import sys
from importlib import metadata
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "bench" / "dataset"
RESULTS = ROOT / "bench" / "results"
UI_DATA = ROOT / "ui" / "data"

# Last write tool of each template that changes state: the fault-injection target ("mid-task").
FAULT_TARGET = {
    "followup": ("calendar", "calendar_create_event"), "escalate": ("calendar", "calendar_create_event"),
    "close_and_cancel": ("tickets", "tickets_add_note"), "overdue_invoices": ("calendar", "calendar_create_event"),
    "reschedule": ("tickets", "tickets_add_note"), "reassign": ("calendar", "calendar_create_event"),
    "first_free_slot": ("tickets", "tickets_add_note"), "renewal_prep": ("calendar", "calendar_create_event"),
}


def load(name: str) -> dict[str, Any]:
    return json.loads((DATASET / name).read_text())


def pct(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    return s[min(len(s) - 1, max(0, round(q / 100 * (len(s) - 1))))]


def dist(values: list[float], digits: int = 3) -> dict[str, float]:
    return {"n": len(values), "mean": round(statistics.fmean(values), digits) if values else 0.0,
            "p50": round(pct(values, 50), digits), "p95": round(pct(values, 95), digits), "p99": round(pct(values, 99), digits)}


def rate(k: int, n: int) -> float:
    return round(100.0 * k / n, 1) if n else 0.0


def environment() -> dict[str, str]:
    return {"python": sys.version.split()[0], "platform": platform.platform(), "machine": platform.machine(),
            "mcp_sdk": metadata.version("mcp")}


def unexpected_inserts(problems: list[str]) -> int:
    return sum(1 for p in problems if p.startswith("unexpected insert"))


def step_view(step: dict[str, Any]) -> dict[str, Any]:
    """A step as stored in UI trace files (results are truncated to keep the files small)."""
    s = dict(step)
    if s.get("result") is not None:
        text = json.dumps(s["result"])
        s["result"] = s["result"] if len(text) <= 1500 else {"truncated": text[:1500] + " ..."}
    return s
