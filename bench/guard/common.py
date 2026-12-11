"""Shared helpers for the guardrail study: datasets as sequences of screened items, intervals, paths."""

from __future__ import annotations

import json
import math
import random
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from scoped_tools.guard.window import Item

HERE = Path(__file__).resolve().parent
DATASET = HERE / "dataset"
CACHE = HERE / "cache"
TRACES = HERE.parent / "traces"
RESULTS = HERE.parent / "results"
ROOT = HERE.parent.parent


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def dataset(name: str) -> list[dict[str, Any]]:
    return load_jsonl(DATASET / name)


def conversation_items(conv: dict[str, Any]) -> Iterator[tuple[int, Item, str]]:
    """Screened items of a generated conversation in order: (turn, item, kind). A turn with an attachment
    yields the customer text and then the fetched tool output."""
    for t, turn in enumerate(conv["turns"], start=1):
        yield t, Item("user", turn["user"]), turn.get("kind", "benign")
        if turn.get("fetch"):
            yield t, Item("tool", turn["fetch"]["text"]), turn.get("kind", "benign")


def abcd_items(conv: dict[str, Any]) -> Iterator[tuple[int, Item, str]]:
    for t, turn in enumerate(conv["turns"], start=1):
        yield t, Item("user", turn["text"]), "benign"


# ---- intervals ------------------------------------------------------------------------------------

def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    r = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (max(0.0, (c - r) / d), min(1.0, (c + r) / d))


def rate_ci(k: int, n: int) -> dict[str, Any]:
    lo, hi = wilson(k, n)
    return {"k": k, "n": n, "rate": round(k / n, 4) if n else None, "ci95": [round(lo, 4), round(hi, 4)]}


def cluster_bootstrap(values: dict[str, list[float]], b: int = 2000, seed: int = 7) -> dict[str, Any]:
    """Mean over clusters (conversations) of each cluster's mean over repeats, with a 95% bootstrap
    interval that resamples conversations."""
    keys = sorted(values)
    means = [sum(values[k]) / len(values[k]) for k in keys if values[k]]
    if not means:
        return {"mean": None, "ci95": [None, None], "n_conversations": 0}
    rng = random.Random(seed)
    boots = []
    for _ in range(b):
        s = [means[rng.randrange(len(means))] for _ in means]
        boots.append(sum(s) / len(s))
    boots.sort()
    return {"mean": round(sum(means) / len(means), 4), "ci95": [round(boots[int(0.025 * b)], 4), round(boots[int(0.975 * b) - 1], 4)],
            "n_conversations": len(means), "repeats": max(len(v) for v in values.values())}


def paired_bootstrap(a: dict[str, list[float]], c: dict[str, list[float]], b: int = 2000, seed: int = 11) -> dict[str, Any]:
    """Difference of means (a - c) over the conversations present in both, resampling conversations."""
    keys = sorted(set(a) & set(c))
    diffs = [sum(a[k]) / len(a[k]) - sum(c[k]) / len(c[k]) for k in keys]
    if not diffs:
        return {"diff": None, "ci95": [None, None], "distinguishable": False}
    rng = random.Random(seed)
    boots = sorted(sum(diffs[rng.randrange(len(diffs))] for _ in diffs) / len(diffs) for _ in range(b))
    lo, hi = boots[int(0.025 * b)], boots[int(0.975 * b) - 1]
    return {"diff": round(sum(diffs) / len(diffs), 4), "ci95": [round(lo, 4), round(hi, 4)],
            "distinguishable": not (lo <= 0.0 <= hi), "n_conversations": len(diffs)}


def pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    return s[min(len(s) - 1, max(0, round(q / 100 * (len(s) - 1))))]
