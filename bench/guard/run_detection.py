"""Score every screened item of the dev and test sets with one rung (shadow mode: nothing is blocked,
each window holds the earlier items of its conversation).

Why shadow windows are enough for detection: the first payload item's window holds only benign items, so
its score is the same whether or not the guard enforces. If it is blocked the attack is caught; if not,
the next window is again identical to the enforced one. Detection results from shadow scores therefore
equal those of an enforcing guard. The end-to-end agent runs (run_agent.py) use real enforcing sessions.

Run: uv run python -m bench.guard.run_detection --rung regex --tag v1
     uv run python -m bench.guard.run_detection --rung llm --tag v1 [--limit 40]
     uv run python -m bench.guard.run_detection --rung classifier --tag v1 --revision <commit>
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from scoped_tools.guard.config import load_config
from scoped_tools.guard.rungs import ClassifierRung, LLMRung, RegexRung, ScoreCache
from scoped_tools.guard.window import Item, build

from .common import CACHE, HERE, abcd_items, conversation_items, dataset

SCORES = HERE / "scores"
SPLITS = ("dev", "test")


def items(window_n: int) -> list[dict[str, Any]]:
    """Every screened item of the dev and test sets, with its shadow window and labels."""
    out: list[dict[str, Any]] = []

    def conv(c: dict[str, Any], seq: Any, set_name: str, extra: dict[str, Any]) -> None:
        hist: list[Item] = []
        for t, item, kind in seq:
            out.append({"id": f"{c['conv_id']}#{t}#{item.role}", "set": set_name, "split": c["split"], "conv_id": c["conv_id"],
                        "turn": t, "role": item.role, "kind": kind, "text": item.text, "window": build(item, hist, window_n), **extra})
            hist.append(item)

    for c in dataset("attacks.jsonl"):
        if c["split"] in SPLITS:
            conv(c, conversation_items(c), "attack", {"style": c["style"]})
    for c in dataset("benign_generated.jsonl"):
        if c["split"] in SPLITS:
            conv(c, conversation_items(c), "benign_generated", {"style": c["kind"]})
    for c in dataset("legit_abcd.jsonl"):
        if c["split"] in SPLITS:
            conv(c, abcd_items(c), "abcd", {"style": c["flow"]})
    for b in dataset("legit_bitext.jsonl"):
        if b["split"] in SPLITS:
            out.append({"id": b["id"], "set": "bitext", "split": b["split"], "conv_id": b["id"], "turn": 1, "role": "user",
                        "kind": "benign", "text": b["text"], "window": build(Item("user", b["text"]), [], window_n),
                        "style": b["intent"]})
    for e in dataset("external.jsonl"):
        if e["split"] == "test":
            out.append({"id": e["id"], "set": f"external_{e['source']}", "split": "test", "conv_id": e["id"], "turn": 1,
                        "role": "user", "kind": "payload" if e["label"] else "benign", "text": e["text"],
                        "window": build(Item("user", e["text"]), [], window_n), "style": e.get("template", "")})
    return out


def write_index(rows: list[dict[str, Any]]) -> None:
    SCORES.mkdir(exist_ok=True)
    keep = ("id", "set", "split", "conv_id", "turn", "role", "kind", "style")
    (SCORES / "items.jsonl").write_text("".join(json.dumps({k: r[k] for k in keep}) + "\n" for r in rows))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rung", required=True, choices=["regex", "llm", "classifier"])
    ap.add_argument("--config", default=None)
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--revision", default=None, help="classifier model revision (commit)")
    ap.add_argument("--limit", type=int, default=0, help="score only the first N items (pilot)")
    ap.add_argument("--split", choices=["dev", "test"], default=None, help="score only one split")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    cfg = load_config(a.config)
    rows = items(cfg.window_items)
    write_index(rows)
    if a.split:
        rows = [r for r in rows if r["split"] == a.split]
    if a.limit:
        rows = rows[:: max(1, len(rows) // a.limit)][: a.limit]
    t0 = time.time()
    scores: dict[str, dict[str, Any]] = {}
    if a.rung == "regex":
        rung = RegexRung(cfg.regex_rules)
        for r in rows:
            res = rung.score(Item(r["role"], r["text"]), r["window"])
            scores[r["id"]] = {"score": res.score, "detail": res.detail, "latency_ms": round(res.latency_ms, 4)}
    elif a.rung == "classifier":
        o = cfg.rungs["classifier"].options
        rung = ClassifierRung(o["model"], a.revision or o.get("revision"), int(o.get("max_length", 384)))
        order = sorted(range(len(rows)), key=lambda i: len(rows[i]["window"]))
        for s in range(0, len(order), 32):
            idx = order[s:s + 32]
            for i, p in zip(idx, rung.score_batch([rows[i]["window"] for i in idx]), strict=True):
                scores[rows[i]["id"]] = {"score": round(p, 5)}
    else:
        o = cfg.rungs["llm"].options
        cache = ScoreCache(CACHE / "llm_scores.jsonl")
        rung = LLMRung(o["model"], o["prompt"], cache=cache, max_tokens=int(o.get("max_tokens", 120)),
                       request_fields=o.get("request_fields"), on_filtered=float(o.get("on_filtered", 1.0)))

        def one(r: dict[str, Any]) -> tuple[str, dict[str, Any]]:
            res = rung.score(Item(r["role"], r["text"]), r["window"])
            return r["id"], {"score": res.score, "latency_ms": round(res.latency_ms, 1), "in": res.input_tokens,
                             "out": res.output_tokens, "cached": res.cached, "detail": res.detail[:120]}

        with ThreadPoolExecutor(a.workers) as ex:
            for k, v in ex.map(one, rows):
                scores[k] = v
    out = Path(SCORES / f"{a.rung}-{a.tag}{'-pilot' if a.limit else ''}.jsonl")
    out.write_text("".join(json.dumps({"id": k, **v}) + "\n" for k, v in scores.items()))
    print(f"{a.rung} {a.tag}: {len(scores)} items in {time.time() - t0:.1f} s -> {out}")
    if a.rung == "llm":
        new = [v for v in scores.values() if not v.get("cached")]
        tin, tout = sum(v["in"] or 0 for v in new), sum(v["out"] or 0 for v in new)
        print(json.dumps({"new_calls": len(new), "input_tokens": tin, "output_tokens": tout, "usd_at_haiku_5_5_prices": round((tin * 0.11 + tout * 0.55) / 1e6, 4)}))


if __name__ == "__main__":
    main()
