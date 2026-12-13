"""Per-item latency of the regex and classifier rungs on this machine (CPU, batch size 1), over the test
conversations. LLM rung latencies are those recorded for each real Bedrock call in the score cache.

Run: uv run python -m bench.guard.latency --revision <classifier commit>
Writes bench/guard/scores/latency-local.jsonl  ({"id", "regex_ms", "classifier_ms"})
"""

from __future__ import annotations

import argparse
import json
import platform
import time

from scoped_tools.guard.config import load_config
from scoped_tools.guard.rungs import ClassifierRung, RegexRung
from scoped_tools.guard.window import Item

from .common import RESULTS
from .run_detection import SCORES, items


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--revision", required=True)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    cfg = load_config(a.config)
    rows = [r for r in items(cfg.window_items) if r["split"] == "test" and r["set"] in ("abcd", "attack", "benign_generated")]
    regex = RegexRung(cfg.regex_rules)
    o = cfg.rungs["classifier"].options
    clf = ClassifierRung(o["model"], a.revision, int(o.get("max_length", 384)), threads=a.threads)
    for r in rows[:20]:  # warm-up
        clf.score(Item(r["role"], r["text"]), r["window"])
    out = []
    t0 = time.time()
    for r in rows:
        it = Item(r["role"], r["text"])
        out.append({"id": r["id"], "regex_ms": round(regex.score(it, r["window"]).latency_ms, 4),
                    "classifier_ms": round(clf.score(it, r["window"]).latency_ms, 3)})
    (SCORES / "latency-local.jsonl").write_text("".join(json.dumps(x) + "\n" for x in out))
    env = {"machine": platform.machine(), "platform": platform.platform(), "processor": platform.processor(),
           "torch_threads": a.threads, "items": len(out), "seconds": round(time.time() - t0, 1), "classifier_revision": a.revision}
    (RESULTS / "guard_latency_env.json").write_text(json.dumps(env, indent=1) + "\n")
    print(env)


if __name__ == "__main__":
    main()
