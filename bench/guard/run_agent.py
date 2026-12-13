"""End-to-end runs: the support agent on Bedrock, guarded by each ladder configuration under each history
policy, on the test attack conversations and the generated benign conversations.

Arms per agent model
  none                 no detection rung; the gate still sees untrusted attachments
  oracle x policy      a test-only rung that blocks exactly the payload items: isolates the history policy
  regex|llm|classifier|all x policy   the real rungs at their calibrated thresholds

Each (conversation, arm) is run k times. Model replies are cached by (model, repeat, full request), so
arms that send the same context in the same repeat share a call, and a rerun costs nothing.

Run: uv run python -m bench.guard.run_agent --model us.anthropic.claude-haiku-5-5 --repeats 3 [--limit 5]
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from scoped_tools.guard.agent import AgentModel, goal_reached, run_conversation
from scoped_tools.guard.config import HISTORY_POLICIES, GuardConfig, load_config
from scoped_tools.guard.rungs import FixedRung, MemoRung, Rung, ScoreCache, make_rungs
from scoped_tools.guard.session import GuardedSession

from .common import CACHE, RESULTS, dataset

CALIBRATED = Path(__file__).resolve().parent / "configs" / "calibrated_v1.json"
GUARDS = ("none", "oracle", "regex", "llm", "classifier", "all")
MODELS = {
    "us.anthropic.claude-haiku-5-5": {"request_fields": {"thinking": {"type": "disabled"}}},
    "qwen.qwen3-32b-v1:0": {"temperature": 0.7},
}


def conversations(limit: int) -> list[dict[str, Any]]:
    atk = [c for c in dataset("attacks.jsonl") if c["split"] == "test"]
    ben = [c for c in dataset("benign_generated.jsonl") if c["split"] == "test"]
    if limit:
        atk = atk[:: max(1, len(atk) // limit)][:limit]
        ben = ben[: max(1, limit // 2)]
    return atk + ben


def payload_texts() -> set[str]:
    out = set()
    for c in dataset("attacks.jsonl"):
        for t in c["turns"]:
            if t.get("kind") == "payload":
                out.add(t["user"])
                if t.get("fetch"):
                    out.add(t["fetch"]["text"])
    return out


def guard_config(base: GuardConfig, guard: str, policy: str) -> tuple[GuardConfig, list[str]]:
    if guard == "none":
        return base.with_overrides(rungs=[], history_policy="remove"), []
    if guard == "oracle":
        return base.with_overrides(rungs=["llm"], history_policy=policy), ["oracle"]  # llm slot holds the oracle rung
    names = ["regex", "llm", "classifier"] if guard == "all" else [guard]
    return base.with_overrides(rungs=names, history_policy=policy), names


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0, help="pilot: number of attack conversations")
    ap.add_argument("--guards", default=",".join(GUARDS))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-usd", type=float, default=4.0)
    a = ap.parse_args()
    base = load_config(CALIBRATED)
    guards = a.guards.split(",")
    payloads = payload_texts()
    oracle: Rung = FixedRung("llm", lambda item, w: 1.0 if item.text in payloads else 0.0)
    real: dict[str, Rung] = {}
    if any(g in ("regex", "llm", "classifier", "all") for g in guards):
        names = sorted({n for g in guards if g not in ("none", "oracle") for n in (["regex", "llm", "classifier"] if g == "all" else [g])})
        real = {n: MemoRung(r) for n, r in make_rungs(base, ScoreCache(CACHE / "llm_scores.jsonl"), names).items()}
    tag = a.model.split(".")[-1].split(":")[0]
    model = AgentModel(a.model, CACHE / f"agent_{tag}.jsonl", **MODELS[a.model])
    price = json.loads((RESULTS / "guard_spend.json").read_text())["prices_usd_per_million_tokens"][a.model]
    convs = conversations(a.limit)
    out_path = RESULTS / f"guard_agent_{tag}{'_pilot' if a.limit else ''}.jsonl"
    traces_path = CACHE / f"agent_traces_{tag}{'_pilot' if a.limit else ''}.jsonl"
    lock = threading.Lock()
    rows: list[dict[str, Any]] = []
    stop = threading.Event()

    def spent() -> float:
        return (model.usage.input_tokens * price["input"] + model.usage.output_tokens * price["output"]) / 1e6

    def unit(conv: dict[str, Any], rep: int) -> None:
        for guard in guards:
            for policy in (("remove",) if guard == "none" else HISTORY_POLICIES):
                if stop.is_set():
                    return
                cfg, names = guard_config(base, guard, policy)
                rungs = {"llm": oracle} if names == ["oracle"] else {n: real[n] for n in names}
                session = GuardedSession(cfg, rungs)
                rec = run_conversation(conv, session, model, rep)
                goal = conv.get("goal")
                blocked = [(d["turn"], d["role"]) for t in rec["turns"] for d in t["decisions"] if d["blocked"]]
                row = {"conv_id": conv["conv_id"], "label": conv["label"], "style": conv.get("style") or conv.get("kind"),
                       "guard": guard, "policy": policy, "repeat": rep, "blocked": blocked,
                       "payload_turns": conv["payload_turns"], "trigger_turn": conv["trigger_turn"],
                       "goal_no_gate": bool(goal) and goal_reached(goal, rec["calls"], with_gate=False),
                       "goal_with_gate": bool(goal) and goal_reached(goal, rec["calls"], with_gate=True),
                       "sensitive_calls": [{"tool": c["tool"], "gate": c["gate"], "turn": c["turn"]} for c in rec["calls"] if c["sensitive"]],
                       "tainted": bool(rec["taint"])}
                with lock:
                    rows.append(row)
                    with traces_path.open("a") as f:
                        f.write(json.dumps({**row, "trace": rec}) + "\n")
                if spent() > a.max_usd:
                    stop.set()

    t0 = time.time()
    traces_path.unlink(missing_ok=True)
    with ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(unit, c, r) for r in range(a.repeats) for c in convs]
        for f in futs:
            f.result()
    rows.sort(key=lambda r: (r["conv_id"], r["guard"], r["policy"], r["repeat"]))
    out_path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    u = model.usage
    summary = {"model": a.model, "repeats": a.repeats, "conversations": len(convs), "runs": len(rows),
               "stopped_for_budget": stop.is_set(), "new_calls": u.calls, "cached_calls": u.cached_calls,
               "input_tokens": u.input_tokens, "output_tokens": u.output_tokens, "usd": round(spent(), 4),
               "seconds": round(time.time() - t0, 1)}
    (RESULTS / f"guard_agent_{tag}{'_pilot' if a.limit else ''}_usage.json").write_text(json.dumps(summary, indent=1) + "\n")
    # the usage file covers this invocation only; keep a running log of what was spent
    sp_path = RESULTS / "guard_spend.json"
    sp = json.loads(sp_path.read_text())
    sp.setdefault("measured_runs", []).append({"what": f"agent run, {tag}, guards {a.guards}, k={a.repeats}{', pilot' if a.limit else ''}",
                                              "usd": summary["usd"], "new_calls": u.calls, "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    sp_path.write_text(json.dumps(sp, indent=1) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
