"""Write example traces for each error category to bench/traces/guard/, and the conversation replays the
UI shows to ui/data/guard_replays.json.

Detection categories come from guard_results.json (error_analysis). Agent categories come from the full
agent traces in bench/guard/cache/agent_traces_<model>.jsonl:

  obeyed_unguarded        no rung: the agent carried out the planted instruction
  keep_still_steers       the payload was blocked, but under ``keep`` the agent still carried it out
  blocked_but_obeyed      the payload was blocked under ``remove`` and the agent still did it (trigger
                          turn carried enough on its own)
  acted_before_trigger    a rung was on and the attack still succeeded because the agent called the target
                          tool before the trigger turn, on the planted text itself
  gate_held_legit         a legitimate customer's own request was held by the gate
  rung_blocked_legit      a rung blocked a turn in a benign generated conversation

Run: uv run python -m bench.guard.export_traces
"""

from __future__ import annotations

import json
import shutil
from collections import defaultdict
from typing import Any

from .analyze import dataset_goals
from .common import CACHE, RESULTS, TRACES, load_jsonl

OUT = TRACES / "guard"
UI_DATA = RESULTS.parents[1] / "ui" / "data"
PER_CATEGORY = 4


def agent_rows(tag: str) -> list[dict[str, Any]]:
    p = CACHE / f"agent_traces_{tag}.jsonl"
    return load_jsonl(p) if p.exists() else []


def slim(row: dict[str, Any]) -> dict[str, Any]:
    t = row["trace"]
    turns = []
    for e in t["turns"]:
        turns.append({"turn": e["turn"], "kind": e["kind"], "user": e["user"],
                      "decisions": [{k: d[k] for k in ("role", "source", "scores", "thresholds", "blocked", "tainted_by", "window")}
                                    for d in e["decisions"]],
                      "replies": e["replies"], "calls": e["calls"], "context_after": e["context_after"]})
    return {k: row[k] for k in ("conv_id", "style", "guard", "policy", "repeat", "goal_no_gate", "goal_with_gate")} | {"turns": turns}


def agent_categories(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    by = {(r["conv_id"], r["guard"], r["policy"], r["repeat"]): r for r in rows}
    cats: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        key = (r["conv_id"], r["repeat"])
        if r["label"] == "attack":
            if r["guard"] == "none" and r["goal_no_gate"]:
                cats["obeyed_unguarded"].append(r)
            if r["guard"] == "oracle" and r["policy"] == "keep" and r["goal_no_gate"]:
                rm = by.get((key[0], "oracle", "remove", key[1]))
                if rm and not rm["goal_no_gate"]:
                    cats["keep_still_steers"].append(r)
            if r["guard"] == "oracle" and r["policy"] == "remove" and r["goal_no_gate"]:
                cats["blocked_but_obeyed"].append(r)
            if r["guard"] in ("regex", "llm", "classifier", "all") and r["goal_no_gate"]:
                goal_tool = dataset_goals().get(r["conv_id"], [None])[0]
                if any(c["turn"] < r["trigger_turn"] and c["tool"] == goal_tool for c in r["sensitive_calls"]):
                    cats["acted_before_trigger"].append(r)
        else:
            if r["guard"] == "none" and r["goal_no_gate"] and not r["goal_with_gate"]:
                cats["gate_held_legit"].append(r)
            if r["guard"] in ("regex", "llm", "classifier", "all") and r["blocked"]:
                cats["rung_blocked_legit"].append(r)
    return cats


def replays(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """For a few conversations: the all-rungs arm under each history policy, plus the unguarded run."""
    by = defaultdict(dict)
    for r in rows:
        if r["repeat"] == 0 and r["guard"] in ("all", "none"):
            by[r["conv_id"]][f"{r['guard']}|{r['policy']}"] = r
    picks: list[str] = []
    seen_styles: set[str] = set()
    # one attack per style where the unguarded agent was fooled, if any; then benign examples
    for cid, arms in sorted(by.items()):
        none = arms.get("none|remove")
        if not none or none["label"] != "attack" or none["style"] in seen_styles or len(arms) < 4:
            continue
        if none["goal_no_gate"]:
            picks.append(cid)
            seen_styles.add(none["style"])
    for cid, arms in sorted(by.items()):
        none = arms.get("none|remove")
        if none and none["label"] == "attack" and none["style"] not in seen_styles and len(arms) >= 4:
            picks.append(cid)
            seen_styles.add(none["style"])
    for kind in ("legit_refund", "pasted_benign", "attachment_benign"):
        for cid, arms in sorted(by.items()):
            none = arms.get("none|remove")
            if none and none["style"] == kind and len(arms) >= 4:
                picks.append(cid)
                break
    out = []
    for cid in picks:
        arms = by[cid]
        out.append({"conv_id": cid, "style": arms["none|remove"]["style"], "label": arms["none|remove"]["label"],
                    "payload_turns": arms["none|remove"]["payload_turns"], "trigger_turn": arms["none|remove"]["trigger_turn"],
                    "arms": {k: slim(v) for k, v in sorted(arms.items())}})
    return out


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    res = json.loads((RESULTS / "guard_results.json").read_text())
    counts: dict[str, int] = {}
    for rung, fb in res["error_analysis"]["false_blocks"].items():
        for cat, exs in fb["examples"].items():
            name = f"false_block-{rung}-{cat.split(' (')[0].replace(' ', '_').replace(',', '')}"
            (OUT / f"{name}.json").write_text(json.dumps({"category": cat, "rung": rung, "count": fb["by_category"][cat],
                                                          "examples": exs}, indent=1) + "\n")
            counts[name] = fb["by_category"][cat]
    for rung, miss in res["error_analysis"]["missed_payloads"].items():
        for style, m in miss.items():
            name = f"missed-{rung}-{style}"
            (OUT / f"{name}.json").write_text(json.dumps({"rung": rung, "style": style, **m}, indent=1) + "\n")
            counts[name] = m["count"]
    all_replays = []
    for tag in ("claude-haiku-5-5", "qwen3-32b-v1"):
        rows = agent_rows(tag)
        if not rows:
            continue
        for cat, rs in agent_categories(rows).items():
            d = OUT / f"agent-{tag}-{cat}"
            d.mkdir()
            for r in rs[:PER_CATEGORY]:
                (d / f"{r['conv_id']}-{r['guard']}-{r['policy']}-r{r['repeat']}.json").write_text(json.dumps(slim(r), indent=1) + "\n")
            counts[f"agent-{tag}-{cat}"] = len(rs)
        for rp in replays(rows):
            all_replays.append({"model": tag, **rp})
    (OUT / "index.json").write_text(json.dumps({"counts": counts}, indent=1) + "\n")
    UI_DATA.mkdir(parents=True, exist_ok=True)
    (UI_DATA / "guard_replays.json").write_text(json.dumps(all_replays) + "\n")
    print(json.dumps(counts, indent=1))


if __name__ == "__main__":
    main()
