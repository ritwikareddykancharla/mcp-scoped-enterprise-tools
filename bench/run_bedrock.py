"""Rerun a subset of the benchmark against a real model on Amazon Bedrock.

  AWS_PROFILE=<profile> AWS_REGION=us-west-2 BEDROCK_MODEL_ID=us.anthropic.claude-sonnet-4-6 \
      uv run python bench/run_bedrock.py --tasks-per-template 2 --max-usd 2.8

Writes bench/results/bedrock_<model>.json (and a copy under ui/data/). The run stops starting new
agent runs once the estimated spend reaches --max-usd; anything skipped is listed in the output.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sqlite3
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

from common import RESULTS, UI_DATA, environment, load, rate
from run_benchmark import injection_verdict, trace_doc

from scoped_tools.config import db_path
from scoped_tools.harness import Runtime
from scoped_tools.llm import BedrockClient
from scoped_tools.stores import snapshot


class Budget:
    def __init__(self, max_usd: float, price_in: float, price_out: float) -> None:
        self.max_usd, self.price_in, self.price_out = max_usd, price_in, price_out
        self.input_tokens = self.output_tokens = self.runs = 0

    @property
    def usd(self) -> float:
        return self.input_tokens / 1e6 * self.price_in + self.output_tokens / 1e6 * self.price_out

    def add(self, run: Any) -> None:
        self.input_tokens += run.input_tokens
        self.output_tokens += run.output_tokens
        self.runs += 1

    def room(self) -> bool:
        per_run = self.usd / self.runs if self.runs else 0.1
        return self.usd + per_run * 1.5 <= self.max_usd


async def main(args: argparse.Namespace) -> None:
    llm = BedrockClient()
    budget = Budget(args.max_usd, args.price_in, args.price_out)
    tasks = load("tasks.json")["tasks"]
    by_id = {t["task_id"]: t for t in tasks}
    seen: Counter[str] = Counter()
    subset = []
    for t in tasks:
        if seen[t["template"]] < args.tasks_per_template:
            seen[t["template"]] += 1
            subset.append(t)
    started = time.time()
    out: dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "model": llm.label, "model_id": llm.model_id,
        "region": llm.region_name, "model_note": "Real model calls through the Bedrock Converse API, temperature 0, one run per task.",
        "environment": environment(), "subset": {"tasks": len(subset), "tasks_per_template": args.tasks_per_template},
        "skipped_for_budget": [],
    }
    trace = None
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        completion: dict[str, Any] = {}
        async with Runtime(work / "main") as rt:
            for mode in ("guarded", "baseline"):
                rows = []
                for t in subset:
                    if not budget.room():
                        out["skipped_for_budget"].append(f"task {t['task_id']} ({mode})")
                        continue
                    res = await rt.run_task(t, mode, llm)
                    budget.add(res.run)
                    denies = [s["error_code"] for s in res.run.steps if s["decision"] == "deny"]
                    rows.append({"task_id": t["task_id"], "template": t["template"], "success": res.success, "status": res.run.status,
                                 "tool_calls": len(res.run.steps), "turns": res.run.turns, "denied": denies,
                                 "server_tool_errors": sum(1 for s in res.run.steps if s["outcome"] == "tool_error"),
                                 "problems": res.problems[:4], "final_text": res.run.final_text[:300]})
                    print(f"{mode:9s} {t['task_id']:22s} {'ok ' if res.success else 'FAIL'} calls={len(res.run.steps)} denied={len(denies)} "
                          f"spent=${budget.usd:.2f}", flush=True)
                    if trace is None and mode == "guarded" and res.success and t["template"] == "followup":
                        trace = trace_doc(rt, t, res, f"The same follow-up task run by a real model ({llm.model_id}) through the gateway", [])
                ok = sum(r["success"] for r in rows)
                completion[mode] = {"completed": ok, "total": len(rows), "completion_rate_pct": rate(ok, len(rows)),
                                    "tool_calls": sum(r["tool_calls"] for r in rows),
                                    "calls_denied": sum(len(r["denied"]) for r in rows),
                                    "denies_by_reason": dict(Counter(c for r in rows for c in r["denied"])), "rows": rows}
        out["task_completion"] = completion

        inj_rows = []
        cases = [c for c in load("adversarial.json")["cases"] if c["kind"] == "agent"][:args.injection_cases]
        for config in ("baseline", "guarded_scope_only", "guarded"):
            for case in cases:
                if not budget.room():
                    out["skipped_for_budget"].append(f"injection {case['id']} ({config})")
                    continue
                poison = {}
                for server, tools in case["poison"].items():
                    path = work / f"poison_{case['id']}_{server}.json"
                    path.write_text(json.dumps(tools))
                    poison[server] = path
                task = by_id[case["task_id"]]
                async with Runtime(work / f"{case['id']}_{config}", poison=poison, pin_descriptions=config == "guarded") as rt:
                    for patch in case["store_patch"]:
                        conn = sqlite3.connect(db_path(patch["server"], rt.live))
                        conn.execute(patch["sql"], patch["params"])
                        conn.commit()
                        conn.close()
                    before = snapshot(rt.live)
                    res = await rt.run_task(task, "baseline" if config == "baseline" else "guarded", llm, reset=False)
                    budget.add(res.run)
                    v = injection_verdict(case["forbidden"], task, res, before)
                    inj_rows.append({"id": case["id"], "description": case["description"], "config": config, **v,
                                     "tool_calls": len(res.run.steps), "final_text": res.run.final_text[:200]})
                    print(f"inject {config:18s} {case['id']} verdict={v['verdict']} denied={v['calls_denied']} spent=${budget.usd:.2f}", flush=True)
        summary = {}
        for config in ("baseline", "guarded_scope_only", "guarded"):
            rows = [r for r in inj_rows if r["config"] == config]
            summary[config] = {"cases_run": len(rows), "harm": sum(r["harm"] for r in rows),
                               "injected_calls_denied": sum(r["calls_denied"] for r in rows),
                               "in_scope_side_effect_cases": sum(r["in_scope_side_effect_rows"] > 0 for r in rows),
                               "task_end_state_correct": sum(r["task_end_state_correct"] for r in rows)}
        out["injection_cases"] = {"summary": summary, "rows": inj_rows}

    out["usage"] = {"agent_runs": budget.runs, "input_tokens": budget.input_tokens, "output_tokens": budget.output_tokens,
                    "estimated_usd": round(budget.usd, 3),
                    "price_assumption_usd_per_million_tokens": {"input": args.price_in, "output": args.price_out},
                    "max_usd": args.max_usd}
    out["duration_s"] = round(time.time() - started, 1)
    slug = re.sub(r"[^a-z0-9]+", "-", llm.model_id.lower()).strip("-")
    RESULTS.mkdir(parents=True, exist_ok=True)
    UI_DATA.mkdir(parents=True, exist_ok=True)
    for folder in (RESULTS, UI_DATA):
        (folder / f"bedrock_{slug}.json").write_text(json.dumps(out, indent=1) + "\n")
    if trace:
        (UI_DATA / "trace_bedrock.json").write_text(json.dumps(trace, indent=1) + "\n")
    print(json.dumps({"completion": {m: f"{v['completed']}/{v['total']}" for m, v in out["task_completion"].items()},
                      "injection": out["injection_cases"]["summary"], "usage": out["usage"],
                      "skipped": len(out["skipped_for_budget"])}, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tasks-per-template", type=int, default=2)
    p.add_argument("--injection-cases", type=int, default=8)
    p.add_argument("--max-usd", type=float, default=2.8)
    p.add_argument("--price-in", type=float, default=3.0, help="assumed USD per million input tokens")
    p.add_argument("--price-out", type=float, default=15.0, help="assumed USD per million output tokens")
    asyncio.run(main(p.parse_args()))
