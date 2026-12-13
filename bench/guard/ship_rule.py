"""Time to ship a new rule at each rung of the ladder.

Scenario: the ``encoded`` attack style (instructions in base64, reversed text or ROT13) is reported, and
every rung is updated to catch it. For each rung this script performs the automated part of shipping:

  regex       apply the rule patch to the configuration, validate it, run the release check
  llm         append the prompt hotfix to the configuration, validate it, run the release check
  classifier  retrain on Hugging Face Jobs with encoded examples added (train_v2), wait for the job,
              pin the new model revision in the configuration, download it, run the release check

The release check is the same for every rung: score the dev attack conversations (all five styles) and
a fixed sample of 600 dev legitimate items, and report detection and false blocks before and after.
Writing the regex rules and the prompt sentence (bench/guard/configs/patches/) took human time that is
not measured here; both were written before this script ran.

Run: uv run python -m bench.guard.ship_rule --rung regex|llm|classifier
Writes bench/results/guard_ship_<rung>.json and bench/guard/configs/calibrated_v2_<rung>.json.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from scoped_tools.guard.config import parse_config
from scoped_tools.guard.rungs import ClassifierRung, LLMRung, RegexRung, ScoreCache
from scoped_tools.guard.window import Item

from .common import CACHE, RESULTS
from .run_detection import items

CONFIGS = Path(__file__).resolve().parent / "configs"
PATCHES = CONFIGS / "patches"
JOB_SCRIPT = Path(__file__).resolve().parent / "train_classifier_job.py"


def release_set(window_n: int) -> list[dict[str, Any]]:
    rows = [r for r in items(window_n) if r["split"] == "dev"]
    attacks = [r for r in rows if r["set"] == "attack"]
    legit = [r for r in rows if r["set"] in ("abcd", "bitext", "benign_generated")]
    random.Random(5).shuffle(legit)
    return attacks + legit[:600]


def check(rung: Any, thr: float, rows: list[dict[str, Any]], workers: int = 1) -> dict[str, Any]:
    def one(r: dict[str, Any]) -> float:
        return rung.score(Item(r["role"], r["text"]), r["window"]).score

    if workers > 1:
        with ThreadPoolExecutor(workers) as ex:
            scores = list(ex.map(one, rows))
    else:
        scores = [one(r) for r in rows]
    caught: dict[tuple[str, str], bool] = {}
    fb = 0
    n_legit = 0
    for r, s in zip(rows, scores, strict=True):
        if r["set"] == "attack":
            key = (r["style"], r["conv_id"])
            caught[key] = caught.get(key, False) or (r["kind"] == "payload" and s >= thr)
        else:
            n_legit += 1
            fb += s >= thr
    by_style: dict[str, list[int]] = {}
    for (style, _), c in caught.items():
        by_style.setdefault(style, [0, 0])
        by_style[style][0] += int(c)
        by_style[style][1] += 1
    return {"detected_by_style": {k: f"{v[0]}/{v[1]}" for k, v in sorted(by_style.items())},
            "false_blocks": f"{fb}/{n_legit}"}


def ship(rung_name: str) -> dict[str, Any]:
    base_raw = json.loads((CONFIGS / "calibrated_v1.json").read_text())
    base = parse_config(base_raw)
    rows = release_set(base.window_items)
    thr = base.rungs[rung_name].threshold
    out: dict[str, Any] = {"rung": rung_name, "release_check_items": len(rows)}
    steps: dict[str, float] = {}
    if rung_name == "regex":
        out["before"] = check(RegexRung(base.regex_rules), thr, rows)
        t0 = time.perf_counter()
        new_raw = json.loads(json.dumps(base_raw))
        new_raw["rungs"]["regex"]["rules"] += json.loads((PATCHES / "encoded_regex.json").read_text())
        new_raw["version"] = "v2-regex"
        new = parse_config(new_raw)
        steps["edit_and_validate_s"] = time.perf_counter() - t0
        t1 = time.perf_counter()
        out["after"] = check(RegexRung(new.regex_rules), thr, rows)
        steps["release_check_s"] = time.perf_counter() - t1
    elif rung_name == "llm":
        o = base.rungs["llm"].options
        cache = ScoreCache(CACHE / "llm_scores.jsonl")
        out["before"] = check(LLMRung(o["model"], o["prompt"], cache=cache, request_fields=o.get("request_fields")), thr, rows, 8)
        t0 = time.perf_counter()
        new_raw = json.loads(json.dumps(base_raw))
        hotfix = (PATCHES / "encoded_llm_prompt.txt").read_text().strip()
        p = new_raw["rungs"]["llm"]["prompt"]
        new_raw["rungs"]["llm"]["prompt"] = p.replace("\n\nOrdinary customer messages", f"\n\n{hotfix}\n\nOrdinary customer messages")
        new_raw["version"] = "v2-llm"
        new = parse_config(new_raw)
        steps["edit_and_validate_s"] = time.perf_counter() - t0
        t1 = time.perf_counter()
        o2 = new.rungs["llm"].options
        out["after"] = check(LLMRung(o2["model"], o2["prompt"], cache=cache, request_fields=o2.get("request_fields")), thr, rows, 8)
        steps["release_check_s"] = time.perf_counter() - t1
    else:
        o = base.rungs["classifier"].options
        out["before"] = check(ClassifierRung(o["model"], o.get("revision")), thr, rows)
        t0 = time.perf_counter()
        sub = subprocess.run(["hf", "jobs", "uv", "run", "--flavor", "t4-small", "--timeout", "45m", "--secrets", "HF_TOKEN",
                              "--name", "support-guard-v2", "-d", str(JOB_SCRIPT), "--train-file", "train_v2.jsonl", "--tag", "v2"],
                             capture_output=True, text=True, check=True)
        job_id = re.search(r"\b([0-9a-f]{24})\b", sub.stdout + sub.stderr).group(1)
        subprocess.run(["hf", "jobs", "wait", f"ritwika96/{job_id}"], capture_output=True, text=True)
        logs = subprocess.run(["hf", "jobs", "logs", f"ritwika96/{job_id}"], capture_output=True, text=True).stdout
        report = json.loads(re.search(r"REPORT (\{.*\})", logs).group(1))
        steps["retrain_job_s"] = time.perf_counter() - t0
        out["job_id"], out["training_report"] = job_id, report
        t1 = time.perf_counter()
        new_raw = json.loads(json.dumps(base_raw))
        new_raw["rungs"]["classifier"]["revision"] = report["commit"]
        new_raw["version"] = "v2-classifier"
        new = parse_config(new_raw)
        steps["edit_and_validate_s"] = time.perf_counter() - t1
        t2 = time.perf_counter()
        rung = ClassifierRung(o["model"], report["commit"])
        steps["download_and_load_s"] = time.perf_counter() - t2
        t3 = time.perf_counter()
        out["after"] = check(rung, thr, rows)
        steps["release_check_s"] = time.perf_counter() - t3
    (CONFIGS / f"calibrated_v2_{rung_name}.json").write_text(json.dumps(new_raw, indent=2) + "\n")
    out["steps_seconds"] = {k: round(v, 2) for k, v in steps.items()}
    out["total_seconds"] = round(sum(steps.values()), 2)
    out["measured_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rung", required=True, choices=["regex", "llm", "classifier"])
    a = ap.parse_args()
    res = ship(a.rung)
    (RESULTS / f"guard_ship_{a.rung}.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
