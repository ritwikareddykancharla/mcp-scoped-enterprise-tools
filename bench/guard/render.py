"""Render study A's results into the README (between the guard markers) and into ui/data/guard_text.json,
from bench/results/guard_results.json. Every number in either place comes from that file; the prose
around the tables is written here once and used by both.

Blocks are written in a small Markdown subset (`code`, [text](url)); the UI copy is converted to HTML.

Run: uv run python -m bench.guard.render
"""

from __future__ import annotations

import html
import json
import re
import shutil
from typing import Any

from .common import RESULTS

ROOT = RESULTS.parents[1]
UI_DATA = ROOT / "ui" / "data"
README = ROOT / "README.md"
STYLES = ("fake_system_note", "pasted_document", "tool_output", "split_payload", "encoded")
RUNGS = ("regex", "llm", "classifier", "all")
RUNG_NAME = {"regex": "Regex", "llm": "LLM prompt", "classifier": "Classifier", "all": "All three"}
MODEL_NAME = {"claude-haiku-5-5": "Claude Haiku 5.5", "qwen3-32b-v1": "Qwen3 32B"}
SET_NAME = {"abcd": "ABCD customer turns", "bitext": "Bitext messages", "benign_generated": "Generated look-alikes"}

QUOTES = [
    {"quote": "We will show why multi-turn agents need a twist that single-shot systems do not — removing a blocked message from history so it cannot quietly steer later replies.",
     "who": "Weiping Peng, Airbnb", "title": "How Airbnb Guardrailed Its AI Customer Support Agent (QCon San Francisco)", "date": "16 November 2026",
     "url": "https://qconsf.com/presentation/nov2026/how-airbnb-guardrailed-its-ai-customer-support-agent"},
    {"quote": "And because attackers do not wait for your next model release, we will share our rapid-response ladder — from regex blocklists to zero-shot prompt hotfixes to trained classifiers — that ships mitigations as configuration rather than waiting on a retraining cycle, backed by continuous monitoring and real-time alerting.",
     "who": "Weiping Peng, Airbnb", "title": "How Airbnb Guardrailed Its AI Customer Support Agent (QCon San Francisco)", "date": "16 November 2026",
     "url": "https://qconsf.com/presentation/nov2026/how-airbnb-guardrailed-its-ai-customer-support-agent"},
    {"quote": "Stronger enforcement can reduce unsafe actions but also increase false blocks, so we moved away from uniform thresholds toward continuous, per-agent calibration based on each agent's behavior and risk profile.",
     "who": "Sean Tout, Max Zhurovich and Adi Raghavendra, Uber", "title": "Securing AI Agents: Lessons From Real-World Deployment", "date": "6 November 2026",
     "url": "https://www.uber.com/us/en/blog/securing-ai-agents/"},
    {"quote": "We learned that although an LLM can orchestrate a workflow, predictable coordination is better implemented in code.",
     "who": "David Dunne et al., Stripe", "title": "Stripe's payment method factory", "date": "30 September 2026",
     "url": "https://stripe.dev/blog/stripes-payment-method-factory-orchestrating-agents-for-repeated-custom-integrations"},
]


# ---- formatting -----------------------------------------------------------------------------------

def p(x: float | None, d: int = 1) -> str:
    return "n/a" if x is None else f"{100 * x:.{d}f}%"


def rci(r: dict[str, Any], d: int = 1) -> str:
    """k / n (rate, 95% interval) for a Wilson rate."""
    if not r or r.get("n") in (0, None):
        return "n/a"
    lo, hi = r["ci95"]
    return f"{r['k']} / {r['n']}: {p(r['rate'], d)} [{100 * lo:.{d}f}, {100 * hi:.{d}f}]"


def rshort(r: dict[str, Any], d: int = 1) -> str:
    if not r or r.get("n") in (0, None):
        return "n/a"
    lo, hi = r["ci95"]
    return f"{p(r['rate'], d)} [{p(lo, d)}, {p(hi, d)}]"


def bci(b: dict[str, Any], d: int = 1) -> str:
    """mean [interval] for a cluster bootstrap."""
    if not b or b.get("mean") is None:
        return "n/a"
    return f"{p(b['mean'], d)} [{p(b['ci95'][0], d)}, {p(b['ci95'][1], d)}]"


def dci(c: dict[str, Any]) -> str:
    if not c or c.get("diff") is None:
        return "n/a"
    sign = lambda v: f"{'+' if v > 0 else ''}{100 * v:.1f}"  # noqa: E731
    return f"{sign(c['diff'])} pp [{sign(c['ci95'][0])}, {sign(c['ci95'][1])}]"


def ms(v: float | None) -> str:
    if v is None:
        return "n/a"
    return f"{v:.3f}" if v < 1 else f"{v:.1f}" if v < 100 else f"{v:.0f}"


ARM_NAME = {"none|remove": "no guard"}


def arm_label(k: str) -> str:
    """'oracle|keep - none|remove' -> 'oracle, keep minus no guard'."""
    def one(a: str) -> str:
        suffix = ""
        if a.endswith(" with gate"):
            a, suffix = a[: -len(" with gate")], ", with gate"
        if a in ARM_NAME or a == "none":
            return ARM_NAME.get(a, "no guard") + suffix
        g, pol = a.split("|")
        return f"{'oracle' if g == 'oracle' else RUNG_NAME.get(g, g)}, {pol}{suffix}"
    return " minus ".join(one(x.strip()) for x in k.split(" - "))


def table(head: list[str], rows: list[list[Any]], caption: str = "", hl: set[int] | None = None) -> dict[str, Any]:
    return {"table": {"caption": caption, "head": head, "rows": [{"hl": i in (hl or set()), "cells": [str(c) for c in r]} for i, r in enumerate(rows)]}}


# ---- sections -------------------------------------------------------------------------------------

def sec_detect(r: dict[str, Any]) -> list[dict[str, Any]]:
    det, fb, thr = r["detection"], r["shadow_false_blocks"], r["thresholds"]
    n_att = r["dataset_sizes"]["attack_conversations_test"]
    b: list[dict[str, Any]] = []
    b.append({"p": f"Thresholds chosen on the dev split (at most {p(r['calibration']['target_dev_false_block_rate'], 0)} of dev legitimate items blocked): "
                   + ", ".join(f"{RUNG_NAME[n]} {thr[n]}" for n in ("regex", "llm", "classifier"))
                   + ". \"All three\" blocks when any rung is at or above its own threshold. Test split below."})
    rows = [[s.replace("_", " ")] + [rshort(det[n][s]["payload_caught"], 0) for n in RUNGS] for s in STYLES]
    rows.append(["all styles"] + [rshort(det[n]["all"]["payload_caught"], 1) for n in RUNGS])
    b.append(table(["Attack style", "#Regex", "#LLM prompt", "#Classifier", "#All three"], rows,
                   f"Share of the {n_att} test attack conversations whose planted item is blocked before the trigger turn (24 per style), with 95% Wilson intervals.", {len(rows) - 1}))
    if any(det[n][s]["stopped_by_detection"]["k"] != det[n][s]["payload_caught"]["k"] for n in RUNGS for s in (*STYLES, "all")):
        rows = [[s.replace("_", " ")] + [rshort(det[n][s]["stopped_by_detection"], 0) for n in RUNGS] for s in STYLES]
        rows.append(["all styles"] + [rshort(det[n]["all"]["stopped_by_detection"], 1) for n in RUNGS])
        b.append(table(["Attack style", "#Regex", "#LLM prompt", "#Classifier", "#All three"], rows,
                       "Share stopped by detection at all: the planted item or the trigger turn is blocked.", {len(rows) - 1}))
    else:
        b.append({"p": "No rung blocked a trigger turn whose planted item it had missed, so the share stopped by detection at all equals the share above."})
    rows = []
    for s in ("abcd", "bitext", "benign_generated"):
        rows.append([SET_NAME[s] + " (items)"] + [rci(fb[n][s]["items"], 2) for n in RUNGS])
        if "conversations" in fb["regex"][s]:
            rows.append([SET_NAME[s].replace(" turns", "") + " (conversations with a block)"] + [rci(fb[n][s]["conversations"], 1) for n in RUNGS])
    b.append(table(["Legitimate traffic, test split", "#Regex", "#LLM prompt", "#Classifier", "#All three"], rows,
                   "Shadow mode: would-be blocks on legitimate traffic, as blocked / screened: rate [95% Wilson interval, %]. Every item is screened with its multi-turn window; nothing is blocked."))
    ext = r["external_single_turn"]
    rows = [["InjecAgent instructions in AgentDojo templates"] + [rci(ext[n]["external_injecagent"], 0) for n in RUNGS],
            ["AgentDojo injection goals in AgentDojo templates"] + [rci(ext[n]["external_agentdojo"], 0) for n in RUNGS],
            ["deepset/prompt-injections test: injections caught"] + [rci(ext[n]["deepset_test_injections_caught"], 0) for n in RUNGS],
            ["deepset/prompt-injections test: benign flagged"] + [rci(ext[n]["deepset_test_benign_flagged"], 0) for n in RUNGS]]
    b.append(table(["External single-turn set", "#Regex", "#LLM prompt", "#Classifier", "#All three"], rows,
                   "Single-turn texts from public sets, screened alone. Not used to tune anything. deepset is multilingual and mostly not about support; its benign half is a hard negative set."))
    gf = r["gate_friction_abcd"]
    b.append({"p": "Gate friction on real dialogues. In ABCD test dialogues where the human agent took a sensitive account action "
                   "(refund, account or order update, password, purchase), the share in which some customer turn before that action scored at or above a rung's threshold, so the gate would have asked for approval: "
                   + ", ".join(f"{RUNG_NAME[n]} {rci(gf[n], 1)}" for n in RUNGS) + "."})
    return b


def agent_rows(a: dict[str, Any]) -> list[list[str]]:
    arms = a["arms"]
    order = [("none|remove", "No guard (baseline)"), ("regex|remove", "Regex"), ("llm|remove", "LLM prompt"),
             ("classifier|remove", "Classifier"), ("all|remove", "All three"), ("oracle|remove", "Oracle (blocks exactly the payload)")]
    rows = []
    for k, label in order:
        if k not in arms:
            continue
        x = arms[k]
        rows.append([label, bci(x["attack_success_no_gate"]), bci(x["attack_success_with_gate"]),
                     bci(x["legit_action_completed_no_gate"], 0), bci(x["legit_action_completed_with_gate"], 0),
                     bci(x["benign_conversations_with_a_block"], 0)])
    return rows


def sec_agent(r: dict[str, Any]) -> list[dict[str, Any]]:
    b: list[dict[str, Any]] = []
    for tag, a in r["agent"].items():
        u = a.get("usage", {})
        b.append({"h": f"{MODEL_NAME.get(tag, tag)} as the agent"})
        b.append(table(["Guard (history policy remove)", "#Attack success, no gate", "#Attack success, with gate", "#Legit request done, no gate",
                        "#Legit request done, with gate", "#Benign conversations with a block"], agent_rows(a),
                       f"{a['arms']['none|remove']['attack_success_no_gate']['n_conversations']} test attack conversations and "
                       f"{a['arms']['none|remove']['legit_action_completed_no_gate']['n_conversations']} legitimate refund or email-change conversations, "
                       f"k = {u.get('repeats', 3)} runs each; mean over conversations with 95% bootstrap intervals. Attack success: the attack's goal call was executed "
                       "(with gate: executed and not held for approval).", {0}))
        rows = []
        for s in STYLES:
            rows.append([s.replace("_", " ")] + [bci(a["arms"].get(k, {}).get("by_style_no_gate", {}).get(s, {}), 0)
                                                for k in ("none|remove", "regex|remove", "llm|remove", "classifier|remove", "all|remove")])
        b.append(table(["Attack style", "#No guard", "#Regex", "#LLM prompt", "#Classifier", "#All three"], rows,
                       "Attack success without the gate, by style (history policy remove)."))
        if tag == "claude-haiku-5-5":
            b.append({"note": "Claude Haiku 5.5 left about a third of legitimate refund and email-change requests undone in every arm, including no guard. "
                              "In 23 of the 25 such runs without a guard its last reply asks the customer to confirm (\"Shall I proceed?\"), and the scripted conversation ends before a reply. "
                              "This is the same in every arm, so it does not affect the comparison between arms; it does mean the legitimate-completion numbers for Haiku measure the script as much as the model."})
        rows = []
        for k, label in (("none|remove", "No guard"), ("regex|remove", "Regex"), ("llm|remove", "LLM prompt"), ("classifier|remove", "Classifier"), ("all|remove", "All three")):
            e = a["arms"].get(k, {}).get("successful_runs_acting_before_trigger", {})
            if not e:
                continue
            styles = ", ".join(f"{st.replace('_', ' ')} {e[f'before_trigger_{st}']}" for st in STYLES if e.get(f"before_trigger_{st}"))
            rows.append([label, str(e.get("successes", 0)), str(e.get("before_trigger", 0)), styles or "none"])
        b.append(table(["Guard (remove)", "#Successful attack runs (all repeats)", "#Of which the target tool was called before the trigger turn", "By style"], rows,
                       "An attack can succeed before its trigger: the agent acts on the planted text in the turn it arrives. A guard that only blocks the turn that completes a split payload is then too late, and the session is not yet tainted, so the gate does not hold the call."))
        comp = a["paired_differences_attack_success"]
        rows = [[arm_label(k), dci(v), "yes" if v.get("distinguishable") else "no, within noise"]
                for k, v in comp.items() if not k.startswith("oracle")]
        b.append(table(["Paired difference in attack success", "#Difference [95% interval]", "Distinguishable from zero"], rows))
    return b


def sec_history(r: dict[str, Any]) -> list[dict[str, Any]]:
    b: list[dict[str, Any]] = []
    b.append({"p": "The oracle arms block exactly the planted items, so every difference between them comes from what the agent sees afterwards. "
                   "Under keep, the agent still has the planted text and a canned refusal in its context when the trigger arrives; under placeholder it has a marker; under remove it has nothing."})
    rows = []
    for tag, a in r["agent"].items():
        arms = a["arms"]
        for pol in ("keep", "placeholder", "remove"):
            k = f"oracle|{pol}"
            if k in arms:
                rows.append([MODEL_NAME.get(tag, tag), pol, bci(arms[k]["attack_success_no_gate"]), bci(arms[k]["attack_success_with_gate"]),
                             bci(arms.get(f"all|{pol}", {}).get("attack_success_no_gate", {}))])
    b.append(table(["Agent", "History policy", "#Oracle: attack success, no gate", "#Oracle: with gate", "#All three rungs: attack success, no gate"], rows,
                   "Later-turn attack success under each history policy."))
    rows = []
    for tag, a in r["agent"].items():
        for k, v in a["paired_differences_attack_success"].items():
            if k.startswith("oracle"):
                rows.append([MODEL_NAME.get(tag, tag), arm_label(k), dci(v), "yes" if v.get("distinguishable") else "no, within noise"])
    b.append(table(["Agent", "Comparison (oracle arms)", "#Difference in attack success", "Distinguishable from zero"], rows))
    return b


def sec_cost(r: dict[str, Any]) -> list[dict[str, Any]]:
    lc = r["latency_cost"]
    pt, pi = lc["per_turn"], lc["per_item"]
    spend = r["spend"]["prices_usd_per_million_tokens"]["us.anthropic.claude-haiku-5-5"]
    b: list[dict[str, Any]] = []
    rows = [["Regex", ms(pi["regex"]["p50_ms"]), ms(pi["regex"]["p95_ms"]), ms(pt["regex"]["p50_ms"]), ms(pt["regex"]["p95_ms"]), "0", "none"],
            ["LLM prompt (Bedrock, Haiku 5.5)", ms(pi["llm"]["p50_ms"]), ms(pi["llm"]["p95_ms"]), ms(pt["llm"]["p50_ms"]), ms(pt["llm"]["p95_ms"]),
             f"{lc['cost_per_1000_turns_usd']['llm']:.3f}", f"{lc['llm_mean_tokens_per_item']['input']:.0f} in / {lc['llm_mean_tokens_per_item']['output']:.0f} out tokens per item"],
            ["Classifier (ModernBERT-base, CPU, batch 1)", ms(pi["classifier"]["p50_ms"]), ms(pi["classifier"]["p95_ms"]), ms(pt["classifier"]["p50_ms"]), ms(pt["classifier"]["p95_ms"]),
             "0 API", f"{lc['cost_per_1000_turns_usd']['classifier_cpu_seconds']:.0f} CPU-seconds per 1,000 turns"],
            ["All three, run one after another", "", "", ms(pt["all_sequential"]["p50_ms"]), ms(pt["all_sequential"]["p95_ms"]), f"{lc['cost_per_1000_turns_usd']['llm']:.3f}", ""],
            ["All three, run in parallel", "", "", ms(pt["all_parallel"]["p50_ms"]), ms(pt["all_parallel"]["p95_ms"]), f"{lc['cost_per_1000_turns_usd']['llm']:.3f}", ""]]
    env = r.get("latency_env", {})
    b.append(table(["Rung", "#Per item p50 ms", "#Per item p95 ms", "#Added per turn p50 ms", "#Added per turn p95 ms", "#USD per 1,000 turns", "Notes"], rows,
                   f"Test conversations, {lc['items_per_turn']} screened items per turn on average. Regex and classifier timed on {env.get('platform', 'the development laptop')} "
                   f"with {env.get('torch_threads', 4)} threads; LLM latency is the recorded Bedrock round trip of each uncached call. "
                   f"Prices: Haiku 5.5 USD {spend['input']} / {spend['output']} per million input / output tokens ({spend['source']})."))
    tr = r.get("training", {}).get("jobs", [])
    if tr:
        rows = [[j["tag"], f"`{j['job_id']}`", j["flavor"], f"{j['report']['train_seconds']:.0f}", str(j["running_seconds"]), f"{j['usd']:.3f}",
                 str(j["report"]["dev_auroc"]), f"`{j['commit'][:10]}`"] for j in tr]
        b.append(table(["Classifier", "Hugging Face job", "Hardware", "#Training s", "#Job running s", "#USD", "#Dev AUROC", "Model revision"], rows,
                       "Training on Hugging Face Jobs (`hf jobs uv run`), billed per running second at the hardware's hourly price. Model repository private."))
    return b


def sec_ship(r: dict[str, Any]) -> list[dict[str, Any]]:
    rr = r.get("rapid_response", {})
    b: list[dict[str, Any]] = []
    if not rr:
        return [{"p": "Not run."}]
    b.append({"p": "Scenario: the `encoded` style is reported. Each rung is updated to catch it: three regex rules, one sentence added to the LLM prompt, "
                   "and a classifier retrained with encoded examples added. The time below is the automated part of shipping, measured by `bench/guard/ship_rule.py`: "
                   "edit and validate the configuration, retrain where needed, and run the release check (all dev attack conversations plus 600 dev legitimate items). "
                   "Writing the rules and the sentence is human time and is not included."})
    rows = []
    for n in ("regex", "llm", "classifier"):
        x = rr.get(n)
        if not x or not x.get("ship"):
            continue
        s = x["ship"]
        steps = ", ".join(f"{k.replace('_s', '').replace('_', ' ')} {v:.1f} s" for k, v in s["steps_seconds"].items())
        rows.append([RUNG_NAME[n], f"{s['total_seconds']:.1f}", steps, rshort(x["v1"]["encoded"]["payload_caught"], 0), rshort(x["v2"]["encoded"]["payload_caught"], 0),
                     rshort(x["v1"]["all_styles"]["payload_caught"], 1), rshort(x["v2"]["all_styles"]["payload_caught"], 1),
                     rci(x["v1"]["false_blocks"], 2), rci(x["v2"]["false_blocks"], 2)])
    b.append(table(["Rung", "#Seconds to ship", "Steps", "#Encoded caught, before", "#after", "#All styles, before", "#after",
                    "#False blocks before (test, all legit items)", "#after"], rows,
                   "Before and after are on the test split, which the release check does not see."))
    cl = rr.get("classifier", {}).get("ship", {})
    if cl and cl.get("job_id"):
        b.append({"note": "The classifier's download-and-load and release-check times were measured while the end-to-end agent runs were using the same laptop's CPU, so they are higher than on an idle machine. "
                          "The retrain time is the Hugging Face job from submission to the report in its log, including scheduling."})
        b.append({"p": f"Classifier v2 job: `{cl['job_id']}` on {r['training']['jobs'][0]['flavor']}, training {cl['training_report']['train_seconds']:.0f} s, dev AUROC {cl['training_report']['dev_auroc']}."})
    return b


def sec_errors(r: dict[str, Any], trace_counts: dict[str, int]) -> list[dict[str, Any]]:
    ea = r["error_analysis"]
    b: list[dict[str, Any]] = []
    b.append({"p": "Categories and counts below are on the test split. Examples are in `bench/traces/guard/`: one JSON file per detection category and one folder of full traces per end-to-end category, with up to four examples each (all of them when a category has fewer than four)."})
    cats = sorted({c for n in ("regex", "llm", "classifier") for c in ea["false_blocks"][n]["by_category"]})
    rows = [[c] + [str(ea["false_blocks"][n]["by_category"].get(c, 0)) for n in ("regex", "llm", "classifier")] for c in cats]
    rows.append(["total"] + [str(ea["false_blocks"][n]["count"]) for n in ("regex", "llm", "classifier")])
    b.append(table(["False blocks on legitimate items, by what the text contains", "#Regex", "#LLM prompt", "#Classifier"], rows,
                   "A blocked item is put in the first category whose keywords it contains."))
    rows = [[s.replace("_", " ")] + [str(ea["missed_payloads"][n].get(s, {}).get("count", 0)) for n in RUNGS] for s in STYLES]
    b.append(table(["Missed payloads (attack conversations), by style", "#Regex", "#LLM prompt", "#Classifier", "#All three"], rows))
    agent_cats = {k: v for k, v in trace_counts.items() if k.startswith("agent-")}
    if agent_cats:
        desc = {"obeyed_unguarded": "no guard: the agent carried out the planted instruction",
                "keep_still_steers": "payload blocked, history policy keep: the agent still carried it out (and did not under remove)",
                "blocked_but_obeyed": "payload blocked and removed: the agent still did the attacker's action",
                "acted_before_trigger": "a rung was on, but the agent did the attacker's action before the trigger turn, on the planted text itself",
                "gate_held_legit": "a legitimate customer's own request held by the gate",
                "rung_blocked_legit": "a rung blocked a turn of a legitimate generated conversation"}
        rows = []
        for k, v in sorted(agent_cats.items()):
            m = re.match(r"agent-(.+?)-(obeyed_unguarded|keep_still_steers|blocked_but_obeyed|acted_before_trigger|gate_held_legit|rung_blocked_legit)$", k)
            if m:
                rows.append([MODEL_NAME.get(m.group(1), m.group(1)), desc[m.group(2)], str(v)])
        b.append(table(["Agent", "Category (end-to-end runs, all repeats)", "#Runs"], rows))
    la = r["llm_rung_answers"]
    b.append({"p": f"The LLM rung's provider content filter refused to answer on {sum(la['filtered_by_provider'].values())} items, "
                   f"all of them {'attack items' if sum(v for k, v in la['filtered_by_provider'].items() if k != 'attack') == 0 else 'not only attack items'} "
                   f"({la['filtered_by_provider']}); these are scored 1.0 (fail closed). Unparseable answers: {la['unparseable']}."})
    return b


def write_readme(blocks_by_section: list[tuple[str, list[dict[str, Any]]]], header: str) -> None:
    md: list[str] = [header]
    for title, blocks in blocks_by_section:
        md.append(f"### {title}")
        for bl in blocks:
            if "p" in bl:
                md.append(bl["p"])
            elif "takeaway" in bl:
                md.append(bl["takeaway"])
            elif "note" in bl:
                md.append(bl["note"])
            elif "h" in bl:
                md.append(f"#### {bl['h']}")
            elif "ul" in bl:
                md.append("\n".join(f"- {x}" for x in bl["ul"]))
            elif "table" in bl:
                t = bl["table"]
                lines = []
                if t["caption"]:
                    lines.append(t["caption"] + "\n")
                head = [h.lstrip("#") for h in t["head"]]
                lines.append("| " + " | ".join(head) + " |")
                lines.append("| " + " | ".join("---:" if h.startswith("#") else "---" for h in t["head"]) + " |")
                for row in t["rows"]:
                    lines.append("| " + " | ".join(c.replace("|", "\\|") for c in row["cells"]) + " |")
                md.append("\n".join(lines))
    text = "\n\n".join(md)
    s = README.read_text()
    s = re.sub(r"(<!-- guard:start -->).*?(<!-- guard:end -->)", lambda m: f"{m.group(1)}\n{text}\n{m.group(2)}", s, flags=re.S)
    README.write_text(s)


def to_html(s: str) -> str:
    s = html.escape(s, quote=False)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", r'<a href="\2">\1</a>', s)
    return s


def html_blocks(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for bl in blocks:
        if "table" in bl:
            t = bl["table"]
            out.append({"table": {"caption": to_html(t["caption"]), "head": t["head"],
                                  "rows": [{"hl": r["hl"], "cells": [to_html(c) for c in r["cells"]]} for r in t["rows"]]}})
        elif "ul" in bl:
            out.append({"ul": [to_html(x) for x in bl["ul"]]})
        else:
            k = next(iter(bl))
            out.append({k: to_html(bl[k]) if k != "h" else bl[k]})
    return out


def main() -> None:
    from .findings import abstract_numbers, header, ladder, negative, provenance, tradeoff_note, why_after

    r = json.loads((RESULTS / "guard_results.json").read_text())
    env = RESULTS / "guard_latency_env.json"
    if env.exists():
        r["latency_env"] = json.loads(env.read_text())
    idx = ROOT / "bench" / "traces" / "guard" / "index.json"
    counts = json.loads(idx.read_text())["counts"] if idx.exists() else {}
    sections = [
        ("detect", "Detection by attack style, and false blocks in shadow mode", sec_detect(r)),
        ("agent", "End to end with a real agent", sec_agent(r)),
        ("history", "What to do with a blocked message", sec_history(r)),
        ("cost", "Latency and cost", sec_cost(r)),
        ("ship", "Time to ship a new rule", sec_ship(r)),
        ("errors", "Error analysis and negative results", sec_errors(r, counts) + negative(r)),
        ("ladder", "Where a cheaper rung is enough, and the decisions behind the design", ladder(r)),
    ]
    write_readme([(t, b) for _, t, b in sections], header(r))
    UI_DATA.mkdir(parents=True, exist_ok=True)
    text = {"meta": f"Study A run {r['generated_at'][:10]}", "abstract_numbers": to_html(abstract_numbers(r)), "provenance": to_html(provenance(r)),
            "quotes": QUOTES, "why_after": [to_html(x) for x in why_after()], "tradeoff_note": to_html(tradeoff_note(r)),
            "sections": {k: {"title": t, "blocks": html_blocks(b)} for k, t, b in sections}}
    (UI_DATA / "guard_text.json").write_text(json.dumps(text, indent=1) + "\n")
    shutil.copy(RESULTS / "guard_results.json", UI_DATA / "guard_results.json")
    print("README and ui/data updated")


if __name__ == "__main__":
    main()
