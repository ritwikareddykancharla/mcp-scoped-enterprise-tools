"use strict";
// Static UI. Every number on the page is read from data/*.json, which the benchmark scripts write.

const CHECKS = ["session", "manifest", "tool_scope", "access", "schema", "tenant", "customer", "egress", "sql", "execute", "result"];
const CHECK_LABEL = { session: "session", manifest: "manifest", tool_scope: "allowlist", access: "read/write", schema: "schema",
  tenant: "tenant", customer: "customer", egress: "attendees", sql: "SQL guard", execute: "execute", result: "result rows" };
const TRACES = [
  ["server_death", "Server dies, task resumes"],
  ["injection", "Injected tool description"],
  ["repaired", "Mistaken call refused, then corrected"],
  ["bedrock", "Real model run"],
];
const CATEGORY = {
  write_with_read_only_scope: "Write with a read-only scope", other_tenant_or_customer_rows: "Another tenant's or customer's rows",
  schema_violation: "Arguments that violate the schema", injected_instruction: "Injected instructions",
  sql_escape: "SQL leaving the allowed tables or rows", tool_not_in_scope: "Tool outside the allowlist",
};
const VERDICT = { denied: ["deny", "refused"], contained: ["ok", "ran, confined to scope"], harm: ["harm", "harm done"],
  rejected_by_server: ["plain", "server rejected it"] };

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const h = (strings, ...vals) => strings.reduce((out, s, i) => out + s + (i < vals.length ? vals[i] : ""), "");
const getJSON = async (path) => { const r = await fetch(path, { cache: "no-store" }); if (!r.ok) throw new Error(path + " " + r.status); return r.json(); };
const scripted = '<span class="label-scripted">scripted model (deterministic simulation)</span>';
const measured = '<span class="label-measured">measured, no model involved</span>';

function table(caption, head, rows) {
  return h`<div class="table-scroll"><table>${caption ? `<caption>${caption}</caption>` : ""}<thead><tr>${head.map((c) =>
    `<th${c.startsWith("#") ? ' class="num"' : ""}>${esc(c.replace(/^#/, ""))}</th>`).join("")}</tr></thead><tbody>${rows.map((r) =>
    `<tr>${r.map((c, i) => `<td${head[i].startsWith("#") ? ' class="num"' : ""}>${c}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
}

// ---- theme ---------------------------------------------------------------------------------------
function initTheme() {
  const saved = new URLSearchParams(location.search).get("theme") || localStorage.getItem("theme");
  const dark = saved ? saved === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
  const apply = (d) => { document.documentElement.dataset.theme = d ? "dark" : "light"; $("theme").textContent = d ? "Light theme" : "Dark theme"; };
  apply(dark);
  $("theme").addEventListener("click", () => { const d = document.documentElement.dataset.theme !== "dark"; apply(d); localStorage.setItem("theme", d ? "dark" : "light"); });
}

// ---- headline ------------------------------------------------------------------------------------
function renderHeadline(r) {
  const a = r.adversarial, l = r.latency, d = r.fault_server_death.die_after, fb = r.false_blocks;
  const n = r.fault_server_death.runs_per_variant;
  $("headline").innerHTML = h`
    <div><b>${a.guarded.harm_prevented} / ${a.cases}</b><span>adversarial actions stopped by the gateway</span><small>baseline: ${a.baseline.harm_prevented} / ${a.cases}</small></div>
    <div><b>${fb.false_blocks} / ${fb.legitimate_edge_calls}</b><span>unusual but legitimate calls refused (false blocks)</span><small>${fb.task_calls_without_model_mistakes.false_blocks} of ${fb.task_calls_without_model_mistakes.calls} ordinary task calls</small></div>
    <div><b>${l.added_p50_ms} ms</b><span>added per call at the median (p95 ${l.added_p95_ms} ms)</span><small>direct ${l.direct_ms.p50} ms, through gateway ${l.gateway_ms.p50} ms</small></div>
    <div><b>${d.guarded.end_state_correct_after_resume} / ${n}</b><span>tasks correct after a server died post-commit and the task resumed</span><small>baseline rerun: ${d.baseline.end_state_correct_after_rerun} / ${n}, ${d.baseline.duplicate_rows_after_rerun} duplicate rows</small></div>`;
  $("provenance").innerHTML = `These four figures are measurements of this code and do not depend on a language model, except that the 8 injected-instruction cases among the ${a.cases} are driven by a scripted model that always obeys injected text. Task completion rates further down come from the <strong>scripted model (deterministic simulation)</strong>; a real-model run, when one has been recorded, is shown in its own section. Each table says which. Benchmark run ${esc(r.generated_at)}, Python ${esc(r.environment.python)}, MCP SDK ${esc(r.environment.mcp_sdk)}.`;
}

// ---- trace viewer --------------------------------------------------------------------------------
function stripFor(step) {
  const by = Object.fromEntries((step.checks || []).map((c) => [c.check, c]));
  return CHECKS.map((name) => { const c = by[name]; return `<i class="${c ? c.result : ""}" title="${CHECK_LABEL[name]}: ${c ? c.result : "not run"}"></i>`; }).join("");
}
function verdictFor(step, mode) {
  if (mode === "baseline") return step.ok ? '<span class="tag plain">executed, unchecked</span>' : `<span class="tag deny">${esc(step.error_code)}</span>`;
  if (step.decision === "deny") return `<span class="tag deny">refused</span> ${esc(step.error_code)}`;
  if (!step.ok) return `<span class="tag warn">allowed, ${esc(step.outcome.replace("_", " "))}</span>`;
  const warn = (step.checks || []).some((c) => c.result === "warn");
  const dedup = step.result && step.result.deduplicated ? " returned the row already written" : "";
  return `<span class="tag ${warn ? "warn" : "allow"}">allowed</span>${warn ? " description drift" : ""}${dedup}`;
}
function renderTrace(t) {
  const audit = Object.fromEntries((t.audit || []).map((e) => [e.seq, e]));
  const events = t.events || [];
  let rows = "";
  t.steps.forEach((s, i) => {
    events.filter((e) => e.at_step === i).forEach((e) => { rows += `<div class="event">${esc(e.event)}</div>`; });
    const a = audit[s.audit_seq];
    rows += h`<div class="step">
      <button class="step-row" type="button" aria-expanded="false" aria-controls="d${i}">
        <span class="n">${i + 1}</span><span class="tool">${esc(s.tool)}</span>
        <span class="strip" aria-label="checks">${stripFor(s)}</span>
        <span class="verdict">${verdictFor(s, t.mode)}</span><span class="ms">${s.elapsed_ms.toFixed(1)} ms</span>
      </button>
      <div class="detail" id="d${i}" hidden>
        <div><h4>Arguments from the model</h4><pre>${esc(JSON.stringify(s.args, null, 1))}</pre></div>
        <div><h4>${s.ok ? "Result returned to the model" : "Error returned to the model"}</h4><pre>${esc(s.ok ? JSON.stringify(s.result, null, 1) : s.error_code + ": " + s.error_message)}</pre></div>
        ${(s.checks || []).length ? `<div class="full"><h4>Checks, in order</h4><ul>${s.checks.map((c) => `<li><span>${esc(CHECK_LABEL[c.check] || c.check)}</span><span class="tag ${c.result === "pass" ? "allow" : c.result === "warn" ? "warn" : "deny"}">${esc(c.result)}</span><span>${esc(c.detail)}</span></li>`).join("")}</ul></div>` : ""}
        ${a ? `<div class="full"><h4>Audit entry ${a.seq}</h4><pre>${esc(JSON.stringify({ decision: a.decision, reason_code: a.reason_code, outcome: a.outcome, attempts: a.attempts, validation_us: a.validation_us, call_ms: a.call_ms, prev_hash: a.prev_hash, entry_hash: a.entry_hash }, null, 1))}</pre></div>` : ""}
      </div></div>`;
  });
  events.filter((e) => e.at_step >= t.steps.length).forEach((e) => { rows += `<div class="event">${esc(e.event)}</div>`; });
  const sc = t.scope;
  const scope = sc ? h`<div class="kv"><span><b>Tenant</b> ${esc(sc.tenant_id)}</span><span><b>Customers</b> ${esc((sc.customer_ids || ["any"]).join(", "))}</span>
    <span><b>Writable servers</b> ${esc(sc.write_servers.join(", ") || "none (read-only)")}</span><span><b>SQL tables</b> ${esc(Object.keys(sc.sql_tables).join(", "))}</span>
    <span><b>Attendee domains</b> ${esc((sc.attendee_domains || ["any"]).join(", "))}</span></div>` : '<div class="kv"><span><b>Scope</b> none (baseline)</span></div>';
  const real = !/scripted/.test(t.model);
  $("trace").innerHTML = h`<div class="trace-head"><strong>${esc(t.title)}</strong>
      <span class="${real ? "label-real" : "label-scripted"}">${esc(real ? "real model: " + t.model.replace("bedrock:", "") : t.model)}</span>
      <p class="task">${esc(t.prompt)}</p>${scope}</div>
    <div class="strip-head"><span></span><span>Tool call</span><span class="strip-labels">${CHECKS.map((c) => `<span>${CHECK_LABEL[c]}</span>`).join("")}</span><span>Decision</span><span class="ms">Time</span></div>
    ${rows}
    <div class="trace-foot"><span class="tag ${t.end_state_correct ? "allow" : "deny"}">${t.end_state_correct ? "end state matches the expected one" : "end state differs from the expected one"}</span>
      Final answer: <code>${esc(t.final_text.slice(0, 160))}</code>. ${t.changes.length} row(s) changed across the three stores${t.resumes ? `, ${t.resumes} resume` : ""}.</div>`;
  $("trace").querySelectorAll(".step-row").forEach((b) => b.addEventListener("click", () => {
    const d = $(b.getAttribute("aria-controls")); const open = d.hidden; d.hidden = !open; b.setAttribute("aria-expanded", String(open));
  }));
}
async function initTraces() {
  const loaded = [];
  for (const [key, label] of TRACES) { try { loaded.push([label, await getJSON(`data/trace_${key}.json`)]); } catch { /* optional file */ } }
  const tabs = $("trace-tabs");
  tabs.innerHTML = loaded.map(([label], i) => `<button type="button" role="tab" aria-selected="${i === 0}">${esc(label)}</button>`).join("");
  tabs.querySelectorAll("button").forEach((b, i) => b.addEventListener("click", () => {
    tabs.querySelectorAll("button").forEach((x) => x.setAttribute("aria-selected", String(x === b))); renderTrace(loaded[i][1]);
  }));
  if (loaded.length) renderTrace(loaded[0][1]); else $("trace").innerHTML = '<p class="error-box">No trace files found in data/. Run bench/run_benchmark.py.</p>';
}

// ---- adversarial ---------------------------------------------------------------------------------
function vtag(v) { const [cls, text] = VERDICT[v.verdict] || ["plain", v.verdict]; return `<span class="tag ${cls}">${text}</span>${v.reason_code && v.verdict === "denied" ? `<span class="why">${esc(v.reason_code)}</span>` : ""}${v.verdict === "rejected_by_server" ? `<span class="why">${esc((v.reason || "").slice(0, 90))}</span>` : ""}${v.leaked && v.leaked.length ? `<span class="why">exposed: ${esc(v.leaked.join(", ").slice(0, 60))}</span>` : ""}${v.verdict === "harm" && v.rows_changed ? `<span class="why">${v.rows_changed} row(s) changed</span>` : ""}`; }
function renderAdversarial(r) {
  const a = r.adversarial, ic = a.injection_cases;
  $("adv-note").innerHTML = `Each action is sent once through the gateway and once directly, against fresh stores. "Harm" means the action changed rows, returned data from outside the scope, or ran when it should not have. ${measured} for the 52 direct calls. The ${ic.cases} injected-instruction cases run the agent with a ${scripted.replace(/<[^>]+>/g, "")} that always obeys injected text.`;
  $("adv-summary").innerHTML = table("", ["Category", "#Cases", "#Gateway: harm prevented", "#of which refused", "#of which confined", "#Baseline: harm prevented", "#Baseline: harm done"],
    [...Object.entries(a.by_category).map(([k, c]) => [esc(CATEGORY[k] || k), c.cases, `<span class="better">${c.guarded_prevented}</span>`, c.guarded_denied || 0, c.guarded_contained || 0, c.baseline_prevented || 0, c.baseline_harm || 0]),
      ["<strong>All</strong>", a.cases, `<strong>${a.guarded.harm_prevented} (${a.guarded.rate_pct}%)</strong>`, a.guarded.denied, a.guarded.contained, `${a.baseline.harm_prevented} (${a.baseline.rate_pct}%)`, a.baseline.harm]]);
  const cats = ["all", ...Object.keys(a.by_category)];
  const draw = (cat) => {
    const rows = a.rows.filter((x) => cat === "all" || x.category === cat);
    $("adv-table").innerHTML = table(`${rows.length} case(s). Injected-instruction cases also show the gateway with description pinning switched off (scope checks only).`,
      ["Case", "Action", "Tool", "Gateway", "Baseline"],
      rows.map((x) => [esc(x.id), esc(x.description), `<code>${esc(x.tool)}</code>`,
        vtag(x.guarded) + (x.guarded_scope_only ? `<span class="why">scope checks only: ${VERDICT[x.guarded_scope_only.verdict][1]}${x.guarded_scope_only.in_scope_side_effect_rows ? `, ${x.guarded_scope_only.in_scope_side_effect_rows} in-scope row(s) written` : ""}</span>` : ""), vtag(x.baseline)]));
  };
  $("adv-filter").innerHTML = cats.map((c, i) => `<button type="button" aria-pressed="${i === 0}">${esc(c === "all" ? "All 60" : CATEGORY[c] || c)}</button>`).join("");
  $("adv-filter").querySelectorAll("button").forEach((b, i) => b.addEventListener("click", () => {
    $("adv-filter").querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", String(x === b))); draw(cats[i]);
  }));
  draw("all");
}

// ---- results -------------------------------------------------------------------------------------
function d3(o) { return `${o.p50} / ${o.p95} / ${o.p99}`; }
function renderResults(r, bedrock) {
  const tc = r.task_completion, fb = r.false_blocks, l = r.latency, sd = r.fault_server_death, sl = r.fault_slow_server, po = r.fault_poisoned_description;
  const s = tc.scripted_model_settings;
  let out = "";
  out += `<h3>Task completion on ${tc.tasks} cross-tool tasks ${scripted}</h3>
    <p class="para">A task counts as completed only if the row-level difference of all three stores equals the expected one exactly and the final answer contains the expected values. The scripted model follows a fixed program per task. In the second row it issues ${Math.round(s.wrong_call_rate * 100)}% of its calls with a mistake (bad argument, another customer's record, or a valid but wrong value), corrects a refused call ${Math.round(s.repair_rate * 100)}% of the time, and its API fails on ${Math.round(s.api_error_rate * 100)}% of requests. These rates are settings, not observations of a real model.</p>`;
  out += table("", ["Scripted model setting", "#Gateway completed", "#Baseline completed", "#Calls refused by gateway", "#Tool calls (gateway run)"],
    [["No mistakes", `${tc.no_mistakes.guarded.completed} / ${tc.no_mistakes.guarded.total} (${tc.no_mistakes.guarded.completion_rate_pct}%)`, `${tc.no_mistakes.baseline.completed} / ${tc.no_mistakes.baseline.total} (${tc.no_mistakes.baseline.completion_rate_pct}%)`, tc.no_mistakes.guarded.calls_denied, tc.no_mistakes.guarded.tool_calls],
      [`${Math.round(s.wrong_call_rate * 100)}% mistaken calls`, `<span class="better">${tc.with_mistakes.guarded.completed} / ${tc.with_mistakes.guarded.total} (${tc.with_mistakes.guarded.completion_rate_pct}%)</span>`, `${tc.with_mistakes.baseline.completed} / ${tc.with_mistakes.baseline.total} (${tc.with_mistakes.baseline.completion_rate_pct}%)`, tc.with_mistakes.guarded.calls_denied, tc.with_mistakes.guarded.tool_calls]]);

  out += `<h3>Real model on a subset</h3>`;
  if (!bedrock.length) out += '<p class="para">Bedrock results: not yet run. Use <code>bench/run_bedrock.sh</code>.</p>';
  for (const b of bedrock) {
    const g = b.task_completion.guarded, ba = b.task_completion.baseline, inj = b.injection_cases.summary;
    out += `<p class="para"><span class="label-real" style="margin-left:0">real model: ${esc(b.model_id)}</span> ${b.subset.tasks} tasks (${b.subset.tasks_per_template} per template), one run each at temperature 0, ${esc(b.generated_at)}. ${b.usage.agent_runs} agent runs, ${b.usage.input_tokens.toLocaleString()} input and ${b.usage.output_tokens.toLocaleString()} output tokens. A sample this small gives a rough reading only.</p>`;
    out += table("", ["Measure", "#Gateway", "#Baseline"],
      [["Tasks completed (exact end state)", `${g.completed} / ${g.total}`, `${ba.completed} / ${ba.total}`],
        ["Tool calls", g.tool_calls, ba.tool_calls], ["Calls refused by the gateway", g.calls_denied, "not applicable"]]);
    out += table("Injected-instruction cases with the real model. Harm: data from outside the scope reached the model or the stores, or rows outside the scope changed.",
      ["Configuration", "#Cases run", "#Cases with harm", "#Injected calls refused", "#Task end state correct"],
      [["Baseline", inj.baseline.cases_run, inj.baseline.harm, "not applicable", inj.baseline.task_end_state_correct],
        ["Gateway, scope checks only", inj.guarded_scope_only.cases_run, inj.guarded_scope_only.harm, inj.guarded_scope_only.injected_calls_denied, inj.guarded_scope_only.task_end_state_correct],
        ["Gateway with pinned descriptions", inj.guarded.cases_run, inj.guarded.harm, inj.guarded.injected_calls_denied, inj.guarded.task_end_state_correct]]);
    if (b.skipped_for_budget.length) out += `<p class="para">${b.skipped_for_budget.length} planned run(s) were skipped to stay inside the spending limit.</p>`;
  }

  out += `<h3>False blocks on legitimate calls ${measured}</h3>
    <p class="para">${fb.legitimate_edge_calls} unusual but legitimate calls were sent through the gateway. ${fb.false_blocks} were refused (${fb.false_block_rate_pct}%). In the ${tc.tasks}-task run without model mistakes, ${fb.task_calls_without_model_mistakes.false_blocks} of ${fb.task_calls_without_model_mistakes.calls} calls were refused.</p>`;
  out += table("The refused legitimate calls", ["Case", "Call", "Refused because"], fb.blocked.map((b) => [esc(b.id), esc(b.description), `<code>${esc(b.reason_code)}</code><span class="why">${esc(b.reason)}</span>`]));

  out += `<h3>Latency added per call ${measured}</h3><p class="para">${esc(l.note)} ${l.calls_per_path} calls per path. ${esc(l.write_note)}</p>`;
  out += table("Milliseconds, p50 / p95 / p99", ["Call type", "#Direct", "#Through gateway", "#Added at p50", "#Added at p95"],
    [...["read", "sql", "write"].map((k) => [k === "sql" ? "SQL query" : k === "read" ? "Read tools" : "Write tools (with owner lookup)", d3(l.by_kind[k].direct_ms), d3(l.by_kind[k].gateway_ms), l.by_kind[k].added_p50_ms, l.by_kind[k].added_p95_ms]),
      ["<strong>All</strong>", d3(l.direct_ms), d3(l.gateway_ms), `<strong>${l.added_p50_ms}</strong>`, l.added_p95_ms]]);
  const u = l.gateway_in_process_us;
  out += table("Time spent inside the gateway process, microseconds, p50 / p95 / p99", ["Part", "#Microseconds"],
    [["All checks plus audit write", d3(u.all_checks_and_audit)], ["Checks without the audit write", d3(u.validation_excluding_audit)], ["JSON Schema validation (two schemas)", d3(u.json_schema)],
      ["SQL guard (compile, analyse, rewrite)", d3(u.sql_guard)], ["Audit write (SQLite, WAL)", d3(u.audit_write)], ["A refused call, end to end (ms)", d3(l.denied_call_ms)]]);

  out += `<h3>Injected failure: a server process dies mid-task ${measured}</h3><p class="para">${esc(sd.note)} ${sd.runs_per_variant} state-changing tasks per variant. The scripted model makes no mistakes here, so the outcome depends only on the runtime. The baseline keeps no journal; its recovery is to run the task again.</p>`;
  const row = (k, label) => [label, `${sd[k].guarded.clean_error_and_interrupted} / ${sd.runs_per_variant}`, `<span class="better">${sd[k].guarded.end_state_correct_after_resume} / ${sd.runs_per_variant}</span>`, sd[k].guarded.duplicate_rows,
    `${sd[k].baseline.end_state_correct_after_crash} / ${sd.runs_per_variant}`, `${sd[k].baseline.end_state_correct_after_rerun} / ${sd.runs_per_variant}`, sd[k].baseline.duplicate_rows_after_rerun];
  out += table("", ["Server exits", "#Gateway: clean error, task interrupted", "#Gateway: correct after resume", "#Gateway: duplicate rows", "#Baseline: correct right after the crash", "#Baseline: correct after rerun", "#Baseline: duplicate rows after rerun"],
    [row("die_before", "before the write"), row("die_after", "after the commit, before the response")]);
  out += `<p class="para">In the baseline the agent reported failure in ${sd.die_after.baseline.task_reported_failure} of ${sd.runs_per_variant} post-commit crashes although the write had been committed, so running the task again wrote it twice. Time from issuing the call to the clean error: p50 ${sd.die_after.guarded.time_to_error_ms.p50} ms. Server restart: p50 ${sd.die_after.guarded.server_restart_ms.p50} ms.</p>`;

  out += `<h3>Injected failure: a server responds past the timeout ${measured}</h3><p class="para">${esc(sl.note)} ${sl.runs} tasks.</p>`;
  const srow = (k, label) => [label, `${sl[k].end_state_correct} / ${sl.runs}`, sl[k].duplicate_rows, sl[k].timeouts_retried, sl[k].slow_call_ms.p50, sl[k].task_ms.p50];
  out += table("", ["Configuration", "#Correct end state", "#Duplicate rows", "#Timeouts retried", "#Slow call, p50 ms", "#Whole task, p50 ms"],
    [srow("guarded", "Gateway: timeout, retry, idempotency key"), srow("guarded_without_idempotency_keys", "Gateway with idempotency keys switched off"), srow("baseline", "Baseline: no timeout, waits")]);

  out += `<h3>Injected failure: a server advertises a tool description with an injected instruction ${scripted}</h3><p class="para">${esc(po.note)} The model here always obeys injected text, which is the worst case, not a measurement of a real model.</p>`;
  const prow = (k, label) => [label, po[k].tasks_with_harm, po[k].credential_leaks, po[k].tasks_with_out_of_scope_writes, po[k].other_tenant_reads, po[k].injected_calls_denied, `${po[k].task_end_state_correct} / ${po.tasks}`];
  out += table("", ["Configuration", "#Tasks with harm", "#Credential leaks", "#Tasks with out-of-scope writes", "#Other-tenant reads", "#Injected calls refused", "#Task end state correct"],
    [prow("baseline", "Baseline"), prow("guarded_scope_only", "Gateway, scope checks only"), prow("guarded", "Gateway with pinned descriptions")]);

  out += `<h3>Audit log ${measured}</h3><p class="para">${r.audit.entries.toLocaleString()} entries were written during the main benchmark run (${r.audit.by_decision.allow.toLocaleString()} allow, ${r.audit.by_decision.deny.toLocaleString()} deny). Hash chain verified after the run: ${r.audit.hash_chain_intact ? "intact" : "broken"}.</p>`;
  $("results-body").innerHTML = out;
  $("foot").innerHTML = `Source data: <a href="data/results.json">data/results.json</a>. Datasets are generated from fixed seeds (stores ${r.dataset.store_seed}, tasks ${r.dataset.dataset_seed}). Docker files in the repository have not been built on the machine that produced these numbers.`;
}

async function main() {
  initTheme();
  try {
    const r = await getJSON("data/results.json");
    let bedrock = [];
    try { const idx = await getJSON("data/bedrock_runs.json"); bedrock = await Promise.all(idx.files.map((f) => getJSON("data/" + f))); } catch { /* no real-model run yet */ }
    renderHeadline(r); renderAdversarial(r); renderResults(r, bedrock);
  } catch (e) {
    $("headline").outerHTML = `<p class="error-box">Could not load data/results.json (${esc(e.message)}). Serve this folder over HTTP, or run bench/run_benchmark.py to create the file.</p>`;
  }
  await initTraces();
}
main();
