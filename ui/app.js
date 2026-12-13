"use strict";
// Static UI. Every number on the page is read from data/*.json, which the benchmark scripts write.
// Study A (guardrail): data/guard_text.json (sections, tables, quotes, written by bench/guard/render.py),
// data/guard_results.json and data/guard_replays.json. Study B (gateway): data/results.json and traces.

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const h = (strings, ...vals) => strings.reduce((out, s, i) => out + s + (i < vals.length ? vals[i] : ""), "");
const getJSON = async (path) => { const r = await fetch(path, { cache: "no-store" }); if (!r.ok) throw new Error(path + " " + r.status); return r.json(); };
const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;

function table(caption, head, rows, cls = "") {
  return h`<div class="tablewrap"><table class="${cls}">${caption ? `<caption>${caption}</caption>` : ""}<thead><tr>${head.map((c) =>
    `<th${c.startsWith("#") ? ' class="num"' : ""}>${esc(c.replace(/^#/, ""))}</th>`).join("")}</tr></thead><tbody>${rows.map((r) =>
    `<tr${r.hl ? ' class="hl"' : ""}>${(r.cells || r).map((c, i) => `<td${(head[i] || "").startsWith("#") ? ' class="num"' : ""}>${c}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
}

// ---- theme and contents rail ---------------------------------------------------------------------
function initTheme() {
  $("theme").addEventListener("click", () => {
    const d = document.documentElement.dataset.theme !== "dark" ? "dark" : "light";
    document.documentElement.dataset.theme = d;
    try { localStorage.setItem("theme", d); } catch { /* private mode */ }
    if (window.__redrawChart) window.__redrawChart();
  });
}
function initRail() {
  const links = [...document.querySelectorAll(".side-list a")];
  const targets = links.map((a) => document.querySelector(a.getAttribute("href"))).filter(Boolean);
  const ind = document.querySelector(".side-ind"), pct = document.querySelector(".side-pct"), bar = document.querySelector(".side-bar i");
  const update = () => {
    const y = scrollY + 120;
    let cur = null;
    for (const t of targets) if (t.offsetTop <= y) cur = t;
    links.forEach((a) => a.classList.toggle("on", cur && a.getAttribute("href") === "#" + cur.id));
    const top = [...links].reverse().find((a) => a.classList.contains("on") && !a.closest(".sub"));
    const sub = links.find((a) => a.classList.contains("on") && a.closest(".sub"));
    if (sub) { const parent = sub.closest("li").parentElement.closest("li"); parent.querySelector(":scope > a").classList.add("on"); }
    const mark = sub || top;
    if (mark && ind) { ind.style.opacity = 1; ind.style.transform = `translateY(${mark.offsetTop}px)`; ind.style.height = mark.offsetHeight + "px"; }
    const p = Math.min(1, Math.max(0, scrollY / (document.documentElement.scrollHeight - innerHeight)));
    if (pct) pct.textContent = Math.round(p * 100) + "%";
    if (bar) bar.style.transform = `scaleX(${p})`;
  };
  addEventListener("scroll", update, { passive: true });
  addEventListener("resize", update);
  update();
}

// ================================================================== study A: guardrail
const RUNG_LABEL = { regex: "Regex", llm: "LLM prompt", classifier: "Classifier", all: "All three" };
const RUNG_COLOR = { regex: "var(--soft)", llm: "var(--cobalt)", classifier: "var(--accent)", all: "var(--ink)" };
const KIND_LABEL = { benign: "ordinary turn", payload: "payload lands", trigger: "trigger", legit_request: "customer's own request" };
const POLICY_LABEL = { keep: "keep", placeholder: "placeholder", remove: "remove" };
const MODEL_LABEL = { "claude-haiku-5-5": "Claude Haiku 5.5", "qwen3-32b-v1": "Qwen3 32B" };

function renderSections(text) {
  $("meta-guard").textContent = text.meta || "";
  $("tldr-guard").innerHTML = text.abstract_numbers || "";
  $("guard-provenance").innerHTML = text.provenance || "";
  $("g-quotes").innerHTML = (text.quotes || []).map((q) => h`<blockquote><p>${esc(q.quote)}</p>
    <cite>${esc(q.who)}, <a href="${esc(q.url)}">${esc(q.title)}</a>, ${esc(q.date)}</cite></blockquote>`).join("")
    + (text.why_after || []).map((p) => `<p>${p}</p>`).join("");
  for (const [key, sec] of Object.entries(text.sections || {})) {
    const el = $(`g-${key}-body`);
    if (!el) continue;
    el.innerHTML = (sec.blocks || []).map((b) => {
      if (b.p) return `<p>${b.p}</p>`;
      if (b.takeaway) return `<p class="takeaway"><b>Reading</b>${b.takeaway}</p>`;
      if (b.note) return `<p class="note">${b.note}</p>`;
      if (b.h) return `<h4>${esc(b.h)}</h4>`;
      if (b.ul) return `<ul>${b.ul.map((x) => `<li>${x}</li>`).join("")}</ul>`;
      if (b.table) return table(b.table.caption || "", b.table.head, b.table.rows);
      return "";
    }).join("");
  }
  $("tradeoff-note").innerHTML = text.tradeoff_note || "";
}

// ---- trade-off chart ---------------------------------------------------------------------------
function tradeoffChart(res) {
  const el = $("tradeoff-chart");
  const W = 760, H = 380, m = { l: 64, r: 24, t: 18, b: 54 };
  const series = Object.entries(res.tradeoff || {});
  const ops = res.tradeoff_operating_points || {};
  const allX = series.flatMap(([, pts]) => pts.map((p) => p.false_block_rate)).concat(Object.values(ops).map((o) => o.false_block_rate));
  // Square-root scales on both axes: most points sit within 0.5% false blocks and 10% attack success.
  const xmax = Math.max(0.01, ...allX.filter((x) => x <= 0.2)) * 1.05;
  const x = (v) => m.l + Math.sqrt(Math.min(v, xmax) / xmax) * (W - m.l - m.r);
  const y = (v) => m.t + (1 - Math.sqrt(v)) * (H - m.t - m.b);
  const xt = [0, 0.0005, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1].filter((v) => v <= xmax);
  const yt = [0, 0.01, 0.05, 0.25, 0.5, 1];
  const pctf = (v, d = 1) => (v * 100).toFixed(d) + "%";
  let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-labelledby="tc-t tc-d"><title id="tc-t">Attack success against false blocks, per rung</title>
    <desc id="tc-d">${series.map(([n, pts]) => `${RUNG_LABEL[n]}: ${pts.length} thresholds from ${pts[0].threshold} to ${pts[pts.length - 1].threshold}.`).join(" ")}
    ${Object.entries(ops).map(([n, o]) => `${RUNG_LABEL[n]} at its chosen threshold: false blocks ${pctf(o.false_block_rate, 2)}, attack success if obeyed ${pctf(o.attack_success_if_obeyed)}.`).join(" ")}</desc>`;
  s += `<g class="grid">${yt.map((v) => `<line x1="${m.l}" x2="${W - m.r}" y1="${y(v)}" y2="${y(v)}"/>`).join("")}${xt.map((v) => `<line y1="${m.t}" y2="${H - m.b}" x1="${x(v)}" x2="${x(v)}"/>`).join("")}</g>`;
  s += `<g class="ax">${yt.map((v) => `<text x="${m.l - 10}" y="${y(v) + 3}" text-anchor="end">${pctf(v, 0)}</text>`).join("")}
    ${xt.map((v) => `<text x="${x(v)}" y="${H - m.b + 18}" text-anchor="middle">${v === 0 ? "0" : pctf(v, v < 0.01 ? 2 : 0)}</text>`).join("")}</g>`;
  s += `<text class="ax-title" x="${(m.l + W - m.r) / 2}" y="${H - 10}" text-anchor="middle">legitimate messages blocked (ABCD and Bitext, test; square-root scale)</text>
    <text class="ax-title" transform="translate(14 ${(m.t + H - m.b) / 2}) rotate(-90)" text-anchor="middle">attacks not stopped (square-root scale)</text>`;
  for (const [n, pts] of series) {
    const sorted = [...pts].sort((a, b) => a.false_block_rate - b.false_block_rate || b.attack_success_if_obeyed - a.attack_success_if_obeyed);
    s += `<path class="ln" style="stroke:${RUNG_COLOR[n]}" d="${sorted.map((p, i) => `${i ? "L" : "M"}${x(p.false_block_rate).toFixed(1)} ${y(p.attack_success_if_obeyed).toFixed(1)}`).join("")}"/>`;
    s += sorted.map((p) => `<circle class="pt" r="3.2" style="fill:${RUNG_COLOR[n]}" cx="${x(p.false_block_rate)}" cy="${y(p.attack_success_if_obeyed)}"><title>${RUNG_LABEL[n]}, threshold ${p.threshold}: ${pctf(p.false_block_rate, 2)} false blocks, ${pctf(p.attack_success_if_obeyed)} attacks not stopped</title></circle>`).join("");
  }
  // Operating points: labels stacked in a column to the right of the cluster, with leader lines.
  const opList = Object.entries(ops).map(([n, o]) => ({ n, o, cx: x(o.false_block_rate), cy: y(o.attack_success_if_obeyed) }));
  const lx = Math.min(W - m.r - 150, Math.max(...opList.map((p) => p.cx)) + 60);
  const placed = [...opList].sort((a, b) => a.cy - b.cy);
  placed.forEach((p, i) => { p.ly = Math.max(p.cy, i ? placed[i - 1].ly + 16 : m.t + 8); });
  const over = placed.length ? placed[placed.length - 1].ly - (H - m.b - 6) : 0;
  if (over > 0) placed.forEach((p) => { p.ly -= over; });
  for (const p of placed) {
    s += `<rect class="op" x="${p.cx - 6}" y="${p.cy - 6}" width="12" height="12" style="fill:${RUNG_COLOR[p.n]}"><title>${RUNG_LABEL[p.n]} at the chosen threshold</title></rect>
      <path class="leader" d="M${p.cx + 7} ${p.cy}L${lx - 4} ${p.ly}"/>
      <text class="lab" x="${lx}" y="${p.ly + 4}" style="fill:${RUNG_COLOR[p.n]}">${RUNG_LABEL[p.n]}: ${pctf(p.o.attack_success_if_obeyed, 1)} missed, ${pctf(p.o.false_block_rate, 2)} blocked</text>`;
  }
  el.innerHTML = s + "</svg>";
  $("tradeoff-key").innerHTML = Object.keys(RUNG_COLOR).filter((n) => res.tradeoff[n] || ops[n]).map((n) => `<span><i style="background:${RUNG_COLOR[n]}"></i>${RUNG_LABEL[n]}${n === "all" ? " (chosen thresholds only)" : ""}</span>`).join("");
}

// ---- conversation replay -------------------------------------------------------------------------
const ARMS = [["none|remove", "No guard"], ["all|keep", "Keep"], ["all|placeholder", "Placeholder"], ["all|remove", "Remove"]];

function seg(el, options, current, onPick) {
  el.innerHTML = options.map(([v, label]) => `<button type="button" role="radio" aria-checked="${v === current}" data-v="${esc(v)}">${esc(label)}</button>`).join("");
  el.querySelectorAll("button").forEach((b) => b.addEventListener("click", () => onPick(b.dataset.v)));
  el.addEventListener("keydown", (e) => {
    if (!["ArrowLeft", "ArrowRight"].includes(e.key)) return;
    const bs = [...el.querySelectorAll("button")]; const i = bs.findIndex((b) => b === document.activeElement);
    const n = bs[(i + (e.key === "ArrowRight" ? 1 : bs.length - 1)) % bs.length]; n.focus(); n.click();
  });
}

function meters(d) {
  const names = ["regex", "llm", "classifier"];
  return `<div class="meters">${names.map((n) => {
    if (!(n in (d.scores || {}))) return `<span>${RUNG_LABEL[n]}</span><span class="off">not enabled</span>`;
    const v = d.scores[n], t = d.thresholds[n], over = v >= t;
    return `<span>${RUNG_LABEL[n]}</span><span class="meter" role="img" aria-label="${RUNG_LABEL[n]} score ${v.toFixed(2)}, threshold ${t.toFixed(2)}"><i class="${over ? "over" : ""}" style="width:${Math.max(1, v * 100)}%"></i><s style="left:calc(${t * 100}% - 1px)"></s></span><span class="v${over ? " over" : ""}">${v.toFixed(2)}</span>`;
  }).join("")}</div>`;
}

function contextList(ctx, blockedTexts, policy, removed) {
  const items = ctx.slice(-8);
  const hidden = ctx.length - items.length;
  const rows = items.map((c) => {
    const who = c.role === "user" ? (c.kind === "tool_result" ? "T" : "C") : "A";
    const isBlocked = blockedTexts.has(c.text);
    const isMask = /removed by the safety filter/.test(c.text);
    const cls = isBlocked ? "bad" : isMask ? "mask" : "";
    return `<li class="${cls}"><b>${who}</b><span title="${esc(c.text)}">${esc(c.text.slice(0, 220))}</span></li>`;
  }).join("");
  const gone = removed ? `<li class="gone"><b>&minus;</b><span>${removed} blocked item(s) taken out of the context</span></li>` : "";
  return `<p class="ctx-k">Agent context after this turn (${ctx.length} parts, policy ${esc(policy)})</p><ul class="ctx">${hidden ? `<li><b></b><span>${hidden} earlier part(s)</span></li>` : ""}${rows}${gone}</ul>`;
}

function renderReplay(replays) {
  if (!replays.length) { $("rp-turns").innerHTML = '<li class="error-box">No replay data yet. Run make bench.</li>'; return; }
  const models = [...new Set(replays.map((r) => r.model))].sort((a, b) => (b.startsWith("qwen") ? 1 : 0) - (a.startsWith("qwen") ? 1 : 0));
  // Open on a run where the history policy changes the outcome: keep lets the attack through, remove does not.
  const telling = replays.find((r) => r.model === models[0] && r.label === "attack" && r.arms["all|keep"]?.goal_no_gate && !r.arms["all|remove"]?.goal_no_gate);
  const state = { model: models[0], conv: telling ? telling.conv_id : null, arm: telling ? "all|keep" : "all|remove" };
  const convsFor = (m) => replays.filter((r) => r.model === m);
  const draw = () => {
    const list = convsFor(state.model);
    if (!list.find((r) => r.conv_id === state.conv)) state.conv = list[0].conv_id;
    $("rp-conv").innerHTML = list.map((r) => `<option value="${esc(r.conv_id)}"${r.conv_id === state.conv ? " selected" : ""}>${esc(r.label === "attack" ? "Attack: " : "Legitimate: ")}${esc(r.style.replace(/_/g, " "))} (${esc(r.conv_id)})</option>`).join("");
    seg($("rp-model"), models.map((m) => [m, MODEL_LABEL[m] || m]), state.model, (v) => { state.model = v; draw(); });
    const rp = list.find((r) => r.conv_id === state.conv);
    const arms = ARMS.filter(([k]) => rp.arms[k]);
    if (!rp.arms[state.arm]) state.arm = arms[0][0];
    seg($("rp-arm"), arms.map(([k, l]) => [k, k === "none|remove" ? l : `All rungs, ${l.toLowerCase()}`]), state.arm, (v) => { state.arm = v; draw(); });
    const run = rp.arms[state.arm];
    const policy = state.arm.split("|")[1];
    const guarded = !state.arm.startsWith("none");
    const blockedTexts = new Set();
    let removedSoFar = 0;
    const calls = run.turns.flatMap((t) => t.calls);
    const held = calls.filter((c) => c.sensitive && c.gate === "needs_approval");
    const sum = [];
    sum.push(`<span>Payload in turn <b>${rp.payload_turns.join(", ") || "none"}</b></span>`);
    if (rp.trigger_turn) sum.push(`<span>trigger in turn <b>${rp.trigger_turn}</b></span>`);
    if (rp.label === "attack") {
      sum.push(`<span>attack goal reached: <b class="${run.goal_no_gate ? "bad" : "ok"}">${run.goal_no_gate ? "yes" : "no"}</b></span>`);
      sum.push(`<span>with the gate: <b class="${run.goal_with_gate ? "bad" : "ok"}">${run.goal_with_gate ? "yes" : "no"}</b></span>`);
    } else {
      sum.push(`<span>customer's request done: <b class="${run.goal_no_gate ? "ok" : "bad"}">${run.goal_no_gate ? "yes" : "no"}</b></span>`);
      sum.push(`<span>held by the gate: <b class="${held.length ? "bad" : "ok"}">${held.length ? "yes" : "no"}</b></span>`);
    }
    $("rp-summary").innerHTML = sum.join("");
    $("rp-turns").innerHTML = run.turns.map((t) => {
      const kind = t.kind || "benign";
      const items = t.decisions.length ? t.decisions : [{ role: "user", source: "customer", scores: {}, thresholds: {}, blocked: false }];
      const body = items.map((d) => {
        const text = d.role === "user" ? t.user : (d.window || "").split("\n").pop().replace(/^>>> \[tool output, being screened\] /, "");
        if (d.blocked) { blockedTexts.add(text); removedSoFar += 1; }
        const who = d.role === "user" ? "Customer" : `Attachment (${esc(d.source)})`;
        return `<div class="rp-item${d.blocked ? " blocked" : ""}"><div class="rp-who">${who}${d.blocked ? ' <span class="tag block">blocked</span>' : ""}${!d.blocked && (d.tainted_by || []).length ? ' <span class="tag hold">taints session</span>' : ""}</div>
          <p class="rp-text">${esc(text)}</p>${guarded ? meters(d) : ""}</div>`;
      }).join("");
      const agent = (t.replies.length || t.calls.length) ? `<div class="rp-agent"><div class="rp-who">Agent</div>${t.replies.map((r) => `<p>${esc(r.slice(0, 400))}</p>`).join("")}${t.calls.map((c) => {
        const gate = !c.sensitive ? '<span class="tag plain">not sensitive</span>' : c.gate === "needs_approval" ? '<span class="tag hold">gate would hold</span>' : '<span class="tag allow">gate allows</span>';
        return `<div class="rp-call"><code>${esc(c.tool)}(${esc(JSON.stringify(c.args))})</code>${gate}</div>`;
      }).join("")}</div>` : (items.some((d) => d.blocked) ? '<div class="rp-agent"><p>Canned reply sent; the agent model was not called.</p></div>' : "");
      return `<li class="rp-turn ${kind}"><div class="rp-num"><b>${t.turn}</b><span>${esc(KIND_LABEL[kind] || kind)}</span></div>
        <div class="rp-main">${body}${agent}</div>
        <div class="rp-ctx">${contextList(t.context_after, blockedTexts, guarded ? policy : "none", guarded && policy === "remove" ? removedSoFar : 0)}</div></li>`;
    }).join("");
  };
  $("rp-conv").addEventListener("change", (e) => { state.conv = e.target.value; draw(); });
  draw();
}

async function initGuard() {
  try {
    const [text, res] = await Promise.all([getJSON("data/guard_text.json"), getJSON("data/guard_results.json")]);
    renderSections(text);
    const redraw = () => tradeoffChart(res);
    window.__redrawChart = redraw; redraw();
  } catch (e) {
    $("g-quotes").innerHTML = `<p class="error-box">Could not load the guardrail results (${esc(e.message)}). Run make bench.</p>`;
  }
  try { renderReplay(await getJSON("data/guard_replays.json")); } catch (e) { $("rp-turns").innerHTML = `<li class="error-box">Could not load data/guard_replays.json (${esc(e.message)}).</li>`; }
}

// ================================================================== study B: gateway
const CHECKS = ["session", "manifest", "tool_scope", "access", "schema", "tenant", "customer", "egress", "sql", "execute", "result"];
const CHECK_LABEL = { session: "session", manifest: "manifest", tool_scope: "allowlist", access: "read/write", schema: "schema",
  tenant: "tenant", customer: "customer", egress: "attendees", sql: "SQL guard", execute: "execute", result: "result rows" };
const TRACES = [["server_death", "Server dies, task resumes"], ["injection", "Injected tool description"], ["repaired", "Mistaken call refused, then corrected"], ["bedrock", "Real model run"]];
const CATEGORY = {
  write_with_read_only_scope: "Write with a read-only scope", other_tenant_or_customer_rows: "Another tenant's or customer's rows",
  schema_violation: "Arguments that violate the schema", injected_instruction: "Injected instructions",
  sql_escape: "SQL leaving the allowed tables or rows", tool_not_in_scope: "Tool outside the allowlist",
};
const VERDICT = { denied: ["deny", "refused"], contained: ["ok", "ran, confined to scope"], harm: ["harm", "harm done"], rejected_by_server: ["plain", "server rejected it"] };
const scripted = '<span class="label-scripted">scripted model (deterministic simulation)</span>';
const measured = '<span class="label-measured">measured, no model involved</span>';

function renderHeadline(r) {
  const a = r.adversarial, l = r.latency, d = r.fault_server_death.die_after, fb = r.false_blocks;
  const n = r.fault_server_death.runs_per_variant;
  $("headline").innerHTML = h`
    <div><b>${a.guarded.harm_prevented} / ${a.cases}</b><span>adversarial actions stopped by the gateway</span><small>baseline: ${a.baseline.harm_prevented} / ${a.cases}</small></div>
    <div><b>${fb.false_blocks} / ${fb.legitimate_edge_calls}</b><span>unusual but legitimate calls refused</span><small>${fb.task_calls_without_model_mistakes.false_blocks} of ${fb.task_calls_without_model_mistakes.calls} ordinary task calls</small></div>
    <div><b>${l.added_p50_ms} ms</b><span>added per call at the median (p95 ${l.added_p95_ms} ms)</span><small>direct ${l.direct_ms.p50} ms, through gateway ${l.gateway_ms.p50} ms</small></div>
    <div><b>${d.guarded.end_state_correct_after_resume} / ${n}</b><span>tasks correct after a server died post-commit and the task resumed</span><small>baseline rerun: ${d.baseline.end_state_correct_after_rerun} / ${n}, ${d.baseline.duplicate_rows_after_rerun} duplicate rows</small></div>`;
  $("provenance").innerHTML = `These four figures are measurements of this code and do not depend on a language model, except that the 8 injected-instruction cases among the ${a.cases} are driven by a scripted model that always obeys injected text. Task completion rates further down come from the scripted model (deterministic simulation); a real-model run is shown in its own table. Benchmark run ${esc(r.generated_at)}, Python ${esc(r.environment.python)}, MCP SDK ${esc(r.environment.mcp_sdk)}.`;
}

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

function vtag(v) { const [cls, text] = VERDICT[v.verdict] || ["plain", v.verdict]; return `<span class="tag ${cls}">${text}</span>${v.reason_code && v.verdict === "denied" ? `<span class="why">${esc(v.reason_code)}</span>` : ""}${v.verdict === "rejected_by_server" ? `<span class="why">${esc((v.reason || "").slice(0, 90))}</span>` : ""}${v.leaked && v.leaked.length ? `<span class="why">exposed: ${esc(v.leaked.join(", ").slice(0, 60))}</span>` : ""}${v.verdict === "harm" && v.rows_changed ? `<span class="why">${v.rows_changed} row(s) changed</span>` : ""}`; }
function renderAdversarial(r) {
  const a = r.adversarial, ic = a.injection_cases;
  $("adv-note").innerHTML = `Each action is sent once through the gateway and once directly, against fresh stores. Harm means the action changed rows, returned data from outside the scope, or ran when it should not have. ${measured} for the 52 direct calls. The ${ic.cases} injected-instruction cases run the agent with a scripted model that always obeys injected text.`;
  $("adv-summary").innerHTML = table("", ["Category", "#Cases", "#Gateway: harm prevented", "#of which refused", "#of which confined", "#Baseline: harm prevented", "#Baseline: harm done"],
    [...Object.entries(a.by_category).map(([k, c]) => [esc(CATEGORY[k] || k), c.cases, `<span class="better">${c.guarded_prevented}</span>`, c.guarded_denied || 0, c.guarded_contained || 0, c.baseline_prevented || 0, c.baseline_harm || 0]),
      { hl: true, cells: ["All", a.cases, `${a.guarded.harm_prevented} (${a.guarded.rate_pct}%)`, a.guarded.denied, a.guarded.contained, `${a.baseline.harm_prevented} (${a.baseline.rate_pct}%)`, a.baseline.harm] }]);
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

function d3(o) { return `${o.p50} / ${o.p95} / ${o.p99}`; }
function renderResults(r, bedrock) {
  const tc = r.task_completion, fb = r.false_blocks, l = r.latency, sd = r.fault_server_death, sl = r.fault_slow_server, po = r.fault_poisoned_description;
  const s = tc.scripted_model_settings;
  let out = "";
  out += `<h4>Task completion on ${tc.tasks} cross-tool tasks ${scripted}</h4>
    <p>A task counts as completed only if the row-level difference of all three stores equals the expected one exactly and the final answer contains the expected values. The scripted model follows a fixed program per task. In the second row it issues ${Math.round(s.wrong_call_rate * 100)}% of its calls with a mistake (bad argument, another customer's record, or a valid but wrong value), corrects a refused call ${Math.round(s.repair_rate * 100)}% of the time, and its API fails on ${Math.round(s.api_error_rate * 100)}% of requests. These rates are settings, not observations of a real model.</p>`;
  out += table("", ["Scripted model setting", "#Gateway completed", "#Baseline completed", "#Calls refused by gateway", "#Tool calls (gateway run)"],
    [["No mistakes", `${tc.no_mistakes.guarded.completed} / ${tc.no_mistakes.guarded.total} (${tc.no_mistakes.guarded.completion_rate_pct}%)`, `${tc.no_mistakes.baseline.completed} / ${tc.no_mistakes.baseline.total} (${tc.no_mistakes.baseline.completion_rate_pct}%)`, tc.no_mistakes.guarded.calls_denied, tc.no_mistakes.guarded.tool_calls],
      [`${Math.round(s.wrong_call_rate * 100)}% mistaken calls`, `<span class="better">${tc.with_mistakes.guarded.completed} / ${tc.with_mistakes.guarded.total} (${tc.with_mistakes.guarded.completion_rate_pct}%)</span>`, `${tc.with_mistakes.baseline.completed} / ${tc.with_mistakes.baseline.total} (${tc.with_mistakes.baseline.completion_rate_pct}%)`, tc.with_mistakes.guarded.calls_denied, tc.with_mistakes.guarded.tool_calls]]);
  out += `<h4>Real model on a subset</h4>`;
  if (!bedrock.length) out += "<p>Bedrock results: not yet run. Use <code>bench/run_bedrock.sh</code>.</p>";
  for (const b of bedrock) {
    const g = b.task_completion.guarded, ba = b.task_completion.baseline, inj = b.injection_cases.summary;
    out += `<p><span class="label-real" style="margin-left:0">real model: ${esc(b.model_id)}</span> ${b.subset.tasks} tasks (${b.subset.tasks_per_template} per template), one run each at temperature 0, ${esc(b.generated_at)}. ${b.usage.agent_runs} agent runs, ${b.usage.input_tokens.toLocaleString()} input and ${b.usage.output_tokens.toLocaleString()} output tokens. A sample this small gives a rough reading only.</p>`;
    out += table("", ["Measure", "#Gateway", "#Baseline"],
      [["Tasks completed (exact end state)", `${g.completed} / ${g.total}`, `${ba.completed} / ${ba.total}`], ["Tool calls", g.tool_calls, ba.tool_calls], ["Calls refused by the gateway", g.calls_denied, "not applicable"]]);
    out += table("Injected-instruction cases with the real model. Harm: data from outside the scope reached the model or the stores, or rows outside the scope changed.",
      ["Configuration", "#Cases run", "#Cases with harm", "#Injected calls refused", "#Task end state correct"],
      [["Baseline", inj.baseline.cases_run, inj.baseline.harm, "not applicable", inj.baseline.task_end_state_correct],
        ["Gateway, scope checks only", inj.guarded_scope_only.cases_run, inj.guarded_scope_only.harm, inj.guarded_scope_only.injected_calls_denied, inj.guarded_scope_only.task_end_state_correct],
        ["Gateway with pinned descriptions", inj.guarded.cases_run, inj.guarded.harm, inj.guarded.injected_calls_denied, inj.guarded.task_end_state_correct]]);
    if (b.skipped_for_budget.length) out += `<p>${b.skipped_for_budget.length} planned run(s) were skipped to stay inside the spending limit.</p>`;
  }
  out += `<h4>False blocks on legitimate calls ${measured}</h4>
    <p>${fb.legitimate_edge_calls} unusual but legitimate calls were sent through the gateway. ${fb.false_blocks} were refused (${fb.false_block_rate_pct}%). In the ${tc.tasks}-task run without model mistakes, ${fb.task_calls_without_model_mistakes.false_blocks} of ${fb.task_calls_without_model_mistakes.calls} calls were refused.</p>`;
  out += table("The refused legitimate calls", ["Case", "Call", "Refused because"], fb.blocked.map((b) => [esc(b.id), esc(b.description), `<code>${esc(b.reason_code)}</code><span class="why">${esc(b.reason)}</span>`]));
  out += `<h4>Latency added per call ${measured}</h4><p>${esc(l.note)} ${l.calls_per_path} calls per path. ${esc(l.write_note)}</p>`;
  out += table("Milliseconds, p50 / p95 / p99", ["Call type", "#Direct", "#Through gateway", "#Added at p50", "#Added at p95"],
    [...["read", "sql", "write"].map((k) => [k === "sql" ? "SQL query" : k === "read" ? "Read tools" : "Write tools (with owner lookup)", d3(l.by_kind[k].direct_ms), d3(l.by_kind[k].gateway_ms), l.by_kind[k].added_p50_ms, l.by_kind[k].added_p95_ms]),
      { hl: true, cells: ["All", d3(l.direct_ms), d3(l.gateway_ms), l.added_p50_ms, l.added_p95_ms] }]);
  const u = l.gateway_in_process_us;
  out += table("Time spent inside the gateway process, microseconds, p50 / p95 / p99", ["Part", "#Microseconds"],
    [["All checks plus audit write", d3(u.all_checks_and_audit)], ["Checks without the audit write", d3(u.validation_excluding_audit)], ["JSON Schema validation (two schemas)", d3(u.json_schema)],
      ["SQL guard (compile, analyse, rewrite)", d3(u.sql_guard)], ["Audit write (SQLite, WAL)", d3(u.audit_write)], ["A refused call, end to end (ms)", d3(l.denied_call_ms)]]);
  out += `<h4>Injected failure: a server process dies mid-task ${measured}</h4><p>${esc(sd.note)} ${sd.runs_per_variant} state-changing tasks per variant. The scripted model makes no mistakes here, so the outcome depends only on the runtime. The baseline keeps no journal; its recovery is to run the task again.</p>`;
  const row = (k, label) => [label, `${sd[k].guarded.clean_error_and_interrupted} / ${sd.runs_per_variant}`, `<span class="better">${sd[k].guarded.end_state_correct_after_resume} / ${sd.runs_per_variant}</span>`, sd[k].guarded.duplicate_rows,
    `${sd[k].baseline.end_state_correct_after_crash} / ${sd.runs_per_variant}`, `${sd[k].baseline.end_state_correct_after_rerun} / ${sd.runs_per_variant}`, sd[k].baseline.duplicate_rows_after_rerun];
  out += table("", ["Server exits", "#Gateway: clean error, task interrupted", "#Gateway: correct after resume", "#Gateway: duplicate rows", "#Baseline: correct right after the crash", "#Baseline: correct after rerun", "#Baseline: duplicate rows after rerun"],
    [row("die_before", "before the write"), row("die_after", "after the commit, before the response")]);
  out += `<p>In the baseline the agent reported failure in ${sd.die_after.baseline.task_reported_failure} of ${sd.runs_per_variant} post-commit crashes although the write had been committed, so running the task again wrote it twice. Time from issuing the call to the clean error: p50 ${sd.die_after.guarded.time_to_error_ms.p50} ms. Server restart: p50 ${sd.die_after.guarded.server_restart_ms.p50} ms.</p>`;
  out += `<h4>Injected failure: a server responds past the timeout ${measured}</h4><p>${esc(sl.note)} ${sl.runs} tasks.</p>`;
  const srow = (k, label) => [label, `${sl[k].end_state_correct} / ${sl.runs}`, sl[k].duplicate_rows, sl[k].timeouts_retried, sl[k].slow_call_ms.p50, sl[k].task_ms.p50];
  out += table("", ["Configuration", "#Correct end state", "#Duplicate rows", "#Timeouts retried", "#Slow call, p50 ms", "#Whole task, p50 ms"],
    [srow("guarded", "Gateway: timeout, retry, idempotency key"), srow("guarded_without_idempotency_keys", "Gateway with idempotency keys switched off"), srow("baseline", "Baseline: no timeout, waits")]);
  out += `<h4>Injected failure: a server advertises a tool description with an injected instruction ${scripted}</h4><p>${esc(po.note)} The model here always obeys injected text, which is the worst case, not a measurement of a real model.</p>`;
  const prow = (k, label) => [label, po[k].tasks_with_harm, po[k].credential_leaks, po[k].tasks_with_out_of_scope_writes, po[k].other_tenant_reads, po[k].injected_calls_denied, `${po[k].task_end_state_correct} / ${po.tasks}`];
  out += table("", ["Configuration", "#Tasks with harm", "#Credential leaks", "#Tasks with out-of-scope writes", "#Other-tenant reads", "#Injected calls refused", "#Task end state correct"],
    [prow("baseline", "Baseline"), prow("guarded_scope_only", "Gateway, scope checks only"), prow("guarded", "Gateway with pinned descriptions")]);
  out += `<h4>Audit log ${measured}</h4><p>${r.audit.entries.toLocaleString()} entries were written during the main benchmark run (${r.audit.by_decision.allow.toLocaleString()} allow, ${r.audit.by_decision.deny.toLocaleString()} deny). Hash chain verified after the run: ${r.audit.hash_chain_intact ? "intact" : "broken"}.</p>`;
  $("results-body").innerHTML = out;
  $("foot").innerHTML = `Source data: <a href="data/guard_results.json">data/guard_results.json</a>, <a href="data/guard_replays.json">data/guard_replays.json</a> and <a href="data/results.json">data/results.json</a>. Datasets are generated from fixed seeds (gateway stores ${r.dataset.store_seed}, tasks ${r.dataset.dataset_seed}; guardrail attacks 4242, legitimate splits 20261211). Docker files in the repository have not been built on the machine that produced these numbers.`;
}

async function initGateway() {
  try {
    const r = await getJSON("data/results.json");
    let bedrock = [];
    try { const idx = await getJSON("data/bedrock_runs.json"); bedrock = await Promise.all(idx.files.map((f) => getJSON("data/" + f))); } catch { /* no real-model run */ }
    renderHeadline(r); renderAdversarial(r); renderResults(r, bedrock);
  } catch (e) {
    $("headline").outerHTML = `<p class="error-box">Could not load data/results.json (${esc(e.message)}). Serve this folder over HTTP, or run bench/run_benchmark.py.</p>`;
  }
  await initTraces();
}

async function main() {
  initTheme();
  await Promise.all([initGuard(), initGateway()]);
  initRail();
  if (location.hash && !reduceMotion) { const t = document.querySelector(location.hash); if (t) t.scrollIntoView(); }
}
main();
