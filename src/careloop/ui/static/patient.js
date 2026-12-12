// Patient page: header, pre-visit brief, Ask box (SSE), timeline, goals, memory, adopted playbooks.
import {
  ApiError, clear, evidenceChip, fmtDate, fmtMs, fmtNum, h, icon, relTime, richText, severityBadge, spinnerLabel, streamSSE, titleCase, waterfall,
} from "./common.js";
import {
  call, cachedBrief, chronicFlags, complexity, errorText, rememberBrief, state, toast,
} from "./core.js";
import { findingCard, renderResult, statusBadge } from "./results.js";

const tidy = (s) => String(s || "").replace(/\s*\((?:disorder|finding|procedure|situation|regime\/therapy|record artifact|substance|product|morphologic abnormality)\)/g, "").trim();

// ----------------------------------------------------------------------------- header
export function complexityBadge(p) {
  const c = complexity(p);
  const el = h("span", { class: "cx", "data-level": c.level, title: "Heuristic from age, active medication count and active conditions. Not a clinical risk score." },
    h("span", { class: "cx-bars", "aria-hidden": "true" }, h("i"), h("i"), h("i")),
    `${c.label} complexity`);
  return el;
}

function header(p, onBrief, briefBtnRef) {
  const flags = chronicFlags(p);
  const loc = [p.city, p.state].filter(Boolean).join(", ");
  const btn = h("button", { type: "button", class: "btn primary", onclick: onBrief }, icon("list", 16), "Pre-visit brief");
  briefBtnRef.el = btn;
  return h("section", { class: "panel pt-head", "aria-labelledby": "pt-title" },
    h("div", { class: "who" },
      h("h1", { id: "pt-title" }, `${p.name_redacted || "Patient"}`, complexityBadge(p)),
      h("p", { class: "sub", text: [p.age != null ? `${p.age} y` : null, p.sex, loc, `${p.active_med_count ?? "?"} active medications`].filter(Boolean).join(" · ") }),
      flags.length ? h("div", { class: "chips pt-badges" }, flags.map((f) => h("span", { class: "badge" }, f))) : null,
      h("p", { class: "hint mono", text: p.patient_id })),
    h("div", { class: "actions" }, btn,
      h("a", { class: "btn", href: "#ask", onclick: (e) => { e.preventDefault(); document.getElementById("ask-input")?.focus(); } }, icon("search", 16), "Ask a question")));
}

// ----------------------------------------------------------------------------- brief
function briefPanel(patientId, ctx) {
  const body = h("div", { class: "panel-body", id: "brief-body" });
  const panel = h("section", { class: "panel", "aria-labelledby": "brief-title" },
    h("div", { class: "panel-head" }, icon("list", 18), h("h2", { id: "brief-title", text: "Pre-visit brief" }), h("span", { class: "grow" })),
    body);
  const head = panel.querySelector(".panel-head");

  const showEmpty = () => {
    const cached = cachedBrief(patientId);
    clear(body, h("div", { class: "empty" }, h("strong", { text: "No brief generated in this session" }),
      cached ? `Last run ${relTime(cached.at)}: ${Object.entries(cached.counts).filter(([, n]) => n).map(([k, n]) => `${n} ${k}`).join(", ") || "no findings"}. ` : null,
      "Runs every brief-enabled agent in parallel (care gaps, goals, and any domain agents that are registered) and ranks the findings by severity."));
  };
  showEmpty();

  const run = async () => {
    const btn = ctx.briefBtn.el;
    if (btn) btn.disabled = true;
    clear(body, spinnerLabel("Running the pre-visit brief across agents…"));
    body.setAttribute("aria-busy", "true");
    try {
      const outcome = await call(`/patients/${encodeURIComponent(patientId)}/brief`, { method: "POST", body: {} });
      rememberBrief(patientId, outcome);
      clear(body, renderResult(outcome, { onRetry: run }));
      head.querySelector(".grow").replaceWith(h("span", { class: "grow hint", text: `Generated ${new Date().toLocaleTimeString()}` }));
      ctx.onBrief?.(outcome);
    } catch (err) {
      clear(body, h("div", { class: "notice bad", role: "alert" }, icon("x", 18), h("div", { class: "grow" }, h("strong", { text: "The brief could not be generated" }), errorText(err)),
        h("button", { type: "button", class: "btn sm", onclick: run }, icon("refresh", 14), "Retry")));
    } finally {
      body.removeAttribute("aria-busy");
      if (btn) btn.disabled = false;
    }
  };
  return { panel, run };
}

// ----------------------------------------------------------------------------- ask box (SSE)
// Quick actions: each prompt is routed by the supervisor to the agent named on the button.
const SUGGESTIONS = [
  ["Medication safety review", "med_safety", "Run a medication safety review"],
  ["Trial pre-screen", "trial_scout", "Any recruiting clinical trials for this patient?"],
  ["Evidence question", "evidence", "What does the evidence say about SGLT2 inhibitors in heart failure?"],
  ["SOAP note", "documentation", "Draft a SOAP note"],
  ["Weekly summary", "documentation", "Write a weekly summary for the care team"],
  ["Referral letter", "documentation", "Draft a referral letter to cardiology"],
  ["Care gaps", "general", "Are there any care gaps?"],
  ["Medication list", "general", "What medications is this patient on?"],
];

function askPanel(patientId) {
  const input = h("textarea", { class: "input", id: "ask-input", rows: "2", maxlength: "4000", placeholder: "Ask about this patient's record, medications, results or goals…" });
  const sendBtn = h("button", { type: "submit", class: "btn primary" }, icon("send", 16), "Ask");
  const out = h("div", { class: "ask-out", "aria-live": "polite" });
  let controller = null;

  const form = h("form", { class: "ask-form", onsubmit: (e) => { e.preventDefault(); ask(input.value); } },
    h("div", { class: "ask-row" }, h("div", { class: "field" }, h("label", { for: "ask-input", text: "Question for the care agents" }), input), sendBtn),
    h("div", { class: "suggestions", role: "group", "aria-label": "Agent quick actions" },
      SUGGESTIONS.map(([label, agent, prompt]) => h("button", { type: "button", class: "suggestion", title: `Asks: "${prompt}" (usually handled by ${agent})`,
        onclick: () => { input.value = prompt; ask(prompt); } }, icon("bot", 12), ` ${label}`))),
    h("p", { class: "hint", text: "Letters, notes and anything addressed to the patient are drafts: they go to the approval queue and nothing is sent until a clinician approves." }));
  input.addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) { e.preventDefault(); ask(input.value); } });

  async function ask(text) {
    text = (text || "").trim();
    if (!text) { input.focus(); return; }
    controller?.abort();
    controller = new AbortController();
    sendBtn.disabled = true;
    const activity = h("div", { class: "activity", role: "list", "aria-label": "Live agent activity" });
    const live = h("div", { class: "rich", "aria-live": "polite" });
    const findings = h("div", { class: "findings" });
    const notices = h("div", { class: "stack" });
    const footer = h("div", {});
    clear(out, h("div", { class: "label", text: `You asked: ${text}` }), activity, notices, live, findings, footer);
    const pendingNode = h("span", { class: "node", role: "listitem" }, h("span", { class: "spinner" }), "working");
    activity.append(pendingNode);
    let answer = "";
    let final = null;
    try {
      for await (const { event, data } of streamSSE(`/patients/${encodeURIComponent(patientId)}/chat`, { token: state.token, body: { message: text, channel: "console" }, signal: controller.signal })) {
        if (event === "node") {
          pendingNode.before(h("span", { class: "node done", role: "listitem" }, icon("check", 12), data.agent ? `${data.node}:${data.agent}` : data.node, data.ms != null ? h("span", { class: "ms", text: fmtMs(data.ms) }) : null));
        } else if (event === "token") {
          answer += data.text || "";
          clear(live, richText(answer));
        } else if (event === "finding") {
          findings.append(findingCard(data.finding));
        } else if (event === "approval") {
          notices.append(h("div", { class: "notice", role: "status" }, icon("clock", 18), h("div", { class: "grow" },
            h("strong", { text: `Draft queued for approval (${data.kind || "message"})` }),
            data.draft ? h("div", { class: "answer-box" }, richText(data.draft)) : null,
            h("a", { href: "#/approvals", text: "Open approval queue" }))));
        } else if (event === "escalation") {
          notices.append(h("div", { class: "notice bad", role: "alert" }, icon("critical", 18), h("div", { class: "grow" }, h("strong", { text: `Escalation: ${data.level} (${data.category})` }), data.message)));
        } else if (event === "error") {
          notices.append(h("div", { class: "notice bad", role: "alert" }, icon("x", 18), h("div", { class: "grow" }, h("strong", { text: "Stream error" }), data.message || "The assistant hit an error.")));
        } else if (event === "done") {
          final = data;
        }
      }
    } catch (err) {
      if (err.name !== "AbortError") notices.append(h("div", { class: "notice bad", role: "alert" }, icon("x", 18), h("div", { class: "grow" }, h("strong", { text: "Request failed" }), errorText(err))));
    } finally {
      pendingNode.remove();
      sendBtn.disabled = false;
    }
    if (final) {
      clear(live);
      clear(findings);
      clear(footer, renderResult(final, { onRetry: () => ask(text) }));
      if (final.status === "awaiting_approval") ctx.refreshApprovals?.();
    }
  }
  const ctx = { refreshApprovals: null };
  const panel = h("section", { class: "panel", id: "ask", "aria-labelledby": "ask-title" },
    h("div", { class: "panel-head" }, icon("search", 18), h("h2", { id: "ask-title", text: "Ask" }), h("span", { class: "grow hint", text: "Ctrl/Cmd+Enter to send" })),
    h("div", { class: "panel-body" }, form, out));
  return { panel, ctx };
}

// ----------------------------------------------------------------------------- timeline
const KEY_LABS = [
  ["hba1c", ["4548-4", "17856-6", "41995-2"], "HbA1c"],
  ["bp", ["85354-9"], "Blood pressure"],
  ["egfr", ["33914-3", "62238-1", "98979-8", "48642-3", "77147-7"], "eGFR"],
  ["creat", ["38483-4", "2160-0"], "Creatinine"],
  ["ldl", ["18262-6", "2089-1", "13457-7"], "LDL cholesterol"],
  ["glu", ["2339-0", "2345-7"], "Glucose"],
  ["bmi", ["39156-5"], "BMI"],
  ["wt", ["29463-7"], "Body weight"],
  ["hr", ["8867-4"], "Heart rate"],
  ["spo2", ["2708-6", "59408-5"], "Oxygen saturation"],
  ["k", ["6298-4"], "Potassium"],
  ["hgb", ["718-7"], "Hemoglobin"],
];
const SBP = "8480-6";
const DBP = "8462-4";
const num = (v) => (typeof v === "number" ? v : typeof v === "string" && v.trim() !== "" && !Number.isNaN(Number(v)) ? Number(v) : null);
const byDateDesc = (a, b) => String(b.date || "").localeCompare(String(a.date || ""));

function series(observations, codes) {
  return observations.filter((o) => codes.includes(o.code) && num(o.value) !== null && o.date).sort(byDateDesc);
}

function sparkline(points) {
  const vals = points.map((p) => num(p.value)).reverse();
  if (vals.length < 2) return null;
  const w = 88, hgt = 22, pad = 3;
  const min = Math.min(...vals), max = Math.max(...vals), span = max - min || 1;
  const xy = vals.map((v, i) => [pad + (i * (w - 2 * pad)) / (vals.length - 1), hgt - pad - ((v - min) / span) * (hgt - 2 * pad)]);
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", `0 0 ${w} ${hgt}`);
  svg.setAttribute("class", "spark");
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", `Trend over ${vals.length} readings: ${fmtNum(vals[0])} to ${fmtNum(vals[vals.length - 1])}`);
  const line = document.createElementNS("http://www.w3.org/2000/svg", "polyline");
  line.setAttribute("points", xy.map((p) => p.join(",")).join(" "));
  line.setAttribute("fill", "none");
  line.setAttribute("stroke", "currentColor");
  line.setAttribute("stroke-width", "1.6");
  line.setAttribute("stroke-linejoin", "round");
  const dot = document.createElementNS("http://www.w3.org/2000/svg", "circle");
  dot.setAttribute("cx", String(xy[xy.length - 1][0]));
  dot.setAttribute("cy", String(xy[xy.length - 1][1]));
  dot.setAttribute("r", "2.4");
  dot.setAttribute("fill", "currentColor");
  svg.append(line, dot);
  return svg;
}

export function buildTimeline(summary) {
  const items = [];
  const classLabel = { AMB: "Ambulatory", EMER: "Emergency", IMP: "Inpatient", VR: "Virtual", HH: "Home health" };
  for (const e of summary.encounters || []) {
    const [what, reason] = String(e.display || "Encounter").split(/;\s*reason:\s*/i);
    items.push({ kind: "encounter", date: e.onset, title: tidy(what), sub: [classLabel[e.status] || e.status, reason ? `reason: ${tidy(reason)}` : null].filter(Boolean), src: e.source });
  }
  for (const c of summary.conditions || []) {
    items.push({ kind: "condition", date: c.onset, title: tidy(c.display), sub: [c.status || "active"], src: c.source });
  }
  for (const m of summary.medications || []) {
    items.push({ kind: "medication", date: m.authored, title: tidy(m.name), sub: [m.dose, m.frequency, m.status].filter(Boolean), src: m.source });
  }
  const obs = summary.observations || [];
  for (const [, codes, label] of KEY_LABS) {
    if (codes[0] === "85354-9") {
      const sys = series(obs, [SBP]);
      const dia = series(obs, [DBP]);
      if (sys.length) {
        const d = dia.find((x) => x.date === sys[0].date) || dia[0];
        items.push({ kind: "lab", date: sys[0].date, title: label, value: `${fmtNum(num(sys[0].value))}/${d ? fmtNum(num(d.value)) : "?"} ${sys[0].unit || "mmHg"}`, spark: sparkline(sys), src: sys[0].source });
      }
      continue;
    }
    const s = series(obs, codes);
    if (s.length) items.push({ kind: "lab", date: s[0].date, title: label, value: `${fmtNum(num(s[0].value))}${s[0].unit ? ` ${s[0].unit}` : ""}`, spark: sparkline(s), src: s[0].source });
  }
  return items.sort((a, b) => String(b.date || "").localeCompare(String(a.date || "")));
}

const KIND_META = {
  encounter: { icon: "calendar", label: "Visit" },
  condition: { icon: "pulse", label: "Condition" },
  medication: { icon: "pill", label: "Medication" },
  lab: { icon: "flask", label: "Latest result" },
};

function timelinePanel(summary) {
  const items = buildTimeline(summary);
  const list = h("ol", { class: "timeline", "aria-label": "Clinical timeline, newest first" });
  const more = h("button", { type: "button", class: "btn sm", onclick: () => { limit += 30; paint(); } }, "Show more");
  let filter = "all";
  let limit = 30;
  const filterBar = h("div", { class: "filters", role: "group", "aria-label": "Filter timeline" });
  const kinds = [["all", "All"], ["encounter", "Visits"], ["condition", "Conditions"], ["medication", "Medications"], ["lab", "Results"]];
  const counts = (k) => (k === "all" ? items.length : items.filter((i) => i.kind === k).length);
  const buttons = kinds.map(([k, label]) => {
    const b = h("button", { type: "button", class: "filter", "aria-pressed": k === "all" ? "true" : "false", onclick: () => { filter = k; limit = 30; buttons.forEach((x) => x.setAttribute("aria-pressed", String(x === b))); paint(); } }, `${label} `, h("span", { class: "hint", text: counts(k) }));
    return b;
  });
  filterBar.append(...buttons);

  function paint() {
    const shown = items.filter((i) => filter === "all" || i.kind === filter);
    clear(list);
    if (!shown.length) { list.append(h("li", { class: "empty" }, "Nothing recorded for this filter.")); more.hidden = true; return; }
    for (const it of shown.slice(0, limit)) {
      const meta = KIND_META[it.kind];
      list.append(h("li", { class: "tl-item", "data-kind": it.kind },
        h("time", { class: "tl-date", datetime: it.date || "", text: fmtDate(it.date) }),
        h("div", { class: "tl-rail" }, h("span", { class: "tl-dot", title: meta.label }, icon(meta.icon, 14))),
        h("div", { class: "tl-body" },
          h("div", { class: "tl-kind", text: meta.label }),
          h("div", { class: "tl-title", text: it.title }),
          h("div", { class: "tl-sub" },
            it.value ? h("span", { class: "lab-val", text: it.value }) : null,
            it.spark || null,
            (it.sub || []).map((s) => h("span", { text: s })),
            it.src ? evidenceChip(it.src) : null))));
    }
    more.hidden = shown.length <= limit;
  }
  paint();
  return h("section", { class: "panel", "aria-labelledby": "tl-title" },
    h("div", { class: "panel-head" }, icon("calendar", 18), h("h2", { id: "tl-title", text: "Timeline" }), h("span", { class: "grow" }), filterBar),
    h("div", { class: "panel-body" }, list, h("div", { class: "pt-badges" }, more)));
}

// ----------------------------------------------------------------------------- goals
const CMP = { lt: "<", le: "≤", gt: ">", ge: "≥", eq: "=" };
const GOAL_STATUS = { active: ["accent", "target"], met: ["ok", "check"], blocked: ["bad", "warn"], dropped: ["", "x"] };

export function goalProgress(goal) {
  const pts = (goal.history || []).filter((e) => e.event === "observation" && num(e.value) !== null).sort((a, b) => String(a.date || "").localeCompare(String(b.date || "")));
  const latest = pts[pts.length - 1];
  if (goal.status === "met") return { pct: 100, latest, first: pts[0] };
  if (!latest || goal.target == null || !goal.comparator) return { pct: 0, latest, first: pts[0] };
  const start = num(pts[0].value), cur = num(latest.value), t = goal.target;
  let pct;
  if (goal.comparator === "lt" || goal.comparator === "le") pct = start <= t ? 100 : ((start - cur) / (start - t)) * 100;
  else if (goal.comparator === "gt" || goal.comparator === "ge") pct = start >= t ? 100 : ((cur - start) / (t - start)) * 100;
  else pct = start === t ? 100 : (1 - Math.abs(cur - t) / Math.abs(start - t)) * 100;
  return { pct: Math.max(0, Math.min(100, Math.round(pct))), latest, first: pts[0] };
}

function goalsPanel(patientId, goalsData, reload) {
  const body = h("div", { class: "panel-body" });
  const goals = (goalsData?.goals || []).filter((g) => g.status !== "dropped");
  if (!goals.length) body.append(h("div", { class: "empty" }, h("strong", { text: "No goals yet" }), "Import the goals from the FHIR care plan, or add one below."));
  for (const g of goals) {
    const prog = goalProgress(g);
    const [tone, ic] = GOAL_STATUS[g.status] || ["", "info"];
    const meter = h("div", { class: `meter ${g.status}`, role: "progressbar", "aria-valuemin": "0", "aria-valuemax": "100", "aria-valuenow": String(prog.pct), "aria-label": `Progress toward ${g.title}` }, h("span"));
    meter.firstChild.style.width = `${prog.pct}%`;
    body.append(h("article", { class: "goal" },
      h("div", { class: "goal-top" }, h("h3", { text: g.title }), h("span", { class: `badge ${tone}` }, icon(ic, 12), titleCase(g.status))),
      meter,
      h("div", { class: "goal-meta" },
        g.target != null ? h("span", {}, "Target ", h("b", { class: "mono", text: `${CMP[g.comparator] || ""} ${fmtNum(g.target)}` })) : null,
        prog.latest ? h("span", {}, "Latest ", h("b", { class: "mono", text: `${fmtNum(num(prog.latest.value))}${prog.latest.unit ? ` ${prog.latest.unit}` : ""}` }), ` on ${fmtDate(prog.latest.date)}`) : h("span", { text: "No readings yet" }),
        g.due ? h("span", { text: `Due ${fmtDate(g.due)}` }) : null,
        h("span", { class: "mono", text: `${prog.pct}%` }),
        prog.latest?.source ? evidenceChip(prog.latest.source) : null)));
  }

  const importBtn = h("button", { type: "button", class: "btn sm", onclick: async () => {
    importBtn.disabled = true;
    try {
      const r = await call(`/patients/${encodeURIComponent(patientId)}/goals/from-careplan`, { method: "POST" });
      toast(r.created.length ? `Imported ${r.created.length} goal(s) from the care plan.` : "No new goals found in the care plan.");
      reload();
    } catch (err) { toast(errorText(err), { bad: true }); } finally { importBtn.disabled = false; }
  } }, icon("plus", 14), "Import from care plan");

  const f = {
    title: h("input", { class: "input", id: "g-title", required: true, minlength: "3", maxlength: "200", placeholder: "e.g. Bring HbA1c below 7%" }),
    metric: h("input", { class: "input", id: "g-metric", maxlength: "32", placeholder: "LOINC, e.g. 4548-4" }),
    cmp: h("select", { class: "input", id: "g-cmp" }, h("option", { value: "", text: "Comparator" }), ...Object.entries(CMP).map(([k, v]) => h("option", { value: k, text: `${v}  (${k})` }))),
    target: h("input", { class: "input", id: "g-target", type: "number", step: "any", placeholder: "Target" }),
    due: h("input", { class: "input", id: "g-due", type: "date" }),
  };
  const form = h("form", { class: "form-grid", onsubmit: async (e) => {
    e.preventDefault();
    const payload = { title: f.title.value.trim() };
    if (f.metric.value.trim()) payload.metric_code = f.metric.value.trim();
    if (f.cmp.value) payload.comparator = f.cmp.value;
    if (f.target.value !== "") payload.target = Number(f.target.value);
    if (f.due.value) payload.due = f.due.value;
    try {
      await call(`/patients/${encodeURIComponent(patientId)}/goals`, { method: "POST", body: payload });
      toast("Goal added.");
      reload();
    } catch (err) { toast(errorText(err), { bad: true }); }
  } },
  h("div", { class: "field wide" }, h("label", { for: "g-title", text: "Goal" }), f.title),
  h("div", { class: "field" }, h("label", { for: "g-metric", text: "Metric code" }), f.metric),
  h("div", { class: "field" }, h("label", { for: "g-cmp", text: "Comparator" }), f.cmp),
  h("div", { class: "field" }, h("label", { for: "g-target", text: "Target" }), f.target),
  h("div", { class: "field" }, h("label", { for: "g-due", text: "Due" }), f.due),
  h("div", { class: "wide" }, h("button", { type: "submit", class: "btn sm primary" }, icon("plus", 14), "Add goal")));

  body.append(h("details", { class: "disclose" }, h("summary", { text: "Add a goal" }), form));
  return h("section", { class: "panel", "aria-labelledby": "goals-title" },
    h("div", { class: "panel-head" }, icon("target", 18), h("h2", { id: "goals-title", text: "Goals" }), h("span", { class: "grow" }), importBtn), body);
}

// ----------------------------------------------------------------------------- memory
export function lastConsolidated(facts) {
  const stamps = (facts || []).map((f) => f.updated_at).filter(Boolean).sort();
  return stamps.length ? stamps[stamps.length - 1] : null;
}

function memoryPanel(patientId, mem, reload) {
  const facts = mem?.facts || [];
  const buffer = mem?.buffer || [];
  const last = lastConsolidated(facts);
  const body = h("div", { class: "panel-body" });

  body.append(h("div", { class: "mem-head" },
    h("span", { class: "badge accent" }, icon("clock", 12), last ? `Last consolidated ${relTime(last)} (${fmtDate(last, true)})` : "Not consolidated yet"),
    h("span", { class: `badge${buffer.length ? " bad" : ""}`, text: `${buffer.length} note${buffer.length === 1 ? "" : "s"} waiting for the nightly pass` })));

  const consolidateBtn = h("button", { type: "button", class: "btn sm", onclick: async () => {
    consolidateBtn.disabled = true;
    try {
      const r = await call(`/patients/${encodeURIComponent(patientId)}/memory/consolidate`, { method: "POST" });
      toast(`Consolidated: ${r.processed} processed, ${r.created} new, ${r.merged} merged, ${r.superseded} superseded.`);
      reload();
    } catch (err) { toast(errorText(err), { bad: true }); consolidateBtn.disabled = false; }
  } }, icon("refresh", 14), "Consolidate now");

  body.append(h("div", { class: "subhead", text: `Long-term facts (${facts.length})` }));
  if (!facts.length) body.append(h("p", { class: "hint", text: "No consolidated facts yet." }));
  for (const fact of facts) {
    const forget = h("button", { type: "button", class: "btn sm ghost danger", "aria-label": `Forget: ${fact.text}`, onclick: async () => {
      if (forget.dataset.armed !== "1") { forget.dataset.armed = "1"; forget.replaceChildren(icon("trash", 14), "Confirm"); return; }
      try { await call(`/patients/${encodeURIComponent(patientId)}/memory/${encodeURIComponent(fact.key || fact.id)}`, { method: "DELETE", body: { reason: "removed in console" } }); toast("Fact forgotten (soft delete, audited)."); reload(); } catch (err) { toast(errorText(err), { bad: true }); }
    } }, icon("trash", 14), "Forget");
    body.append(h("div", { class: "fact" },
      h("div", {}, h("div", { text: fact.text }),
        h("div", { class: "meta" }, h("span", { class: "badge", text: fact.kind }), h("span", { text: `${fact.mentions || 1}× mentioned` }), fact.created_at ? h("span", { text: `since ${fmtDate(fact.created_at)}` }) : null, fact.source ? h("span", { class: "mono", text: fact.source }) : null)),
      forget));
  }

  if (buffer.length) {
    body.append(h("div", { class: "subhead", text: `Buffer: not yet consolidated (${buffer.length})` }));
    for (const n of buffer) body.append(h("div", { class: "fact" }, h("div", {}, h("div", { text: n.text }), h("div", { class: "meta" }, h("span", { class: "badge", text: n.kind }), n.created_at ? h("span", { text: fmtDate(n.created_at, true) }) : null)), h("span")));
  }

  const text = h("input", { class: "input", id: "m-text", minlength: "3", maxlength: "1000", required: true, placeholder: "Add a note to this patient's memory" });
  const kind = h("select", { class: "input", id: "m-kind" }, ["fact", "preference", "correction", "event"].map((k) => h("option", { value: k, text: titleCase(k) })));
  body.append(h("form", { class: "form-grid subhead-gap", onsubmit: async (e) => {
    e.preventDefault();
    try { await call(`/patients/${encodeURIComponent(patientId)}/memory`, { method: "POST", body: { text: text.value.trim(), kind: kind.value } }); toast("Note added to the buffer."); reload(); } catch (err) { toast(errorText(err), { bad: true }); }
  } },
  h("div", { class: "field wide" }, h("label", { for: "m-text", text: "New note" }), text),
  h("div", { class: "field" }, h("label", { for: "m-kind", text: "Kind" }), kind),
  h("div", { class: "field" }, h("span", { class: "label", text: " " }), h("button", { type: "submit", class: "btn sm" }, icon("plus", 14), "Add note"))));

  return h("section", { class: "panel", "aria-labelledby": "mem-title" },
    h("div", { class: "panel-head" }, icon("memory", 18), h("h2", { id: "mem-title", text: "Memory" }), h("span", { class: "grow" }), consolidateBtn), body);
}

function playbooksPanel(adoptions, catalog) {
  const items = adoptions?.adoptions || [];
  return h("section", { class: "panel", "aria-labelledby": "pbk-title" },
    h("div", { class: "panel-head" }, icon("log", 18), h("h2", { id: "pbk-title", text: "Adopted playbooks" }), h("span", { class: "grow" }), h("a", { class: "btn sm ghost", href: "#/playbooks" }, "All playbooks")),
    h("div", { class: "panel-body" }, items.length
      ? items.map((a) => h("div", { class: "fact" }, h("div", {}, h("div", { class: "mono", text: a.playbook }), h("div", { class: "meta" }, h("span", { class: `badge ${a.enabled ? "ok" : ""}`, text: a.enabled ? "enabled" : "paused" }), h("span", { text: `${a.runs} run(s)` }), a.last_run_at ? h("span", { text: `last ${relTime(a.last_run_at)}` }) : null, a.expires_at ? h("span", { text: `until ${fmtDate(a.expires_at)}` }) : null)), h("span")))
      : h("p", { class: "hint", text: catalog ? "No playbooks adopted for this patient." : "No playbook information available." })));
}

// ----------------------------------------------------------------------------- page
export async function renderPatient(root, patientId) {
  clear(root, h("div", { class: "stack" }, h("span", { class: "skeleton" }), h("span", { class: "skeleton" }), spinnerLabel("Loading patient…")));
  const id = encodeURIComponent(patientId);
  const [summary, goals, memory, adoptions] = await Promise.allSettled([
    call(`/patients/${id}/summary`), call(`/patients/${id}/goals`), call(`/patients/${id}/memory`), call(`/patients/${id}/playbooks`),
  ]);
  if (summary.status === "rejected") {
    clear(root, h("div", { class: "notice bad", role: "alert" }, icon("x", 18), h("div", { class: "grow" }, h("strong", { text: "Could not load this patient" }), errorText(summary.reason))));
    return;
  }
  const listed = state.byId.get(patientId) || {
    patient_id: patientId, name_redacted: summary.value.name_redacted, age: summary.value.age, sex: summary.value.sex,
    active_med_count: (summary.value.medications || []).filter((m) => m.status === "active").length,
    active_conditions: (summary.value.conditions || []).filter((c) => (c.status || "active") === "active").map((c) => c.display),
  };

  const briefBtn = { el: null };
  const ctx = { briefBtn };
  const brief = briefPanel(patientId, ctx);
  const ask = askPanel(patientId);
  ask.ctx.refreshApprovals = () => window.dispatchEvent(new CustomEvent("cl:refresh-approvals"));
  ctx.onBrief = () => window.dispatchEvent(new CustomEvent("cl:brief", { detail: { patientId } }));

  const reloadSide = async () => {
    const [g, m] = await Promise.allSettled([call(`/patients/${id}/goals`), call(`/patients/${id}/memory`)]);
    sideSlots.goals.replaceWith((sideSlots.goals = goalsPanel(patientId, g.value, reloadSide)));
    sideSlots.memory.replaceWith((sideSlots.memory = memoryPanel(patientId, m.value, reloadSide)));
  };
  const sideSlots = {
    goals: goalsPanel(patientId, goals.status === "fulfilled" ? goals.value : null, reloadSide),
    memory: memoryPanel(patientId, memory.status === "fulfilled" ? memory.value : null, reloadSide),
  };

  const failed = [goals, memory].filter((r) => r.status === "rejected");
  clear(root, h("div", { class: "stack" },
    header(listed, brief.run, briefBtn),
    failed.length ? h("div", { class: "notice warn", role: "status" }, icon("warn", 18), h("div", { class: "grow" }, h("strong", { text: "Some panels are unavailable" }), failed.map((f) => errorText(f.reason)).join(" "))) : null,
    brief.panel,
    ask.panel,
    h("div", { class: "detail-grid" },
      timelinePanel(summary.value),
      h("div", { class: "stack" }, sideSlots.goals, sideSlots.memory, playbooksPanel(adoptions.status === "fulfilled" ? adoptions.value : null, adoptions.status === "fulfilled")))));
}

export { severityBadge, statusBadge, waterfall, ApiError };
