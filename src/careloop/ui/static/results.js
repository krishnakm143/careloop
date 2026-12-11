// Generic rendering of agent output: a supervisor outcome (brief / chat "done") or any AgentResult-shaped
// object {agent, answer, findings, citations, trace}. Domain agents appear here with no UI change.
import { SEVERITY, append, clear, evidenceChips, fmtMs, h, icon, richText, severityBadge, severityRank, titleCase, waterfall } from "./common.js";

const STATUS_BADGE = {
  answered: ["ok", "check", "Answered"],
  awaiting_approval: ["accent", "clock", "Awaiting approval"],
  escalated: ["bad", "critical", "Escalated"],
  rejected: ["bad", "x", "Rejected"],
  blocked: ["bad", "x", "Blocked by output guard"],
  error: ["bad", "x", "Error"],
};

export function statusBadge(status) {
  const [tone, ic, label] = STATUS_BADGE[status] || ["", "info", titleCase(status || "unknown")];
  return h("span", { class: `badge ${tone}` }, icon(ic, 12), label);
}

/** Agent-runtime warnings (timeout / failure) are partial-result notices, not clinical findings. */
export const isRuntimeFinding = (f) => f.category === "runtime" || /\b(timed out|failed)\b/i.test(f.title || "");

export function findingCard(f) {
  const runtime = isRuntimeFinding(f);
  const sev = SEVERITY[f.severity] ? f.severity : "info";
  return h("article", { class: `finding sev-${sev}${runtime ? " runtime" : ""}`, "aria-label": `${SEVERITY[sev].label} finding: ${f.title}` },
    h("div", { class: "finding-head" },
      severityBadge(sev),
      h("h3", { text: f.title }),
      f.category ? h("span", { class: "badge mono", text: f.category }) : null),
    f.detail ? h("p", { class: "detail", text: f.detail }) : null,
    f.recommendation
      ? h("div", { class: "reco" }, icon("target", 16), h("div", {}, h("b", { text: "Suggested next step: " }), f.recommendation))
      : null,
    f.evidence && f.evidence.length ? h("div", {}, h("div", { class: "label", text: `Evidence (${f.evidence.length})` }), evidenceChips(f.evidence)) : null);
}

export function rankFindings(findings) {
  return [...(findings || [])].sort((a, b) => severityRank(a.severity) - severityRank(b.severity));
}

function normalize(outcome) {
  if (Array.isArray(outcome.results) && outcome.results.length) {
    return outcome.results.map((r) => ({
      agent: r.agent || "agent",
      answer: r.answer || "",
      findings: r.findings || [],
      citations: r.citations || [],
      trace: r.trace || [],
      needsApproval: !!r.needs_approval,
    }));
  }
  const agents = outcome.agents && outcome.agents.length ? outcome.agents : outcome.agent ? [outcome.agent] : [];
  return [{
    agent: agents.join(" + ") || "assistant",
    answer: outcome.response ?? outcome.answer ?? "",
    findings: outcome.findings || [],
    citations: outcome.citations || [],
    trace: outcome.timings || outcome.trace || [],
    needsApproval: outcome.status === "awaiting_approval" || !!outcome.needs_approval,
  }];
}

function countsRow(findings) {
  const counts = { critical: 0, high: 0, warn: 0, info: 0 };
  for (const f of findings) if (counts[f.severity] !== undefined) counts[f.severity] += 1;
  const nodes = Object.entries(counts).filter(([, n]) => n).map(([sev, n]) =>
    h("span", { class: `sev ${sev}` }, icon(SEVERITY[sev].icon, 13), `${n} ${SEVERITY[sev].label}`));
  return h("div", { class: "counts", role: "group", "aria-label": "Findings by severity" }, nodes.length ? nodes : h("span", { class: "badge ok" }, icon("check", 12), "No findings"));
}

/**
 * Render an outcome. `opts.onRetry` adds a retry action to the partial-result notice;
 * `opts.showTrace` (default true) adds the collapsible waterfall.
 */
export function renderResult(outcome, opts = {}) {
  const views = normalize(outcome);
  const root = h("div", { class: "stack" });
  const allFindings = views.flatMap((v) => v.findings);
  const runtime = allFindings.filter(isRuntimeFinding);
  const clinical = rankFindings(allFindings.filter((f) => !isRuntimeFinding(f)));

  if (runtime.length) {
    root.append(h("div", { class: "notice warn", role: "status" }, icon("clock", 18),
      h("div", { class: "grow" },
        h("strong", { text: "Partial results" }),
        runtime.map((f) => h("div", { text: `${f.title}. ${f.detail || ""}`.trim() })),
        "The findings below come from the agents that did answer."),
      opts.onRetry ? h("button", { type: "button", class: "btn sm", onclick: opts.onRetry }, icon("refresh", 14), "Retry") : null));
  }

  const meta = h("div", { class: "brief-meta" });
  if (outcome.status) meta.append(statusBadge(outcome.status));
  const agentNames = outcome.agents && outcome.agents.length ? outcome.agents : views.map((v) => v.agent);
  if (agentNames.length) meta.append(h("span", { class: "chips" }, agentNames.map((a) => h("span", { class: "badge mono agent-tag" }, icon("bot", 12), a))));
  if (outcome.intent) meta.append(h("span", { text: `intent: ${outcome.intent}` }));
  if (outcome.route_method) meta.append(h("span", { text: `routed by ${outcome.route_method}` }));
  if (outcome.total_ms != null) meta.append(h("span", { text: `${fmtMs(outcome.total_ms)} total` }));
  root.append(meta);
  root.append(countsRow(clinical));

  if (clinical.length) root.append(h("div", { class: "findings", role: "list", "aria-label": "Findings, most severe first" }, clinical.map((f) => h("div", { role: "listitem" }, findingCard(f)))));

  for (const view of views) {
    if (!view.answer.trim()) continue;
    const heading = views.length > 1 ? h("div", { class: "label" }, `Agent: ${view.agent}`) : h("div", { class: "label", text: "Summary" });
    root.append(h("div", {}, heading, h("div", { class: "answer-box" }, richText(view.answer, view.citations))));
  }

  const citations = views.flatMap((v) => v.citations);
  if (citations.length) {
    root.append(h("details", { class: "disclose", open: citations.length <= 6 },
      h("summary", { text: `Sources (${new Set(citations.map((c) => `${c.kind}:${c.id}`)).size})` }),
      evidenceChips(citations)));
  }

  if (opts.showTrace !== false) {
    const traces = views.flatMap((v) => v.trace);
    const timings = outcome.timings && outcome.timings.length ? outcome.timings : traces;
    if (timings.length) {
      root.append(h("details", { class: "disclose" },
        h("summary", {}, icon("bars", 14), `Agent trace (${timings.length} nodes)`),
        waterfall(timings)));
    }
  }
  return root;
}

export function mount(el, node) {
  clear(el);
  append(el, [node]);
}
