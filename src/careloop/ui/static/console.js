// Clinician console: sign-in, patient list + patient page, approval queue, playbooks, agents, audit.
// Hash routes: #/ · #/patient/<id> · #/approvals · #/playbooks · #/agents · #/audit
import {
  ApiError, api, clear, debounce, fmtDate, h, icon, relTime, richText, spinnerLabel, themeToggle, titleCase,
} from "./common.js";
import {
  call, callAdmin, cachedBrief, chronicFlags, errorText, patientName, setAdminToken, setToken, signOut, state, toast,
} from "./core.js";
import { complexityBadge, renderPatient } from "./patient.js";
import { findingCard, statusBadge } from "./results.js";

const app = document.getElementById("app");
const DISCLAIMER = "Decision support for clinicians only. CareLoop is not a medical device and does not replace clinical judgement. "
  + "Every patient-facing message and every letter is reviewed by a clinician before it is sent. Demo data is synthetic (Synthea).";

// ----------------------------------------------------------------------------- shell
const NAV = [
  ["#/", "Patients", "user"],
  ["#/approvals", "Approvals", "clock"],
  ["#/playbooks", "Playbooks", "log"],
  ["#/agents", "Agents", "bot"],
  ["#/audit", "Audit", "shield"],
];

let main = null;
let navEl = null;

function shell() {
  navEl = h("nav", { class: "nav", "aria-label": "Console sections" },
    NAV.filter(([href]) => href !== "#/audit" || state.role === "admin" || state.adminToken).map(([href, label, ic]) =>
      h("a", { href, dataset: { route: href } }, icon(ic, 16), label, href === "#/approvals" ? h("span", { class: "count", hidden: true }) : null)));
  main = h("main", { id: "main", tabindex: "-1" });
  clear(app,
    h("header", { class: "topbar" },
      h("a", { class: "brand", href: "#/" }, h("span", { class: "brand-mark", "aria-hidden": "true" }, icon("heart", 18)),
        h("span", { class: "brand-name", text: "CareLoop" }), h("span", { class: "brand-sub", text: "Clinician console" })),
      navEl,
      h("div", { class: "top-actions" },
        state.health?.llm ? h("span", { class: "badge mono", title: "Language model mode reported by /health", text: `LLM: ${state.health.llm}` }) : null,
        h("span", { class: "badge", text: state.role ? titleCase(state.role) : "Signed in" }),
        themeToggle(),
        h("button", { type: "button", class: "btn sm ghost", onclick: () => { signOut(); } }, icon("lock", 14), "Sign out"))),
    main,
    h("footer", { class: "disclaimer", text: DISCLAIMER }));
}

function setActiveNav(route) {
  for (const a of navEl?.querySelectorAll("a") || []) {
    const active = a.dataset.route === route || (route.startsWith("#/patient/") && a.dataset.route === "#/");
    active ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current");
  }
}

function paintPendingCount() {
  const badge = navEl?.querySelector(".count");
  if (!badge) return;
  const n = state.pending.length;
  badge.hidden = n === 0;
  badge.textContent = String(n);
  badge.setAttribute("aria-label", `${n} pending`);
}

async function refreshPending() {
  try {
    state.pending = (await call("/approvals?status=pending")).approvals || [];
  } catch { state.pending = []; }
  paintPendingCount();
}

// ----------------------------------------------------------------------------- sign in
function signInPage(message) {
  const token = h("input", { class: "input", id: "tok", type: "password", autocomplete: "off", required: true, placeholder: "Bearer token" });
  const admin = h("input", { class: "input", id: "admintok", type: "password", autocomplete: "off", placeholder: "Optional: admin token for the audit log" });
  const err = h("div", { role: "alert" });
  const devHint = state.health?.auth === "dev-tokens"
    ? h("p", { class: "notice warn dev-hint" }, icon("warn", 16), h("span", {}, "This server is using built-in development tokens. Try ",
      h("code", { text: "dev-clinician" }), " (and ", h("code", { text: "dev-admin" }), " for the audit log). Never use them in production."))
    : null;
  clear(app, h("main", { id: "main", class: "signin" },
    h("section", { class: "panel", "aria-labelledby": "si-title" },
      h("div", { class: "panel-body" },
        h("div", { class: "brand" }, h("span", { class: "brand-mark", "aria-hidden": "true" }, icon("heart", 18)), h("span", { class: "brand-name", text: "CareLoop" })),
        h("h1", { id: "si-title", text: "Sign in to the clinician console" }),
        h("p", { class: "hint", text: "The token stays in this browser tab only (sessionStorage) and is cleared when the tab closes." }),
        message ? h("div", { class: "notice bad", role: "alert" }, icon("x", 16), h("div", { class: "grow", text: message })) : null,
        devHint,
        h("form", { class: "stack", onsubmit: async (e) => {
          e.preventDefault();
          clear(err);
          setToken(token.value.trim());
          setAdminToken(admin.value.trim() || null);
          const ok = await probeRole();
          if (!ok) { clear(err, h("div", { class: "notice bad" }, icon("x", 16), h("div", { class: "grow", text: "That token was not accepted for the console (clinician or admin role needed)." }))); return; }
          start();
        } },
        h("div", { class: "field" }, h("label", { for: "tok", text: "Clinician or admin token" }), token),
        h("details", { class: "disclose" }, h("summary", { text: "Admin token (optional)" }), h("div", { class: "field" }, h("label", { for: "admintok", text: "Admin token" }), admin)),
        err,
        h("button", { type: "submit", class: "btn primary" }, icon("lock", 16), "Sign in"))),
      h("p", { class: "disclaimer", text: DISCLAIMER }))));
  token.focus();
}

/** Work out the role from what the token may call: patients list (clinician/admin), audit (admin). */
async function probeRole() {
  if (!state.token) return false;
  try {
    const res = await api("/patients", { token: state.token });
    state.patients = res.patients || [];
    state.byId = new Map(state.patients.map((p) => [p.patient_id, p]));
  } catch {
    setToken(null);
    return false;
  }
  try {
    await api("/audit?limit=1", { token: state.token });
    state.role = "admin";
  } catch {
    state.role = "clinician";
  }
  return true;
}

// ----------------------------------------------------------------------------- patients
function patientRow(p, current) {
  const flags = chronicFlags(p);
  const brief = cachedBrief(p.patient_id);
  const counts = brief?.counts ? Object.entries(brief.counts).filter(([, n]) => n) : [];
  const pending = state.pending.filter((a) => a.patient_id === p.patient_id).length;
  return h("a", { class: "pt", href: `#/patient/${encodeURIComponent(p.patient_id)}`, "aria-current": current ? "true" : "false" },
    h("div", { class: "pt-top" }, h("span", { class: "pt-name", text: p.name_redacted || p.patient_id.slice(0, 8) }),
      h("span", { class: "pt-meta", text: [p.age != null ? `${p.age} y` : null, p.sex, p.city].filter(Boolean).join(" · ") })),
    h("div", { class: "pt-badges" },
      complexityBadge(p),
      flags.slice(0, 3).map((f) => h("span", { class: "badge", text: f })),
      flags.length > 3 ? h("span", { class: "badge", text: `+${flags.length - 3}` }) : null,
      pending ? h("span", { class: "badge accent" }, icon("clock", 12), `${pending} to review`) : null,
      counts.length ? h("span", { class: "badge", title: `Brief run ${relTime(brief.at)}` }, icon("list", 12), counts.map(([k, n]) => `${n} ${k}`).join(", ")) : null));
}

function patientsPage(selectedId) {
  const search = h("input", { class: "input", id: "pt-search", type: "search", placeholder: "Filter by name, city or condition", autocomplete: "off" });
  const sort = h("select", { class: "input", id: "pt-sort", "aria-label": "Sort patients" },
    h("option", { value: "complexity", text: "Most complex first" }), h("option", { value: "name", text: "Name" }), h("option", { value: "age", text: "Age (oldest first)" }));
  const list = h("div", { class: "pt-list", role: "list", "aria-label": "Patients" });
  const detail = h("div", { class: "detail-pane" });
  const split = h("div", { class: "split", "data-mode": selectedId ? "detail" : "list" },
    h("section", { class: "panel list-pane", "aria-label": "Patient list" },
      h("div", { class: "list-tools" }, h("label", { class: "sr-only", for: "pt-search", text: "Filter patients" }), search, sort,
        h("span", { class: "hint", role: "status", id: "pt-count" })),
      list),
    detail);

  const score = (p) => (p.age >= 75 ? 2 : p.age >= 65 ? 1 : 0) + (p.active_med_count >= 10 ? 2 : p.active_med_count >= 5 ? 1 : 0) + ((p.active_conditions || []).length >= 8 ? 2 : (p.active_conditions || []).length >= 4 ? 1 : 0);
  const paint = () => {
    const q = search.value.trim().toLowerCase();
    let rows = state.patients.filter((p) => !q || [p.name_redacted, p.city, p.state, ...(p.active_conditions || [])].join(" ").toLowerCase().includes(q));
    if (sort.value === "name") rows = rows.sort((a, b) => String(a.name_redacted).localeCompare(String(b.name_redacted)));
    else if (sort.value === "age") rows = rows.sort((a, b) => (b.age ?? 0) - (a.age ?? 0));
    else rows = rows.sort((a, b) => score(b) - score(a));
    clear(list, rows.length ? rows.map((p) => h("div", { role: "listitem" }, patientRow(p, p.patient_id === selectedId))) : h("p", { class: "empty", text: "No patients match this filter." }));
    document.getElementById("pt-count").textContent = `${rows.length} of ${state.patients.length} patients`;
  };
  search.addEventListener("input", debounce(paint, 120));
  sort.addEventListener("change", paint);

  clear(main, split);
  paint();
  if (selectedId) {
    clear(detail, h("p", {}, h("a", { class: "btn sm ghost back-link", href: "#/" }, "← All patients")), h("div", { id: "pt-root" }));
    renderPatient(detail.querySelector("#pt-root"), selectedId);
  } else {
    clear(detail, h("div", { class: "empty empty-detail" }, h("strong", { text: "Pick a patient" }),
      "Open a patient to run the pre-visit brief, ask the agents a question, or review goals and memory. ",
      "Most complex records are listed first (age, medication count and active conditions: a heuristic, not a risk score)."));
  }
}

// ----------------------------------------------------------------------------- approvals
const KIND_LABEL = { patient_message: "Message to patient", letter: "Letter / note", message: "Message" };

function approvalCard(a, onDone) {
  const editor = h("textarea", { class: "input", rows: "10", "aria-label": "Edit the draft before approving", hidden: true });
  editor.value = a.draft || "";
  const preview = h("div", { class: "draft" }, richText(a.draft || "", a.citations || []));
  const note = h("input", { class: "input", maxlength: "1000", placeholder: "Note for the audit log (optional; required to reject)", "aria-label": "Decision note" });
  const outcome = h("div", { class: "outcome", "aria-live": "polite" });
  const canDecide = state.role === "clinician";
  const buttons = [];

  const decide = async (decision) => {
    if (decision === "reject" && !note.value.trim()) { note.focus(); toast("Add a short note saying why the draft is rejected.", { bad: true }); return; }
    if (decision === "edit" && editor.value.trim() === (a.draft || "").trim()) { toast("The text is unchanged: use Approve instead.", { bad: true }); return; }
    buttons.forEach((b) => { b.disabled = true; });
    try {
      const res = await call(`/approvals/${encodeURIComponent(a.id)}/decision`, { method: "POST", body: { decision, text: decision === "edit" ? editor.value : undefined, note: note.value.trim() || undefined } });
      const final = res.approval || res;
      clear(outcome, h("div", { class: `notice ${decision === "reject" ? "warn" : "ok"}`, role: "status" }, icon(decision === "reject" ? "x" : "check", 18),
        h("div", { class: "grow" }, h("strong", { text: decision === "reject" ? "Rejected: nothing was sent" : a.kind === "patient_message" ? "Approved and delivered to the patient's inbox" : "Approved" }),
          final.final_text && decision !== "reject" ? h("div", { class: "draft" }, richText(final.final_text, a.citations || [])) : null)));
      toast(decision === "reject" ? "Draft rejected." : "Draft approved.");
      onDone?.();
    } catch (err) {
      buttons.forEach((b) => { b.disabled = false; });
      if (err instanceof ApiError && err.status === 409) { toast("Someone else already decided this draft. Refreshing.", { bad: true }); onDone?.(true); return; }
      clear(outcome, h("div", { class: "notice bad", role: "alert" }, icon("x", 18), h("div", { class: "grow", text: errorText(err) })));
    }
  };

  const editBtn = h("button", { type: "button", class: "btn sm", onclick: () => {
    const editing = editor.hidden;
    editor.hidden = !editing;
    preview.hidden = editing;
    editBtn.replaceChildren(icon("edit", 14), editing ? "Preview" : "Edit");
    saveBtn.hidden = !editing;
    if (editing) editor.focus();
  } }, icon("edit", 14), "Edit");
  const approveBtn = h("button", { type: "button", class: "btn sm primary", onclick: () => decide("approve") }, icon("check", 14), "Approve and send");
  const saveBtn = h("button", { type: "button", class: "btn sm primary", hidden: true, onclick: () => decide("edit") }, icon("check", 14), "Approve edited text");
  const rejectBtn = h("button", { type: "button", class: "btn sm danger", onclick: () => decide("reject") }, icon("x", 14), "Reject");
  buttons.push(editBtn, approveBtn, saveBtn, rejectBtn);

  return h("article", { class: "panel appr", "aria-labelledby": `ap-${a.id}` },
    h("div", { class: "panel-body" },
      h("div", { class: "appr-head" },
        h("h2", { id: `ap-${a.id}` }, KIND_LABEL[a.kind] || titleCase(a.kind), " for ",
          h("a", { href: `#/patient/${encodeURIComponent(a.patient_id)}`, text: patientName(a.patient_id) })),
        statusBadge(a.status === "pending" ? "awaiting_approval" : a.status),
        h("span", { class: "badge mono" }, icon("bot", 12), a.agent || "agent"),
        h("span", { class: "hint", title: fmtDate(a.created_at, true), text: relTime(a.created_at) })),
      (a.findings || []).length ? h("details", { class: "disclose" }, h("summary", { text: `Why this was drafted (${a.findings.length} finding${a.findings.length === 1 ? "" : "s"})` }),
        h("div", { class: "findings" }, a.findings.map(findingCard))) : null,
      h("div", { class: "label", text: a.status === "pending" ? "Draft (nothing is sent until you approve)" : "Draft" }),
      preview, editor,
      a.status === "pending"
        ? (canDecide
          ? h("div", { class: "stack" }, note, h("div", { class: "appr-actions" }, editBtn, h("span", { class: "spacer" }), rejectBtn, saveBtn, approveBtn))
          : h("p", { class: "hint", text: "Only a clinician token can approve or reject drafts (admins can view the queue)." }))
        : h("p", { class: "hint", text: `${titleCase(a.status)}${a.decided_by ? ` by ${a.decided_by}` : ""}${a.decision_note ? `: ${a.decision_note}` : ""}` }),
      outcome));
}

async function approvalsPage() {
  const status = h("select", { class: "input", id: "ap-status" }, ["pending", "approved", "edited", "rejected", "all"].map((s) => h("option", { value: s, text: titleCase(s) })));
  const patient = h("select", { class: "input", id: "ap-patient" }, h("option", { value: "", text: "All patients" }),
    state.patients.map((p) => h("option", { value: p.patient_id, text: p.name_redacted || p.patient_id })));
  const queue = h("div", { class: "queue", "aria-live": "polite" });
  const load = async () => {
    clear(queue, spinnerLabel("Loading drafts…"));
    try {
      const qs = new URLSearchParams({ status: status.value });
      if (patient.value) qs.set("patient_id", patient.value);
      const items = (await call(`/approvals?${qs}`)).approvals || [];
      if (status.value === "pending" && !patient.value) { state.pending = items; paintPendingCount(); }
      clear(queue, items.length
        ? items.map((a) => approvalCard(a, () => { refreshPending(); if (status.value === "pending") setTimeout(load, 1200); }))
        : h("div", { class: "empty" }, h("strong", { text: status.value === "pending" ? "Nothing waiting for review" : "No drafts match" }),
          "Patient-facing replies with clinical content, letters and notes appear here before anything is sent."));
    } catch (err) {
      clear(queue, h("div", { class: "notice bad", role: "alert" }, icon("x", 18), h("div", { class: "grow", text: errorText(err) })));
    }
  };
  status.addEventListener("change", load);
  patient.addEventListener("change", load);
  clear(main,
    h("div", { class: "page-head" }, h("h1", { text: "Approval queue" }), h("span", { class: "grow" }),
      h("div", { class: "filters-bar" },
        h("div", { class: "field" }, h("label", { for: "ap-status", text: "Status" }), status),
        h("div", { class: "field" }, h("label", { for: "ap-patient", text: "Patient" }), patient),
        h("button", { type: "button", class: "btn sm", onclick: load }, icon("refresh", 14), "Refresh"))),
    queue);
  await load();
}

// ----------------------------------------------------------------------------- playbooks
async function playbooksPage() {
  clear(main, spinnerLabel("Loading playbooks…"));
  let items = [];
  try { items = (await call("/playbooks")).playbooks || []; } catch (err) {
    clear(main, h("div", { class: "notice bad", role: "alert" }, icon("x", 18), h("div", { class: "grow", text: errorText(err) })));
    return;
  }
  const cards = items.map((pb) => {
    const out = h("div", { "aria-live": "polite" });
    const pick = h("select", { class: "input", "aria-label": `Patient to adopt ${pb.name} for` },
      state.patients.map((p) => h("option", { value: p.patient_id, text: p.name_redacted || p.patient_id })));
    const adopt = pb.scope === "patient"
      ? h("div", { class: "appr-actions" }, pick,
        h("button", { type: "button", class: "btn sm", onclick: async (e) => {
          const btn = e.currentTarget;
          btn.disabled = true;
          try {
            await call(`/patients/${encodeURIComponent(pick.value)}/playbooks/${encodeURIComponent(pb.name)}`, { method: "POST", body: {} });
            clear(out, h("p", { class: "hint", text: `Adopted for ${patientName(pick.value)}. Scheduled runs follow its schedule${pb.approval_required ? " and every message waits for approval" : ""}.` }));
          } catch (err) { toast(errorText(err), { bad: true }); } finally { btn.disabled = false; }
        } }, icon("plus", 14), "Adopt"))
      : h("p", { class: "hint", text: "Runs for every patient (global)." });
    return h("article", { class: "panel pb" },
      h("h2", { text: pb.name }),
      h("p", { text: pb.description || "" }),
      h("dl", { class: "kv" },
        h("dt", { text: "Agent" }), h("dd", { class: "mono", text: pb.agent || "system" }),
        h("dt", { text: "Schedule" }), h("dd", { class: "mono", text: pb.schedule || "on demand" }),
        h("dt", { text: "Audience" }), h("dd", { text: titleCase(pb.audience || "clinician") }),
        h("dt", { text: "Approval" }), h("dd", { text: pb.approval_required ? "Required before sending" : "Not required" }),
        pb.active_for_days ? [h("dt", { text: "Active for" }), h("dd", { text: `${pb.active_for_days} days` })] : null),
      adopt, out);
  });
  clear(main, h("div", { class: "page-head" }, h("h1", { text: "Playbooks" }), h("span", { class: "grow hint", text: "Markdown playbooks under playbooks/; adopt patient-scoped ones per patient." })),
    h("div", { class: "cards" }, cards));
}

// ----------------------------------------------------------------------------- agents
async function agentsPage() {
  clear(main, spinnerLabel("Loading agents…"));
  try {
    const res = await call("/agents");
    const agents = res.agents || [];
    clear(main,
      h("div", { class: "page-head" }, h("h1", { text: "Agents" }), h("span", { class: "grow hint", text: "Registered in the supervisor. The router picks by intent and keywords; brief-enabled agents run in parallel for the pre-visit brief." })),
      h("div", { class: "cards" }, agents.map((a) => h("article", { class: "panel pb" },
        h("h2", { text: a.name }),
        h("p", { text: a.description || "" }),
        h("dl", { class: "kv" },
          h("dt", { text: "Audiences" }), h("dd", { text: (a.audiences || []).map(titleCase).join(", ") || "any" }),
          h("dt", { text: "Intents" }), h("dd", { class: "mono", text: (a.intents || []).join(", ") || "none" }),
          h("dt", { text: "Pre-visit brief" }), h("dd", { text: a.in_brief ? "Yes" : "No" }),
          h("dt", { text: "Kind" }), h("dd", { class: "mono", text: a.kind || "" }))))),
      res.subagents?.length ? h("p", { class: "hint", text: `Background subagents: ${res.subagents.join(", ")}` }) : null);
  } catch (err) {
    clear(main, h("div", { class: "notice bad", role: "alert" }, icon("x", 18), h("div", { class: "grow", text: errorText(err) })));
  }
}

// ----------------------------------------------------------------------------- audit (admin)
async function auditPage() {
  const patient = h("select", { class: "input", id: "au-patient" }, h("option", { value: "", text: "All patients" }),
    state.patients.map((p) => h("option", { value: p.patient_id, text: p.name_redacted || p.patient_id })));
  const verify = h("div", { class: "verify", "aria-live": "polite" });
  const table = h("div", {});
  const load = async () => {
    clear(table, spinnerLabel("Loading audit log…"));
    try {
      const qs = new URLSearchParams({ limit: "200" });
      if (patient.value) qs.set("patient_id", patient.value);
      const rows = ((await callAdmin(`/audit?${qs}`)).entries || []).slice().reverse();
      clear(table, h("div", { class: "table-wrap" }, h("table", { class: "audit" },
        h("thead", {}, h("tr", {}, ["#", "Time", "Actor", "Action", "Patient", "Detail"].map((t) => h("th", { scope: "col", text: t })))),
        h("tbody", {}, rows.map((r) => h("tr", {},
          h("td", { class: "mono", text: r.seq }), h("td", { class: "mono", text: fmtDate(r.ts, true) }), h("td", { class: "mono", text: r.actor }),
          h("td", { class: "mono", text: r.action }), h("td", { text: r.patient_id ? patientName(r.patient_id) : "" }),
          h("td", { class: "mono", text: r.detail ? JSON.stringify(r.detail).slice(0, 160) : "" })))))));
    } catch (err) {
      clear(table, h("div", { class: "notice bad", role: "alert" }, icon("x", 18), h("div", { class: "grow", text: errorText(err) })));
    }
  };
  const runVerify = async () => {
    clear(verify, spinnerLabel("Verifying the hash chain…"));
    try {
      const v = await callAdmin("/audit/verify");
      clear(verify, h("span", { class: `badge ${v.ok ? "ok" : "bad"}` }, icon(v.ok ? "check" : "x", 12), v.ok ? "Hash chain intact" : `Chain broken at ${v.broken_at}`),
        h("span", { class: "hint", text: `${v.checked} entries checked` }), v.reason ? h("span", { class: "hint", text: v.reason }) : null);
    } catch (err) { clear(verify, h("span", { class: "badge bad", text: errorText(err) })); }
  };
  patient.addEventListener("change", load);
  clear(main,
    h("div", { class: "page-head" }, h("h1", { text: "Audit log" }), h("span", { class: "grow" }),
      h("div", { class: "filters-bar" }, h("div", { class: "field" }, h("label", { for: "au-patient", text: "Patient" }), patient),
        h("button", { type: "button", class: "btn sm", onclick: runVerify }, icon("shield", 14), "Verify chain"))),
    verify, table);
  await Promise.all([load(), runVerify()]);
}

// ----------------------------------------------------------------------------- router
async function route() {
  if (!state.token || !state.role) return;
  const hash = location.hash || "#/";
  const [, section, rawId] = /^#\/([a-z]*)\/?(.*)$/.exec(hash) || [];
  const key = section ? `#/${section}` : "#/";
  setActiveNav(key === "#/patient" ? "#/patient/" : key);
  hideOpenTip();
  try {
    if (key === "#/patient" && rawId) patientsPage(decodeURIComponent(rawId));
    else if (key === "#/approvals") await approvalsPage();
    else if (key === "#/playbooks") await playbooksPage();
    else if (key === "#/agents") await agentsPage();
    else if (key === "#/audit") await auditPage();
    else patientsPage(null);
  } catch (err) {
    clear(main, h("div", { class: "notice bad", role: "alert" }, icon("x", 18), h("div", { class: "grow", text: errorText(err) })));
  }
  main.focus({ preventScroll: true });
}

function hideOpenTip() {
  const tip = document.getElementById("cl-tip");
  if (tip) tip.hidden = true;
}

async function start() {
  shell();
  await refreshPending();
  route();
}

async function boot() {
  try { state.health = await api("/health"); } catch { state.health = null; }
  if (state.token && (await probeRole())) start();
  else signInPage();
}

window.addEventListener("hashchange", route);
window.addEventListener("cl:signout", () => signInPage("You are signed out. Sign in again to continue."));
window.addEventListener("cl:refresh-approvals", refreshPending);
window.addEventListener("cl:brief", () => { if (location.hash.startsWith("#/patient/")) refreshPending(); });
setInterval(() => { if (state.token && state.role && document.visibilityState === "visible") refreshPending(); }, 30000);
boot();
