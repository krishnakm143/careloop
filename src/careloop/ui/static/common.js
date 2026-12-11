// Shared helpers for the CareLoop console and patient chat: DOM builder, API client, SSE reader,
// token storage, icons, severity badges, evidence chips, a small safe text renderer and the trace
// waterfall. Everything that reaches the DOM from the API goes through textContent (never innerHTML).

// ----------------------------------------------------------------------------- DOM
export const $ = (selector, root = document) => root.querySelector(selector);
export const $$ = (selector, root = document) => Array.from(root.querySelectorAll(selector));

/** h("div", {class: "x", onclick: fn, aria: {label: "y"}}, "text", node, [more]) */
export function h(tag, props, ...kids) {
  const el = document.createElement(tag);
  for (const [key, value] of Object.entries(props || {})) {
    if (value === undefined || value === null || value === false) continue;
    if (key === "class") el.className = value;
    else if (key === "text") el.textContent = value;
    else if (key === "dataset") Object.assign(el.dataset, value);
    else if (key === "aria") for (const [k, v] of Object.entries(value)) el.setAttribute(`aria-${k}`, String(v));
    else if (key.startsWith("on") && typeof value === "function") el.addEventListener(key.slice(2).toLowerCase(), value);
    else if (value === true) el.setAttribute(key, "");
    else el.setAttribute(key, String(value));
  }
  append(el, kids);
  return el;
}

export function append(parent, kids) {
  for (const kid of kids.flat(Infinity)) {
    if (kid === null || kid === undefined || kid === false) continue;
    parent.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
  }
  return parent;
}

export function clear(el, ...kids) {
  el.replaceChildren();
  return append(el, kids);
}

// ----------------------------------------------------------------------------- icons
const SVG_NS = "http://www.w3.org/2000/svg";
const ICONS = {
  info: '<circle cx="12" cy="12" r="9"/><path d="M12 11v5M12 8h.01"/>',
  warn: '<path d="M12 3 22 20H2z"/><path d="M12 10v4M12 17h.01"/>',
  high: '<path d="M12 2 22 12 12 22 2 12z"/><path d="M12 7v6M12 16.5h.01"/>',
  critical: '<path d="M8 2h8l6 6v8l-6 6H8l-6-6V8z"/><path d="M12 7v6M12 16.5h.01"/>',
  check: '<path d="m5 12.5 4.5 4.5L19 7.5"/>',
  x: '<path d="M6 6l12 12M18 6 6 18"/>',
  clock: '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
  edit: '<path d="M4 20h4L19 9l-4-4L4 16z"/><path d="m13.5 6.5 4 4"/>',
  external: '<path d="M14 4h6v6M20 4 10 14M18 14v5a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V7a1 1 0 0 1 1-1h5"/>',
  shield: '<path d="M12 3 4 6v6c0 4.5 3.2 8 8 9 4.8-1 8-4.5 8-9V6z"/><path d="m8.5 12 2.5 2.5L15.5 10"/>',
  pulse: '<path d="M3 12h4l2.5-6 4 12 2.5-6H21"/>',
  user: '<circle cx="12" cy="8" r="4"/><path d="M4 21c1-4.5 4-6.5 8-6.5s7 2 8 6.5"/>',
  pill: '<rect x="3" y="8.5" width="18" height="7" rx="3.5" transform="rotate(-35 12 12)"/><path d="m9.2 9.2 5.6 5.6"/>',
  flask: '<path d="M9 3h6M10 3v6l-5.5 9.5A1.5 1.5 0 0 0 5.8 21h12.4a1.5 1.5 0 0 0 1.3-2.5L14 9V3"/><path d="M7.5 15h9"/>',
  calendar: '<rect x="3.5" y="5" width="17" height="15" rx="2"/><path d="M3.5 10h17M8 3v4M16 3v4"/>',
  list: '<path d="M8 6h12M8 12h12M8 18h12M4 6h.01M4 12h.01M4 18h.01"/>',
  chevron: '<path d="m9 6 6 6-6 6"/>',
  down: '<path d="m6 9 6 6 6-6"/>',
  send: '<path d="M21 3 3 10.5l7 3 3 7z"/><path d="m10 13.5 11-10.5"/>',
  refresh: '<path d="M20 11a8 8 0 1 0-1.8 5.8M20 4v7h-7"/>',
  sun: '<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M2 12h2M20 12h2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/>',
  moon: '<path d="M20 14.5A8.5 8.5 0 0 1 9.5 4 8.5 8.5 0 1 0 20 14.5z"/>',
  search: '<circle cx="11" cy="11" r="6.5"/><path d="m16 16 4.5 4.5"/>',
  lock: '<rect x="5" y="10.5" width="14" height="10" rx="2"/><path d="M8 10.5V8a4 4 0 0 1 8 0v2.5"/>',
  record: '<path d="M7 3h7l5 5v13H7z"/><path d="M14 3v5h5M10 13h6M10 17h6"/>',
  label: '<path d="M4 4h10l6 6-8 8-8-8z"/><path d="M9 9h.01"/>',
  book: '<path d="M5 4h11a3 3 0 0 1 3 3v13H8a3 3 0 0 1-3-3z"/><path d="M5 17a3 3 0 0 1 3-3h11"/>',
  trial: '<path d="M9 3h6M10 3v6l-5 9a1.5 1.5 0 0 0 1.3 2.2h11.4A1.5 1.5 0 0 0 19 18l-5-9V3"/><path d="M8.5 14.5h7"/>',
  rule: '<path d="M3 17 17 3l4 4L7 21z"/><path d="m7 13 2 2M10 10l2 2M13 7l2 2"/>',
  memory: '<path d="M6 3h12v18l-6-4-6 4z"/>',
  target: '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1"/>',
  plus: '<path d="M12 5v14M5 12h14"/>',
  trash: '<path d="M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13"/>',
  phone: '<path d="M5 4h4l2 5-2.5 1.5a11 11 0 0 0 5 5L15 13l5 2v4a2 2 0 0 1-2 2A16 16 0 0 1 3 6a2 2 0 0 1 2-2z"/>',
  bot: '<rect x="4" y="8" width="16" height="11" rx="3"/><path d="M12 8V4M9 13h.01M15 13h.01M9.5 16h5"/>',
  heart: '<path d="M12 20s-7.5-4.6-7.5-10.2A4.3 4.3 0 0 1 12 7.5a4.3 4.3 0 0 1 7.5 2.3C19.5 15.4 12 20 12 20z"/>',
  bars: '<path d="M5 20V13M12 20V8M19 20V4"/>',
  log: '<path d="M5 4h14v16H5z"/><path d="M8.5 9h7M8.5 13h7M8.5 17h4"/>',
};

export function icon(name, size = 16) {
  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("width", String(size));
  svg.setAttribute("height", String(size));
  svg.setAttribute("fill", "none");
  svg.setAttribute("stroke", "currentColor");
  svg.setAttribute("stroke-width", "2");
  svg.setAttribute("stroke-linecap", "round");
  svg.setAttribute("stroke-linejoin", "round");
  svg.setAttribute("aria-hidden", "true");
  svg.setAttribute("focusable", "false");
  // ICONS holds trusted, static markup only.
  svg.innerHTML = ICONS[name] || ICONS.info;
  return svg;
}

// ----------------------------------------------------------------------------- formatting
export function fmtDate(value, withTime = false) {
  if (!value) return "undated";
  const d = new Date(value);
  if (Number.isNaN(d.getTime())) return String(value).slice(0, 10);
  const day = d.toISOString().slice(0, 10);
  return withTime ? `${day} ${d.toISOString().slice(11, 16)}Z` : day;
}

export function relTime(value) {
  const d = new Date(value);
  if (!value || Number.isNaN(d.getTime())) return "";
  const s = Math.round((Date.now() - d.getTime()) / 1000);
  if (s < 45) return "just now";
  if (s < 3600) return `${Math.round(s / 60)} min ago`;
  if (s < 86400) return `${Math.round(s / 3600)} h ago`;
  return `${Math.round(s / 86400)} d ago`;
}

export function fmtMs(ms) {
  if (ms === null || ms === undefined || Number.isNaN(Number(ms))) return "";
  const n = Number(ms);
  return n >= 1000 ? `${(n / 1000).toFixed(2)} s` : `${n < 10 ? n.toFixed(1) : Math.round(n)} ms`;
}

export function fmtNum(value) {
  if (typeof value !== "number") return String(value ?? "");
  return Number.isInteger(value) ? String(value) : String(Math.round(value * 100) / 100);
}

export const titleCase = (s) => String(s || "").replace(/[_-]+/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());

export function safeUrl(url) {
  try {
    const u = new URL(url, location.origin);
    return u.protocol === "https:" || u.protocol === "http:" ? u.href : null;
  } catch {
    return null;
  }
}

// ----------------------------------------------------------------------------- storage + theme
const memoryStore = new Map();
export const session = {
  get(key) {
    try { return sessionStorage.getItem(key) ?? memoryStore.get(key) ?? null; } catch { return memoryStore.get(key) ?? null; }
  },
  set(key, value) {
    memoryStore.set(key, value);
    try { sessionStorage.setItem(key, value); } catch { /* private mode: memory only */ }
  },
  remove(key) {
    memoryStore.delete(key);
    try { sessionStorage.removeItem(key); } catch { /* ignore */ }
  },
};

export function themeToggle() {
  const current = () => document.documentElement.getAttribute("data-theme") || "auto";
  const label = () => ({ auto: "Theme: follows system", light: "Theme: light", dark: "Theme: dark" }[current()]);
  const btn = h("button", { type: "button", class: "btn ghost sm icon", "aria-label": label(), title: label() });
  const paint = () => {
    const t = current();
    btn.replaceChildren(icon(t === "dark" ? "moon" : "sun", 18));
    btn.setAttribute("aria-label", `${label()}. Activate to change.`);
    btn.title = label();
    btn.dataset.theme = t;
  };
  btn.addEventListener("click", () => {
    const next = { auto: "light", light: "dark", dark: "auto" }[current()];
    if (next === "auto") document.documentElement.removeAttribute("data-theme");
    else document.documentElement.setAttribute("data-theme", next);
    try { next === "auto" ? localStorage.removeItem("careloop.theme") : localStorage.setItem("careloop.theme", next); } catch { /* ignore */ }
    paint();
  });
  paint();
  return btn;
}

// ----------------------------------------------------------------------------- API
export class ApiError extends Error {
  constructor(status, detail) {
    super(detail || `HTTP ${status}`);
    this.status = status;
    this.detail = detail;
  }
}

async function errorDetail(res) {
  try {
    const body = await res.json();
    if (typeof body.detail === "string") return body.detail;
    if (Array.isArray(body.detail)) return body.detail.map((d) => d.msg || JSON.stringify(d)).join("; ");
    return JSON.stringify(body.detail || body);
  } catch {
    return res.statusText || `HTTP ${res.status}`;
  }
}

export async function api(path, { method = "GET", body, token, signal } = {}) {
  const headers = { Accept: "application/json" };
  if (token) headers.Authorization = `Bearer ${token}`;
  if (body !== undefined) headers["Content-Type"] = "application/json";
  const res = await fetch(path, { method, headers, body: body === undefined ? undefined : JSON.stringify(body), signal });
  if (!res.ok) throw new ApiError(res.status, await errorDetail(res));
  return res.status === 204 ? null : res.json();
}

/** POST a JSON body and yield `{event, data}` for each Server-Sent Event in the response. */
export async function* streamSSE(path, { body, token, signal } = {}) {
  const res = await fetch(path, {
    method: "POST",
    headers: { Accept: "text/event-stream", "Content-Type": "application/json", Authorization: `Bearer ${token}` },
    body: JSON.stringify(body),
    signal,
  });
  if (!res.ok) throw new ApiError(res.status, await errorDetail(res));
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    buffer += decoder.decode(value || new Uint8Array(), { stream: !done });
    buffer = buffer.replace(/\r\n/g, "\n");
    let cut;
    while ((cut = buffer.indexOf("\n\n")) !== -1) {
      const block = buffer.slice(0, cut);
      buffer = buffer.slice(cut + 2);
      const parsed = parseSSEBlock(block);
      if (parsed) yield parsed;
    }
    if (done) break;
  }
  const tail = parseSSEBlock(buffer);
  if (tail) yield tail;
}

export function parseSSEBlock(block) {
  let event = "message";
  const data = [];
  for (const line of block.split("\n")) {
    if (line.startsWith(":")) continue;
    if (line.startsWith("event:")) event = line.slice(6).trim();
    else if (line.startsWith("data:")) data.push(line.slice(5).replace(/^ /, ""));
  }
  if (!data.length) return null;
  try {
    return { event, data: JSON.parse(data.join("\n")) };
  } catch {
    return { event, data: { raw: data.join("\n") } };
  }
}

// ----------------------------------------------------------------------------- severity
export const SEVERITY = {
  critical: { rank: 0, label: "Critical", icon: "critical" },
  high: { rank: 1, label: "High", icon: "high" },
  warn: { rank: 2, label: "Warning", icon: "warn" },
  info: { rank: 3, label: "Info", icon: "info" },
};
export const severityRank = (s) => (SEVERITY[s] ? SEVERITY[s].rank : 9);

export function severityBadge(severity) {
  const meta = SEVERITY[severity] || SEVERITY.info;
  return h("span", { class: `sev ${SEVERITY[severity] ? severity : "info"}` }, icon(meta.icon, 14), meta.label);
}

// ----------------------------------------------------------------------------- evidence chips
export const KINDS = {
  fhir: { label: "FHIR", long: "Patient record (FHIR)", icon: "record" },
  openfda: { label: "FDA label", long: "openFDA drug label", icon: "label" },
  pubmed: { label: "PubMed", long: "PubMed article", icon: "book" },
  trial: { label: "Trial", long: "ClinicalTrials.gov study", icon: "trial" },
  rxnorm: { label: "RxNorm", long: "RxNorm drug concept", icon: "pill" },
  rule: { label: "Rule", long: "Deterministic rule", icon: "rule" },
  memory: { label: "Memory", long: "Patient memory note", icon: "memory" },
};

let tipEl = null;
let tipOwner = null;

function ensureTip() {
  if (tipEl) return tipEl;
  tipEl = h("div", { class: "tip", role: "tooltip", id: "cl-tip", hidden: true });
  document.body.append(tipEl);
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") hideTip(); });
  window.addEventListener("scroll", hideTip, { passive: true, capture: true });
  return tipEl;
}

export function showTip(owner, { kind, title, snippet, meta }) {
  const tip = ensureTip();
  const k = KINDS[kind];
  clear(tip,
    h("div", { class: "tip-head" }, k ? h("span", { class: `badge` }, icon(k.icon, 12), k.label) : null, h("span", { text: title })),
    snippet ? h("div", { class: "tip-snippet", text: snippet }) : null,
    meta ? h("div", { class: "tip-meta", text: meta }) : null);
  tip.hidden = false;
  tipOwner = owner;
  owner.setAttribute("aria-describedby", "cl-tip");
  const r = owner.getBoundingClientRect();
  const t = tip.getBoundingClientRect();
  const pad = 8;
  let left = Math.min(Math.max(pad, r.left), window.innerWidth - t.width - pad);
  let top = r.bottom + 6;
  if (top + t.height > window.innerHeight - pad && r.top - t.height - 6 > pad) top = r.top - t.height - 6;
  tip.style.left = `${Math.max(pad, left)}px`;
  tip.style.top = `${top}px`;
}

export function hideTip() {
  if (!tipEl) return;
  tipEl.hidden = true;
  if (tipOwner) tipOwner.removeAttribute("aria-describedby");
  tipOwner = null;
}

export function attachTip(el, content) {
  const show = () => showTip(el, typeof content === "function" ? content() : content);
  el.addEventListener("mouseenter", show);
  el.addEventListener("focus", show);
  el.addEventListener("mouseleave", hideTip);
  el.addEventListener("blur", hideTip);
  if (el.tagName === "BUTTON") el.addEventListener("click", () => (tipOwner === el ? hideTip() : show()));
}

function shortRef(ref) {
  const label = ref.label || "";
  if (ref.kind === "fhir") {
    const [type, id = ""] = String(ref.id).split("/");
    return label ? label : `${type}/${id.slice(-6)}`;
  }
  if (ref.kind === "pubmed") return `PMID ${String(ref.id).replace(/^pmid:?/i, "")}`;
  return label || String(ref.id);
}

/** A source chip: coloured by kind, labelled with the kind (never colour only), links to `url` when present. */
export function evidenceChip(ref) {
  const kind = KINDS[ref.kind] ? ref.kind : "rule";
  const meta = KINDS[kind];
  const url = ref.url ? safeUrl(ref.url) : null;
  const inner = [icon(meta.icon, 12), h("span", { class: "chip-kind", text: meta.label }), h("span", { class: "chip-id", text: shortRef(ref) })];
  const el = url
    ? h("a", { class: `chip k-${kind}`, href: url, target: "_blank", rel: "noopener noreferrer", "aria-label": `${meta.long}: ${shortRef(ref)} (opens in a new tab)` }, ...inner, icon("external", 11))
    : h("button", { type: "button", class: `chip k-${kind}`, "aria-label": `${meta.long}: ${shortRef(ref)}` }, ...inner);
  attachTip(el, () => ({
    kind,
    title: meta.long,
    snippet: ref.label || "(no supporting snippet recorded)",
    meta: `${ref.id}${url ? ` · ${new URL(url).host}` : ""}`,
  }));
  return el;
}

export function evidenceChips(refs) {
  const seen = new Set();
  const unique = (refs || []).filter((r) => {
    const key = `${r.kind}:${r.id}`;
    if (seen.has(key)) return false;
    seen.add(key);
    return true;
  });
  return h("div", { class: "chips", role: "list", "aria-label": "Sources" }, unique.map((r) => h("span", { role: "listitem" }, evidenceChip(r))));
}

// ----------------------------------------------------------------------------- safe text rendering
const INLINE = /(\*\*[^*\n]+\*\*|`[^`\n]+`|\[(?:fhir|openfda|pubmed|trial|rxnorm|rule|memory|pmid|nct):\s*[^\]\s]+\])/gi;
const MARKER_RE = /^\[(fhir|openfda|pubmed|trial|rxnorm|rule|memory|pmid|nct):\s*([^\]\s]+)\]$/i;

function citationNode(kindRaw, id, citations, order) {
  let kind = kindRaw.toLowerCase();
  kind = kind === "pmid" ? "pubmed" : kind === "nct" ? "trial" : kind;
  const key = `${kind}:${id}`;
  if (!order.has(key)) order.set(key, order.size + 1);
  const ref = (citations || []).find((c) => c.kind === kind && c.id === id) || { kind, id };
  const n = order.get(key);
  const url = ref.url ? safeUrl(ref.url) : null;
  const props = { class: `cite chip k-${KINDS[kind] ? kind : "rule"}` };
  const el = url
    ? h("a", { ...props, href: url, target: "_blank", rel: "noopener noreferrer", "aria-label": `Source ${n}: ${KINDS[kind]?.long || kind}` }, String(n))
    : h("button", { ...props, type: "button", "aria-label": `Source ${n}: ${KINDS[kind]?.long || kind}` }, String(n));
  attachTip(el, () => ({ kind, title: `Source ${n}: ${KINDS[kind]?.long || kind}`, snippet: ref.label || "(no supporting snippet recorded)", meta: id }));
  return el;
}

function inline(text, citations, order) {
  const out = [];
  let last = 0;
  for (const m of text.matchAll(INLINE)) {
    if (m.index > last) out.push(text.slice(last, m.index));
    const tok = m[0];
    if (tok.startsWith("**")) out.push(h("strong", { text: tok.slice(2, -2) }));
    else if (tok.startsWith("`")) out.push(h("code", { text: tok.slice(1, -1) }));
    else {
      const parts = MARKER_RE.exec(tok);
      out.push(parts ? citationNode(parts[1], parts[2], citations, order) : tok);
    }
    last = m.index + tok.length;
  }
  if (last < text.length) out.push(text.slice(last));
  return out;
}

/** Minimal markdown subset (headings, bullets, quotes, bold, code) plus `[kind:id]` citation markers. */
export function richText(text, citations = []) {
  const root = h("div", { class: "rich" });
  const order = new Map();
  let list = null;
  for (const raw of String(text || "").split("\n")) {
    const line = raw.trimEnd();
    const bullet = /^\s*(?:[-*•]|\d+[.)])\s+(.*)$/.exec(line);
    if (bullet) {
      if (!list) { list = h("ul"); root.append(list); }
      list.append(h("li", {}, ...inline(bullet[1], citations, order)));
      continue;
    }
    list = null;
    if (!line.trim()) continue;
    const heading = /^#{1,4}\s+(.*)$/.exec(line);
    if (heading) root.append(h("h4", {}, ...inline(heading[1], citations, order)));
    else if (line.startsWith(">")) root.append(h("blockquote", {}, ...inline(line.replace(/^>\s?/, ""), citations, order)));
    else root.append(h("p", {}, ...inline(line, citations, order)));
  }
  return root;
}

// ----------------------------------------------------------------------------- trace waterfall
/**
 * Per-node timings -> waterfall. The API reports durations, not start times, so offsets are
 * reconstructed: nodes run in order, and `agent:*` nodes run in parallel from the same offset.
 */
export function waterfall(timings, { caption = true } = {}) {
  const rows = (timings || []).filter((t) => t && typeof t.node === "string" && Number.isFinite(Number(t.ms)));
  if (!rows.length) return h("p", { class: "hint", text: "No timing data was returned for this run." });
  let cursor = 0;
  let groupStart = null;
  let groupEnd = 0;
  const placed = [];
  for (const t of rows) {
    const ms = Number(t.ms);
    const parallel = t.node.startsWith("agent:");
    if (parallel) {
      if (groupStart === null) groupStart = cursor;
      placed.push({ ...t, ms, start: groupStart, parallel });
      groupEnd = Math.max(groupEnd, groupStart + ms);
    } else {
      if (groupStart !== null) { cursor = groupEnd; groupStart = null; groupEnd = 0; }
      placed.push({ ...t, ms, start: cursor, parallel });
      cursor += ms;
    }
  }
  if (groupStart !== null) cursor = groupEnd;
  const total = Math.max(cursor, ...placed.map((p) => p.start + p.ms), 0.0001);
  const slowest = Math.max(...placed.map((p) => p.ms));
  const wrap = h("div", { class: "waterfall", role: "list", "aria-label": "Agent trace, per node" });
  for (const p of placed) {
    const bar = h("span", { class: "wf-bar" });
    bar.style.left = `${(p.start / total) * 100}%`;
    bar.style.width = `${Math.max((p.ms / total) * 100, 0.6)}%`;
    wrap.append(h("div", { class: `wf-row${p.parallel ? " agent" : ""}${p.ms === slowest && placed.length > 2 ? " slow" : ""}`, role: "listitem" },
      h("span", { class: "wf-name", text: p.node, title: p.node }),
      h("span", { class: "wf-track", "aria-hidden": "true" }, bar),
      h("span", { class: "wf-ms", text: fmtMs(p.ms) })));
  }
  const box = h("div", {}, wrap);
  if (caption) box.append(h("p", { class: "wf-note", text: `Total about ${fmtMs(total)}. Offsets are reconstructed from per-node durations; hatched bars are agents running in parallel; the slowest node is marked in orange.` }));
  return box;
}

// ----------------------------------------------------------------------------- misc
export function spinnerLabel(text) {
  return h("span", { class: "hint", role: "status" }, h("span", { class: "spinner" }), " ", text);
}

export function debounce(fn, wait = 150) {
  let id;
  return (...args) => { clearTimeout(id); id = setTimeout(() => fn(...args), wait); };
}
