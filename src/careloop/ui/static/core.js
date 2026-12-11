// Console state and API access. The bearer token lives in sessionStorage (tab-scoped, cleared on close).
import { ApiError, api, h, session } from "./common.js";

const TOKEN_KEY = "careloop.console.token";
const ADMIN_KEY = "careloop.console.admin";

export const state = {
  token: session.get(TOKEN_KEY),
  adminToken: session.get(ADMIN_KEY),
  role: null, // "clinician" | "admin" | null (probed after sign-in)
  health: null,
  patients: [],
  byId: new Map(),
  pending: [], // pending approvals (for nav count and list badges)
  briefs: new Map(), // patient_id -> {at, counts, outcome}
};

export function setToken(token) {
  state.token = token || null;
  token ? session.set(TOKEN_KEY, token) : session.remove(TOKEN_KEY);
}

export function setAdminToken(token) {
  state.adminToken = token || null;
  token ? session.set(ADMIN_KEY, token) : session.remove(ADMIN_KEY);
}

export function signOut() {
  setToken(null);
  setAdminToken(null);
  state.role = null;
  state.patients = [];
  state.byId = new Map();
  state.pending = [];
  state.briefs = new Map();
  window.dispatchEvent(new CustomEvent("cl:signout"));
}

/** Authenticated API call. A 401 means the token is wrong or gone: drop it and return to sign in. */
export async function call(path, opts = {}) {
  try {
    return await api(path, { ...opts, token: opts.token ?? state.token });
  } catch (err) {
    if (err instanceof ApiError && err.status === 401 && !opts.token) {
      signOut();
    }
    throw err;
  }
}

/** Audit endpoints need the admin role: use the dedicated admin token when one was entered. */
export function callAdmin(path, opts = {}) {
  return api(path, { ...opts, token: state.adminToken || state.token });
}

export function toast(message, { bad = false } = {}) {
  const box = document.getElementById("toasts");
  if (!box) return;
  const el = h("div", { class: `toast${bad ? " bad" : ""}`, text: message });
  box.append(el);
  setTimeout(() => el.remove(), bad ? 7000 : 4000);
}

export function errorText(err) {
  if (err instanceof ApiError) {
    if (err.status === 403) return `Not allowed for this token's role (${err.detail}).`;
    if (err.status === 404) return `Not found (${err.detail}).`;
    if (err.status === 503) return `Service not ready (${err.detail}).`;
    return `${err.detail || "Request failed"} (HTTP ${err.status}).`;
  }
  return err && err.message ? err.message : String(err);
}

export const patientName = (id) => state.byId.get(id)?.name_redacted || `${String(id).slice(0, 8)}…`;

// ----------------------------------------------------------------------------- derived record flags
const CHRONIC = [
  [/diabetes/i, "Diabetes"],
  [/kidney|renal/i, "Kidney disease"],
  [/heart failure|cardiac failure/i, "Heart failure"],
  [/ischemic heart|coronary|myocardial/i, "Coronary disease"],
  [/hypertension/i, "Hypertension"],
  [/copd|emphysema|chronic obstructive/i, "COPD"],
  [/asthma/i, "Asthma"],
  [/atrial fibrillation/i, "Atrial fibrillation"],
];

/** Heuristic record complexity (age, medication count, active conditions). It is not a clinical risk score. */
export function complexity(p) {
  let score = 0;
  const age = p.age ?? 0;
  const meds = p.active_med_count ?? 0;
  const conds = (p.active_conditions || []).length;
  score += age >= 75 ? 2 : age >= 65 ? 1 : 0;
  score += meds >= 10 ? 2 : meds >= 5 ? 1 : 0;
  score += conds >= 8 ? 2 : conds >= 4 ? 1 : 0;
  const level = score >= 4 ? 3 : score >= 2 ? 2 : 1;
  return { level, label: ["", "Low", "Moderate", "High"][level], score };
}

export function chronicFlags(p) {
  const text = (p.active_conditions || []).join(" | ");
  return CHRONIC.filter(([re]) => re.test(text)).map(([, label]) => label);
}

export function briefCounts(findings) {
  const counts = { critical: 0, high: 0, warn: 0, info: 0 };
  for (const f of findings || []) if (counts[f.severity] !== undefined) counts[f.severity] += 1;
  return counts;
}

export function rememberBrief(patientId, outcome) {
  const entry = { at: new Date().toISOString(), counts: briefCounts(outcome.findings), outcome };
  state.briefs.set(patientId, entry);
  try {
    session.set(`careloop.brief.${patientId}`, JSON.stringify({ at: entry.at, counts: entry.counts }));
  } catch { /* ignore */ }
  return entry;
}

export function cachedBrief(patientId) {
  if (state.briefs.has(patientId)) return state.briefs.get(patientId);
  try {
    const raw = session.get(`careloop.brief.${patientId}`);
    return raw ? JSON.parse(raw) : null;
  } catch {
    return null;
  }
}
