// Patient chat (/chat/<patient_id>): sign in with a patient token, then talk to the care assistant.
// Replies with clinical content are held for a clinician's review; emergencies get a fixed message at once.
import { ApiError, api, clear, h, icon, relTime, richText, session, streamSSE, themeToggle } from "./common.js";

const app = document.getElementById("app");
const patientId = decodeURIComponent(location.pathname.replace(/^\/chat\//, "").replace(/\/+$/, ""));
const TOKEN_KEY = `careloop.chat.token.${patientId}`;
const EMERGENCY = "If this is an emergency, call your local emergency number now (911 in the US, 112 in India and the EU).";
const ABOUT = "This assistant is an AI, not a doctor or nurse. It can only see your own record. "
  + "Anything about your medicines or health is checked by your care team before it reaches you. It is not a medical device.";
const STARTERS = ["What medicines am I on?", "Can you explain my care plan?", "I missed a dose yesterday", "Remind me to take my pills at 8pm"];

let token = session.get(TOKEN_KEY);
let health = null;
let thread = null;
let banner = null;
let input = null;
let sendBtn = null;
let busy = false;
let pollTimer = null;

// ----------------------------------------------------------------------------- sign in
function signIn(message) {
  const tok = h("input", { class: "input", id: "tok", type: "password", autocomplete: "off", required: true, placeholder: "Access code from your care team" });
  clear(app, h("main", { id: "main", class: "chat-signin" },
    h("section", { class: "panel", "aria-labelledby": "si-title" }, h("div", { class: "panel-body stack" },
      h("div", { class: "brand" }, h("span", { class: "brand-mark", "aria-hidden": "true" }, icon("heart", 18)), h("span", { class: "brand-name", text: "CareLoop" })),
      h("h1", { id: "si-title", text: "Your care assistant" }),
      h("p", { class: "hint", text: ABOUT }),
      h("p", { class: "emergency-strip", role: "note" }, icon("phone", 16), EMERGENCY),
      message ? h("div", { class: "notice bad", role: "alert" }, icon("x", 16), h("div", { class: "grow", text: message })) : null,
      health?.auth === "dev-tokens" ? h("p", { class: "notice warn" }, icon("warn", 16), h("span", {}, "Demo server: use ", h("code", { text: "dev-patient" }), ".")) : null,
      h("form", { class: "stack", onsubmit: async (e) => {
        e.preventDefault();
        token = tok.value.trim();
        try {
          await api(`/patients/${encodeURIComponent(patientId)}/conversation`, { token });
          session.set(TOKEN_KEY, token);
          start();
        } catch (err) {
          token = null;
          signIn(err instanceof ApiError && err.status === 403 ? "That code is for a different patient." : "That code was not accepted.");
        }
      } },
      h("div", { class: "field" }, h("label", { for: "tok", text: "Access code" }), tok),
      h("button", { type: "submit", class: "btn primary" }, icon("lock", 16), "Continue"))))));
  tok.focus();
}

function signOut() {
  session.remove(TOKEN_KEY);
  token = null;
  clearInterval(pollTimer);
  signIn();
}

// ----------------------------------------------------------------------------- rendering
function statusNote(status) {
  if (status === "awaiting_approval") return h("div", { class: "msg-note pending" }, icon("clock", 13), "Your care team is checking this reply before it is final.");
  if (status === "rejected") return h("div", { class: "msg-note" }, icon("x", 13), "Your care team will reply to you directly.");
  if (status === "blocked") return h("div", { class: "msg-note" }, icon("shield", 13), "Some of this answer was withheld because it could not be checked against your record.");
  return null;
}

function bubble(turn) {
  const mine = turn.speaker === "user";
  const escalated = turn.status === "escalated";
  return h("li", { class: `msg ${mine ? "me" : "bot"}${escalated ? " urgent" : ""}` },
    mine ? null : h("span", { class: "avatar", "aria-hidden": "true" }, icon(escalated ? "critical" : "bot", 16)),
    h("div", { class: "msg-body" },
      h("div", { class: "msg-who" }, mine ? "You" : h("span", {}, "Care assistant ", h("span", { class: "ai-tag", text: "AI" })),
        turn.at ? h("time", { datetime: turn.at, title: new Date(turn.at).toLocaleString(), text: relTime(turn.at) }) : null),
      mine ? h("p", { class: "msg-text", text: turn.text }) : richText(turn.text || "", turn.citations || []),
      mine ? null : statusNote(turn.status)));
}

function showEmergency(message) {
  clear(banner, h("div", { class: "notice bad emergency", role: "alert" }, icon("phone", 20),
    h("div", { class: "grow" }, h("strong", { text: "Get help now" }), message || EMERGENCY)));
  banner.hidden = false;
  banner.scrollIntoView({ block: "nearest" });
}

function scrollToEnd() {
  thread.lastElementChild?.scrollIntoView({ block: "end", behavior: "smooth" });
}

async function loadHistory() {
  const { turns } = await api(`/patients/${encodeURIComponent(patientId)}/conversation`, { token });
  clear(thread);
  if (!turns.length) {
    thread.append(h("li", { class: "empty starter" }, h("strong", { text: "Hello. How can I help today?" }),
      h("span", { text: "You can ask about your medicines, results, appointments or care plan, or tell me how you are feeling." }),
      h("div", { class: "starters", role: "group", "aria-label": "Example messages" },
        STARTERS.map((s) => h("button", { type: "button", class: "suggestion", onclick: () => send(s) }, s)))));
  }
  for (const t of turns) thread.append(bubble(t));
  const waiting = turns.some((t) => t.status === "awaiting_approval");
  clearInterval(pollTimer);
  if (waiting) pollTimer = setInterval(() => { if (!busy && document.visibilityState === "visible") loadHistory().catch(() => {}); }, 20000);
  return turns;
}

// ----------------------------------------------------------------------------- sending
async function send(text) {
  text = (text || "").trim();
  if (!text || busy) return;
  busy = true;
  sendBtn.disabled = true;
  input.value = "";
  thread.querySelector(".starter")?.remove();
  thread.append(bubble({ speaker: "user", text, at: new Date().toISOString() }));
  const live = h("div", { class: "rich" }, h("span", { class: "typing", "aria-label": "The assistant is replying" }, h("i"), h("i"), h("i")));
  const note = h("div", {});
  const reply = h("li", { class: "msg bot" }, h("span", { class: "avatar", "aria-hidden": "true" }, icon("bot", 16)),
    h("div", { class: "msg-body" }, h("div", { class: "msg-who" }, h("span", {}, "Care assistant ", h("span", { class: "ai-tag", text: "AI" }))), live, note));
  thread.append(reply);
  scrollToEnd();
  let answer = "";
  let final = null;
  try {
    for await (const { event, data } of streamSSE(`/patients/${encodeURIComponent(patientId)}/chat`, { token, body: { message: text, channel: "chat" } })) {
      if (event === "token") { answer += data.text || ""; clear(live, richText(answer)); }
      else if (event === "escalation") { reply.classList.add("urgent"); showEmergency(data.message); }
      else if (event === "error") clear(note, h("div", { class: "msg-note" }, icon("x", 13), data.message || "Something went wrong."));
      else if (event === "done") final = data;
    }
  } catch (err) {
    if (err instanceof ApiError && err.status === 401) { signOut(); return; }
    clear(note, h("div", { class: "msg-note" }, icon("x", 13), "Your message could not be sent. Please try again. ", EMERGENCY));
  } finally {
    busy = false;
    sendBtn.disabled = false;
    input.focus();
  }
  if (final) {
    clear(live, richText(final.response || answer, final.citations || []));
    clear(note, statusNote(final.status));
    if (final.status === "escalated") showEmergency(final.escalation?.message || final.response);
    if (final.status === "awaiting_approval") loadHistoryLater();
  }
  scrollToEnd();
}

function loadHistoryLater() {
  clearInterval(pollTimer);
  pollTimer = setInterval(() => { if (!busy && document.visibilityState === "visible") loadHistory().catch(() => {}); }, 20000);
}

// ----------------------------------------------------------------------------- page
async function start() {
  thread = h("ol", { class: "thread", "aria-label": "Conversation", "aria-live": "polite" });
  banner = h("div", { class: "banner", hidden: true });
  input = h("textarea", { class: "input", id: "composer-input", rows: "2", maxlength: "4000", placeholder: "Type a message", "aria-describedby": "composer-hint" });
  sendBtn = h("button", { type: "submit", class: "btn primary icon", "aria-label": "Send message" }, icon("send", 18));
  input.addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(input.value); } });
  clear(app,
    h("header", { class: "chat-top" },
      h("span", { class: "brand-mark", "aria-hidden": "true" }, icon("heart", 18)),
      h("div", { class: "grow" }, h("h1", { text: "Care assistant" }), h("p", { class: "hint", text: "AI assistant · reviewed by your care team" })),
      themeToggle(),
      h("button", { type: "button", class: "btn sm ghost", onclick: signOut }, "Sign out")),
    h("p", { class: "emergency-strip", role: "note" }, icon("phone", 16), EMERGENCY),
    banner,
    h("main", { id: "main", class: "chat-main" }, thread),
    h("form", { class: "composer", onsubmit: (e) => { e.preventDefault(); send(input.value); } },
      h("label", { class: "sr-only", for: "composer-input", text: "Message to the care assistant" }), input, sendBtn,
      h("p", { id: "composer-hint", class: "hint", text: `Enter to send, Shift+Enter for a new line. ${ABOUT}` })));
  try {
    await loadHistory();
  } catch (err) {
    if (err instanceof ApiError && (err.status === 401 || err.status === 403)) { session.remove(TOKEN_KEY); token = null; signIn("Please sign in again."); return; }
    thread.append(h("li", { class: "notice bad", role: "alert" }, icon("x", 16), h("div", { class: "grow", text: "Your conversation could not be loaded. Please try again later." })));
  }
  scrollToEnd();
  input.focus();
}

async function boot() {
  try { health = await api("/health"); } catch { health = null; }
  if (token) start();
  else signIn();
}

boot();
