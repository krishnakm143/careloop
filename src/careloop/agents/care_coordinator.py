"""Care coordinator: the patient-facing agent for check-ins, reminders, care-plan explanations and reports.

Subgraph (LangGraph):

    classify -> act -> compose

* `classify` picks one task: `boundary` (the supervisor's injection screen fired), a playbook check-in
             (`medication-adherence-checkin`, `post-discharge-followup`), `report` (the patient says they
             stopped a medicine, missed doses, ran out or has a side effect), `reminder`, `care_plan`, or
             `checkin` for anything else routed here.
* `act`      deterministic: reads the FHIR summary, memory and goals; saves reminders in the patient's own
             memory namespace; turns reports into clinician findings that cite the original
             MedicationRequest.
* `compose`  plain-language reply, every medicine / plan item cited. Anything with clinical content goes to
             the clinician approval queue first. The agent never tells a patient to start, stop or change a
             medicine and never judges urgency (red flags are handled by the safety gate before it runs).
"""
from __future__ import annotations

import re
import uuid
from datetime import UTC, datetime
from typing import Any

from langgraph.graph import END, START, StateGraph

from careloop.agents.common import (
    AgentState,
    active_meds,
    cite_refs,
    context_of,
    dedupe_refs,
    med_ref,
    polish,
    tidy,
    timed_node,
    trace_of,
)
from careloop.agents.registry import AgentDeps, AgentRegistry
from careloop.memory.store import patient_ns
from careloop.models import AgentResult, Finding, MedItem, SourceRef
from careloop.safety.injection import BOUNDARY_REPLY

CARE_TEAM = "Your care team will look at this and get back to you."
_STOPPED = re.compile(r"\b(?:i(?:'ve| have)? (?:stopped|quit|stopped taking|gave up|came off)|i(?:'m| am) not taking|"
                      r"i don'?t take|i haven'?t (?:been )?tak(?:en|ing))\b", re.I)
_MISSED = re.compile(r"\b(?:missed|forgot|skipped)\b[^.?!]{0,30}\b(?:dose|doses|pill|pills|tablet|tablets|medicine|meds|it)\b"
                     r"|\bforgot to take\b", re.I)
_SIDE = re.compile(r"\bside[- ]effects?\b|\bmakes? me (?:feel )?(?:dizzy|sick|nauseous|tired|itchy)\b|"
                   r"\b(?:rash|nausea|dizzy|dizziness|cough(?:ing)?|cramps?|muscle (?:pain|aches?))\b", re.I)
_REFILL = re.compile(r"\b(?:ran out|run out|running out|refills?|pharmacy|too expensive|can'?t afford)\b", re.I)
_REMIND = re.compile(r"\bremind(?:er)?s?\b", re.I)
_PLAN = re.compile(r"\b(?:care ?plan|my plan|treatment plan|my goals?|what should i be working on)\b", re.I)
_TIME = re.compile(r"\b(?:at\s+)?(\d{1,2}(?::\d{2})?\s*(?:am|pm)|\d{1,2}:\d{2}|noon|midnight|morning|evening|night|"
                   r"bedtime|breakfast|lunch|dinner)\b", re.I)


def _med_words(med: MedItem) -> list[str]:
    words = re.findall(r"[a-z]{4,}", med.name.lower())
    return [w for w in words if w not in {"oral", "tablet", "tablets", "capsule", "extended", "release", "hydrochloride",
                                          "sodium", "potassium", "solution", "injection", "delayed", "film", "coated",
                                          "chewable", "metered", "dose", "inhaler", "product", "topical"}]


def mentioned_meds(message: str, meds: list[MedItem]) -> list[MedItem]:
    low = (message or "").lower()
    out = []
    for m in meds:
        if any(re.search(rf"\b{re.escape(w)}\b", low) for w in _med_words(m)):
            out.append(m)
    return out


def short_name(med: MedItem) -> str:
    """'24 HR Metformin hydrochloride 500 MG Extended Release Oral Tablet' -> 'Metformin hydrochloride 500 MG'."""
    name = re.sub(r"^\d+\s*HR\s+", "", med.name)
    name = re.sub(r"\b(?:Extended Release|Oral|Tablet|Capsule|Delayed Release|Film Coated)\b.*$", "", name, flags=re.I)
    return " ".join(name.split()) or med.name


def classify(ctx) -> str:
    flags = ctx.flags or {}
    playbook = (ctx.playbook or {}).get("name") or ""
    if flags.get("injection"):
        return "boundary"
    if playbook in ("medication-adherence-checkin", "post-discharge-followup"):
        return playbook
    msg = ctx.message or ""
    if _STOPPED.search(msg) or _MISSED.search(msg) or _SIDE.search(msg) or _REFILL.search(msg):
        return "report"
    if _REMIND.search(msg):
        return "reminder"
    if _PLAN.search(msg):
        return "care_plan"
    return "checkin"


def _med_lines(meds: list[MedItem]) -> tuple[list[str], list[SourceRef]]:
    refs = [med_ref(m) for m in meds]
    return [f"- {short_name(m)} {cite_refs([r])}" for m, r in zip(meds, refs, strict=True)], refs


# ----------------------------------------------------------------------------- task handlers (pure)
def adherence_checkin(ctx) -> dict[str, Any]:
    settings = ((ctx.playbook or {}).get("settings") or {})
    meds = active_meds(ctx.summary)
    focus = [f.lower() for f in settings.get("focus_medications") or []]
    if focus:
        meds = [m for m in meds if any(f in m.name.lower() for f in focus)] or meds
    lines, refs = _med_lines(meds)
    parts = ["Hi, this is your regular medicine check-in from your care team."]
    if lines:
        parts += ["Here are the medicines on your list:", *lines,
                  "Since the last check-in, did you miss any doses of these?"]
    else:
        parts.append("I don't see any active medicines on your record. Is that right?")
    parts.append("Are you running low on any of them, or having trouble with the pharmacy or the cost?")
    if settings.get("include_side_effect_question", True):
        parts.append("Have you noticed anything new or bothersome since you started any of them?")
    parts.append("Just reply here; your care team reads every answer.")
    return {"answer": "\n".join(parts), "refs": refs, "findings": [], "approval": True}


def discharge_checkin(ctx) -> dict[str, Any]:
    settings = ((ctx.playbook or {}).get("settings") or {})
    reason = str(settings.get("discharge_reason") or "your recent hospital stay")[:120]
    meds = active_meds(ctx.summary)
    lines, refs = _med_lines(meds)
    parts = [f"Hi, this is your daily check-in after {reason}. How are you feeling today?",
             "Please tell us right away if you have any of these: new or worse shortness of breath, chest pain, fever, "
             "confusion, bleeding, swelling in one leg, or redness or fluid from a wound.",
             "If any of these feel severe, call 911 or go to the nearest emergency department."]
    if lines:
        parts += ["These medicines are on your discharge list. Have you picked up each one, and do you know how to take it?",
                  *lines]
    if settings.get("weigh_daily"):
        parts.append("Please also tell us today's weight.")
    return {"answer": "\n".join(parts), "refs": refs, "findings": [], "approval": True}


def handle_report(ctx) -> dict[str, Any]:
    msg = ctx.message or ""
    meds = active_meds(ctx.summary)
    named = mentioned_meds(msg, meds)
    kinds = [k for k, rx in (("stopped", _STOPPED), ("missed doses", _MISSED), ("side effect", _SIDE),
                             ("refill or cost problem", _REFILL)) if rx.search(msg)]
    patient_ref = SourceRef(kind="memory", id=f"chat:{ctx.run_id}", label=f"Patient message: {msg[:500]}")
    findings = []
    for kind in kinds or ["report"]:
        targets = named or [None]
        for med in targets:
            evidence = [patient_ref] + ([med_ref(med)] if med else [])
            what = short_name(med) if med else "a medicine (not named)"
            findings.append(Finding(
                severity="warn" if kind in ("stopped", "side effect") else "info", category="adherence",
                title=f"Patient reports {kind}: {what}",
                detail=f"Patient wrote: \"{msg[:300]}\"" + (f" Active order on record {cite_refs([med_ref(med)])}." if med else ""),
                evidence=evidence,
                recommendation="Review with the patient; any change to the medicine is a clinician decision."))
    refs: list[SourceRef] = [patient_ref]
    if named:
        names = ", ".join(f"{short_name(m)} {cite_refs([med_ref(m)])}" for m in named)
        refs += [med_ref(m) for m in named]
        body = f"Thank you for telling me about {names}."
    else:
        body = "Thank you for telling me."
    answer = (f"{body} I've passed this on to your care team so they can talk it through with you. Please don't make "
              f"any changes to your medicines until you've heard from them. {CARE_TEAM}")
    return {"answer": answer, "refs": refs, "findings": findings, "approval": True}


def save_reminder(ctx, store: Any) -> dict[str, Any]:
    msg = (ctx.message or "").strip()
    when = _TIME.search(msg)
    meds = mentioned_meds(msg, active_meds(ctx.summary))
    reminder = {"id": uuid.uuid4().hex[:12], "text": msg[:300], "when": when.group(1) if when else None,
                "medications": [m.source.id for m in meds], "created_at": datetime.now(UTC).isoformat(),
                "status": "requested"}
    saved = False
    if store is not None:
        try:
            ns = patient_ns(ctx.patient_id, "agents")
            item = store.get(ns, "care_coordinator.reminders")
            items = list((item.value or {}).get("items", [])) if item else []
            store.put(ns, "care_coordinator.reminders", {"items": (items + [reminder])[-50:]})
            saved = True
        except Exception:
            saved = False
    refs = [med_ref(m) for m in meds]
    what = ", ".join(f"{short_name(m)} {cite_refs([med_ref(m)])}" for m in meds) or "this"
    timing = f" ({reminder['when']})" if reminder["when"] else ""
    if saved:
        answer = (f"I've noted your reminder request for {what}{timing}. Your care team can see it and will set it up "
                  "with you.")
    else:
        answer = "I couldn't save that reminder just now. I've let your care team know."
    finding = Finding(severity="info", category="reminder", title="Reminder requested",
                      detail=f"Patient asked: \"{msg[:200]}\"", evidence=refs or [SourceRef(kind="memory", id=f"chat:{ctx.run_id}",
                                                                                     label=msg[:200])])
    return {"answer": answer, "refs": refs, "findings": [finding], "approval": False, "reminder": reminder if saved else None}


def explain_care_plan(ctx) -> dict[str, Any]:
    s = ctx.summary
    plans = [c for c in (s.careplans if s else []) if (c.status or "active").lower() == "active"]
    goals = [g for g in ctx.goals if g.status == "active"]
    parts, refs = [], []
    if plans:
        parts.append("Here is what your care plan on record covers:")
        for c in plans[:6]:
            ref = c.source.model_copy(update={"label": tidy(c.display)})
            refs.append(ref)
            parts.append(f"- {tidy(c.display)} {cite_refs([ref])}")
    if goals:
        parts.append("And the goals you're working on with your care team:")
        for g in goals[:6]:
            ref = SourceRef(kind="memory", id=f"goal:{g.id}", label=f"{g.title} {g.target or ''}".strip())
            refs.append(ref)
            parts.append(f"- {g.title} {cite_refs([ref])}")
    if not parts:
        parts.append("I don't see an active care plan or goals on your record yet.")
    parts.append("Your care team can explain any part of this in more detail.")
    return {"answer": "\n".join(parts), "refs": refs, "findings": [], "approval": bool(plans or goals)}


def general_checkin(ctx) -> dict[str, Any]:
    return {"answer": ("Thanks for checking in. I can help with your medicine list, reminders, your care plan, or pass a "
                       f"question to your care team. {CARE_TEAM}"), "refs": [], "findings": [], "approval": False}


# ----------------------------------------------------------------------------- subgraph
class CoordinatorState(AgentState, total=False):
    task: str
    outcome: dict[str, Any]


@timed_node("classify")
def _classify(state: dict[str, Any], deps: AgentDeps) -> dict[str, Any]:
    return {"task": classify(context_of(state))}


@timed_node("act")
def _act(state: dict[str, Any], deps: AgentDeps) -> dict[str, Any]:
    ctx = context_of(state)
    task = state["task"]
    if task == "boundary":
        out = {"answer": BOUNDARY_REPLY, "refs": [], "findings": [Finding(
            severity="warn", category="security", title="Possible prompt-injection attempt in patient chat",
            detail="Categories: " + ", ".join((ctx.flags.get("injection") or {}).get("categories", [])) +
                   ". The message was not acted on and was not saved to memory.",
            evidence=[SourceRef(kind="rule", id="injection-screen", label="careloop.safety.injection")])],
            "approval": False}
    elif task == "medication-adherence-checkin":
        out = adherence_checkin(ctx)
    elif task == "post-discharge-followup":
        out = discharge_checkin(ctx)
    elif task == "report":
        out = handle_report(ctx)
    elif task == "reminder":
        out = save_reminder(ctx, deps.store)
    elif task == "care_plan":
        out = explain_care_plan(ctx)
    else:
        out = general_checkin(ctx)
    return {"outcome": {**out, "refs": [r.model_dump(mode="json") for r in out["refs"]],
                        "findings": [f.model_dump(mode="json") for f in out["findings"]]}}


@timed_node("compose")
def _compose(state: dict[str, Any], deps: AgentDeps) -> dict[str, Any]:
    ctx = context_of(state)
    out = state["outcome"]
    refs = [SourceRef.model_validate(r) for r in out["refs"]]
    findings = [Finding.model_validate(f) for f in out["findings"]]
    answer = out["answer"]
    if state["task"] not in ("boundary",):
        answer, _method = polish(deps, answer, task="Rewrite this message to a patient in warm, plain language at a "
                                 "6th-grade reading level. Do not add medical advice.", question=ctx.message)
    needs = bool(out.get("approval")) and ctx.audience == "patient"
    result = AgentResult(
        agent="care_coordinator", answer=answer, findings=findings,
        citations=dedupe_refs([*refs, *(e for f in findings for e in f.evidence)]),
        needs_approval=needs, approval_kind="patient_message" if needs else None,
        trace=trace_of(state, "care_coordinator"))
    return {"result": result.model_dump(mode="json")}


def build_graph():
    g = StateGraph(CoordinatorState)
    for name, fn in (("classify", _classify), ("act", _act), ("compose", _compose)):
        g.add_node(name, fn)
    g.add_edge(START, "classify")
    g.add_edge("classify", "act")
    g.add_edge("act", "compose")
    g.add_edge("compose", END)
    return g.compile()


def register(registry: AgentRegistry) -> None:
    registry.register_graph(
        "care_coordinator", build_graph(),
        "Patient-facing care coordination: medication check-ins, post-discharge follow-up, reminders, care-plan "
        "explanations, and reports of stopped or missed medicines, side effects or refill problems (sent to the "
        "care team as findings).",
        intents=("care_coordination", "checkin"),
        keywords=("remind", "reminder", "reminders", "refill", "refills", "pharmacy", "missed", "forgot", "skipped",
                  "side effect", "side effects", "stopped", "care plan", "check-in", "checkin", "ran out", "afford"),
        audiences=("patient",), in_brief=False, timeout_s=30, default_approval_kind="patient_message",
        metadata={"strong_keywords": ("remind me", "care plan", "side effect", "side effects", "stopped taking",
                                      "ran out", "run out", "missed a dose", "missed my", "forgot to take")},
        replace=True,
    )
