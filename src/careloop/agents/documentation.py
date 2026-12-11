"""Documentation agent: SOAP note, referral letter, prior-authorization draft and the weekly care summary.

Subgraph (LangGraph):

    plan -> [facts, med_screen] -> draft

* `plan`        which document: weekly summary (the `weekly-care-summary` playbook or "weekly summary"),
                prior authorization (+ the drug named), referral (+ the specialty named) or a SOAP note.
* `facts`       FHIR facts (latest vitals and key labs, active conditions and medications, care gaps), patient
                reports from memory and goal status, each kept with its source.
* `med_screen`  the medication-safety screen (interactions, renal dosing, Beers, duplicates), reused from
                `careloop.agents.med_safety`, so the document carries the same cited flags. Runs in parallel.
* `draft`       a deterministic, fully cited document; with an LLM key the prose may be polished (kept only if
                every citation marker and number survives). Letters and notes are drafts: they go to the
                clinician approval queue (`letter`). The weekly summary is clinician-facing and needs none.

Nothing is invented: sections without data say so ("No HbA1c on record"), and the plan section lists
care gaps and flags for the clinician to decide, never new orders.
"""
from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta
from typing import Any

from langgraph.graph import END, START, StateGraph

from careloop.agents.common import (
    BMI_CODES,
    DISCLAIMER,
    EGFR_CODES,
    HBA1C_CODES,
    AgentState,
    active_conditions,
    active_meds,
    cite_refs,
    context_of,
    dedupe_refs,
    latest_obs,
    med_ref,
    obs_ref,
    polish,
    sort_findings,
    tidy,
    timed_node,
    trace_of,
)
from careloop.agents.general import care_gaps
from careloop.agents.registry import AgentDeps, AgentRegistry
from careloop.clinical.drug_knowledge import knowledge_base
from careloop.models import AgentResult, Finding, SourceRef

VITALS = (("Systolic blood pressure", ("8480-6",)), ("Diastolic blood pressure", ("8462-4",)),
          ("Body weight", ("29463-7",)), ("BMI", BMI_CODES), ("Heart rate", ("8867-4",)))
LABS = (("HbA1c", HBA1C_CODES), ("eGFR", EGFR_CODES), ("Creatinine", ("2160-0", "38483-4")),
        ("LDL cholesterol", ("18262-6", "13457-7", "2089-1")), ("Potassium", ("2823-3", "6298-4")))
SPECIALTIES = {
    "nephrology": r"nephro|kidney|renal", "cardiology": r"cardio|heart", "endocrinology": r"endocrin|diabet",
    "podiatry": r"podiat|foot", "ophthalmology": r"ophthalm|eye|retin", "dietitian": r"dietit|nutrition",
    "oncology": r"oncolog|cancer", "pharmacy": r"pharmac",
}


def plan_document(message: str, playbook: dict[str, Any] | None) -> dict[str, Any]:
    msg = (message or "").lower()
    if (playbook or {}).get("name") == "weekly-care-summary" or re.search(r"weekly (?:care )?summary|week in review", msg):
        days = int(((playbook or {}).get("settings") or {}).get("lookback_days") or 7)
        return {"kind": "weekly_summary", "lookback_days": max(1, min(days, 90))}
    if re.search(r"prior[- ]?auth|pre[- ]?authori[sz]ation|\bPA request\b", msg, re.I):
        kb = knowledge_base()
        names = sorted({i for p in kb.pairs for g in (p.a, p.b) for i in g.ingredients}
                       | {i for d in kb.renal.drugs for i in d.ingredients}, key=len, reverse=True)
        drug = next((n for n in names if re.search(rf"\b{re.escape(n)}\b", msg)), None)
        if drug is None:
            m = re.search(r"\bfor ([a-z][a-z-]{3,})", msg)
            drug = m.group(1) if m else None
        return {"kind": "prior_auth", "drug": drug}
    if re.search(r"referr|refer to|letter", msg):
        spec = next((name for name, pat in SPECIALTIES.items() if re.search(pat, msg)), None)
        return {"kind": "referral", "specialty": spec}
    return {"kind": "soap"}


def _obs_lines(summary, groups) -> tuple[list[str], list[SourceRef]]:
    lines, refs = [], []
    for label, codes in groups:
        obs = latest_obs(summary, codes)
        if obs is None:
            continue
        ref = obs_ref(obs)
        refs.append(ref)
        lines.append(f"{ref.label or label} {cite_refs([ref])}")
    return lines, refs


def gather_facts(ctx) -> dict[str, Any]:
    s = ctx.summary
    vitals, vrefs = _obs_lines(s, VITALS)
    labs, lrefs = _obs_lines(s, LABS)
    conds = [c.source.model_copy(update={"label": tidy(c.display)}) for c in active_conditions(s)]
    meds = [med_ref(m) for m in active_meds(s)]
    gaps = care_gaps(s) if s else []
    reports = []
    for m in ctx.memories[:8]:
        text = str(m.get("text", "")).strip()
        if text:
            reports.append(SourceRef(kind="memory", id=str(m.get("id") or m.get("key")), label=text[:300]))
    goals = []
    for g in ctx.goals:
        last = next((h for h in reversed(g.history) if h.get("event") == "observation"), None)
        label = f"Goal: {g.title} (status {g.status})" + (f", latest {last.get('value')} on {str(last.get('date', ''))[:10]}"
                                                          if last else "")
        goals.append(SourceRef(kind="memory", id=f"goal:{g.id}", label=label))
    return {"vitals": vitals, "labs": labs, "obs_refs": [r.model_dump(mode="json") for r in vrefs + lrefs],
            "conditions": [r.model_dump(mode="json") for r in conds], "meds": [r.model_dump(mode="json") for r in meds],
            "gaps": [g.model_dump(mode="json") for g in gaps], "reports": [r.model_dump(mode="json") for r in reports],
            "goals": [r.model_dump(mode="json") for r in goals]}


def _bullet_refs(refs: list[SourceRef], empty: str) -> list[str]:
    return [f"- {r.label} {cite_refs([r])}" for r in refs] or [f"- {empty}"]


def _finding_line(f: Finding) -> str:
    return f"- {f.severity.upper()}: {f.title} {cite_refs(f.evidence)}"


def draft_document(ctx, plan: dict[str, Any], facts: dict[str, Any], med_findings: list[Finding]) -> tuple[str, list[SourceRef]]:
    conds = [SourceRef.model_validate(r) for r in facts["conditions"]]
    meds = [SourceRef.model_validate(r) for r in facts["meds"]]
    obs = [SourceRef.model_validate(r) for r in facts["obs_refs"]]
    reports = [SourceRef.model_validate(r) for r in facts["reports"]]
    goals = [SourceRef.model_validate(r) for r in facts["goals"]]
    gaps = [Finding.model_validate(g) for g in facts["gaps"]]
    flags = [f for f in sort_findings(med_findings) if f.severity in ("critical", "high", "warn") and f.evidence]
    s = ctx.summary
    who = f"{s.age}-year-old {s.sex or 'patient'}" if s and s.age is not None else "Patient"
    patient_ref = SourceRef(kind="fhir", id=f"Patient/{ctx.patient_id}", label=f"Patient age {s.age}, sex {s.sex}" if s else None)
    refs = [*conds, *meds, *obs, *reports, *goals, patient_ref, *(e for f in gaps + flags for e in f.evidence)]
    obs_lines = [f"- {line}" for line in facts["vitals"] + facts["labs"]] or ["- No recent vitals or labs on record."]
    flag_lines = [_finding_line(f) for f in flags] or ["- No medication-safety flags from the curated tables."]
    gap_lines = [f"- {g.title}: {g.detail}" for g in gaps] or ["- No overdue monitoring found."]
    kind = plan["kind"]

    if kind == "weekly_summary":
        since = (datetime.now(UTC) - timedelta(days=plan["lookback_days"])).date().isoformat()
        recent = [r for r in obs if (r.label or "")[-10:] >= since]
        lines = [f"**Weekly care summary** (last {plan['lookback_days']} days, since {since}) {cite_refs([patient_ref])}",
                 "**Goals**", *_bullet_refs(goals, "No active goals."),
                 "**New results**", *([f"- {r.label} {cite_refs([r])}" for r in recent] or ["- No new results this week."]),
                 "**What the patient told us**", *_bullet_refs(reports[:5], "Nothing new in memory."),
                 "**Medication flags**", *flag_lines,
                 "**Care gaps**", *gap_lines]
    elif kind == "prior_auth":
        drug = plan.get("drug") or "the requested medicine"
        lines = [f"**Prior authorization request (draft)**: {drug}",
                 f"Patient: {who} {cite_refs([patient_ref])}.",
                 "**Diagnoses on record**", *_bullet_refs(conds, "No active conditions on record."),
                 "**Current medications**", *_bullet_refs(meds, "No active medications on record."),
                 "**Supporting results**", *obs_lines,
                 "**Medication-safety screen**", *flag_lines,
                 "**To complete by the clinician**: clinical rationale, prior therapies tried and outcomes, requested "
                 "dose and duration, payer form fields."]
    elif kind == "referral":
        spec = plan.get("specialty") or "specialist"
        lines = [f"**Referral letter (draft)** to {spec}",
                 f"Dear colleague, I am referring this {who} {cite_refs([patient_ref])}.",
                 "**Active problems**", *_bullet_refs(conds, "No active conditions on record."),
                 "**Current medications**", *_bullet_refs(meds, "No active medications on record."),
                 "**Recent results**", *obs_lines,
                 "**Medication-safety flags**", *flag_lines,
                 "**Reason for referral and question**: to complete by the referring clinician."]
    else:
        lines = ["**SOAP note (draft)**",
                 "**S**: Patient-reported (memory):", *_bullet_refs(reports[:5], "No patient reports in memory."),
                 "**O**:", *obs_lines,
                 "**A**: Active problems:", *_bullet_refs(conds, "No active conditions on record."),
                 "Medication-safety flags:", *flag_lines,
                 "**P**: Items for the clinician to address:", *gap_lines,
                 "- Plan: to complete by the clinician."]
    lines.append(f"_Draft generated from the record; every line cites its source. {DISCLAIMER}_")
    return "\n".join(lines), dedupe_refs(refs)


# ----------------------------------------------------------------------------- subgraph
class DocState(AgentState, total=False):
    plan: dict[str, Any]
    facts: dict[str, Any]
    med_findings: list[dict[str, Any]]


@timed_node("plan")
def _plan(state: dict[str, Any], deps: AgentDeps) -> dict[str, Any]:
    ctx = context_of(state)
    return {"plan": plan_document(ctx.message, ctx.playbook)}


@timed_node("facts")
def _facts(state: dict[str, Any], deps: AgentDeps) -> dict[str, Any]:
    return {"facts": gather_facts(context_of(state))}


@timed_node("med_screen")
def _med_screen(state: dict[str, Any], deps: AgentDeps) -> dict[str, Any]:
    from careloop.agents.med_safety import screen_medications

    ctx = context_of(state)
    if ctx.summary is None:
        return {"med_findings": []}
    report = screen_medications(ctx.summary, "", deps, knowledge_base())
    return {"med_findings": [f.model_dump(mode="json") for f in report.findings]}


@timed_node("draft")
def _draft(state: dict[str, Any], deps: AgentDeps) -> dict[str, Any]:
    ctx = context_of(state)
    plan = state["plan"]
    med_findings = [Finding.model_validate(f) for f in state.get("med_findings") or []]
    if ctx.summary is None:
        answer = "Cannot draft the document: the patient record is unavailable right now."
        result = AgentResult(agent="documentation", answer=answer, findings=[Finding(
            severity="warn", category="runtime", title="Record unavailable", detail="The FHIR summary could not be loaded.")],
            trace=trace_of(state, "documentation"))
        return {"result": result.model_dump(mode="json")}
    text, refs = draft_document(ctx, plan, state["facts"], med_findings)
    text, method = polish(deps, text, task="Tidy this clinical document for a clinician reader without changing facts.")
    gaps = [Finding.model_validate(g) for g in state["facts"]["gaps"]]
    is_letter = plan["kind"] != "weekly_summary"
    findings = [Finding(severity="info", category="documentation", title=f"Draft {plan['kind'].replace('_', ' ')}",
                        detail=f"Generated {method}; {len(refs)} sources cited.", evidence=refs[:1]), *gaps]
    result = AgentResult(
        agent="documentation", answer=text, findings=findings, citations=dedupe_refs([*refs, *(e for f in gaps for e in f.evidence)]),
        needs_approval=is_letter, approval_kind="letter" if is_letter else None, trace=trace_of(state, "documentation"))
    return {"result": result.model_dump(mode="json")}


def build_graph():
    g = StateGraph(DocState)
    for name, fn in (("plan", _plan), ("facts", _facts), ("med_screen", _med_screen), ("draft", _draft)):
        g.add_node(name, fn)
    g.add_edge(START, "plan")
    g.add_edge("plan", "facts")
    g.add_edge("plan", "med_screen")
    g.add_edge(["facts", "med_screen"], "draft")
    g.add_edge("draft", END)
    return g.compile()


def register(registry: AgentRegistry) -> None:
    registry.register_graph(
        "documentation", build_graph(),
        "Clinical documentation drafts grounded in the record: SOAP note, referral letter, prior-authorization request "
        "and the weekly care summary; every line cited, letters go to approval.",
        intents=("documentation", "note", "letter", "weekly_summary"),
        keywords=("soap", "note", "letter", "referral", "refer", "prior auth", "authorization", "summary", "summarise",
                  "summarize", "document", "draft"),
        audiences=("clinician",), in_brief=False, timeout_s=45, default_approval_kind="letter",
        metadata={"strong_keywords": ("soap note", "referral letter", "prior auth", "prior authorization",
                                      "weekly summary", "care summary", "write a note", "draft a letter", "draft a note")},
        replace=True,
    )
