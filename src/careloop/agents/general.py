"""Built-in `general` agent: grounded answers about the patient's own record, goals and care gaps.

It is the router's fallback and takes part in the pre-visit brief (care gaps + goal status). All
content comes from the FHIR summary / goals / memory with inline citations; the LLM (when
online) only rephrases a deterministic fact sheet and must keep its markers. Patient-facing
replies that carry clinical content are marked `needs_approval`.
"""
from __future__ import annotations

import re
from datetime import UTC, date, datetime

from pydantic import BaseModel

from careloop.agents.registry import AgentContext, AgentDeps, AgentRegistry, AgentSpec
from careloop.models import AgentResult, Finding, PatientSummary, SourceRef
from careloop.safety.output_guard import cite, extract_markers

_TOPICS: dict[str, re.Pattern[str]] = {
    "medications": re.compile(r"\b(?:medication|medications|medicine|medicines|meds|pills?|tablets?|prescri\w*|drugs?)\b", re.I),
    "results": re.compile(r"\b(?:labs?|results?|a1c|hba1c|blood pressure|bp|cholesterol|ldl|egfr|kidney|readings?|weight|bmi|glucose|sugar)\b", re.I),
    "conditions": re.compile(r"\b(?:conditions?|diagnos\w*|problems?|history|illness\w*)\b", re.I),
    "goals": re.compile(r"\b(?:goals?|targets?|progress|care plan)\b", re.I),
    "allergies": re.compile(r"\ballerg\w*", re.I),
    "visits": re.compile(r"\b(?:visits?|appointments?|encounters?|admission|discharge\w*)\b", re.I),
    "memory": re.compile(r"\b(?:remember|preferences?|prefer|told you)\b", re.I),
}

# (condition keywords, LOINC codes, label, max age in days): recommended monitoring intervals.
_CARE_GAPS: list[tuple[tuple[str, ...], tuple[str, ...], str, int]] = [
    (("diabetes",), ("4548-4", "17856-6", "41995-2"), "HbA1c", 183),
    (("hypertension",), ("8480-6", "85354-9"), "blood pressure", 92),
    (("chronic kidney", "ckd", "kidney disease"), ("33914-3", "62238-1", "98979-8", "48642-3"), "eGFR", 365),
    (("hyperlipidemia", "hypercholesterolemia"), ("18262-6", "13457-7", "2089-1"), "LDL cholesterol", 365),
]

_SEVERITY_RANK = {"critical": 0, "high": 1, "warn": 2, "info": 3}


class _Rephrased(BaseModel):
    answer: str


def _fmt_value(value, unit) -> str:
    if value is None:
        return "no value"
    if isinstance(value, float):
        value = f"{value:g}"
    return f"{value} {unit}".strip() if unit else str(value)


def _latest_by_code(summary: PatientSummary):
    latest = {}
    for obs in summary.observations:
        if obs.value is None:
            continue
        cur = latest.get(obs.code)
        if cur is None or (obs.date or "") > (cur.date or ""):
            latest[obs.code] = obs
    return sorted(latest.values(), key=lambda o: o.date or "", reverse=True)


def care_gaps(summary: PatientSummary, today: date | None = None) -> list[Finding]:
    """Monitoring overdue for an active chronic condition (e.g. no HbA1c in 6 months for diabetes)."""
    today = today or datetime.now(UTC).date()
    findings: list[Finding] = []
    active = [c for c in summary.conditions if (c.status or "active").lower() in {"active", "recurrence", "relapse"}]
    for keywords, codes, label, max_days in _CARE_GAPS:
        cond = next((c for c in active if any(k in c.display.lower() for k in keywords)), None)
        if cond is None:
            continue
        dated = [o for o in summary.observations if o.code in codes and o.date]
        last = max(dated, key=lambda o: o.date, default=None)
        if last is not None:
            try:
                age = (today - date.fromisoformat(last.date[:10])).days
            except ValueError:
                age = None
            if age is not None and age <= max_days:
                continue
            detail = f"Last {label} was {_fmt_value(last.value, last.unit)} on {last.date[:10]} {cite(last.source)}, more than {max_days} days ago."
            evidence = [cond.source, last.source]
        else:
            detail = f"No {label} on record for {cond.display} {cite(cond.source)}."
            evidence = [cond.source]
        findings.append(Finding(
            severity="warn", title=f"Care gap: {label} monitoring", detail=detail, evidence=evidence,
            recommendation=f"Consider ordering {label}.", category="care_gap",
        ))
    return findings


def _fact_sheet(ctx: AgentContext, topics: list[str]) -> tuple[list[str], list[SourceRef]]:
    s = ctx.summary
    lines: list[str] = []
    refs: list[SourceRef] = []

    def add(line: str, ref: SourceRef | None) -> None:
        lines.append(f"- {line} {cite(ref)}" if ref else f"- {line}")
        if ref:
            refs.append(ref)

    if s is not None and "medications" in topics:
        meds = [m for m in s.medications if m.status in {"active", "on-hold", "intended"}]
        lines.append("Current medications:" if meds else "No active medications on record.")
        for m in meds[:25]:
            add(" ".join(p for p in (m.name, m.dose, m.frequency) if p), m.source)
    if s is not None and "results" in topics:
        obs = _latest_by_code(s)[:12]
        lines.append("Most recent results:" if obs else "No results on record.")
        for o in obs:
            add(f"{o.display}: {_fmt_value(o.value, o.unit)} ({(o.date or 'undated')[:10]})", o.source)
    if s is not None and "conditions" in topics:
        conds = [c for c in s.conditions if (c.status or "active").lower() == "active"]
        lines.append("Active conditions:" if conds else "No active conditions on record.")
        for c in conds[:20]:
            add(c.display, c.source)
    if s is not None and "allergies" in topics:
        lines.append("Allergies:" if s.allergies else "No allergies on record.")
        for a in s.allergies:
            add(a.display, a.source)
    if s is not None and "visits" in topics:
        visits = sorted(s.encounters, key=lambda e: e.onset or "", reverse=True)[:5]
        lines.append("Recent visits:" if visits else "No visits on record.")
        for e in visits:
            add(f"{e.display} ({(e.onset or 'undated')[:10]})", e.source)
    if "goals" in topics:
        goals = [g for g in ctx.goals if g.status != "dropped"]
        lines.append("Care-plan goals:" if goals else "No care-plan goals have been set yet.")
        for g in goals:
            last = next((h for h in reversed(g.history) if h.get("event") == "observation"), None)
            ref = SourceRef.model_validate(last["source"]) if last and last.get("source") else None
            latest = f", latest {last['value']:g}{(' ' + last['unit']) if last.get('unit') else ''}" if last else ""
            add(f"{g.title}: {g.status}{latest}", ref)
    if "memory" in topics:
        mems = ctx.memories[:6]
        lines.append("What you've told us before:" if mems else "Nothing saved yet.")
        for m in mems:
            lines.append(f"- {m.get('text')}")
    return lines, refs


def _detect_topics(message: str) -> list[str]:
    return [name for name, pattern in _TOPICS.items() if pattern.search(message or "")]


def run_general(ctx: AgentContext, deps: AgentDeps) -> AgentResult:
    if ctx.intent == "brief":
        return _brief(ctx)
    topics = _detect_topics(ctx.message)
    if not topics:
        answer = (
            "I'm the CareLoop assistant. I can look things up in your health record, help you keep track of your "
            "care plan, and pass questions to your care team."
            if ctx.audience == "patient" else
            "No specific topic detected. Ask about the record (meds, results, problems, visits), goals or memory, "
            "or request a pre-visit brief."
        )
        return AgentResult(agent="general", answer=answer)
    if ctx.summary is None and any(t not in {"goals", "memory"} for t in topics):
        return AgentResult(agent="general", answer="The clinical record is not available right now; please try again shortly.",
                           findings=[Finding(severity="warn", title="Record unavailable", detail="Patient summary could not be loaded.")])

    lines, refs = _fact_sheet(ctx, topics)
    deterministic = "\n".join(lines)
    answer = deterministic
    if deps.llm is not None and not getattr(deps.llm, "offline", True):
        system = (
            "Rewrite the fact sheet as a short, warm, plain-language answer to the question. Keep every bracketed "
            "citation marker exactly as written next to the fact it supports. Do not add facts, numbers, advice, "
            "diagnoses or medication instructions."
        )
        rephrased = deps.llm.structured(system, f"Question: {ctx.message}\n\nFact sheet:\n{deterministic}", _Rephrased,
                                        lambda: _Rephrased(answer=deterministic), effort="low")
        # keep the rewrite only if it preserved every citation marker
        if set(extract_markers(rephrased.answer)) >= set(extract_markers(deterministic)):
            answer = rephrased.answer
    clinical = bool(refs)
    return AgentResult(
        agent="general", answer=answer, citations=_dedupe(refs),
        needs_approval=ctx.audience == "patient" and clinical,
        approval_kind="patient_message" if ctx.audience == "patient" and clinical else None,
    )


def _brief(ctx: AgentContext) -> AgentResult:
    findings: list[Finding] = []
    refs: list[SourceRef] = []
    if ctx.summary is not None:
        findings.extend(care_gaps(ctx.summary))
    for g in ctx.goals:
        if g.status == "blocked":
            findings.append(Finding(severity="warn", title=f"Goal blocked: {g.title}", detail=f"Due {g.due}, target not met.",
                                    category="goal"))
    lines, refs = _fact_sheet(ctx, ["goals"])
    parts = ["Care gaps:"] + ([f"- {f.title}: {f.detail}" for f in findings if f.category == "care_gap"] or ["- None detected."])
    parts += lines
    for f in findings:
        refs.extend(f.evidence)
    findings.sort(key=lambda f: _SEVERITY_RANK[f.severity])
    return AgentResult(agent="general", answer="\n".join(parts), findings=findings, citations=_dedupe(refs))


def _dedupe(refs: list[SourceRef]) -> list[SourceRef]:
    seen, out = set(), []
    for r in refs:
        if (r.kind, r.id) not in seen:
            seen.add((r.kind, r.id))
            out.append(r)
    return out


def register(registry: AgentRegistry) -> None:
    registry.register(AgentSpec(
        name="general",
        description="Grounded answers from the patient's own record, goals and memory; care gaps for the pre-visit brief.",
        runner=run_general,
        intents=("general", "record", "brief"),
        keywords=("medication", "medications", "results", "lab", "goal", "allergy", "appointment", "condition"),
        audiences=("patient", "clinician"),
        in_brief=True,
        timeout_s=20,
    ), replace=True)
