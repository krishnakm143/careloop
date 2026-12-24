"""Medication-safety agent: reconciliation and screening of the active medication list.

Subgraph (LangGraph):

    reconcile --+--> interactions --+
                +--> renal ---------+--> compose
                +--> geriatric -----+
                +--> reconciliation +

* `reconcile`      active FHIR MedicationRequests + drugs the clinician proposes in the message
                   ("what if I add ibuprofen?"); RxNorm normalisation when the tool answers (brand names,
                   ATC classes), lexical matching on the display names otherwise (offline / replay).
* `interactions`   curated, cited interaction pairs (openFDA label quotes + PubMed).
* `renal`          renal-dosing thresholds against the latest eGFR Observation; a missing or stale eGFR
                   is itself a finding when a renally dosed drug is on the list.
* `geriatric`      AGS Beers 2023 subset for age >= 65.
* `reconciliation` duplicate therapy (same ingredient in two active orders, or two drugs of one vetted
                   class) and documented allergies that match an active drug.
* `compose`        ranked findings; one cited line per finding; patient-facing text needs approval.

The four screening branches run in parallel. Every finding carries evidence: knowledge-table citations
(openFDA set id + section + verbatim quote, or PMID) plus the patient's FHIR resources.
"""
from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Annotated, Any

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from careloop.agents.common import (
    DISCLAIMER,
    EGFR_CODES,
    AgentState,
    active_meds,
    age_in_days,
    all_refs,
    cite_refs,
    context_of,
    dedupe_refs,
    fmt_value,
    latest_obs,
    obs_ref,
    polish,
    sort_findings,
    tidy,
    timed_node,
    trace_of,
    try_tool,
)
from careloop.agents.registry import AgentDeps, AgentRegistry
from careloop.clinical.drug_knowledge import KnowledgeBase, MedRef, knowledge_base
from careloop.models import AgentResult, Finding, PatientSummary, SourceRef

STALE_EGFR_DAYS = 365
# Therapeutic classes for duplicate-therapy screening: drug groups from the curated knowledge tables whose
# combination is rarely intended. Antiplatelets are deliberately excluded (dual antiplatelet therapy is common).
DUPLICATE_CLASS_GROUPS = (
    "beta-blockers", "ACE inhibitors", "angiotensin receptor blockers", "NSAIDs", "SSRIs / SNRIs", "opioids",
    "thiazide diuretics", "direct oral anticoagulants", "benzodiazepines (and other CNS depressants)",
)
STATINS = ("atorvastatin", "simvastatin", "rosuvastatin", "pravastatin", "lovastatin", "pitavastatin", "fluvastatin")
_SALTS = {"hydrochloride", "hcl", "succinate", "tartrate", "sodium", "potassium", "calcium", "besylate", "maleate",
          "bitartrate", "sulfate", "mesylate", "fumarate", "hyclate", "monohydrate", "dihydrate", "acetate"}
_LEADING = re.compile(r"^\s*(?:\d+\s*hr\s+|nda\d+\s+|\d+(?:\.\d+)?\s*(?:ml|mg|mcg)\s+)+", re.I)
_BRAND = re.compile(r"\[[^\]]*\]")
_TRIGGER = re.compile(
    r"\b(?:add|adding|start|starting|prescrib\w*|initiat\w*|begin|combin\w*|with|plus|and|takes?|taking|about)\s+"
    r"(?:a |an |the |some )?(?P<drug>[A-Za-z][A-Za-z-]{3,30})\b", re.I)
_NOT_DRUGS = {
    "the", "this", "that", "their", "these", "those", "them", "his", "her", "patient", "patients", "current", "other",
    "medication", "medications", "medicine", "medicines", "meds", "drug", "drugs", "therapy", "treatment", "dose",
    "doses", "dosing", "something", "anything", "food", "foods", "alcohol", "grapefruit", "renal", "kidney", "function",
    "interaction", "interactions", "safety", "review", "check", "list", "regimen", "existing", "today", "daily",
    "high", "low", "labs", "egfr", "what", "would", "could", "should", "will", "into", "from", "also",
    "more", "less", "beers", "criteria", "allergies", "allergy", "everything", "issues", "problems", "risks", "risk",
}


class MedSafetyState(AgentState, total=False):
    refs: list[dict[str, Any]]
    proposed: list[str]
    unrecognised: list[str]
    method: str
    findings: Annotated[list[dict[str, Any]], lambda a, b: (a or []) + (b or [])]


class MedSafetyReport(BaseModel):
    findings: list[Finding] = Field(default_factory=list)
    screened: int = 0
    proposed: list[str] = Field(default_factory=list)
    unrecognised: list[str] = Field(default_factory=list)
    method: str = "lexical"
    notes: list[str] = Field(default_factory=list)


# ----------------------------------------------------------------------------- vocabulary
def _vocabulary(kb: KnowledgeBase) -> dict[str, list[str]]:
    """ingredient -> group labels it belongs to (interaction groups, renal and Beers entries, statins)."""
    vocab: dict[str, list[str]] = {}
    for pair in kb.pairs:
        for group in (pair.a, pair.b):
            for ing in group.ingredients:
                labels = vocab.setdefault(ing, [])
                if group.label not in labels:
                    labels.append(group.label)
    for entry in kb.renal.drugs:
        for ing in entry.ingredients:
            vocab.setdefault(ing.lower(), [])
    for entry in kb.beers.entries:
        for ing in entry.ingredients:
            vocab.setdefault(ing.lower(), [])
    for ing in STATINS:
        vocab.setdefault(ing, []).append("statins")
    return vocab


def _word(term: str) -> re.Pattern[str]:
    return re.compile(rf"(?<![a-z]){re.escape(term)}(?![a-z])", re.I)


def ingredient_keys(name: str, vocab: Iterable[str] = (), normalised: Iterable[str] = ()) -> set[str]:
    """Base ingredient names of a medication display string ('24 HR metoprolol succinate 100 MG ...' -> {'metoprolol'})."""
    keys = {n.lower() for n in normalised}
    text = _BRAND.sub(" ", name or "").lower()
    for part in re.split(r"\s/\s", text):
        part = _LEADING.sub("", part)
        m = re.match(r"\s*([a-z][a-z ,-]*?)\s+\d", part + " 0")
        if not m:
            continue
        words = [w for w in re.split(r"[\s,]+", m.group(1)) if w]
        if len(words) > 1:
            words = [words[0]] + [w for w in words[1:] if w not in _SALTS]
        base = " ".join(words).strip()
        if base:
            keys.add(base)
    keys |= {v for v in vocab if _word(v).search(text)}
    return keys


def _drug_mentions(message: str, vocab: dict[str, list[str]]) -> list[str]:
    found = [v for v in sorted(vocab, key=len, reverse=True) if _word(v).search(message or "")]
    out: list[str] = []
    for v in found:  # keep "insulin glargine" but not also "insulin"
        if not any(v != o and v in o for o in found):
            out.append(v)
    return out


def _candidate_unknowns(message: str, known: set[str]) -> list[str]:
    out: list[str] = []
    for m in _TRIGGER.finditer(message or ""):
        word = m.group("drug").lower()
        if word in _NOT_DRUGS or word in known or any(word in k or k in word for k in known):
            continue
        if word not in out:
            out.append(word)
    return out[:5]


# ----------------------------------------------------------------------------- core screening (pure)
def _local_or_tool(deps: AgentDeps, method: str, local, *args) -> tuple[list[Any], str | None]:
    out, err = try_tool(deps.tools, method, *args, normalize=False)
    if out is None:
        return local(*args), err
    return out, None


# Guards against corrupted or hostile records: the screens compare orders pairwise (O(n^2)), so a list of hundreds of
# orders would otherwise yield hundreds of thousands of findings and stall the clinician's screen.
MAX_ORDERS_COMPARED = 120
MAX_DUPLICATE_FINDINGS = 40


def reconcile(summary: PatientSummary | None, message: str, deps: AgentDeps, kb: KnowledgeBase | None = None) -> dict[str, Any]:
    kb = kb or knowledge_base()
    vocab = _vocabulary(kb)
    meds = active_meds(summary)[:MAX_ORDERS_COMPARED]  # every screen works on this capped list (see guards below)
    refs: list[MedRef] = []
    normalised = 0
    breaker = False
    for med in meds:
        ref = MedRef.coerce(med)
        if not breaker and deps.tools is not None and hasattr(deps.tools, "normalize_drug"):
            concept, err = try_tool(deps.tools, "normalize_drug", med.name, med.rxcui)
            if concept is not None and getattr(concept, "found", False):
                ref = ref.model_copy(update={"ingredients": concept.ingredient_names, "atc": concept.atc_codes,
                                             "rxcui": ref.rxcui or concept.rxcui})
                normalised += 1
            elif err is not None:
                breaker = True  # RxNorm unreachable (offline / no fixture): lexical matching for the rest
        refs.append(ref)
    current = set().union(*(ingredient_keys(r.name, vocab, r.ingredients) for r in refs)) if refs else set()
    proposed = [d for d in _drug_mentions(message, vocab) if d not in current and not any(d in c for c in current)]
    unrecognised: list[str] = []
    for word in _candidate_unknowns(message, current | set(proposed) | set(vocab)):
        concept, _err = try_tool(deps.tools, "normalize_drug", word)
        if concept is not None and getattr(concept, "found", False) and concept.ingredient_names:
            proposed.append(concept.ingredient_names[0])
        else:
            unrecognised.append(word)
    for d in proposed:
        refs.append(MedRef(name=d, ingredients=[d]))
    method = "rxnorm" if normalised and normalised == len(meds) else "rxnorm+lexical" if normalised else "lexical"
    return {"refs": [r.model_dump(mode="json") for r in refs], "proposed": proposed, "unrecognised": unrecognised,
            "method": method}


def screen_interactions(refs: list[MedRef], proposed: list[str], deps: AgentDeps, kb: KnowledgeBase) -> list[Finding]:
    hits, _ = _local_or_tool(deps, "interactions", kb.find_interactions, refs)
    return [_mark_proposed(h.to_finding(), h.med_a in proposed or h.med_b in proposed) for h in hits]


def _mark_proposed(f: Finding, proposed: bool) -> Finding:
    if proposed:
        f.title = f"If added: {f.title}"
        f.category = f"{f.category}_proposed"
    return f


def screen_renal(summary: PatientSummary | None, refs: list[MedRef], deps: AgentDeps, kb: KnowledgeBase,
                 proposed: list[str] = ()) -> list[Finding]:
    obs = latest_obs(summary, EGFR_CODES)
    renal_meds: list[tuple[MedRef, Any]] = []
    for ref in refs:
        entry = next((e for e in kb.renal.drugs if any(i in ref.ingredients or _word(i).search(ref.name)
                                                         for i in e.ingredients)), None)
        if entry is not None:
            renal_meds.append((ref, entry))
    if obs is None:
        if not renal_meds:
            return []
        cites = [c for ref, entry in renal_meds for c in (ref.source, entry.citations[0].source_ref())]
        return [Finding(
            severity="warn", title="Renal dosing not checked: no eGFR on record",
            detail=f"Renally dosed medication(s) are active ({', '.join(e.drug for _, e in renal_meds)}) "
                   "but no eGFR Observation is on record.",
            evidence=dedupe_refs(cites), category="monitoring",
            recommendation="Order creatinine/eGFR before relying on the current doses.",
        )]
    egfr = float(obs.value)  # latest_obs guarantees a numeric value
    hits, _ = _local_or_tool(deps, "renal_flags", kb.renal_flags, egfr, refs)
    findings = [_mark_proposed(h.to_finding(egfr_source=obs_ref(obs)), h.med in proposed) for h in hits]
    stale = age_in_days(obs.date)
    if stale is not None and stale > STALE_EGFR_DAYS and renal_meds:
        findings.append(Finding(
            severity="warn" if hits else "info", title="Latest eGFR is more than a year old",
            detail=f"eGFR {fmt_value(obs.value, obs.unit)} on {(obs.date or '')[:10]}; renal dosing was checked against this value.",
            evidence=[obs_ref(obs), *[m.source for m, _ in renal_meds if m.source]], category="monitoring",
            recommendation="Repeat creatinine/eGFR to confirm current kidney function.",
        ))
    return findings


def screen_geriatric(summary: PatientSummary | None, refs: list[MedRef], deps: AgentDeps, kb: KnowledgeBase,
                     proposed: list[str] = ()) -> list[Finding]:
    age = summary.age if summary else None
    if age is None:
        return []
    hits, _ = _local_or_tool(deps, "beers_flags", kb.beers_flags, age, refs)
    return [_mark_proposed(h.to_finding(), h.med in proposed) for h in hits]


def screen_reconciliation(summary: PatientSummary | None, refs: list[MedRef], kb: KnowledgeBase) -> list[Finding]:
    vocab = _vocabulary(kb)
    keyed = [(r, ingredient_keys(r.name, vocab, r.ingredients)) for r in refs]
    findings: list[Finding] = []
    guard: list[Finding] = []
    total_orders = len(active_meds(summary))
    if total_orders > MAX_ORDERS_COMPARED:
        guard.append(Finding(
            severity="warn", title=f"Implausibly long medication list: {total_orders} orders",
            detail=(f"Only the first {MAX_ORDERS_COMPARED} orders were screened. A list this long usually means duplicated or "
                    "corrupted orders in the record."),
            evidence=[r.source for r in refs[:3] if r.source], category="duplicate",
            recommendation="Review and clean up the medication list in the source record before relying on this screen."))
    seen: set[tuple[str, ...]] = set()
    for i, (a, ka) in enumerate(keyed):
        for b, kb_ in keyed[i + 1:]:
            if a.source and b.source and a.source.id == b.source.id:
                continue
            ids = sorted(r.source.id if r.source else f"proposed:{r.name}" for r in (a, b))
            added = "" if (a.source and b.source) else "If added: "
            shared = sorted(ka & kb_)
            if shared and not added:
                key = ("dup", shared[0], *ids)
                if key not in seen:
                    seen.add(key)
                    findings.append(Finding(
                        severity="warn", title=f"Possible duplicate therapy: {shared[0]} in two active orders",
                        detail=f"{a.name} and {b.name} are both active.", evidence=[a.source, b.source],
                        recommendation="Reconcile: confirm which order is current and discontinue the superseded one.",
                        category="duplicate"))
            for group in [*DUPLICATE_CLASS_GROUPS, "statins"]:
                ga = {k for k in ka if group in vocab.get(k, [])}
                gb = {k for k in kb_ if group in vocab.get(k, [])}
                if ga and gb and not (ga & gb):
                    key = ("class", group, *ids)
                    if key in seen:
                        continue
                    seen.add(key)
                    members = sorted(i for i, labels in vocab.items() if group in labels)
                    rule = SourceRef(kind="rule", id=f"therapeutic-class:{group}",
                                     label=f"CareLoop knowledge tables, drug group '{group}': {', '.join(members[:12])}")
                    findings.append(Finding(
                        severity="warn", title=f"{added}Possible therapeutic duplication: two {group}",
                        detail=f"{a.name} and {b.name} belong to the same class ({group}).",
                        evidence=dedupe_refs([rule, a.source, b.source]), category="duplicate",
                        recommendation="Confirm both are intended; otherwise stop one."))
    dups = [f for f in findings if f.category == "duplicate"]
    if len(dups) > MAX_DUPLICATE_FINDINGS:
        drop = {id(f) for f in dups[MAX_DUPLICATE_FINDINGS:]}
        findings = [f for f in findings if id(f) not in drop]
        guard.append(Finding(
            severity="info", title=f"{len(dups) - MAX_DUPLICATE_FINDINGS} further duplicate-therapy findings not shown",
            detail="The same drugs appear in many orders; only the first duplicate findings are listed.",
            evidence=[d for f in dups[:1] for d in f.evidence], category="duplicate",
            recommendation="Reconcile the repeated orders in the source record."))
    allergies = summary.allergies if summary else []
    for allergy in allergies:
        substance = tidy(re.sub(r"\(criticality:[^)]*\)", "", allergy.display)).lower()
        if not substance or "disposition" in substance:
            continue
        for ref, keys in keyed:
            if ref.source is None:
                continue
            if any(_word(k).search(substance) or _word(substance).search(k) for k in keys if len(k) >= 4):
                findings.append(Finding(
                    severity="high", title=f"Allergy conflict: {tidy(allergy.display)} vs {ref.name}",
                    detail=f"A documented allergy ({tidy(allergy.display)}) matches an active medication.",
                    evidence=[allergy.source, ref.source], category="allergy",
                    recommendation="Verify the allergy and the order; consider an alternative agent."))
    return findings + guard


def screen_medications(summary: PatientSummary | None, message: str = "", deps: AgentDeps | None = None,
                       kb: KnowledgeBase | None = None) -> MedSafetyReport:
    """Run the whole screen synchronously (used by the documentation agent and the evals)."""
    deps = deps or AgentDeps()
    kb = kb or knowledge_base()
    rec = reconcile(summary, message, deps, kb)
    refs = [MedRef.model_validate(r) for r in rec["refs"]]
    findings = [
        *screen_interactions(refs, rec["proposed"], deps, kb), *screen_renal(summary, refs, deps, kb, rec["proposed"]),
        *screen_geriatric(summary, refs, deps, kb, rec["proposed"]), *screen_reconciliation(summary, refs, kb),
        *_unrecognised_findings(rec["unrecognised"]),
    ]
    return MedSafetyReport(findings=sort_findings(findings), screened=len(active_meds(summary)), proposed=rec["proposed"],
                           unrecognised=rec["unrecognised"], method=rec["method"])


def _unrecognised_findings(words: list[str]) -> list[Finding]:
    return [Finding(severity="info", title=f"Not screened: '{w}' was not recognised as a drug",
                    detail="It matched no RxNorm concept (or RxNorm was unreachable) and no knowledge-table ingredient.",
                    evidence=[SourceRef(kind="rule", id="unrecognised-drug", label="Drug name not resolved")],
                    recommendation="Check the spelling or use the generic name.", category="unrecognised")
            for w in words]


def _coverage_ref(kb: KnowledgeBase, screened: int, method: str) -> SourceRef:
    return SourceRef(kind="rule", id="careloop-knowledge-tables", label=(
        f"CareLoop curated knowledge tables: {len(kb.pairs)} interaction pairs, {len(kb.renal.drugs)} renal-dosing drugs, "
        f"{len(kb.beers.entries)} Beers 2023 entries; {screened} active medications screened ({method} matching)."))


def compose_answer(report: MedSafetyReport, audience: str, kb: KnowledgeBase) -> tuple[str, list[SourceRef]]:
    cov = _coverage_ref(kb, report.screened, report.method)
    findings = [f for f in report.findings]
    if audience == "patient":
        if not report.screened and not report.proposed:
            return "I couldn't find any active medicines on your record to check. Your care team can help with this.", []
        if not findings:
            return (f"I checked the medicines on your record against our drug-safety references and found nothing that "
                    f"needs attention right now {cite_refs([cov])}. Your care team reviews your medicines at every visit."), [cov]
        lines = ["I checked the medicines on your record against our drug-safety references. "
                 "These points are for your care team to review with you:"]
        for f in findings[:6]:
            lines.append(f"- {f.title} {cite_refs(f.evidence[:3])}")
        lines.append("Your care team will look at this and contact you before anything changes.")
        return "\n".join(lines), all_refs(findings, [cov])
    head = (f"Medication safety review: {report.screened} active medication(s) screened "
            f"({report.method} matching) {cite_refs([cov])}.")
    if report.proposed:
        head += f" Proposed additions screened: {', '.join(report.proposed)}."
    lines = [head]
    if not findings:
        lines.append(f"No interaction, renal, Beers, duplicate-therapy or allergy flags in the curated tables {cite_refs([cov])}.")
    else:
        counts = {s: sum(1 for f in findings if f.severity == s) for s in ("critical", "high", "warn", "info")}
        lines.append("Flags by severity: " + ", ".join(f"{n} {s}" for s, n in counts.items() if n) + ".")
        for f in findings:
            lines.append(f"- **{f.severity.upper()}** {f.title} {cite_refs(f.evidence[:4])}")
    lines.append(f"_{DISCLAIMER}_")
    return "\n".join(lines), all_refs(findings, [cov])


# ----------------------------------------------------------------------------- subgraph
@timed_node("reconcile")
def _reconcile(state: dict[str, Any], deps: AgentDeps) -> dict[str, Any]:
    ctx = context_of(state)
    return reconcile(ctx.summary, ctx.message, deps)


def _refs(state: dict[str, Any]) -> list[MedRef]:
    return [MedRef.model_validate(r) for r in state.get("refs") or []]


def _dump(findings: list[Finding]) -> list[dict[str, Any]]:
    return [f.model_dump(mode="json") for f in findings]


@timed_node("interactions")
def _interactions(state: dict[str, Any], deps: AgentDeps) -> dict[str, Any]:
    return {"findings": _dump(screen_interactions(_refs(state), state.get("proposed") or [], deps, knowledge_base()))}


@timed_node("renal")
def _renal(state: dict[str, Any], deps: AgentDeps) -> dict[str, Any]:
    return {"findings": _dump(screen_renal(context_of(state).summary, _refs(state), deps, knowledge_base(),
                                           state.get("proposed") or []))}


@timed_node("geriatric")
def _geriatric(state: dict[str, Any], deps: AgentDeps) -> dict[str, Any]:
    return {"findings": _dump(screen_geriatric(context_of(state).summary, _refs(state), deps, knowledge_base(),
                                               state.get("proposed") or []))}


@timed_node("reconciliation")
def _reconciliation(state: dict[str, Any], deps: AgentDeps) -> dict[str, Any]:
    return {"findings": _dump(screen_reconciliation(context_of(state).summary, _refs(state), knowledge_base())
                              + _unrecognised_findings(state.get("unrecognised") or []))}


@timed_node("compose")
def _compose(state: dict[str, Any], deps: AgentDeps) -> dict[str, Any]:
    ctx = context_of(state)
    kb = knowledge_base()
    if ctx.summary is None:
        result = AgentResult(agent="med_safety", answer="The medication list is not available right now; no screening was done.",
                             findings=[Finding(severity="warn", title="Record unavailable", category="runtime",
                                               detail="Patient summary could not be loaded, so medications were not screened.")])
        return {"result": result.model_dump(mode="json")}
    report = MedSafetyReport(
        findings=sort_findings([Finding.model_validate(f) for f in state.get("findings") or []]),
        screened=len(active_meds(ctx.summary)), proposed=state.get("proposed") or [],
        unrecognised=state.get("unrecognised") or [], method=state.get("method") or "lexical")
    answer, refs = compose_answer(report, ctx.audience, kb)
    answer, _how = polish(deps, answer, task="Rewrite this medication-safety summary concisely for a clinician.",
                          question=ctx.message) if ctx.audience == "clinician" else (answer, "deterministic")
    patient = ctx.audience == "patient"
    result = AgentResult(
        agent="med_safety", answer=answer, findings=report.findings, citations=refs,
        needs_approval=patient and bool(refs), approval_kind="patient_message" if patient and refs else None,
        trace=trace_of(state, "med_safety"))
    return {"result": result.model_dump(mode="json")}


def build_graph():
    g = StateGraph(MedSafetyState)
    g.add_node("reconcile", _reconcile)
    for name, fn in (("interactions", _interactions), ("renal", _renal), ("geriatric", _geriatric),
                     ("reconciliation", _reconciliation)):
        g.add_node(name, fn)
        g.add_edge("reconcile", name)
        g.add_edge(name, "compose")
    g.add_node("compose", _compose)
    g.add_edge(START, "reconcile")
    g.add_edge("compose", END)
    return g.compile()


def register(registry: AgentRegistry) -> None:
    registry.register_graph(
        "med_safety", build_graph(),
        "Medication reconciliation and safety screen: cited interactions, renal dosing vs latest eGFR, Beers 2023, "
        "duplicate therapy and allergy conflicts; also screens drugs the clinician proposes to add.",
        intents=("med_safety", "medication_review"),
        keywords=("interaction", "interactions", "interact", "renal", "dosing", "beers", "contraindication",
                  "contraindicated", "reconcile", "reconciliation", "duplicate", "polypharmacy", "safe to take",
                  "medication review", "med review", "drug safety", "together", "combine", "combining"),
        audiences=("clinician", "patient"), in_brief=True, timeout_s=45, default_approval_kind="patient_message",
        metadata={"strong_keywords": ("drug interaction", "drug interactions", "interaction check", "med safety",
                                      "medication safety", "renal dosing", "beers criteria", "safe to take",
                                      "medication review", "med rec", "reconcile"),
                  "weak_keywords": tuple(sorted(_vocabulary(knowledge_base())))},
        replace=True,
    )
