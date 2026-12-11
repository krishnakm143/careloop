"""Trial scout: FHIR conditions -> ClinicalTrials.gov queries -> per-criterion pre-screen -> cited shortlist.

Subgraph (LangGraph):

    plan -> search -> prescreen -> compose

* `plan`      search conditions from the message ("trials for heart failure") or the patient's active FHIR
              Conditions, mapped to ClinicalTrials.gov condition terms; location from the patient's state.
* `search`    live ClinicalTrials.gov v2 through the clinical tools (recruiting, age/sex filtered); when that is
              unavailable, the recorded snapshot in `data/offline/trials.json` (real API responses).
* `prescreen` deterministic checks of age, sex and the numeric criteria the text states (HbA1c, eGFR, BMI) plus
              exclusion conditions, each verdict citing the FHIR resource and the trial. Never "eligible": the
              strongest wording is "potentially eligible, criteria to verify".
* `compose`   clinician digest (or a plain-language note for a patient, which always goes through approval).
              For the `trial-watch` playbook with `only_new`, trials reported before are skipped (memory).
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from careloop.agents.common import (
    BMI_CODES,
    DISCLAIMER,
    EGFR_CODES,
    HBA1C_CODES,
    US_STATES,
    AgentState,
    active_conditions,
    cite_refs,
    context_of,
    dedupe_refs,
    fmt_value,
    latest_obs,
    numeric,
    obs_ref,
    tidy,
    timed_node,
    trace_of,
    try_tool,
)
from careloop.agents.registry import AgentDeps, AgentRegistry
from careloop.clinical.drug_knowledge import PROJECT_ROOT
from careloop.clinical.trials import Trial
from careloop.memory.store import patient_ns
from careloop.models import AgentResult, Finding, PatientSummary, SourceRef

OFFLINE_TRIALS = PROJECT_ROOT / "data" / "offline" / "trials.json"
MAX_QUERIES = 2
MAX_SHOWN = 5

# (patient condition pattern, ClinicalTrials.gov condition term, synonyms used to match recorded trials)
CONDITION_MAP: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    (r"type 2 diabetes|diabetes mellitus type 2|due to type 2 diabetes|kidney due to diabetes|\bt2dm?\b",
     "type 2 diabetes", ("type 2 diabetes", "diabetes mellitus type 2", "diabetes mellitus, type 2", "t2dm",
                         "diabetes type 2", "type 2 diabetes mellitus")),
    (r"chronic kidney disease|\bckd\b|kidney disease", "chronic kidney disease",
     ("chronic kidney disease", "ckd", "diabetic kidney disease", "renal insufficiency, chronic")),
    (r"heart failure", "heart failure", ("heart failure", "chronic heart failure")),
    (r"ischemic heart disease|myocardial infarction|coronary (?:artery|heart) disease", "coronary artery disease",
     ("coronary artery disease", "coronary disease", "ischemic heart disease", "ascvd", "cardiovascular disease",
      "atherosclerosis")),
    (r"obesity|overweight", "obesity", ("obesity", "overweight", "chronic weight management")),
    (r"hypertension", "hypertension", ("hypertension",)),
    (r"malignant neoplasm of breast|breast cancer", "breast cancer", ("breast cancer", "breast neoplasms")),
    (r"neoplasm to colon|colon cancer|colorectal", "colorectal cancer", ("colorectal cancer", "colon cancer")),
    (r"osteoarthritis", "osteoarthritis", ("osteoarthritis", "knee osteoarthritis")),
    (r"osteoporosis", "osteoporosis", ("osteoporosis",)),
)

_OPS = (r"(?P<op>≥|>=|=>|≤|<=|=<|>|<|greater than or equal to|less than or equal to|greater than|less than|"
        r"at least|at most|more than|above|below|over|under|no more than|no less than)")
_RANGE = re.compile(r"(?:between|from|of)?\s*(?P<lo>\d+(?:\.\d+)?)\s*%?\s*(?:and|to|-|–)\s*(?P<hi>\d+(?:\.\d+)?)")
_CMP = re.compile(_OPS + r"\s*(?P<num>\d+(?:\.\d+)?)", re.I)
_OP_NORM = {"≥": "ge", ">=": "ge", "=>": "ge", "greater than or equal to": "ge", "at least": "ge", "no less than": "ge",
            "≤": "le", "<=": "le", "=<": "le", "less than or equal to": "le", "at most": "le", "no more than": "le",
            ">": "gt", "greater than": "gt", "more than": "gt", "above": "gt", "over": "gt",
            "<": "lt", "less than": "lt", "below": "lt", "under": "lt"}
LAB_CRITERIA = {
    "hba1c": (r"hba1c|hb a1c|a1c|glycated ha?emoglobin|ha?emoglobin a1c", HBA1C_CODES, (4.0, 20.0)),
    "egfr": (r"egfr|e-gfr|estimated glomerular filtration rate|glomerular filtration rate", EGFR_CODES, (5.0, 150.0)),
    "bmi": (r"\bbmi\b|body mass index", BMI_CODES, (12.0, 80.0)),
}
# exclusion phrase -> patient condition pattern; "timing" exclusions need a date the chart rarely states
EXCLUSION_CONDITIONS = (
    (r"type 1 diabetes", r"type 1 diabetes", False),
    (r"dialysis|end[- ]stage (?:renal|kidney)|esrd|esrd", r"end[- ]stage|dialysis|chronic kidney disease stage 5", False),
    (r"heart failure", r"heart failure", False),
    (r"malignan|cancer|neoplasm", r"malignan|neoplasm|cancer", False),
    (r"pregnan", r"pregnan", False),
    (r"myocardial infarction|stroke|acute coronary", r"myocardial infarction|stroke", True),
    (r"\bhiv\b", r"\bhiv\b|human immunodeficiency", False),
)


class Check(BaseModel):
    criterion: str
    status: str  # met | not_met | unknown
    note: str
    patient_ref: dict[str, Any] | None = None
    quote: str | None = None


class Screen(BaseModel):
    nct_id: str
    title: str
    verdict: str  # potentially_eligible | likely_excluded
    checks: list[Check] = Field(default_factory=list)
    to_verify: int = 0
    trial: dict[str, Any]


# ----------------------------------------------------------------------------- planning / search (pure)
def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (text or "").lower())


def plan_queries(message: str, summary: PatientSummary | None) -> list[dict[str, Any]]:
    """ClinicalTrials.gov condition terms: those the message names first, else the patient's active conditions."""
    msg = (message or "").lower()
    queries = [{"term": term, "synonyms": syn, "why": "named in the request", "refs": []}
               for pat, term, syn in CONDITION_MAP if re.search(pat, msg)]
    if not queries:
        for pat, term, syn in CONDITION_MAP:
            hits = [c for c in active_conditions(summary) if re.search(pat, tidy(c.display).lower())]
            if hits:
                queries.append({"term": term, "synonyms": syn, "why": tidy(hits[0].display),
                                "refs": [hits[0].source.model_dump(mode="json")]})
    return queries[:MAX_QUERIES]


def patient_location(patient_id: str, deps: AgentDeps) -> str | None:
    rows, _err = try_tool(deps.tools, "list_patients")
    for row in rows or []:
        if row.get("patient_id", row.get("id")) == patient_id and row.get("state"):
            return US_STATES.get(str(row["state"]).upper(), row["state"])
    return None


@lru_cache(maxsize=1)
def offline_trials(path: str | None = None) -> tuple[tuple[Trial, ...], str | None]:
    p = Path(path or OFFLINE_TRIALS)
    if not p.exists():
        return (), None
    data = json.loads(p.read_text())
    trials = tuple(Trial.model_validate({k: v for k, v in t.items() if k != "recorded_at"}) for t in data["trials"])
    dates = sorted({t.get("recorded_at", "")[:10] for t in data["trials"] if t.get("recorded_at")})
    return trials, (dates[-1] if dates else None)


def search_trials(query: dict[str, Any], location: str | None, age: int | None, sex: str | None,
                  deps: AgentDeps, n: int = 5) -> tuple[list[Trial], str, str | None]:
    """(trials, source, note). Live search first; the recorded snapshot when the tool is unavailable."""
    live, err = try_tool(deps.tools, "trials_search", query["term"], location=location, age=age, sex=sex, n=n)
    if live is not None:
        return list(live), "live", None
    trials, recorded = offline_trials()
    syn = {_norm(s) for s in query["synonyms"]}
    out = []
    for t in trials:
        names = [_norm(c) for c in t.conditions] + [_norm(t.title)]
        if not any(s in nm for s in syn for nm in names):
            continue
        if location and t.locations and not any((loc.state or "") == location for loc in t.locations):
            continue
        out.append(t)
    note = f"ClinicalTrials.gov search unavailable ({err}); used the recorded snapshot from {recorded or 'an earlier date'}."
    return out[: n * 3], "recorded", note


# ----------------------------------------------------------------------------- pre-screen (pure)
def _criterion_lines(trial: Trial, which: str) -> list[str]:
    lines = trial.inclusion if which == "inclusion" else trial.exclusion
    if not lines and trial.eligibility_text:
        text = trial.eligibility_text
        parts = re.split(r"exclusion criteria\s*:?", text, flags=re.I)
        body = parts[0] if which == "inclusion" else (parts[1] if len(parts) > 1 else "")
        lines = [ln.strip(" *-•\t") for ln in body.splitlines() if ln.strip(" *-•\t")]
    return [ln for ln in lines if len(ln) > 3]


def parse_bounds(text: str, pattern: str, plausible: tuple[float, float]) -> list[tuple[str, float]]:
    """Numeric bounds stated for a lab in one criterion line, e.g. 'HbA1c ≥7.0% and ≤10.5%' -> [(ge,7.0),(le,10.5)]."""
    m = re.search(pattern, text, re.I)
    if not m:
        return []
    window = re.split(r"[;\n]|\. ", text[m.end(): m.end() + 90])[0]
    bounds: list[tuple[str, float]] = []
    for c in _CMP.finditer(window):
        bounds.append((_OP_NORM[c.group("op").lower()], float(c.group("num"))))
    if not bounds:
        r = _RANGE.search(window)
        if r:
            bounds = [("ge", float(r.group("lo"))), ("le", float(r.group("hi")))]
    lo, hi = plausible
    return [(op, v) for op, v in bounds if lo <= v <= hi]


def _satisfies(value: float, bounds: list[tuple[str, float]]) -> bool:
    ops = {"ge": value >= 0, "le": True}
    for op, b in bounds:
        ops = {"ge": value >= b, "gt": value > b, "le": value <= b, "lt": value < b}
        if not ops[op]:
            return False
    return True


def _bounds_text(bounds: list[tuple[str, float]]) -> str:
    sym = {"ge": "≥", "gt": ">", "le": "≤", "lt": "<"}
    return " and ".join(f"{sym[op]} {fmt_value(v)}" for op, v in bounds)


def prescreen(trial: Trial, summary: PatientSummary | None, patient_ref: SourceRef) -> Screen:
    checks: list[Check] = []
    age, sex = (summary.age, summary.sex) if summary else (None, None)
    pref = patient_ref.model_dump(mode="json")
    if age is not None and (trial.min_age_years is not None or trial.max_age_years is not None):
        lo, hi = trial.min_age_years, trial.max_age_years
        ok = (lo is None or age >= lo) and (hi is None or age <= hi)
        rng = f"{fmt_value(lo) if lo is not None else 'any'} to {fmt_value(hi) if hi is not None else 'no upper limit'}"
        checks.append(Check(criterion="age", status="met" if ok else "not_met", patient_ref=pref,
                            note=f"age {age} vs trial ages {rng}", quote=f"ages {rng}"))
    if sex and trial.sex and trial.sex.upper() not in ("ALL", ""):
        ok = trial.sex.upper() == sex.upper()
        checks.append(Check(criterion="sex", status="met" if ok else "not_met", patient_ref=pref,
                            note=f"sex {sex} vs trial {trial.sex.lower()} only", quote=f"sex {trial.sex}"))
    for which in ("inclusion", "exclusion"):
        for line in _criterion_lines(trial, which):
            for lab, (pattern, codes, plausible) in LAB_CRITERIA.items():
                bounds = parse_bounds(line, pattern, plausible)
                if not bounds:
                    continue
                obs = latest_obs(summary, codes)
                label = {"hba1c": "HbA1c", "egfr": "eGFR", "bmi": "BMI"}[lab]
                if obs is None:
                    checks.append(Check(criterion=f"{which}: {label}", status="unknown", quote=line[:300],
                                        note=f"{label} {_bounds_text(bounds)} required; no {label} on record"))
                    continue
                value = numeric(obs.value)
                inside = _satisfies(value, bounds)
                met = inside if which == "inclusion" else not inside
                checks.append(Check(
                    criterion=f"{which}: {label}", status="met" if met else "not_met", quote=line[:300],
                    patient_ref=obs_ref(obs).model_dump(mode="json"),
                    note=f"latest {label} {fmt_value(obs.value, obs.unit)} ({(obs.date or '')[:10]}) vs "
                         f"{'required' if which == 'inclusion' else 'excluded if'} {_bounds_text(bounds)}"))
            if which == "exclusion":
                low = line.lower()
                for trial_pat, patient_pat, timing in EXCLUSION_CONDITIONS:
                    if not re.search(trial_pat, low):
                        continue
                    hit = next((c for c in active_conditions(summary) if re.search(patient_pat, tidy(c.display).lower())), None)
                    if hit is None:
                        continue
                    checks.append(Check(
                        criterion="exclusion: condition", status="unknown" if timing else "not_met", quote=line[:300],
                        patient_ref=hit.source.model_copy(update={"label": tidy(hit.display)}).model_dump(mode="json"),
                        note=f"{tidy(hit.display)} on record; " + ("check the timing against this exclusion"
                                                                    if timing else "matches this exclusion")))
    n_lines = len(_criterion_lines(trial, "inclusion")) + len(_criterion_lines(trial, "exclusion"))
    checked_quotes = {c.quote for c in checks if c.quote and c.criterion not in ("age", "sex")}
    to_verify = max(0, n_lines - len(checked_quotes)) + sum(1 for c in checks if c.status == "unknown")
    verdict = "likely_excluded" if any(c.status == "not_met" for c in checks) else "potentially_eligible"
    return Screen(nct_id=trial.nct_id, title=trial.title, verdict=verdict, checks=checks, to_verify=to_verify,
                  trial=trial.model_dump(mode="json"))


def trial_ref(screen: Screen) -> SourceRef:
    """The trial's citation with the criteria text used, so every number in the answer can be checked."""
    t = Trial.model_validate(screen.trial)
    quotes = "; ".join(dict.fromkeys(c.quote for c in screen.checks if c.quote))
    label = f"{t.nct_id} {t.title} ({t.status or 'status unknown'}). Criteria used: {quotes}"
    return t.source.model_copy(update={"label": label[:4000], "url": t.url})


# ----------------------------------------------------------------------------- memory (trial-watch only_new)
def _seen_key() -> str:
    return "trial_scout.reported"


def load_seen(store: Any, patient_id: str) -> set[str]:
    if store is None:
        return set()
    try:
        item = store.get(patient_ns(patient_id, "agents"), _seen_key())
    except Exception:
        return set()
    return set((item.value or {}).get("nct_ids", [])) if item else set()


def save_seen(store: Any, patient_id: str, nct_ids: set[str]) -> None:
    if store is None or not nct_ids:
        return
    try:
        store.put(patient_ns(patient_id, "agents"), _seen_key(), {"nct_ids": sorted(nct_ids)})
    except Exception:  # memory is best effort; the digest still goes out
        return


# ----------------------------------------------------------------------------- subgraph
class TrialState(AgentState, total=False):
    queries: list[dict[str, Any]]
    location: str | None
    screens: list[dict[str, Any]]
    sources: list[str]
    searched: int


@timed_node("plan")
def _plan(state: dict[str, Any], deps: AgentDeps) -> dict[str, Any]:
    ctx = context_of(state)
    settings = ((ctx.playbook or {}).get("settings") or {})
    location = settings.get("location") or patient_location(ctx.patient_id, deps)
    return {"queries": plan_queries(ctx.message, ctx.summary), "location": location}


@timed_node("search")
def _search(state: dict[str, Any], deps: AgentDeps) -> dict[str, Any]:
    ctx = context_of(state)
    s = ctx.summary
    found: dict[str, Trial] = {}
    notes, sources = [], []
    for q in state.get("queries") or []:
        trials, source, note = search_trials(q, state.get("location"), s.age if s else None, s.sex if s else None, deps)
        sources.append(source)
        if note:
            notes.append(note)
        for t in trials:
            found.setdefault(t.nct_id, t)
    pref = SourceRef(kind="fhir", id=f"Patient/{ctx.patient_id}",
                     label=f"Patient age {s.age}, sex {s.sex}" if s else "Patient record unavailable")
    screens = [prescreen(t, s, pref) for t in found.values()]
    screens.sort(key=lambda sc: (sc.verdict != "potentially_eligible",
                                 -sum(c.status == "met" for c in sc.checks), sc.to_verify))
    return {"screens": [sc.model_dump(mode="json") for sc in screens], "notes": list(dict.fromkeys(notes)),
            "sources": sources, "searched": len(found)}


def _check_sentence(c: Check, tref: SourceRef) -> str:
    refs = [tref] + ([SourceRef.model_validate(c.patient_ref)] if c.patient_ref else [])
    mark = {"met": "meets", "not_met": "does not meet", "unknown": "to verify"}[c.status]
    return f"{c.criterion} {mark}: {c.note} {cite_refs(refs)}."


@timed_node("compose")
def _compose(state: dict[str, Any], deps: AgentDeps) -> dict[str, Any]:
    ctx = context_of(state)
    screens = [Screen.model_validate(s) for s in state.get("screens") or []]
    only_new = bool(((ctx.playbook or {}).get("settings") or {}).get("only_new"))
    seen = load_seen(deps.store, ctx.patient_id) if only_new else set()
    fresh = [sc for sc in screens if sc.nct_id not in seen]
    queries = state.get("queries") or []
    sources = set(state.get("sources") or [])
    source_text = ("live ClinicalTrials.gov" if sources == {"live"} else
                   "a recorded ClinicalTrials.gov snapshot" if sources == {"recorded"} else "ClinicalTrials.gov")
    search_ref = SourceRef(kind="rule", id="trial-search", label=(
        f"Searched {source_text} for recruiting trials: {', '.join(q['term'] for q in queries) or 'no matching condition'}"
        f"{' near ' + state['location'] if state.get('location') else ''}; {state.get('searched', 0)} trials screened."))
    findings: list[Finding] = []
    refs: list[SourceRef] = [search_ref]
    condition_refs = [SourceRef.model_validate(r) for q in queries for r in q.get("refs", [])]
    refs += condition_refs
    shown_ids: set[str] = set()

    if not queries:
        lines = [f"No active condition on record maps to a trial search term {cite_refs([search_ref])}.",
                 "Name a condition (for example: trials for type 2 diabetes)."]
    elif only_new and not fresh:
        lines = [f"Trial watch: no new recruiting trials since the last run {cite_refs([search_ref])}."]
    elif not fresh:
        lines = [f"No recruiting trials found for {', '.join(q['term'] for q in queries)} {cite_refs([search_ref])}."]
    else:
        eligible = [sc for sc in fresh if sc.verdict == "potentially_eligible"]
        excluded = [sc for sc in fresh if sc.verdict == "likely_excluded"]
        why = "; ".join(f"{q['term']} ({q['why']})" for q in queries)
        lines = [f"**Trial pre-screen**: {len(eligible)} potentially eligible, {len(excluded)} likely excluded of "
                 f"{len(fresh)} recruiting trials for {why} {cite_refs([search_ref, *condition_refs])}."]
        for sc in (eligible + excluded)[:MAX_SHOWN]:
            tref = trial_ref(sc)
            refs.append(tref)
            shown_ids.add(sc.nct_id)
            verdict = ("potentially eligible, criteria to verify" if sc.verdict == "potentially_eligible"
                       else "likely excluded")
            lines.append(f"- **{sc.title}** {cite_refs([tref])}: {verdict}; {sc.to_verify} criteria need chart review.")
            for c in sc.checks:
                lines.append(f"  - {_check_sentence(c, tref)}")
                if c.patient_ref:
                    refs.append(SourceRef.model_validate(c.patient_ref))
            sev = "info"
            findings.append(Finding(
                severity=sev, category="trial", title=f"{sc.nct_id}: {verdict}",
                detail=f"{sc.title}. " + " ".join(f"{c.criterion}: {c.note}." for c in sc.checks),
                evidence=dedupe_refs([tref, *(SourceRef.model_validate(c.patient_ref) for c in sc.checks if c.patient_ref)]),
                recommendation="Review the full criteria with the study team before discussing with the patient."))
        if len(fresh) > MAX_SHOWN:
            lines.append(f"{len(fresh) - MAX_SHOWN} more trials were screened and are listed in the findings.")
            for sc in fresh[MAX_SHOWN:]:
                tref = trial_ref(sc)
                findings.append(Finding(severity="info", category="trial", title=f"{sc.nct_id}: {sc.verdict.replace('_', ' ')}",
                                        detail=sc.title, evidence=[tref]))
                refs.append(tref)
    for note in state.get("notes") or []:
        findings.append(Finding(severity="info", category="runtime", title="Trial search fallback", detail=note,
                                evidence=[search_ref]))

    if ctx.audience == "patient":
        n = sum(1 for sc in fresh if sc.verdict == "potentially_eligible")
        trial_refs = [trial_ref(sc) for sc in fresh if sc.verdict == "potentially_eligible"][:3]
        if trial_refs:
            answer = (f"I found {n} research studies that are recruiting and may relate to your health "
                      f"{cite_refs(trial_refs)}. Joining a study is always your choice. Your care team will look at "
                      "whether any is a good fit and talk it through with you.")
        else:
            answer = "I did not find a recruiting research study that looks like a fit right now. Your care team can tell you more."
        refs += trial_refs
    else:
        lines.append(f"_Pre-screen only: the study team decides eligibility {cite_refs([search_ref])}. Criteria marked "
                     f"to verify need chart review. {DISCLAIMER}_")
        answer = "\n".join(lines)
    if only_new:
        save_seen(deps.store, ctx.patient_id, seen | shown_ids | {sc.nct_id for sc in fresh})
    result = AgentResult(
        agent="trial_scout", answer=answer, findings=findings, citations=dedupe_refs(refs),
        needs_approval=ctx.audience == "patient", approval_kind="patient_message" if ctx.audience == "patient" else None,
        trace=trace_of(state, "trial_scout"))
    return {"result": result.model_dump(mode="json")}


def build_graph():
    g = StateGraph(TrialState)
    for name, fn in (("plan", _plan), ("search", _search), ("compose", _compose)):
        g.add_node(name, fn)
    g.add_edge(START, "plan")
    g.add_edge("plan", "search")
    g.add_edge("search", "compose")
    g.add_edge("compose", END)
    return g.compile()


def register(registry: AgentRegistry) -> None:
    registry.register_graph(
        "trial_scout", build_graph(),
        "Clinical trials: recruiting ClinicalTrials.gov trials for the patient's conditions near them, each "
        "pre-screened criterion by criterion (age, sex, HbA1c, eGFR, BMI, exclusion conditions) with citations.",
        intents=("trials", "trial_scout"),
        keywords=("trial", "trials", "clinicaltrials", "clinical trial", "enroll", "enrol", "recruiting", "study for"),
        audiences=("clinician", "patient"), in_brief=True, timeout_s=60, default_approval_kind="patient_message",
        metadata={"strong_keywords": ("clinical trial", "clinical trials", "trial for", "trials for", "recruiting trials",
                                      "research study", "research studies")},
        replace=True,
    )
