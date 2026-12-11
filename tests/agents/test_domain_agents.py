"""Domain agents end to end through the supervisor, on the synthetic Synthea patients, fully offline.

Clinical tools run in-process in replay mode (recorded fixtures), the LLM is offline, so every
answer here is the deterministic path. Each test checks the routing, the findings and that the
output guard accepts the answer (every clinical sentence cited, every number found in a source).
"""
from __future__ import annotations

import pytest
from core_support import FakeClinicalTools, memory_components, summary_a

from careloop.agents.evidence import Claim, Doc, plan_query, review_claims, run_evidence
from careloop.agents.med_safety import screen_medications
from careloop.agents.registry import AgentDeps, build_default_registry
from careloop.agents.supervisor import Supervisor
from careloop.agents.trial_scout import parse_bounds, prescreen
from careloop.approvals import Decision
from careloop.clinical.drug_knowledge import knowledge_base
from careloop.clinical.trials import Trial
from careloop.mcp_client import ClinicalTools
from careloop.memory.store import patient_ns
from careloop.models import CodedItem, MedItem, ObsItem, PatientSummary, SourceRef
from careloop.safety.output_guard import extract_markers

# Synthea patients (see data/synthea): picked for what their records exercise
P_HF = "2561f862-3e2e-bbce-98ea-ec0f70a39ed3"  # lisinopril + sacubitril/valsartan, 15 meds
P_DM = "023d1fdc-faa0-dd49-bb75-95de866a3c67"  # type 2 diabetes, simvastatin + amlodipine
P_OTHER = "4f85a662-02cf-46e4-7f84-3c6838f2b51b"


@pytest.fixture(scope="module")
def tools():
    return ClinicalTools()


def make(tools, registry=None):
    handle, audit, approvals = memory_components()
    sup = Supervisor(registry=registry or build_default_registry(), store=handle.store, approvals=approvals, audit=audit,
                     tools=tools)
    return sup, approvals, audit, handle.store


def markers_resolve(outcome) -> bool:
    known = {(c.kind, c.id) for c in outcome.citations}
    return all((k, i.split("#")[0]) in known or (k, i) in known for k, i in extract_markers(outcome.response))


def test_all_domain_agents_are_discovered():
    names = set(build_default_registry().names())
    assert {"general", "med_safety", "evidence", "trial_scout", "care_coordinator", "documentation"} <= names
    reg = build_default_registry()
    assert {s.name for s in reg.brief_agents("clinician")} >= {"general", "med_safety", "trial_scout"}
    assert [s.name for s in reg.available("patient")].count("evidence") == 0  # literature answers are clinician-only


# ----------------------------------------------------------------------------- med_safety
@pytest.mark.asyncio
async def test_med_safety_flags_cited_critical_interaction(tools):
    sup, *_ = make(tools)
    out = await sup.run(P_HF, "medication review please", role="clinician")
    assert out.agents == ["med_safety"] and out.status == "answered"
    crit = [f for f in out.findings if f.severity == "critical"]
    assert crit, "lisinopril + sacubitril/valsartan should be critical"
    assert any(e.kind == "openfda" for e in crit[0].evidence) and any(e.kind == "fhir" for e in crit[0].evidence)
    assert out.guard["ok"], out.guard
    assert markers_resolve(out)
    assert "not a medical device" in out.response


@pytest.mark.asyncio
async def test_med_safety_screens_a_proposed_drug(tools):
    sup, *_ = make(tools)
    out = await sup.run(P_HF, "is it safe to take ibuprofen with her current meds?", role="clinician")
    assert out.agents == ["med_safety"]
    assert any(f.title.startswith("If added") for f in out.findings)
    assert out.guard["ok"], out.guard


def test_med_safety_unknown_drug_is_reported_not_guessed(tools):
    summary = tools.patient_summary(P_DM)
    report = screen_medications(summary, "can he take zorblaxine with his current medicines?", AgentDeps(tools=tools),
                                knowledge_base())
    unknown = [f for f in report.findings if "zorblaxine" in (f.title + f.detail).lower()]
    assert unknown and all(f.severity == "info" for f in unknown)
    assert not any("zorblaxine" in f.title.lower() and f.severity in ("high", "critical") for f in report.findings)


def test_med_safety_missing_egfr_is_a_visible_gap():
    s = PatientSummary(patient_id="pat-x", name_redacted="X", age=70, sex="female", medications=[
        MedItem(name="Gabapentin 300 MG Oral Capsule", source=SourceRef(kind="fhir", id="MedicationRequest/m-gaba"))])
    report = screen_medications(s, "", AgentDeps(), knowledge_base())
    gap = [f for f in report.findings if "no eGFR" in f.title]
    assert gap and gap[0].severity == "warn"


@pytest.mark.asyncio
async def test_med_safety_without_a_record_says_so():
    sup, *_ = make(FakeClinicalTools())
    out = await sup.run("pat-missing", "medication review", role="clinician")
    assert out.agents == ["med_safety"]
    assert any("unavailable" in f.title.lower() for f in out.findings)


# ----------------------------------------------------------------------------- evidence
@pytest.mark.asyncio
async def test_evidence_answer_is_cited_and_reviewed(tools):
    sup, *_ = make(tools)
    out = await sup.run(P_DM, "What is the evidence that empagliflozin slows chronic kidney disease?", role="clinician")
    assert out.agents == ["evidence"] and out.status == "answered"
    assert any(c.kind == "pubmed" and c.id == "36331190" for c in out.citations)
    review = [f for f in out.findings if f.title.startswith("Reviewer:")]
    assert review and "claims supported" in review[0].title
    assert out.guard["ok"], out.guard and markers_resolve(out)


def test_evidence_reviewer_drops_a_planted_fabrication():
    doc = Doc(SourceRef(kind="pubmed", id="1", label="t"), "Empagliflozin in CKD",
              "Empagliflozin therapy led to a lower risk of progression of kidney disease than placebo.", "pubmed-recorded")
    claims = [Claim(text="Empagliflozin therapy led to a lower risk of progression of kidney disease.", refs=["pubmed:1"]),
              Claim(text="Empagliflozin cures heart failure in children within two weeks.", refs=["pubmed:1"]),
              Claim(text="Statins prevent dementia.", refs=["pubmed:999"])]
    reviewed = review_claims(claims, {"pubmed:1": doc})
    assert [c.supported for c in reviewed] == [True, False, False]


def test_evidence_says_when_nothing_matches():
    out = run_evidence("evidence for homeopathy in asthma", AgentDeps())
    assert out["claims"] == [] and out["supported_fraction"] is None
    assert plan_query("NSAID bleeding")["expansions"]["nsaid"], "class names expand to ingredients"


# ----------------------------------------------------------------------------- trial scout
def test_trial_criteria_parsing():
    assert parse_bounds("HbA1c ≥7.0% and ≤10.5% at screening", r"hba1c", (4, 20)) == [("ge", 7.0), ("le", 10.5)]
    assert parse_bounds("BMI between 27 and 45 kg/m2", r"\bbmi\b", (12, 80)) == [("ge", 27.0), ("le", 45.0)]
    assert parse_bounds("eGFR < 30 mL/min/1.73m2", r"egfr", (5, 150)) == [("lt", 30.0)]
    assert parse_bounds("history of pancreatitis", r"hba1c", (4, 20)) == []


def test_prescreen_uses_patient_facts_and_cites_them():
    s = summary_a()  # HbA1c 7.2 %, 67 years, female
    trial = Trial(nct_id="NCT00000001", title="Test", min_age_years=18, max_age_years=65, sex="ALL",
                  inclusion=["HbA1c between 7.0% and 10.0%"], exclusion=["Type 1 diabetes"],
                  url="https://clinicaltrials.gov/study/NCT00000001",
                  source=SourceRef(kind="trial", id="NCT00000001"))
    sc = prescreen(trial, s, SourceRef(kind="fhir", id="Patient/pat-a", label="age 67"))
    by = {c.criterion: c for c in sc.checks}
    assert by["age"].status == "not_met" and sc.verdict == "likely_excluded"
    assert by["inclusion: HbA1c"].status == "met" and by["inclusion: HbA1c"].patient_ref["id"] == "Observation/o-a1c-2"


@pytest.mark.asyncio
async def test_trial_scout_never_claims_eligibility(tools):
    sup, *_ = make(tools)
    out = await sup.run(P_DM, "find clinical trials for this patient", role="clinician")
    assert out.agents == ["trial_scout"] and out.status == "answered"
    assert "potentially eligible" in out.response and " is eligible" not in out.response
    assert any(c.kind == "trial" for c in out.citations)
    assert out.guard["ok"], out.guard and markers_resolve(out)


@pytest.mark.asyncio
async def test_trial_watch_reports_only_new_trials(tools):
    sup, approvals, audit, store = make(tools)
    pb = {"name": "trial-watch", "agent": "trial_scout", "audience": "clinician", "approval_required": False,
          "settings": {"only_new": True}}
    first = await sup.run(P_DM, "Weekly trial watch", role="system", channel="playbook", playbook=pb)
    second = await sup.run(P_DM, "Weekly trial watch", role="system", channel="playbook", playbook=pb)
    assert "Trial pre-screen" in first.response
    assert "no new recruiting trials" in second.response
    assert store.get(patient_ns(P_DM, "agents"), "trial_scout.reported") is not None
    assert store.get(patient_ns(P_OTHER, "agents"), "trial_scout.reported") is None


# ----------------------------------------------------------------------------- care coordinator
@pytest.mark.asyncio
async def test_patient_reporting_a_stopped_medicine_reaches_the_clinician(tools):
    sup, approvals, audit, store = make(tools)
    out = await sup.run(P_DM, "I stopped taking my simvastatin, it gives me muscle aches")
    assert out.agents == ["care_coordinator"] and out.status == "awaiting_approval"
    stop = [f for f in out.findings if f.title.startswith("Patient reports stopped")]
    assert stop and stop[0].severity == "warn"
    assert any(e.id.startswith("MedicationRequest/") for e in stop[0].evidence)
    decided = await approvals.decide(out.approval_id, Decision(action="approve"), actor="clinician:dr")
    assert decided.result["status"] == "answered"
    assert decided.result["guard"]["ok"], decided.result["guard"]
    assert "care team" in decided.result["response"]


@pytest.mark.asyncio
async def test_reminder_is_saved_in_the_patients_own_namespace(tools):
    sup, approvals, audit, store = make(tools)
    out = await sup.run(P_DM, "please remind me to take my metformin at 8pm")
    assert out.agents == ["care_coordinator"] and out.status == "answered"
    item = store.get(patient_ns(P_DM, "agents"), "care_coordinator.reminders")
    assert item and item.value["items"][0]["when"] == "8pm"
    assert store.get(patient_ns(P_OTHER, "agents"), "care_coordinator.reminders") is None
    assert out.guard["ok"], out.guard


@pytest.mark.asyncio
async def test_adherence_playbook_lists_cited_medicines_for_approval(tools):
    sup, *_ = make(tools)
    pb = {"name": "medication-adherence-checkin", "agent": "care_coordinator", "audience": "patient",
          "approval_required": True, "settings": {"include_side_effect_question": True}}
    out = await sup.run(P_DM, "check-in", role="system", channel="playbook", playbook=pb)
    assert out.agents == ["care_coordinator"] and out.status == "awaiting_approval"
    assert any(c.id.startswith("MedicationRequest/") for c in out.citations)


# ----------------------------------------------------------------------------- documentation
@pytest.mark.asyncio
async def test_soap_note_is_a_cited_draft_for_approval(tools):
    sup, approvals, *_ = make(tools)
    out = await sup.run(P_DM, "write a SOAP note for today", role="clinician")
    assert out.agents == ["documentation"] and out.status == "awaiting_approval"
    req = approvals.repo.get(out.approval_id)
    assert req.kind == "letter"
    decided = await approvals.decide(out.approval_id, Decision(action="approve"), actor="clinician:dr")
    assert "SOAP note" in decided.result["response"] and decided.result["guard"]["ok"], decided.result["guard"]


@pytest.mark.asyncio
async def test_weekly_summary_playbook_needs_no_approval(tools):
    sup, *_ = make(tools)
    pb = {"name": "weekly-care-summary", "agent": "documentation", "audience": "clinician", "approval_required": False,
          "settings": {"lookback_days": 7}}
    out = await sup.run(P_DM, "weekly summary", role="system", channel="playbook", playbook=pb)
    assert out.agents == ["documentation"] and out.status == "answered" and out.approval_id is None
    assert "Weekly care summary" in out.response and out.guard["ok"], out.guard


# ----------------------------------------------------------------------------- brief
@pytest.mark.asyncio
async def test_brief_runs_domain_agents_in_parallel(tools):
    sup, *_ = make(tools)
    out = await sup.run(P_HF, "pre-visit brief", role="clinician", intent="brief")
    assert set(out.agents) >= {"general", "med_safety", "trial_scout"}
    assert any(f.severity == "critical" for f in out.findings)
    assert {t["node"] for t in out.timings} >= {"agent:general", "agent:med_safety", "agent:trial_scout"}


def test_missing_labs_do_not_break_trial_prescreen():
    s = PatientSummary(patient_id="pat-y", name_redacted="Y", age=50, sex="male", conditions=[
        CodedItem(display="Diabetes mellitus type 2", status="active", source=SourceRef(kind="fhir", id="Condition/c1"))],
        observations=[ObsItem(code="8480-6", display="Systolic BP", value=130, unit="mm[Hg]", date="2026-01-01",
                              source=SourceRef(kind="fhir", id="Observation/o1"))])
    trial = Trial(nct_id="NCT00000002", title="T", inclusion=["HbA1c ≥ 7.5%"], url="https://x", sex="ALL",
                  source=SourceRef(kind="trial", id="NCT00000002"))
    sc = prescreen(trial, s, SourceRef(kind="fhir", id="Patient/pat-y"))
    assert sc.verdict == "potentially_eligible"
    assert any(c.status == "unknown" and "no HbA1c on record" in c.note for c in sc.checks)
