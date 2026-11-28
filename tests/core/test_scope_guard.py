"""Scope guard (no diagnosing/prescribing to patients) and output guard (grounding)."""
import pytest

from careloop.models import SourceRef
from careloop.safety.output_guard import cite, guard_output
from careloop.safety.scope import PATIENT_HANDOFF, check_scope, detect_scope_request, enforce_patient_scope


@pytest.mark.parametrize(("text", "kind"), [
    ("You have pneumonia.", "diagnosis"),
    ("This sounds like a urinary tract infection.", "diagnosis"),
    ("You probably have the flu.", "diagnosis"),
    ("Take 500 mg twice daily.", "prescribing"),
    ("You should stop your metformin.", "prescribing"),
    ("Double your dose tonight.", "prescribing"),
    ("It is nothing to worry about.", "false_reassurance"),
    ("There's no need to see a doctor.", "false_reassurance"),
])
def test_patient_scope_violations(text, kind):
    result = check_scope(text, "patient")
    assert not result.allowed and result.violations[0].kind == kind


@pytest.mark.parametrize("text", [
    "You have an appointment with your care team on Monday.",
    "Please keep taking your medicines as prescribed by your doctor.",
    "You can take a walk after dinner.",
    "Remember to check your blood pressure daily.",
])
def test_patient_scope_allows_safe_text(text):
    assert check_scope(text, "patient").allowed


def test_drug_names_from_context_are_protected():
    assert not check_scope("Stop lisinopril now.", "patient", ["Lisinopril 10 MG Oral Tablet"]).allowed


def test_clinician_audience_is_never_blocked():
    assert check_scope("Likely pneumonia; start amoxicillin 500 mg three times daily.", "clinician").allowed


def test_enforce_strips_and_hands_off():
    text, result = enforce_patient_scope("Thanks for the update. You probably have the flu. Rest well.")
    assert "flu" not in text and text.endswith(PATIENT_HANDOFF) and not result.allowed


@pytest.mark.parametrize(("question", "needs"), [
    ("Can I stop my lisinopril?", True), ("Do I have diabetes?", True),
    ("How much metformin should I take?", True), ("When is my appointment?", False),
])
def test_scope_requests(question, needs):
    assert detect_scope_request(question).needs_clinician is needs


OBS = SourceRef(kind="fhir", id="Observation/o1", label="Hemoglobin A1c 7.2 %")


def test_grounded_answer_passes():
    result = guard_output(f"Latest HbA1c was 7.2% {cite(OBS)}.", [OBS])
    assert result.ok and result.claims == 1 and result.cited_claims == 1


def test_uncited_claim_flagged():
    result = guard_output("Metformin reduces mortality in heart failure.", [])
    assert [i.kind for i in result.issues] == ["uncited_claim"]


def test_fabricated_citation_flagged():
    result = guard_output("SGLT2 inhibitors reduce admissions [pubmed:99999999].", [OBS])
    assert "unknown_citation" in {i.kind for i in result.issues}


def test_invented_number_flagged():
    result = guard_output(f"Latest HbA1c was 8.1% {cite(OBS)}.", [OBS])
    assert [i.kind for i in result.issues] == ["unsupported_number"]


def test_rounding_and_context_numbers_accepted():
    result = guard_output(f"HbA1c 7.2% {cite(OBS)}; systolic 138 mmHg {cite(OBS)}.", [OBS],
                          ["Systolic blood pressure 138 mm[Hg] 2026-10-01"])
    assert result.ok


def test_patient_output_guard_includes_scope():
    result = guard_output("You have pneumonia.", [], audience="patient")
    assert "scope" in {i.kind for i in result.issues}


def test_non_clinical_text_needs_no_citation():
    assert guard_output("Hello! Your message was received in 2024.", []).ok
