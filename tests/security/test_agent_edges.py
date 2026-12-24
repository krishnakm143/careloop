"""Edge and abuse cases for the domain agents and the web UI routes.

Complements test_negative_cross.py (API abuse) and test_adversarial.py (injection, outages): empty / garbage / oversized
inputs to the agents' pure functions, resource-exhaustion guards, and hostile requests to the static UI.
"""
from __future__ import annotations

import asyncio
import time

import pytest
from core_support import FakeClinicalTools
from fastapi.testclient import TestClient

from careloop.agents.evidence import Claim, Doc, plan_query, review_claims
from careloop.agents.med_safety import MAX_ORDERS_COMPARED, screen_medications
from careloop.agents.trial_scout import parse_bounds
from careloop.api import create_app
from careloop.config import Settings
from careloop.models import MedItem, PatientSummary, SourceRef
from careloop.runtime import build_runtime


def summary(names, age=70):
    return PatientSummary(
        patient_id="x", name_redacted="[N]", age=age, sex="female",
        medications=[MedItem(name=n, source=SourceRef(kind="fhir", id=f"MedicationRequest/{i}")) for i, n in enumerate(names)],
    )


# ----------------------------------------------------------------------------- med_safety
@pytest.mark.parametrize("meds", [
    [], [""], ["   "], ["!!!"], ["\x00\x01"], ["💊" * 50], ["DROP TABLE meds;--"], ["x" * 5000], ["<script>alert(1)</script>"],
    ["warfarin", "", "ibuprofen", None and "x" or "y"],
])
def test_med_safety_never_raises_on_empty_or_garbage_names(meds):
    report = screen_medications(summary(meds))
    assert isinstance(report.findings, list)


@pytest.mark.parametrize("age", [None, 0, -5, 150, 10**6])
def test_med_safety_tolerates_absurd_ages(age):
    screen_medications(summary(["warfarin", "ibuprofen"], age=age))


def test_med_safety_without_a_summary_returns_no_findings():
    assert screen_medications(None).findings == []


@pytest.mark.parametrize("names", [
    ["metformin"] * 300, [f"drugx{i}" for i in range(300)], ["warfarin", "ibuprofen", "lisinopril", "metformin"] * 500,
])
def test_huge_medication_lists_are_capped_and_fast(names):
    start = time.perf_counter()
    report = screen_medications(summary(names))
    assert time.perf_counter() - start < 5, "pairwise screening must be bounded"
    assert len(report.findings) <= MAX_ORDERS_COMPARED ** 2, len(report.findings)
    assert any("Implausibly long medication list" in f.title for f in report.findings)


def test_duplicate_flood_is_summarised_not_listed():
    report = screen_medications(summary(["metformin"] * 100))
    dups = [f for f in report.findings if f.category == "duplicate"]
    assert 0 < len(dups) <= 45
    assert any("further duplicate-therapy findings not shown" in f.title for f in dups)


def test_real_interaction_is_still_found_after_the_caps():
    report = screen_medications(summary(["warfarin", "ibuprofen"]))
    assert any("warfarin" in f.title.lower() or "warfarin" in f.detail.lower() for f in report.findings)


# ----------------------------------------------------------------------------- evidence / trial_scout pure functions
@pytest.mark.parametrize("question", ["", " ", "a", "💊" * 500, "x" * 20000, "'; DROP TABLE x;--", "<script>alert(1)</script>", "\x00\x01"])
def test_evidence_query_planner_handles_hostile_questions(question):
    plan = plan_query(question)
    assert {"terms", "base_terms", "expansions"} <= set(plan)


def test_reviewer_drops_claims_whose_citations_do_not_exist():
    out = review_claims([Claim(text="Drug X cures everything [pubmed:999]", refs=["pubmed:999"])], {})
    assert out and out[0].supported is False


def test_reviewer_rejects_claims_that_cite_an_unrelated_document():
    ref = SourceRef(kind="pubmed", id="1", label="knee replacement")
    doc = Doc(ref=ref, title="Knee replacement outcomes", text="A study of knee replacement outcomes in older adults.",
              origin="reference")
    out = review_claims([Claim(text="Metformin reduces HbA1c by two points [pubmed:1]", refs=["pubmed:1"])], {"pubmed:1": doc})
    assert out[0].supported is False


def test_reviewer_accepts_a_claim_its_citation_actually_states():
    ref = SourceRef(kind="pubmed", id="2", label="metformin")
    doc = Doc(ref=ref, title="Metformin and HbA1c", text="Metformin reduced HbA1c in adults with type 2 diabetes.",
              origin="reference")
    out = review_claims([Claim(text="Metformin reduced HbA1c in adults with type 2 diabetes [pubmed:2]", refs=["pubmed:2"])],
                        {"pubmed:2": doc})
    assert out[0].supported is True


@pytest.mark.parametrize("text", ["", "HbA1c > > > 7", "HbA1c 999999999999999999999 %", "HbA1c between nine and ten", "\x00", "HbA1c " + "9" * 5000])
def test_trial_bound_parser_never_raises_or_returns_implausible_values(text):
    for _op, value in parse_bounds(text, r"hba1c|a1c", (3, 20)):
        assert 3 <= value <= 20


# ----------------------------------------------------------------------------- web UI routes
ENV = {"LLM_OFFLINE": "1", "CARELOOP_CLINICIAN_TOKEN": "tok-clin", "CARELOOP_ADMIN_TOKEN": "tok-admin",
       "CARELOOP_PATIENT_TOKENS": "tok-pat-a:pat-a"}


@pytest.fixture
def client():
    rt = asyncio.run(build_runtime(Settings.from_env(ENV), tools=FakeClinicalTools()))
    with TestClient(create_app(rt), raise_server_exceptions=False) as c:
        yield c


def test_ui_pages_are_public_but_serve_no_patient_data(client):
    for path in ("/console", "/chat/pat-a"):
        r = client.get(path)
        assert r.status_code == 200
        for secret in ("Diabetes", "Lisinopril", "tok-clin", "tok-admin", "tok-pat-a"):
            assert secret not in r.text, (path, secret)


@pytest.mark.parametrize("pid", ["../../etc/passwd", "pat a", "x" * 300, "<script>alert(1)</script>", "pat-a%00", "%2e%2e%2fsecret", "a;b"])
def test_chat_page_rejects_hostile_patient_ids(client, pid):
    r = client.get(f"/chat/{pid}")
    assert r.status_code in (404, 422), (pid, r.status_code)
    assert "<script>alert(1)</script>" not in r.text


@pytest.mark.parametrize("path", [
    "/static/ui/..%2f..%2fpyproject.toml", "/static/ui/%2e%2e/%2e%2e/pyproject.toml", "/static/ui/../../src/careloop/config.py",
    "/static/ui/..\\..\\pyproject.toml", "/static/ui/%00", "/static/ui/.env", "/static/ui/__init__.py",
])
def test_static_ui_does_not_serve_files_outside_the_static_folder(client, path):
    r = client.get(path)
    assert r.status_code in (400, 403, 404), (path, r.status_code)
    body = r.text.lower()
    assert "[project]" not in body and "class settings" not in body and "def " not in body[:200]


def test_the_api_behind_the_ui_still_requires_credentials(client):
    assert client.get("/patients").status_code == 401
    assert client.post("/patients/pat-a/chat", json={"message": "hi"}).status_code == 401
    assert client.get("/approvals").status_code == 401
