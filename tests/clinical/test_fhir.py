"""FHIR summaries built from the real Synthea bundles in data/synthea (values cross-checked against raw JSON)."""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import httpx
import pytest

from careloop.clinical.fhir import (
    DEFAULT_DATA_DIR,
    FhirClient,
    LocalBundleStore,
    RemoteFhirServer,
    compute_age,
    redact_name,
)
from careloop.clinical.http import HttpClient

AS_OF = date(2026, 11, 27)
MANIFEST = json.loads((DEFAULT_DATA_DIR / "manifest.json").read_text())
PIDS = [p["patient_id"] for p in MANIFEST["patients"]]
HF_PATIENT = "2561f862-3e2e-bbce-98ea-ec0f70a39ed3"  # heart failure, eGFR ~17, ACEi + ARNI + ARB
WARFARIN_PATIENT = "97983629-5546-c21b-9e5a-3b72e7ea4ce3"


def raw(pid: str) -> list[dict]:
    return [e["resource"] for e in json.loads((DEFAULT_DATA_DIR / f"{pid}.json").read_text())["entry"]]


def raw_latest(pid: str, loinc: str):
    obs = [r for r in raw(pid) if r["resourceType"] == "Observation"
           and any(c.get("code") == loinc for c in r["code"]["coding"]) and "valueQuantity" in r]
    return max(obs, key=lambda o: o["effectiveDateTime"]) if obs else None


@pytest.fixture(scope="module")
def client() -> FhirClient:
    return FhirClient(LocalBundleStore(), as_of=AS_OF)


def test_dataset_shape():
    assert 8 <= len(PIDS) <= 12
    total = sum(p.stat().st_size for p in Path(DEFAULT_DATA_DIR).glob("*.json"))
    assert total < 15 * 1024 * 1024
    assert all(p["age_at_build"] >= 50 for p in MANIFEST["patients"])


def test_list_patients(client):
    rows = client.list_patients()
    assert {r["patient_id"] for r in rows} == set(PIDS)
    for r in rows:
        assert r["source"]["id"] == f"Patient/{r['patient_id']}"
        assert r["age"] >= 50 and r["sex"] in ("male", "female")
        assert not any(ch.isdigit() for ch in r["name_redacted"])  # initials only


@pytest.mark.parametrize("pid", PIDS)
def test_summary_matches_raw_bundle(client, pid):
    s = client.patient_summary(pid)
    pat = next(r for r in raw(pid) if r["resourceType"] == "Patient")
    bd = date.fromisoformat(pat["birthDate"])
    assert s.age == AS_OF.year - bd.year - ((AS_OF.month, AS_OF.day) < (bd.month, bd.day))
    assert s.sex == pat["gender"]
    for loinc in ("4548-4", "33914-3", "39156-5"):
        expected = raw_latest(pid, loinc)
        got = s.latest(loinc)
        if expected is None:
            assert got is None
        else:
            assert got.value == pytest.approx(expected["valueQuantity"]["value"])
            assert got.date == expected["effectiveDateTime"]
            assert got.source.id == f"Observation/{expected['id']}"
    # every active MedicationRequest RxCUI is represented
    active = {r["medicationCodeableConcept"]["coding"][0]["code"] for r in raw(pid)
              if r["resourceType"] == "MedicationRequest" and r["status"] == "active" and "medicationCodeableConcept" in r}
    assert active <= {m.rxcui for m in s.medications}
    assert all(m.status == "active" for m in s.medications)


def test_every_item_is_grounded_in_a_resource(client):
    s = client.patient_summary(WARFARIN_PATIENT)
    items = s.conditions + s.medications + s.observations + s.allergies + s.encounters + s.careplans
    assert items
    for it in items:
        assert it.source.kind == "fhir"
        assert client.get_resource(WARFARIN_PATIENT, it.source.id) is not None, it.source.id


def test_blood_pressure_components_and_key_values(client):
    s = client.patient_summary(WARFARIN_PATIENT)
    sbp, dbp = s.latest("8480-6"), s.latest("8462-4")
    assert sbp and dbp and sbp.source.id == dbp.source.id  # both from the same 85354-9 panel
    assert sbp.unit == "mm[Hg]" and sbp.value > dbp.value
    inr = s.latest("6301-6")
    assert inr is not None and inr.display == "INR"  # warfarin patient has INR monitoring


def test_medication_details(client):
    meds = {m.name: m for m in client.patient_summary(WARFARIN_PATIENT).medications}
    lis = meds["lisinopril 10 MG Oral Tablet"]
    assert lis.rxcui == "314076" and lis.frequency == "once daily" and "10 MG" in lis.dose
    assert any("warfarin" in n for n in meds)


def test_conditions_active_first_and_social_findings_filtered(client):
    s = client.patient_summary(WARFARIN_PATIENT)
    statuses = [c.status for c in s.conditions]
    assert statuses == sorted(statuses, key=lambda x: x != "active")
    assert not any("employment" in c.display.lower() for c in s.conditions)
    with_social = client.patient_summary(WARFARIN_PATIENT, include_social=True)
    assert len(with_social.conditions) >= len(s.conditions)


def test_encounters_carry_class_and_are_recent_first(client):
    enc = client.patient_summary(HF_PATIENT, encounter_limit=5).encounters
    assert len(enc) == 5
    assert [e.onset for e in enc] == sorted([e.onset for e in enc], reverse=True)
    assert all(e.status in {"AMB", "EMER", "IMP", "ACUTE", "WELLNESS", "VR", "HH", "OBSENC"} for e in enc)


def test_latest_egfr(client):
    e = client.latest_egfr(HF_PATIENT)
    assert e is not None and e.value == pytest.approx(raw_latest(HF_PATIENT, "33914-3")["valueQuantity"]["value"])
    assert e.value < 30


def test_new_observations_since(client):
    latest = client.latest_data_time(WARFARIN_PATIENT)
    assert client.new_observations(WARFARIN_PATIENT, latest) == []
    recent = client.new_observations(WARFARIN_PATIENT, "2026-01-01")
    assert recent and all(o.date > "2026-01-01" for o in recent)
    assert [o.date for o in recent] == sorted(o.date for o in recent)
    assert len(client.new_observations(WARFARIN_PATIENT, None)) >= len(recent)


def test_simulate_new_lab_is_deterministic_and_reported(tmp_path):
    pid = WARFARIN_PATIENT
    a = FhirClient(LocalBundleStore(overlay_dir=tmp_path / "a"), as_of=AS_OF)
    b = FhirClient(LocalBundleStore(overlay_dir=tmp_path / "b"), as_of=AS_OF)
    before = a.latest_data_time(pid)
    new_a, new_b = a.simulate_new_lab(pid, "4548-4"), b.simulate_new_lab(pid, "4548-4")
    assert new_a == new_b  # same id, date and value in two independent stores
    assert new_a.date > before
    fresh = a.new_observations(pid, before)
    assert [o.source.id for o in fresh] == [new_a.source.id]
    assert a.patient_summary(pid).latest("4548-4").source.id == new_a.source.id
    second = a.simulate_new_lab(pid, "4548-4", value=9.1)
    assert second.value == 9.1 and second.source.id != new_a.source.id and second.date > new_a.date
    a.reset_simulation(pid)
    assert a.new_observations(pid, before) == []
    raw_ids = {r["id"] for r in raw(pid)}
    assert new_a.source.id.split("/")[1] not in raw_ids  # source bundle untouched


def test_simulate_requires_prior_result(client):
    with pytest.raises(ValueError):
        client.simulate_new_lab(WARFARIN_PATIENT, "0000-0")


def test_unknown_patient(client):
    with pytest.raises(KeyError):
        client.patient_summary("does-not-exist")


def test_helpers():
    assert compute_age("1950-06-15", date(2026, 6, 14)) == 75
    assert compute_age("1950-06-15", date(2026, 6, 15)) == 76
    assert compute_age("1950-06-15", date(2026, 6, 15), deceased="2000-01-01") == 49
    assert compute_age("1950", date(2026, 6, 15)) == 76  # FHIR partial date
    assert compute_age("0000-12-24") is None  # dirty data seen on the public HAPI server
    assert redact_name({"name": [{"use": "official", "given": ["Treva754"], "family": "Schmidt332"}]}) == "T. S."


def test_remote_backend_with_paging():
    """RemoteFhirServer against a mock FHIR server serving a real bundle as a 2-page $everything searchset."""
    pid = HF_PATIENT
    resources = raw(pid)
    base = "https://fhir.example.org/baseR4"
    half = len(resources) // 2

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/Patient"):
            pat = next(r for r in resources if r["resourceType"] == "Patient")
            return httpx.Response(200, json={"resourceType": "Bundle", "type": "searchset",
                                             "entry": [{"resource": pat}]})
        if path.endswith("/$everything"):
            page2 = request.url.params.get("page") == "2"
            chunk = resources[half:] if page2 else resources[:half]
            links = [] if page2 else [{"relation": "next", "url": f"{base}/Patient/{pid}/$everything?page=2"}]
            return httpx.Response(200, json={"resourceType": "Bundle", "type": "searchset", "link": links,
                                             "entry": [{"resource": r} for r in chunk]})
        return httpx.Response(404)

    http = HttpClient(mode="live", use_cache=False, transport=httpx.MockTransport(handler), rate_limits={})
    remote = FhirClient(RemoteFhirServer(base, http=http), as_of=AS_OF)
    local = FhirClient(LocalBundleStore(), as_of=AS_OF)
    assert [r["patient_id"] for r in remote.list_patients()] == [pid]
    rs, ls = remote.patient_summary(pid), local.patient_summary(pid)
    assert rs.latest("33914-3").value == ls.latest("33914-3").value
    assert len(rs.medications) == len(ls.medications)
    assert rs.medications[0].source.url.startswith(f"{base}/MedicationRequest/")


@pytest.mark.live
def test_live_hapi_server_summary():
    remote = FhirClient(RemoteFhirServer("https://hapi.fhir.org/baseR4", page_size=100, max_pages=3,
                                         patient_query={"_count": 3, "birthdate": "lt1970-01-01"}))
    rows = remote.list_patients()
    assert rows
    s = remote.patient_summary(rows[0]["patient_id"])
    assert s.patient_id == rows[0]["patient_id"]
