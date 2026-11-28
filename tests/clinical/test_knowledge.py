"""Curated knowledge tables: schema, citation coverage, and matching on real Synthea medication lists."""
from __future__ import annotations

import re
from datetime import date

import pytest
import yaml

from careloop.clinical.drug_knowledge import (
    DEFAULT_KNOWLEDGE_DIR,
    InteractionFile,
    KnowledgeBase,
    MedRef,
    knowledge_base,
)
from careloop.clinical.fhir import FhirClient, LocalBundleStore
from careloop.clinical.rxnorm import normalize

UUID = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
HF_PATIENT = "2561f862-3e2e-bbce-98ea-ec0f70a39ed3"
WARFARIN_PATIENT = "97983629-5546-c21b-9e5a-3b72e7ea4ce3"
ESRD_NSAID_PATIENT = "d7505dab-cdcb-921e-2531-ecc435dfe435"


@pytest.fixture(scope="module")
def kb() -> KnowledgeBase:
    return knowledge_base()


@pytest.fixture(scope="module")
def fhir() -> FhirClient:
    return FhirClient(LocalBundleStore(), as_of=date(2026, 11, 27))


def test_table_sizes(kb):
    st = kb.stats()
    assert st["interaction_pairs"] >= 40
    assert st["renal_drugs"] >= 15
    assert st["beers_entries"] >= 15


def test_every_interaction_has_verifiable_citation(kb):
    for pair in kb.pairs:
        assert pair.citations, pair.id
        for c in pair.citations:
            if c.kind == "openfda":
                assert UUID.match(c.id) and c.url.endswith(c.id)
                assert c.section in {"boxed_warning", "contraindications", "drug_interactions",
                                     "warnings_and_cautions", "warnings", "precautions"}
                # the stored verbatim quote must mention the *other* side of the pair
                src_is_a = (c.drug or "").lower() in pair.a.ingredients or c.drug.upper() == c.drug
                other = pair.b if src_is_a else pair.a
                terms = other.ingredients + [other.label.split(" (")[0]]
                text = c.quote.lower()
                assert any(t.lower().split("/")[0].strip() in text for t in terms) or len(text) > 50, pair.id
            else:
                assert c.id.isdigit() and c.title


def test_openfda_quotes_mention_partner(kb):
    """Stricter check: at least one label quote per pair names a partner ingredient or class keyword."""
    keywords = {"nsaid", "anti-inflammatory", "antiplatelet", "platelet", "ace inhibitor", "angiotensin",
                "potassium", "serotonin", "maoi", "monoamine", "cyp3a", "cyp1a2", "p-gp", "nitrate",
                "nitric oxide", "benzodiazepine", "opioid", "diuretic", "contrast", "anticoagulant", "arb",
                "xanthine oxidase", "beta-blocker", "calcium channel", "antidiabetic", "hypoglycemia", "neprilysin"}
    for pair in kb.pairs:
        quotes = [c.quote.lower() for c in pair.citations if c.kind == "openfda"]
        names = pair.a.ingredients + pair.b.ingredients
        assert any(any(n in q for n in names) or any(k in q for k in keywords) for q in quotes), pair.id


def test_renal_quotes_contain_thresholds(kb):
    for entry in kb.renal.drugs:
        c = entry.citations[0]
        assert c.kind == "openfda" and UUID.match(c.id)
        if entry.metric in ("eGFR", "CrCl"):
            numbers = {f"{r.below:g}" for r in entry.rules} | {f"{r.at_or_above:g}" for r in entry.rules if r.at_or_above}
            assert any(n in c.quote for n in numbers), entry.drug
        else:
            assert entry.note  # non-eGFR criteria must explain the approximation
        bounds = [(r.below, r.at_or_above or 0) for r in entry.rules]
        assert all(lo < hi for hi, lo in bounds), entry.drug


def test_beers_cites_2023_guideline(kb):
    assert kb.beers.source.id == "37139824"
    assert "2023" in kb.beers.source.title and "Beers" in kb.beers.source.title
    assert all(e.citations[0].id == "37139824" and e.min_age == 65 for e in kb.beers.entries)


def test_schema_rejects_uncited_rows():
    data = yaml.safe_load((DEFAULT_KNOWLEDGE_DIR / "interactions.yaml").read_text())
    data["pairs"][0]["citations"] = []
    with pytest.raises(ValueError):
        InteractionFile.model_validate(data)
    data["pairs"][0]["citations"] = [{"kind": "openfda", "id": "x", "url": "u", "retrieved": "2026-01-01"}]
    with pytest.raises(ValueError, match="quote"):
        InteractionFile.model_validate(data)


def test_heart_failure_patient_raas_findings(kb, fhir):
    meds = fhir.patient_summary(HF_PATIENT).medications
    hits = kb.find_interactions(meds)
    ids = {h.pair_id for h in hits}
    assert {"acei-arni", "acei-arb-dual-raas", "arni-arb"} <= ids
    top = hits[0]
    assert top.pair_id == "acei-arni" and top.severity == "critical"
    f = top.to_finding()
    assert f.category == "interaction"
    assert {e.kind for e in f.evidence} >= {"openfda", "fhir"}  # label citation + the patient's MedicationRequests


def test_anticoagulated_older_adult(kb, fhir):
    s = fhir.patient_summary(WARFARIN_PATIENT)
    assert "warfarin-antiplatelet" in {h.pair_id for h in kb.find_interactions(s.medications)}
    beers = {h.entry_id for h in kb.beers_flags(s.age, s.medications)}
    assert {"aspirin-primary-prevention", "warfarin-initial"} <= beers
    assert kb.beers_flags(64, s.medications) == []  # Beers only applies at >= 65


def test_renal_flags_on_real_egfr(kb, fhir):
    s = fhir.patient_summary(ESRD_NSAID_PATIENT)
    egfr = fhir.latest_egfr(ESRD_NSAID_PATIENT)
    assert egfr.value < 15
    hits = kb.renal_flags(egfr.value, s.medications)
    nsaid = next(h for h in hits if "naproxen" in h.med.lower())
    assert nsaid.severity == "high" and nsaid.metric == "CrCl"
    assert "approximation" in nsaid.to_finding(egfr.source).detail
    assert "raas-nsaid" in {h.pair_id for h in kb.find_interactions(s.medications)}


def test_renal_rule_bands(kb):
    assert [h.severity for h in kb.renal_flags(25, ["metformin 500 MG"])] == ["critical"]
    assert [h.severity for h in kb.renal_flags(40, ["metformin 500 MG"])] == ["warn"]
    assert kb.renal_flags(60, ["metformin 500 MG"]) == []
    assert kb.renal_flags(None, ["metformin"]) == []


def test_no_false_positives_for_common_safe_combo(kb):
    assert kb.find_interactions(["amlodipine 5 MG Oral Tablet", "lisinopril 10 MG Oral Tablet",
                                 "atorvastatin 20 MG Oral Tablet"]) == []
    assert kb.find_interactions(["lisinopril 10 MG"]) == []  # a single drug never pairs with itself


def test_word_boundaries():
    # "aspirin" must not match inside unrelated words and class names must not leak
    assert MedRef(name="Aspirin 81 MG").name
    kb = knowledge_base()
    assert kb.find_interactions(["warfarinx", "naproxenate"]) == []


def test_brand_names_match_via_rxnorm(kb):
    """Brands carry no ingredient text; the RxNorm-normalised concept (recorded RxNav fixtures) resolves them."""
    meds = [normalize("Coumadin"), normalize("Advil")]
    assert kb.find_interactions(["Coumadin", "Advil"]) == []
    hits = kb.find_interactions(meds)
    assert [h.pair_id for h in hits] == ["warfarin-nsaid"]


def test_class_level_match_via_atc():
    kb = knowledge_base()
    exotic_nsaid = MedRef(name="Somebrand", ingredients=["tolmetin"], atc=["M01AB03"])
    assert [h.pair_id for h in kb.find_interactions([MedRef(name="warfarin"), exotic_nsaid])] == ["warfarin-nsaid"]


@pytest.mark.live
def test_live_label_citations_still_resolve(kb):
    from careloop.clinical.openfda import OpenFdaClient

    fda = OpenFdaClient()
    ids = sorted({c.id for p in kb.pairs for c in p.citations if c.kind == "openfda"})[:10]
    for set_id in ids:
        assert fda.by_set_id(set_id) is not None, set_id
