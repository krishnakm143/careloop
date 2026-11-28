"""ClinicalTrials.gov v2 search, parsing and eligibility split."""
from __future__ import annotations

import pytest

from careloop.clinical.trials import TrialsClient, parse_age, split_eligibility


def test_search_with_patient_filters():
    trials = TrialsClient().search("type 2 diabetes", location="Massachusetts", age=62, sex="female", n=5)
    assert 1 <= len(trials) <= 5
    for t in trials:
        assert t.nct_id.startswith("NCT") and len(t.nct_id) == 11
        assert t.status == "RECRUITING"
        assert t.accepts(62, "female")
        assert t.source.kind == "trial" and t.source.id == t.nct_id
        assert t.url == f"https://clinicaltrials.gov/study/{t.nct_id}"
    assert any(t.inclusion and t.exclusion for t in trials)


def test_get_single_study_split():
    t = TrialsClient().get("NCT06065930")
    assert t.inclusion[0].startswith("Men and women of age")
    assert "Consent given to participate" in t.inclusion
    assert t.exclusion[0].startswith("First-degree relative with known T2D")
    assert not any("Exclusion Criteria" in i for i in t.inclusion)
    assert "<" in " ".join(t.inclusion)  # CT.gov markdown escapes ("\\<") are removed


def test_split_eligibility_variants():
    text = ("Key Inclusion Criteria:\n\n* Age 50 years or older\n* HbA1c \\>= 7.5%\n  documented within 3 months\n\n"
            "Key Exclusion Criteria:\n\n1. eGFR \\< 30\n2. Pregnancy")
    inc, exc = split_eligibility(text)
    assert inc == ["Age 50 years or older", "HbA1c >= 7.5% documented within 3 months"]
    assert exc == ["eGFR < 30", "Pregnancy"]
    inc, exc = split_eligibility("- Adults with heart failure\n- NYHA II-III")
    assert inc == ["Adults with heart failure", "NYHA II-III"] and exc == []


@pytest.mark.parametrize("text,years", [("18 Years", 18), ("6 Months", 0.5), ("N/A", None), (None, None)])
def test_parse_age(text, years):
    assert parse_age(text) == years
