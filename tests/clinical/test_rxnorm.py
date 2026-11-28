"""RxNorm normalisation against recorded real RxNav responses."""
from __future__ import annotations

import pytest

from careloop.clinical.rxnorm import RxNormClient, clean_drug_string, normalize


@pytest.fixture
def rx() -> RxNormClient:
    return RxNormClient()


def test_brand_name_resolves_to_ingredient_and_classes(rx):
    c = rx.normalize("Lipitor")
    assert c.matched_by == "exact" and c.tty == "BN"
    assert c.ingredient_names == ["atorvastatin"]
    assert "C10AA" in c.atc_codes
    assert "HMG-CoA Reductase Inhibitor" in c.epc_names
    assert c.source.kind == "rxnorm" and c.source.id == c.rxcui


def test_misspelling_uses_spelling_suggestions(rx):
    # approximateTerm ranks "merbromin" first for this typo; spelling + similarity picks metformin
    c = rx.normalize("metfromin")
    assert c.matched_by == "spelling"
    assert c.ingredient_names == ["metformin"] and c.rxcui == "6809"
    assert "A10BA" in c.atc_codes


def test_brand_with_dose_uses_approximate_match(rx):
    c = rx.normalize("Eliquis 5 mg")
    assert c.matched_by == "approximate"
    assert c.ingredient_names == ["apixaban"]
    assert any(code.startswith("B01AF") for code in c.atc_codes)


def test_misspelled_multiword(rx):
    c = rx.normalize("lisinipril 10 mg")
    assert c.ingredient_names == ["lisinopril"]
    assert "C09AA" in c.atc_codes


def test_synthea_clinical_drug_string_and_combination(rx):
    c = rx.normalize("Acetaminophen 325 MG / Oxycodone Hydrochloride 10 MG Oral Tablet")
    assert c.tty == "SCD"
    assert c.ingredient_names == ["acetaminophen", "oxycodone"]
    assert "Opioid Agonist" in c.epc_names


def test_known_rxcui_skips_name_lookup(rx):
    c = rx.normalize("warfarin sodium 5 MG Oral Tablet", rxcui="855332")
    assert c.matched_by == "rxcui" and c.ingredient_names == ["warfarin"]
    assert "B01AA" in c.atc_codes


def test_unknown_drug_returns_none_match(rx):
    c = rx.normalize("xyzzyq")
    assert not c.found and c.matched_by == "none" and c.ingredients == []


def test_module_level_cache_returns_copies():
    a = normalize("Coumadin")
    a.ingredients.clear()
    assert normalize("Coumadin").ingredient_names == ["warfarin"]


def test_clean_drug_string():
    assert clean_drug_string("  Eliquis 5   mg, ") == "Eliquis 5 mg"
