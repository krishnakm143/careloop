"""openFDA label lookup + section extraction against recorded real responses."""
from __future__ import annotations

import re

import pytest

from careloop.clinical.openfda import OpenFdaClient, find_mentions, parse_label, renal_text, select_sections

UUID = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")


@pytest.fixture
def fda() -> OpenFdaClient:
    return OpenFdaClient()


def test_warfarin_label_sections_and_source(fda):
    lab = fda.label("warfarin")
    assert lab is not None and UUID.match(lab.set_id)
    assert lab.generic_names == ["WARFARIN SODIUM"]  # single-ingredient product chosen
    assert lab.product_type == "HUMAN PRESCRIPTION DRUG"
    assert "bleeding" in lab.section("boxed_warning").lower()
    assert lab.source.kind == "openfda" and lab.source.id == lab.set_id
    assert lab.url.endswith(lab.set_id) and "dailymed" in lab.url
    hits = lab.mentions(["aspirin", "NSAID"], sections=("drug_interactions",))
    assert hits and hits[0].section == "drug_interactions" and "aspirin" in hits[0].text.lower()


def test_metformin_renal_section(fda):
    lab = fda.label("metformin")
    assert "METFORMIN" in lab.generic_names[0]
    assert re.search(r"eGFR.{0,60}30", lab.section("renal"))
    assert "contraindicated" in lab.section("contraindications").lower()


def test_exact_generic_for_combination_product(fda):
    lab = fda.label(generic="SACUBITRIL AND VALSARTAN")
    assert lab is not None and lab.generic_names == ["SACUBITRIL AND VALSARTAN"]
    assert find_mentions(lab, ["ACE inhibitor"], sections=("contraindications",))


def test_unknown_ingredient_returns_none(fda):
    assert fda.label("notarealdrugname") is None


def test_select_sections_truncates(fda):
    lab = fda.label("warfarin")
    out = select_sections(lab, ("boxed_warning", "drug_interactions"), max_chars=200)
    assert set(out) == {"boxed_warning", "drug_interactions"}
    assert all(len(v) <= 200 + len(" …[truncated]") for v in out.values())


def test_parse_label_offline():
    raw = {
        "set_id": "00000000-0000-0000-0000-000000000000", "effective_time": "20250101",
        "openfda": {"generic_name": ["DEMO"], "brand_name": ["Demo"], "rxcui": ["1"], "product_type": ["HUMAN PRESCRIPTION DRUG"]},
        "contraindications": ["4 CONTRAINDICATIONS Severe renal impairment (eGFR below 30 mL/min/1.73 m2)."],
        "drug_interactions": ["7 DRUG INTERACTIONS Nonsteroidal anti-inflammatory drugs (NSAIDs) increase bleeding."],
    }
    lab = parse_label(raw)
    assert "eGFR below 30" in lab.section("renal")
    assert renal_text(raw) == lab.section("renal")
    assert find_mentions(lab, "NSAID")[0].section == "drug_interactions"
    assert not find_mentions(lab, "aspirin")
