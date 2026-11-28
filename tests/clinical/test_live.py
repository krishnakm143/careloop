"""Smoke tests against the real public APIs (skipped unless CARELOOP_LIVE=1)."""
from __future__ import annotations

import pytest

from careloop.clinical.openfda import OpenFdaClient
from careloop.clinical.pubmed import PubMedClient
from careloop.clinical.rxnorm import RxNormClient
from careloop.clinical.trials import TrialsClient

pytestmark = pytest.mark.live


def test_live_rxnav():
    assert RxNormClient().normalize("Zocor").ingredient_names == ["simvastatin"]


def test_live_openfda():
    lab = OpenFdaClient().label("clopidogrel")
    assert lab and "omeprazole" in lab.section("drug_interactions").lower()


def test_live_pubmed():
    assert PubMedClient().search("metformin lactic acidosis renal impairment", n=2)


def test_live_trials():
    assert all(t.nct_id.startswith("NCT") for t in TrialsClient().search("heart failure", n=3))
