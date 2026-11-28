"""Clinical-layer test config: every test replays recorded REAL API responses from tests/fixtures/http.

* Default: ``CARELOOP_FIXTURES=replay`` (no network; a missing fixture fails loudly).
* Re-record against the live APIs:  ``CARELOOP_FIXTURES=record pytest tests/clinical``
* Tests marked ``live`` hit the network and run only with ``CARELOOP_LIVE=1``.
"""
from __future__ import annotations

import os

import pytest

from careloop.clinical import http, openfda, pubmed, rxnorm
from careloop.clinical import tools as clinical_tools

FIXTURE_MODE = os.environ.get("CARELOOP_FIXTURES", "replay")
LIVE = os.environ.get("CARELOOP_LIVE", "").lower() in {"1", "true", "yes"}


def pytest_collection_modifyitems(config, items):
    if LIVE:
        return
    skip = pytest.mark.skip(reason="live API test (set CARELOOP_LIVE=1)")
    for item in items:
        if "live" in item.keywords:
            item.add_marker(skip)


def _reset_caches() -> None:
    http.reset_default_client()
    rxnorm._cached_normalize.cache_clear()
    openfda._cached_label.cache_clear()
    pubmed._cached_fetch.cache_clear()
    clinical_tools.set_fhir_client(None)


@pytest.fixture(autouse=True)
def fixture_mode(request, monkeypatch):
    mode = "live" if "live" in request.keywords else FIXTURE_MODE
    monkeypatch.setenv("CARELOOP_FIXTURES", mode)
    monkeypatch.setenv("CARELOOP_HTTP_CACHE", "0")  # never read/write the user's disk cache in tests
    monkeypatch.delenv("FHIR_BASE_URL", raising=False)
    _reset_caches()
    yield mode
    _reset_caches()
