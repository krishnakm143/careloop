"""ClinicalTools returns identical results in-process and over MCP (stdio subprocess)."""
from __future__ import annotations

import os
import sys

import pytest

from careloop.mcp_client import ClinicalTools, InProcessTransport, McpTransport, ToolCallError, make_transport

pytest.importorskip("mcp")
HF_PATIENT = "2561f862-3e2e-bbce-98ea-ec0f70a39ed3"
WARFARIN_PATIENT = "97983629-5546-c21b-9e5a-3b72e7ea4ce3"


@pytest.fixture(scope="module")
def mcp_tools():
    env = {"CARELOOP_FIXTURES": os.environ.get("CARELOOP_FIXTURES") or "replay", "CARELOOP_HTTP_CACHE": "0"}
    tools = ClinicalTools(McpTransport(command=sys.executable, extra_env=env))
    yield tools
    tools.close()


@pytest.fixture
def local_tools():
    return ClinicalTools("inprocess")


def dump(x):
    if isinstance(x, list):
        return [dump(i) for i in x]
    return x.model_dump(mode="json") if hasattr(x, "model_dump") else x


CALLS = [
    ("list_patients", (), {}),
    ("patient_summary", (HF_PATIENT,), {}),
    ("patient_summary", (WARFARIN_PATIENT,), {"key_labs_only": True, "include_inactive_meds": True}),
    ("new_observations", (WARFARIN_PATIENT, "2026-06-01"), {}),
    ("normalize_drug", ("Lipitor",), {}),
    ("normalize_drug", ("metfromin",), {}),
    ("label", ("warfarin",), {}),
    ("pubmed_fetch", (["37139824"],), {}),
    ("trials_search", ("type 2 diabetes",), {"location": "Massachusetts", "age": 62, "sex": "female", "n": 5}),
]


@pytest.mark.parametrize("method,args,kwargs", CALLS, ids=[f"{c[0]}-{i}" for i, c in enumerate(CALLS)])
def test_parity(mcp_tools, local_tools, method, args, kwargs):
    a = getattr(local_tools, method)(*args, **kwargs)
    b = getattr(mcp_tools, method)(*args, **kwargs)
    assert type(a) is type(b)
    assert dump(a) == dump(b)


def test_parity_knowledge_on_patient_meds(mcp_tools, local_tools):
    s = local_tools.patient_summary(HF_PATIENT)
    egfr = s.latest("33914-3").value
    for method, args in (("interactions", (s.medications,)), ("renal_flags", (egfr, s.medications)),
                         ("beers_flags", (70, s.medications))):
        assert dump(getattr(local_tools, method)(*args)) == dump(getattr(mcp_tools, method)(*args)), method
    hits = local_tools.interactions(s.medications)
    assert hits[0].pair_id == "acei-arni"
    assert any(e.kind == "fhir" for e in hits[0].to_finding().evidence)  # FHIR provenance survives the wire


def test_errors_are_uniform(mcp_tools, local_tools):
    for tools in (local_tools, mcp_tools):
        with pytest.raises(ToolCallError, match="unknown patient"):
            tools.patient_summary("nope")
    assert sorted(mcp_tools.tools()) == sorted(local_tools.tools())


def test_transport_selection(monkeypatch):
    monkeypatch.setenv("CARELOOP_TOOLS", "inprocess")
    assert isinstance(make_transport(), InProcessTransport)
    monkeypatch.setenv("CARELOOP_TOOLS", "mcp")
    assert isinstance(make_transport(), McpTransport)
    monkeypatch.setenv("CARELOOP_TOOLS", "carrier-pigeon")
    with pytest.raises(ValueError):
        make_transport()


def test_on_call_hook_records_calls(local_tools):
    seen = []
    tools = ClinicalTools("inprocess", on_call=lambda tool, args, ms, err: seen.append((tool, err)))
    tools.list_patients()
    with pytest.raises(ToolCallError):
        tools.patient_summary("nope")
    assert seen[0] == ("fhir_list_patients", None)
    assert seen[1][0] == "fhir_patient_summary" and "unknown patient" in seen[1][1]
