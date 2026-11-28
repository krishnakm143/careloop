"""MCP server: tool listing and real round-trips through the official MCP client SDK (in-memory and stdio)."""
from __future__ import annotations

import asyncio
import json
import os
import sys

import pytest

from careloop.mcp_client import FORWARD_ENV_PREFIXES
from careloop.mcp_server import build_server

EXPECTED_TOOLS = {"fhir_list_patients", "fhir_patient_summary", "fhir_new_observations", "rxnorm_normalize",
                  "openfda_label", "pubmed_search", "pubmed_fetch", "trials_search", "knowledge_interactions",
                  "knowledge_renal", "knowledge_beers"}
HF_PATIENT = "2561f862-3e2e-bbce-98ea-ec0f70a39ed3"

mcp = pytest.importorskip("mcp")


def _payload(res) -> dict:
    structured = getattr(res, "structured_content", None) or getattr(res, "structuredContent", None)
    return structured if structured is not None else json.loads(res.content[0].text)


def test_tool_listing_and_descriptions():
    async def run():
        async with mcp.Client(build_server()) as client:
            return (await client.list_tools()).tools

    tools = asyncio.run(run())
    assert {t.name for t in tools} == EXPECTED_TOOLS
    for t in tools:
        assert t.description and len(t.description) > 80, t.name  # written for LLM callers
        assert (getattr(t, "input_schema", None) or getattr(t, "inputSchema", None))["type"] == "object"
    summary = next(t for t in tools if t.name == "fhir_patient_summary")
    assert "patient_id" in summary.input_schema["required"]


def test_in_memory_call_and_tool_error():
    async def run():
        async with mcp.Client(build_server()) as client:
            ok = await client.call_tool("knowledge_interactions",
                                        {"meds": ["warfarin 5 MG Oral Tablet", "naproxen 220 MG"], "normalize": False})
            bad = await client.call_tool("fhir_patient_summary", {"patient_id": "nope"})
            return ok, bad

    ok, bad = asyncio.run(run())
    assert [h["pair_id"] for h in _payload(ok)["hits"]] == ["warfarin-nsaid"]
    is_err = getattr(bad, "is_error", None)
    assert is_err if is_err is not None else bad.isError
    assert "unknown patient" in bad.content[0].text


def test_stdio_round_trip():
    """Spawn `python -m careloop.mcp_server` and talk to it over stdio with the MCP client SDK."""
    env = {k: v for k, v in os.environ.items() if k.startswith(FORWARD_ENV_PREFIXES)}
    env.update(CARELOOP_FIXTURES=os.environ.get("CARELOOP_FIXTURES", "replay"), CARELOOP_HTTP_CACHE="0")
    params = mcp.StdioServerParameters(command=sys.executable, args=["-m", "careloop.mcp_server"], env=env)

    async def run():
        async with mcp.Client(params) as client:
            names = {t.name for t in (await client.list_tools()).tools}
            summ = await client.call_tool("fhir_patient_summary", {"patient_id": HF_PATIENT, "key_labs_only": True})
            inter = await client.call_tool("knowledge_interactions", {"meds": _payload(summ)["medications"]})
            return names, _payload(summ), _payload(inter)

    names, summary, inter = asyncio.run(run())
    assert names == EXPECTED_TOOLS
    assert summary["patient_id"] == HF_PATIENT and summary["medications"]
    assert all(o["source"]["kind"] == "fhir" for o in summary["observations"])
    assert inter["hits"][0]["pair_id"] == "acei-arni"
