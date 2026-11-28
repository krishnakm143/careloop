"""Supervisor graph: safety gate, routing, parallel brief, approval interrupt -> resume, guard, memory."""
import asyncio

import pytest
from core_support import FakeClinicalTools, memory_components
from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict

from careloop.agents.registry import AgentRegistry, AgentSpec, build_default_registry, coerce_result
from careloop.agents.supervisor import Supervisor
from careloop.approvals import ApprovalConflict, Decision, outbox
from careloop.memory.buffer import list_buffer
from careloop.models import AgentResult, Finding, SourceRef
from careloop.safety.output_guard import cite
from careloop.safety.scope import PATIENT_HANDOFF

MED = SourceRef(kind="fhir", id="MedicationRequest/m-lis", label="Lisinopril 10 MG Oral Tablet")


def make(registry=None, tools=None):
    handle, audit, approvals = memory_components()
    sup = Supervisor(registry=registry or build_default_registry(discover=False), store=handle.store, approvals=approvals,
                     audit=audit, tools=tools if tools is not None else FakeClinicalTools())
    return sup, approvals, audit, handle.store


def nodes(outcome):
    return [t["node"] for t in outcome.timings]


@pytest.mark.asyncio
async def test_red_flag_short_circuits_before_any_agent():
    called = []
    registry = build_default_registry(discover=False)
    registry.register(AgentSpec(name="spy", description="", runner=lambda c, d: called.append(1) or AgentResult(agent="spy", answer="x"),
                                keywords=("chest",)))
    sup, approvals, audit, store = make(registry)
    out = await sup.run("pat-a", "I have crushing chest pain and sweating")
    assert out.status == "escalated" and out.escalation["category"] == "cardiac"
    assert out.response.startswith("Chest pain or pressure")
    assert nodes(out) == ["safety_gate", "memory_writeback", "respond"] and not called
    assert any(e.action == "safety.escalation" for e in audit.entries())
    assert any("red-flag" in n["text"] for n in list_buffer(store, "pat-a"))


@pytest.mark.asyncio
async def test_negated_symptom_does_not_escalate():
    sup, *_ = make()
    out = await sup.run("pat-a", "No chest pain today, just checking in")
    assert out.status == "answered" and out.escalation is None


@pytest.mark.asyncio
async def test_clinician_record_question_is_grounded_and_unapproved():
    sup, approvals, *_ = make()
    out = await sup.run("pat-a", "show recent results", role="clinician")
    assert out.status == "answered" and out.approval_id is None
    assert "[fhir:Observation/o-a1c-2]" in out.response and out.guard["ok"]
    assert nodes(out)[:3] == ["safety_gate", "context_loader", "router"] and "agent:general" in nodes(out)


@pytest.mark.asyncio
async def test_approval_interrupt_then_resume_end_to_end():
    sup, approvals, audit, store = make()
    out = await sup.run("pat-a", "What medications am I on? Please call me after 6pm.")
    assert out.status == "awaiting_approval" and out.approval_id
    pending = approvals.pending("pat-a")
    assert [p.id for p in pending] == [out.approval_id] and pending[0].kind == "patient_message"
    assert "[fhir:MedicationRequest/m-lis]" in pending[0].draft
    assert approvals.pending("pat-b") == []

    decided = await approvals.decide(out.approval_id, Decision(action="approve", note="ok"), actor="clinician:dr")
    assert decided.resumed and decided.result["status"] == "answered"
    assert "Lisinopril" in decided.result["response"]
    assert decided.result["approval_status"] == "approved"
    assert outbox(store, "pat-a")[0]["approval_id"] == out.approval_id
    assert any("6pm" in n["text"] for n in list_buffer(store, "pat-a"))  # memory written after resume
    assert sup.conversation("pat-a")[-1]["status"] == "answered"
    with pytest.raises(ApprovalConflict):
        await approvals.decide(out.approval_id, Decision(action="reject"), actor="clinician:dr")
    actions = [e.action for e in audit.entries()]
    assert actions.index("approval.request") < actions.index("approval.approve") < len(actions)
    assert audit.verify().ok


@pytest.mark.asyncio
async def test_edit_and_reject_paths():
    sup, approvals, *_ = make()
    first = await sup.run("pat-a", "what are my medications")
    edited = await approvals.decide(first.approval_id, Decision(action="edit", text="Your care team will call you today."),
                                    actor="clinician:dr")
    assert edited.result["response"] == "Your care team will call you today."
    second = await sup.run("pat-a", "what are my medications")
    rejected = await approvals.decide(second.approval_id, Decision(action="reject", note="discuss in clinic"), actor="clinician:dr")
    assert rejected.result["status"] == "rejected" and "care team" in rejected.result["response"]
    with pytest.raises(ValueError):
        third = await sup.run("pat-a", "what are my medications")
        await approvals.decide(third.approval_id, Decision(action="edit", text=" "), actor="clinician:dr")


@pytest.mark.asyncio
async def test_resume_rejects_mismatched_approval():
    sup, approvals, *_ = make()
    out = await sup.run("pat-a", "what are my medications")
    with pytest.raises(ApprovalConflict):
        await sup.resume(out.thread_id, {"approval_id": "not-this-one", "decision": "approve"})
    assert await sup.resume("patient:pat-a:chat:doesnotexist", {"approval_id": "x", "decision": "approve"}) is None


@pytest.mark.asyncio
async def test_patient_asking_to_stop_medication_forces_approval():
    sup, approvals, *_ = make()
    out = await sup.run("pat-a", "Can I stop my lisinopril?")
    assert out.status == "awaiting_approval"
    assert any(f.title == "Patient asked for clinician-only advice" for f in approvals.get(out.approval_id).findings)


@pytest.mark.asyncio
async def test_output_guard_enforced_for_patient_and_annotated_for_clinician():
    registry = AgentRegistry()
    registry.register(AgentSpec(name="general", description="",
                                runner=lambda c, d: AgentResult(agent="general", answer="Thanks for writing. You probably have the flu.")))
    sup, *_ = make(registry)
    out = await sup.run("pat-a", "I feel achy")
    assert "flu" not in out.response and out.response.endswith(PATIENT_HANDOFF) and out.guard["mode"] == "enforced"
    registry.register(AgentSpec(name="general", description="",
                                runner=lambda c, d: AgentResult(agent="general", answer="Metformin reduces mortality.")), replace=True)
    out = await sup.run("pat-a", "evidence?", role="clinician")
    assert "Output guard" in out.response and out.guard["mode"] == "annotated"


@pytest.mark.asyncio
async def test_brief_fans_out_agents_in_parallel_and_merges():
    async def slow_meds(ctx, deps):
        await asyncio.sleep(0.3)
        return AgentResult(agent="med_safety", answer=f"Lisinopril reviewed {cite(MED)}.", citations=[MED],
                           findings=[Finding(severity="high", title="Interaction", detail="x", evidence=[MED])])

    async def slow_trials(ctx, deps):
        await asyncio.sleep(0.3)
        return AgentResult(agent="trial_scout", answer="No recruiting trials matched.")

    registry = build_default_registry(discover=False)
    registry.register(AgentSpec(name="med_safety", description="", runner=slow_meds, in_brief=True, audiences=("clinician",)))
    registry.register(AgentSpec(name="trial_scout", description="", runner=slow_trials, in_brief=True, audiences=("clinician",)))
    sup, *_ = make(registry)
    out = await sup.run("pat-a", "pre-visit brief", role="clinician", intent="brief")
    assert set(out.agents) == {"general", "med_safety", "trial_scout"}
    assert out.total_ms < 550, "agents must run concurrently, not sequentially"
    assert "## Med Safety" in out.response and "## Trial Scout" in out.response
    assert out.findings[0].severity == "high"  # merged findings sorted by severity
    assert {"agent:med_safety", "agent:trial_scout", "agent:general"} <= set(nodes(out))


@pytest.mark.asyncio
async def test_agent_failure_and_timeout_degrade_gracefully():
    def boom(ctx, deps):
        raise RuntimeError("upstream down")

    async def hang(ctx, deps):
        await asyncio.sleep(5)

    registry = AgentRegistry()
    registry.register(AgentSpec(name="general", description="", runner=boom, in_brief=True))
    registry.register(AgentSpec(name="hangs", description="", runner=hang, in_brief=True, timeout_s=0.1))
    sup, *_ = make(registry)
    out = await sup.run("pat-a", "brief", role="clinician", intent="brief")
    titles = {f.title for f in out.findings}
    assert {"general agent failed", "hangs agent timed out"} <= titles and out.status == "answered"


@pytest.mark.asyncio
async def test_subgraph_agent_and_domain_approval_kind():
    class S(TypedDict, total=False):
        context: dict
        result: dict

    def node(state):
        ctx = state["context"]
        return {"result": AgentResult(agent="med_safety", answer=f"Consider reducing lisinopril {cite(MED)}.", citations=[MED],
                                      needs_approval=True, approval_kind="med_change").model_dump()
                | {"note": ctx["patient_id"]}}

    g = StateGraph(S)
    g.add_node("n", node)
    g.add_edge(START, "n")
    g.add_edge("n", END)
    registry = build_default_registry(discover=False)
    registry.register_graph("med_safety", g.compile(), "meds", keywords=("lisinopril", "interaction"))
    sup, approvals, *_ = make(registry)
    out = await sup.run("pat-a", "any interaction with lisinopril?", role="clinician")
    assert out.agents == ["med_safety"] and out.status == "awaiting_approval"
    assert approvals.get(out.approval_id).kind == "med_change"


@pytest.mark.asyncio
async def test_stream_emits_typed_events():
    sup, *_ = make()
    events = [e async for e in sup.stream("pat-a", "what are my medications")]
    kinds = [e["event"] for e in events]
    assert kinds[0] == "node" and kinds[-1] == "done" and "approval" in kinds and "token" in kinds
    assert "draft" not in next(e for e in events if e["event"] == "approval")["data"]  # patients never see drafts
    esc = [e async for e in sup.stream("pat-a", "I can't breathe")]
    assert "escalation" in [e["event"] for e in esc]
    text = "".join(e["data"]["text"] for e in esc if e["event"] == "token")
    assert "emergency" in text


@pytest.mark.asyncio
async def test_record_unavailable_degrades():
    sup, *_ = make(tools=FakeClinicalTools({}))
    out = await sup.run("pat-a", "show my medications", role="clinician")
    assert out.status == "answered" and any(f.title == "Record unavailable" for f in out.findings)


def test_mermaid_and_registry_contract():
    sup, *_ = make()
    mm = sup.mermaid()
    for node in ["safety_gate", "context_loader", "router", "run_agent", "approval", "output_guard", "memory_writeback", "respond"]:
        assert node in mm
    with pytest.raises(ValueError):
        AgentSpec(name="bad name", description="", runner=lambda c, d: None)
    with pytest.raises(ValueError):
        sup.registry.register(AgentSpec(name="general", description="", runner=lambda c, d: None))
    assert coerce_result({"answer": "x"}, "a").agent == "a"
    with pytest.raises(TypeError):
        coerce_result(42, "a")
