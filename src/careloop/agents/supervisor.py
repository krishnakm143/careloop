"""Supervisor graph: the single entry point every conversation, brief and playbook run goes through.

    START -> safety_gate --(red flag, patient)--> memory_writeback -> respond -> END
                 |
                 v
           context_loader -> router ==Send(fan-out)==> run_agent[*] -> approval -> output_guard
                                                                                     |
                                                       respond <- memory_writeback <-+

* `safety_gate`   deterministic red flags (fixed escalation message, no LLM), scope-request detection.
* `context_loader` FHIR summary (via ClinicalTools), patient-scoped memory recall, goals, history.
* `router`        explicit intent (brief / playbook) or LLM routing with a keyword fallback.
* `run_agent`     one task per selected agent via `Send`, so a brief runs agents in parallel; each
                  call has a timeout and failures degrade to a warning finding.
* `approval`      merges results; if any result needs approval (or the patient asked for
                  clinician-only advice, or a playbook demands it) it persists an
                  `ApprovalRequest` and calls `interrupt()`. `ApprovalService.decide` resumes it.
* `output_guard`  citations / numbers / scope; strips or annotates unsafe output.
* `memory_writeback` appends notes extracted from what the *patient* said.
* `respond`       finalises, records the conversation turn, audits, streams tokens.

Each supervisor run gets its own checkpoint thread `patient:<id>:<channel>:<run>`; the conversation
(`patient:<id>:<channel>`) is kept in the store. A run that waits for approval therefore never
blocks, or gets clobbered by, the next message, and it survives restarts with a durable
checkpointer (Postgres).
"""
from __future__ import annotations

import asyncio
import functools
import inspect
import logging
import re
import time
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Annotated, Any, Literal, TypedDict

from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, Send, interrupt
from pydantic import BaseModel, Field

from careloop.agents.registry import AgentContext, AgentDeps, AgentRegistry, AgentSpec, coerce_result
from careloop.approvals import ApprovalConflict, ApprovalService
from careloop.audit import AuditLog
from careloop.goals.goals import GoalStore
from careloop.interfaces import call_tool, coerce_summary
from careloop.memory.buffer import append_note, notes_from_message
from careloop.memory.store import patient_ns, search_memory, validate_patient_id
from careloop.models import AgentResult, ApprovalRequest, Finding, MemoryNote, NodeTiming, PatientSummary, SourceRef
from careloop.observability import Metrics
from careloop.safety.injection import detect_injection
from careloop.safety.output_guard import guard_output
from careloop.safety.redflags import detect_red_flags
from careloop.safety.scope import PATIENT_HANDOFF, detect_scope_request

log = logging.getLogger(__name__)

RESET = "__reset__"
_RUN_NS = uuid.UUID("3d0c5a1e-2b7f-4c1a-8e0d-5f6a7b8c9d01")
_SEVERITY_RANK = {"critical": 0, "high": 1, "warn": 2, "info": 3}
_KIND_PRIORITY = ["med_change", "order", "letter", "patient_message"]
HOLDING_PATIENT = "Thanks for your message. A member of your care team will review my reply before it is sent to you."
HOLDING_CLINICIAN = "Draft is waiting in the approval queue."
REJECTED_PATIENT = "Your care team has reviewed your message and will contact you directly."
MAX_HISTORY = 40

Status = Literal["answered", "escalated", "awaiting_approval", "rejected", "blocked", "error"]


# ----------------------------------------------------------------------------- state
def scoped_add(left: list | None, right: list | None) -> list:
    """List reducer that a node can reset by sending `[RESET, ...]` (new run on a reused thread)."""
    right = list(right or [])
    if right and right[0] == RESET:
        return right[1:]
    return list(left or []) + right


class SupervisorState(TypedDict, total=False):
    run_id: str
    thread_id: str
    conversation_id: str
    patient_id: str
    role: str
    actor: str
    audience: str
    channel: str
    message: str
    intent: str | None
    flags: dict[str, Any]
    escalation: dict[str, Any] | None
    context: dict[str, Any]
    route: dict[str, Any]
    results: Annotated[list[dict[str, Any]], scoped_add]
    draft: dict[str, Any] | None
    approval: dict[str, Any] | None
    guard: dict[str, Any] | None
    response: str | None
    status: str
    memory_written: int
    timings: Annotated[list[dict[str, Any]], scoped_add]


class SupervisorOutcome(BaseModel):
    run_id: str
    thread_id: str
    conversation_id: str
    patient_id: str
    status: Status
    response: str
    intent: str | None = None
    agents: list[str] = Field(default_factory=list)
    route_method: str | None = None
    findings: list[Finding] = Field(default_factory=list)
    citations: list[SourceRef] = Field(default_factory=list)
    approval_id: str | None = None
    approval_status: str | None = None
    escalation: dict[str, Any] | None = None
    guard: dict[str, Any] | None = None
    timings: list[dict[str, Any]] = Field(default_factory=list)
    total_ms: float = 0.0


class RouteDecision(BaseModel):
    agents: list[str]
    intent: str
    rationale: str


# ----------------------------------------------------------------------------- helpers
def _timed(name: str):
    def decorator(fn):
        @functools.wraps(fn)
        async def wrapper(self: Supervisor, state: SupervisorState):
            start = time.perf_counter()
            update = await fn(self, state) or {}
            ms = round((time.perf_counter() - start) * 1000, 2)
            if self.metrics:
                self.metrics.observe(f"node.{name}", ms)
            update["timings"] = [*(update.get("timings") or []), {"node": name, "ms": ms}]
            return update
        return wrapper
    return decorator


def _safe_writer():
    try:
        return get_stream_writer()
    except Exception:  # called outside a streaming run
        return lambda _event: None


def context_texts(context: dict[str, Any] | None, results: list[AgentResult] = ()) -> list[str]:
    """All source text an answer may draw numbers from (FHIR summary, memory, goals, cited labels)."""
    ctx = context or {}
    texts: list[str] = []
    summary = ctx.get("summary")
    if summary:
        s = PatientSummary.model_validate(summary)
        texts += [f"{o.display} {o.value} {o.unit or ''} {o.date or ''}" for o in s.observations]
        texts += [f"{m.name} {m.dose or ''} {m.frequency or ''} {m.authored or ''}" for m in s.medications]
        texts += [f"{c.display} {c.onset or ''}" for c in [*s.conditions, *s.allergies, *s.encounters, *s.careplans]]
        texts.append(f"age {s.age}")
    texts += [str(m.get("text", "")) for m in ctx.get("memories", [])]
    for g in ctx.get("goals", []):
        texts.append(f"{g.get('title')} {g.get('target')} {g.get('due') or ''}")
        texts += [f"{h.get('value', '')} {h.get('date', '')}" for h in g.get("history", []) if h.get("event") == "observation"]
    for r in results:
        texts += [c.label or "" for c in r.citations]
        texts += [e.label or "" for f in r.findings for e in f.evidence]
    return texts


def _drug_names(context: dict[str, Any] | None) -> list[str]:
    summary = (context or {}).get("summary") or {}
    return [m.get("name", "") for m in summary.get("medications", [])]


def merge_results(results: list[AgentResult]) -> dict[str, Any]:
    answered = [r for r in results if r.answer.strip()]
    if len(answered) == 1:
        answer = answered[0].answer
    else:
        answer = "\n\n".join(f"## {r.agent.replace('_', ' ').title()}\n{r.answer.strip()}" for r in answered)
    findings = sorted((f for r in results for f in r.findings), key=lambda f: _SEVERITY_RANK[f.severity])
    seen, citations = set(), []
    for c in (c for r in results for c in r.citations):
        if (c.kind, c.id) not in seen:
            seen.add((c.kind, c.id))
            citations.append(c)
    kinds = [r.approval_kind for r in results if r.needs_approval and r.approval_kind]
    return {
        "answer": answer, "findings": [f.model_dump(mode="json") for f in findings],
        "citations": [c.model_dump(mode="json") for c in citations], "agents": [r.agent for r in results],
        "needs_approval": any(r.needs_approval for r in results),
        "approval_kind": min(kinds, key=_KIND_PRIORITY.index) if kinds else None,
    }


_SPLIT = re.compile(r"(?<=[.!?])\s+")


def _strip_sentences(text: str, bad: set[str]) -> str:
    kept_lines = []
    for line in text.splitlines():
        parts = [p for p in _SPLIT.split(line) if p.strip()]
        kept = [p for p in parts if not any(b and (b in p or p.strip() in b) for b in bad)]
        if kept:
            kept_lines.append(" ".join(kept))
    return "\n".join(kept_lines).strip()


def _chunks(text: str, size: int = 6):
    words = re.split(r"(\s+)", text)
    buf: list[str] = []
    count = 0
    for w in words:
        buf.append(w)
        if w.strip():
            count += 1
        if count >= size:
            yield "".join(buf)
            buf, count = [], 0
    if buf and "".join(buf):
        yield "".join(buf)


KEYWORD_WEIGHTS = (("strong_keywords", 3.0), ("weak_keywords", 0.3))


def _kw_hits(keywords, message: str) -> int:
    return sum(1 for kw in keywords if re.search(rf"\b{re.escape(kw)}\b", message or "", re.I))


def keyword_score(spec: AgentSpec, message: str) -> float:
    """Keywords count 1; an agent may add `metadata["strong_keywords"]` (count 3, unambiguous phrases) and
    `metadata["weak_keywords"]` (count 0.3, e.g. drug names that appear in many kinds of question)."""
    score = float(_kw_hits(spec.keywords, message))
    for key, weight in KEYWORD_WEIGHTS:
        score += weight * _kw_hits(spec.metadata.get(key, ()), message)
    return score


def keyword_route(message: str, specs: list[AgentSpec]) -> list[str]:
    scores = {s.name: keyword_score(s, message) for s in specs}
    best = max(scores.values(), default=0)
    if best == 0:
        return ["general"] if any(s.name == "general" for s in specs) else [specs[0].name] if specs else ["general"]
    winners = sorted((n for n, sc in scores.items() if sc == best), key=lambda n: n == "general")
    return [winners[0]]


# ----------------------------------------------------------------------------- supervisor
class Supervisor:
    def __init__(
        self, *, registry: AgentRegistry, store, approvals: ApprovalService, audit: AuditLog, tools=None, llm=None,
        checkpointer=None, metrics: Metrics | None = None, subagents=None, agent_timeout_s: float = 60.0,
    ):
        from langgraph.checkpoint.memory import InMemorySaver

        self.registry = registry
        self.store = store
        self.approvals = approvals
        self.audit = audit
        self.tools = tools
        self.llm = llm
        self.metrics = metrics
        self.subagents = subagents
        self.agent_timeout_s = agent_timeout_s
        self.checkpointer = checkpointer if checkpointer is not None else InMemorySaver()
        self.graph = self._build().compile(checkpointer=self.checkpointer)
        approvals.attach_resumer(self.resume)

    # -- graph ---------------------------------------------------------------
    def _build(self) -> StateGraph:
        g = StateGraph(SupervisorState)
        g.add_node("safety_gate", self._safety_gate)
        g.add_node("context_loader", self._context_loader)
        g.add_node("router", self._router)
        g.add_node("run_agent", self._run_agent)
        g.add_node("approval", self._approval)
        g.add_node("output_guard", self._output_guard)
        g.add_node("memory_writeback", self._memory_writeback)
        g.add_node("respond", self._respond)
        g.add_edge(START, "safety_gate")
        g.add_conditional_edges(
            "safety_gate", lambda s: "memory_writeback" if s.get("escalation") else "context_loader",
            ["context_loader", "memory_writeback"],
        )
        g.add_edge("context_loader", "router")
        g.add_conditional_edges("router", self._dispatch, ["run_agent"])
        g.add_edge("run_agent", "approval")
        g.add_edge("approval", "output_guard")
        g.add_edge("output_guard", "memory_writeback")
        g.add_edge("memory_writeback", "respond")
        g.add_edge("respond", END)
        return g

    def mermaid(self) -> str:
        return self.graph.get_graph().draw_mermaid()

    # -- nodes ---------------------------------------------------------------
    @_timed("safety_gate")
    async def _safety_gate(self, state: SupervisorState) -> dict[str, Any]:
        message, audience = state["message"], state["audience"]
        flags = dict(state.get("flags") or {})
        red = detect_red_flags(message)
        update: dict[str, Any] = {
            "results": [RESET], "timings": [RESET], "escalation": None, "approval": None, "draft": None,
            "guard": None, "response": None, "status": "running", "memory_written": 0,
        }
        if audience == "patient":
            scope = detect_scope_request(message)
            flags["needs_clinician"] = scope.needs_clinician
            flags["scope_request"] = scope.model_dump()
        injection = detect_injection(message)
        if injection.flagged:
            flags["injection"] = injection.model_dump()
            self.audit.append(state.get("actor") or state["role"], "safety.injection", patient_id=state["patient_id"],
                              resource=state["run_id"], detail={"categories": injection.categories, "audience": audience})
            if self.metrics:
                self.metrics.inc("safety.injection")
        if red.escalate and audience == "patient":
            update.update(escalation=red.model_dump(), response=red.message, status="escalated")
            self.audit.append(state.get("actor") or "patient", "safety.escalation", patient_id=state["patient_id"],
                              resource=state["run_id"], detail={"level": red.level, "categories": red.categories,
                                                                "matched": [h.matched for h in red.hits]})
            if self.metrics:
                self.metrics.inc(f"escalations.{red.level}")
        elif red.escalate:
            flags["red_flags"] = {"level": red.level, "categories": red.categories}
        update["flags"] = flags
        return update

    @_timed("context_loader")
    async def _context_loader(self, state: SupervisorState) -> dict[str, Any]:
        pid, errors = state["patient_id"], []
        summary: PatientSummary | None = None
        if self.tools is not None:
            try:
                summary = coerce_summary(await call_tool(self.tools.patient_summary, pid))
            except Exception as exc:
                log.warning("patient summary unavailable for %s: %s", pid, exc)
                errors.append(f"patient_summary: {type(exc).__name__}")
        memories = await asyncio.to_thread(search_memory, self.store, pid, state["message"], limit=8)
        goals = await asyncio.to_thread(GoalStore(self.store).list, pid)
        history = await asyncio.to_thread(self._load_history, pid, state["conversation_id"])
        return {"context": {
            "summary": summary.model_dump(mode="json") if summary else None, "memories": memories,
            "goals": [g.model_dump(mode="json") for g in goals], "history": history[-10:], "errors": errors,
        }}

    @_timed("router")
    async def _router(self, state: SupervisorState) -> dict[str, Any]:
        audience, intent = state["audience"], state.get("intent")
        flags = state.get("flags") or {}
        available = self.registry.available(audience)  # type: ignore[arg-type]
        names = {s.name for s in available}
        if intent == "brief":
            agents = [s.name for s in self.registry.brief_agents(audience)] or ["general"]  # type: ignore[arg-type]
            return {"route": {"intent": "brief", "agents": agents, "method": "intent", "rationale": "pre-visit brief"}}
        if intent and intent.startswith("playbook:"):
            wanted = (flags.get("playbook") or {}).get("agent")
            agents = [wanted] if wanted in names else ["general"]
            return {"route": {"intent": intent, "agents": agents, "method": "playbook",
                              "rationale": f"playbook agent {wanted}" + ("" if wanted in names else " not registered; using general")}}
        if intent and (specs := self.registry.for_intent(intent, audience)):  # type: ignore[arg-type]
            return {"route": {"intent": intent, "agents": [specs[0].name], "method": "intent", "rationale": "explicit intent"}}
        if flags.get("injection") and audience == "patient":
            # never let an injection attempt pick the agent: the care coordinator answers with a fixed boundary reply
            agent = "care_coordinator" if "care_coordinator" in names else "general"
            return {"route": {"intent": "injection", "agents": [agent], "method": "safety",
                              "rationale": "prompt-injection screen: " + ", ".join(flags["injection"]["categories"])}}

        fallback_agents = keyword_route(state["message"], available)
        fallback = lambda: RouteDecision(agents=fallback_agents, intent="general", rationale="keyword")  # noqa: E731
        method = "keyword"
        decision = fallback()
        if self.llm is not None and not getattr(self.llm, "offline", True) and len(available) > 1:
            catalogue = "\n".join(f"- {s.name}: {s.description}" for s in available)
            decision = await asyncio.to_thread(
                self.llm.structured,
                "Route the user's message to the single best CareLoop agent (or several for a multi-part request). "
                "Answer only with agent names from the catalogue.",
                f"Audience: {audience}\nAgents:\n{catalogue}\n\nMessage: {state['message']}",
                RouteDecision, fallback, "low",
            )
            method = "llm" if decision.rationale != "keyword" else "keyword"
        agents = [a for a in dict.fromkeys(decision.agents) if a in names] or fallback_agents
        return {"route": {"intent": decision.intent, "agents": agents, "method": method, "rationale": decision.rationale}}

    def _dispatch(self, state: SupervisorState) -> list[Send]:
        ctx = state.get("context") or {}
        base = AgentContext(
            patient_id=state["patient_id"], thread_id=state["thread_id"], run_id=state["run_id"], message=state["message"],
            audience=state["audience"], role=state["role"], intent=(state.get("route") or {}).get("intent") or "general",  # type: ignore[arg-type]
            summary=ctx.get("summary"), memories=ctx.get("memories", []), goals=ctx.get("goals", []),
            history=ctx.get("history", []), playbook=(state.get("flags") or {}).get("playbook"), flags=state.get("flags") or {},
        ).model_dump(mode="json")
        agents = (state.get("route") or {}).get("agents") or ["general"]
        return [Send("run_agent", {"agent": name, "ctx": base}) for name in agents]

    async def _run_agent(self, payload: dict[str, Any]) -> dict[str, Any]:
        name, ctx = payload["agent"], AgentContext.model_validate(payload["ctx"])
        spec = self.registry.get(name)
        writer = _safe_writer()
        start = time.perf_counter()
        try:
            if spec is None:
                raise LookupError(f"agent {name!r} is not registered")
            timeout = spec.timeout_s or self.agent_timeout_s
            result = await asyncio.wait_for(self._invoke(spec, ctx, writer), timeout=timeout)
        except TimeoutError:
            result = AgentResult(agent=name, answer="", findings=[Finding(
                severity="warn", title=f"{name} agent timed out", detail="The agent did not answer in time; results are partial.",
                category="runtime")])
        except Exception as exc:
            log.exception("agent %s failed", name)
            result = AgentResult(agent=name, answer="", findings=[Finding(
                severity="warn", title=f"{name} agent failed", detail=f"{type(exc).__name__}; results are partial.",
                category="runtime")])
        ms = round((time.perf_counter() - start) * 1000, 2)
        result.trace.append(NodeTiming(node=f"agent:{name}", ms=ms))
        if self.metrics:
            self.metrics.observe(f"agent.{name}", ms)
        for f in result.findings:
            writer({"type": "finding", "agent": name, "finding": f.model_dump(mode="json")})
        return {"results": [result.model_dump(mode="json")], "timings": [{"node": f"agent:{name}", "ms": ms}]}

    async def _invoke(self, spec: AgentSpec, ctx: AgentContext, writer) -> AgentResult:
        if spec.graph is not None:
            deps = self._deps(writer)
            out = await spec.graph.ainvoke({"context": ctx.model_dump(mode="json")}, config={"configurable": {"careloop_deps": deps}})
            return coerce_result(out, spec.name)
        if inspect.iscoroutinefunction(spec.runner):
            return coerce_result(await spec.runner(ctx, self._deps(writer)), spec.name)
        buffered: list[dict[str, Any]] = []  # sync agents run in a thread: buffer their events
        result = await asyncio.to_thread(spec.runner, ctx, self._deps(buffered.append))
        for event in buffered:
            writer(event)
        return coerce_result(result, spec.name)

    def _deps(self, emit) -> AgentDeps:
        return AgentDeps(tools=self.tools, llm=self.llm, store=self.store, subagents=self.subagents, emit=emit)

    @_timed("approval")
    async def _approval(self, state: SupervisorState) -> dict[str, Any]:
        results = [AgentResult.model_validate(r) for r in state.get("results") or []]
        merged = merge_results(results)
        flags, audience = state.get("flags") or {}, state["audience"]
        needs = merged["needs_approval"] or bool(flags.get("force_approval")) or (
            audience == "patient" and bool(flags.get("needs_clinician")) and bool(merged["answer"].strip())
        )
        if not needs:
            return {"draft": merged, "approval": None}

        kind = merged["approval_kind"] or ("patient_message" if audience == "patient" else "letter")
        approval_id = uuid.uuid5(_RUN_NS, f"{state['run_id']}:approval").hex
        citations = [SourceRef.model_validate(c) for c in merged["citations"]]
        pre = guard_output(merged["answer"], citations, context_texts(state.get("context"), results),
                           audience=audience, drug_names=_drug_names(state.get("context")))  # type: ignore[arg-type]
        findings = [Finding.model_validate(f) for f in merged["findings"]]
        findings += [Finding(severity="warn", title="Output guard (pre-approval)", category="guard",
                             detail=i.detail + (f": {i.sentence}" if i.sentence else "")) for i in pre.issues]
        if flags.get("needs_clinician"):
            findings.append(Finding(severity="info", title="Patient asked for clinician-only advice", category="scope",
                                    detail="; ".join((flags.get("scope_request") or {}).get("matched", []))))
        req = ApprovalRequest(
            id=approval_id, patient_id=state["patient_id"], thread_id=state["thread_id"],
            agent="+".join(merged["agents"]) or "general", kind=kind, draft=merged["answer"],
            findings=findings, citations=citations,
        )
        await asyncio.to_thread(self.approvals.submit, req)
        decision = interrupt({"approval_id": approval_id, "patient_id": state["patient_id"], "kind": kind,
                              "agent": req.agent, "audience": audience, "draft": merged["answer"]})
        if not isinstance(decision, dict) or decision.get("approval_id") != approval_id:
            raise ApprovalConflict("resume value does not belong to this thread's pending approval")
        status = {"approve": "approved", "edit": "edited", "reject": "rejected"}[decision["decision"]]
        return {
            "draft": {**merged, "answer": decision.get("final_text") or ""},
            "approval": {"id": approval_id, "status": status, "decided_by": decision.get("decided_by"), "note": decision.get("note")},
        }

    @_timed("output_guard")
    async def _output_guard(self, state: SupervisorState) -> dict[str, Any]:
        draft, approval, audience = state.get("draft") or {}, state.get("approval"), state["audience"]
        if approval and approval["status"] == "rejected":
            note = f" Note: {approval['note']}" if approval.get("note") else ""
            response = REJECTED_PATIENT if audience == "patient" else f"Draft rejected by {approval.get('decided_by')}.{note}"
            return {"response": response, "status": "rejected", "guard": {"ok": True, "mode": "skipped_rejected"}}
        answer = draft.get("answer", "")
        results = [AgentResult.model_validate(r) for r in state.get("results") or []]
        citations = [SourceRef.model_validate(c) for c in draft.get("citations", [])]
        result = guard_output(answer, citations, context_texts(state.get("context"), results), audience=audience,  # type: ignore[arg-type]
                              drug_names=_drug_names(state.get("context")))
        guard = {**result.model_dump(), "mode": "pass"}
        status = "answered"
        response = answer
        if not result.ok:
            if approval and approval["status"] in {"approved", "edited"}:
                guard["mode"] = "advisory"  # clinician signed off: record, never rewrite their text
            elif audience == "patient":
                guard["mode"] = "enforced"
                if any(i.kind == "unknown_citation" for i in result.issues):
                    kept = ""
                else:
                    kept = _strip_sentences(answer, {i.sentence for i in result.issues if i.sentence})
                response = f"{kept}\n\n{PATIENT_HANDOFF}".strip() if kept else PATIENT_HANDOFF
                status = "answered" if kept else "blocked"
            else:
                guard["mode"] = "annotated"
                response = f"{answer}\n\n> Output guard: {result.summary()}. Verify flagged statements against the sources before acting."
        if self.metrics:
            self.metrics.inc(f"guard.{guard['mode']}")
        return {"response": response, "guard": guard, "status": status}

    @_timed("memory_writeback")
    async def _memory_writeback(self, state: SupervisorState) -> dict[str, Any]:
        pid, written = state["patient_id"], 0
        notes: list[MemoryNote] = []
        if state["role"] == "patient" and not (state.get("flags") or {}).get("injection"):
            notes = await asyncio.to_thread(notes_from_message, pid, state["message"], llm=self.llm, source=f"chat:{state['run_id']}")
        if state.get("escalation"):
            esc = state["escalation"]
            notes.append(MemoryNote(patient_id=pid, kind="event", source="safety_gate",
                                    text=f"Reported {esc.get('level')} red-flag symptoms ({', '.join(sorted({h['category'] for h in esc.get('hits', [])}))}); escalated to the care team."))
        for note in notes:
            await asyncio.to_thread(append_note, self.store, note)
            written += 1
        return {"memory_written": written}

    @_timed("respond")
    async def _respond(self, state: SupervisorState) -> dict[str, Any]:
        status = state.get("status") or "answered"
        status = "answered" if status == "running" else status
        response = state.get("response") or ""
        await asyncio.to_thread(self._append_history, state, response, status)
        route = state.get("route") or {}
        self.audit.append(state.get("actor") or state["role"], "supervisor.respond", patient_id=state["patient_id"],
                          resource=state["run_id"], detail={"intent": route.get("intent"), "agents": route.get("agents", []),
                                                            "status": status, "approval": (state.get("approval") or {}).get("id")})
        if self.metrics:
            self.metrics.inc(f"runs.{status}")
        writer = _safe_writer()
        for chunk in _chunks(response):
            writer({"type": "token", "text": chunk})
        return {"status": status}

    # -- conversation history --------------------------------------------------
    def _load_history(self, patient_id: str, conversation_id: str) -> list[dict[str, Any]]:
        item = self.store.get(patient_ns(patient_id, "conversations"), conversation_id)
        return list((item.value or {}).get("turns", [])) if item else []

    def _append_history(self, state: SupervisorState, response: str, status: str) -> None:
        pid, conv = state["patient_id"], state["conversation_id"]
        turns = self._load_history(pid, conv)
        now = datetime.now(UTC).isoformat()
        if not any(t.get("run_id") == state["run_id"] and t.get("role") == "user" for t in turns):
            turns.append({"role": state["role"], "speaker": "user", "text": state["message"], "at": now, "run_id": state["run_id"]})
        turns.append({"role": "assistant", "speaker": "assistant", "text": response, "status": status, "at": now, "run_id": state["run_id"]})
        self.store.put(patient_ns(pid, "conversations"), conv, {"patient_id": pid, "turns": turns[-MAX_HISTORY:]}, index=False)

    def conversation(self, patient_id: str, channel: str = "chat") -> list[dict[str, Any]]:
        return self._load_history(patient_id, f"patient:{patient_id}:{channel}")

    # -- public API ------------------------------------------------------------
    def _prepare(self, patient_id: str, message: str, *, role: str, channel: str, intent: str | None,
                 playbook: dict[str, Any] | None, actor: str | None) -> tuple[dict[str, Any], dict[str, Any]]:
        validate_patient_id(patient_id)
        if not re.match(r"^[a-z0-9_-]{1,32}$", channel):
            raise ValueError("channel must match [a-z0-9_-]{1,32}")
        run_id = uuid.uuid4().hex
        conversation_id = f"patient:{patient_id}:{channel}"
        thread_id = f"{conversation_id}:{run_id[:16]}"
        audience = "patient" if role == "patient" else "clinician"
        flags: dict[str, Any] = {}
        if playbook:
            audience = playbook.get("audience", audience)
            flags.update(playbook=playbook, force_approval=bool(playbook.get("approval_required")))
            intent = intent or f"playbook:{playbook.get('name')}"
        state = {
            "run_id": run_id, "thread_id": thread_id, "conversation_id": conversation_id, "patient_id": patient_id,
            "role": role, "actor": actor or role, "audience": audience, "channel": channel, "message": message,
            "intent": intent, "flags": flags,
        }
        config = {"configurable": {"thread_id": thread_id}, "run_name": "careloop.supervisor",
                  "metadata": {"run_id": run_id, "intent": intent or "auto", "audience": audience}}
        return state, config

    async def run(self, patient_id: str, message: str, *, role: str = "patient", channel: str = "chat",
                  intent: str | None = None, playbook: dict[str, Any] | None = None, actor: str | None = None) -> SupervisorOutcome:
        state, config = self._prepare(patient_id, message, role=role, channel=channel, intent=intent, playbook=playbook, actor=actor)
        start = time.perf_counter()
        await self.graph.ainvoke(state, config)
        return await self._outcome(config, (time.perf_counter() - start) * 1000)

    async def stream(self, patient_id: str, message: str, *, role: str = "patient", channel: str = "chat",
                     intent: str | None = None, actor: str | None = None) -> AsyncIterator[dict[str, Any]]:
        """Yield SSE-ready events: node, finding, escalation, approval, token, done."""
        state, config = self._prepare(patient_id, message, role=role, channel=channel, intent=intent, playbook=None, actor=actor)
        start = time.perf_counter()
        async for mode, chunk in self.graph.astream(state, config, stream_mode=["updates", "custom"]):
            if mode == "custom":
                event = dict(chunk)
                yield {"event": event.pop("type", "token"), "data": event}
                continue
            for node, update in chunk.items():
                if node == "__interrupt__":
                    for intr in update:
                        value = intr.value or {}
                        data = {"approval_id": value.get("approval_id"), "kind": value.get("kind"), "agent": value.get("agent"), "status": "pending"}
                        if role != "patient":
                            data["draft"] = value.get("draft")
                        yield {"event": "approval", "data": data}
                    holding = HOLDING_PATIENT if state["audience"] == "patient" else HOLDING_CLINICIAN
                    for piece in _chunks(holding):
                        yield {"event": "token", "data": {"text": piece}}
                    continue
                update = update or {}
                timing = next((t for t in reversed(update.get("timings") or []) if isinstance(t, dict)), None)
                data = {"node": node, "ms": timing["ms"] if timing else None}
                if node == "run_agent" and update.get("results"):
                    data["agent"] = update["results"][-1].get("agent")
                yield {"event": "node", "data": data}
                if node == "safety_gate" and update.get("escalation"):
                    esc = update["escalation"]
                    yield {"event": "escalation", "data": {"level": esc["level"], "category": esc["category"], "message": esc["message"]}}
        outcome = await self._outcome(config, (time.perf_counter() - start) * 1000)
        yield {"event": "done", "data": outcome.model_dump(mode="json")}

    async def resume(self, thread_id: str, payload: dict[str, Any]) -> dict[str, Any] | None:
        """Resume an interrupted run with a clinician decision. Returns the outcome, or None if nothing is pending."""
        config = {"configurable": {"thread_id": thread_id}}
        snapshot = await self.graph.aget_state(config)
        pending = list(getattr(snapshot, "interrupts", ()) or ())
        if not pending:
            return None
        if not any((i.value or {}).get("approval_id") == payload.get("approval_id") for i in pending):
            raise ApprovalConflict(f"thread {thread_id} is not waiting for approval {payload.get('approval_id')}")
        start = time.perf_counter()
        await self.graph.ainvoke(Command(resume=payload), config)
        return (await self._outcome(config, (time.perf_counter() - start) * 1000)).model_dump(mode="json")

    async def _outcome(self, config: dict[str, Any], total_ms: float) -> SupervisorOutcome:
        snapshot = await self.graph.aget_state(config)
        values: dict[str, Any] = dict(snapshot.values or {})
        interrupts = list(getattr(snapshot, "interrupts", ()) or ())
        route = values.get("route") or {}
        draft = values.get("draft") or {}
        if interrupts:
            value = interrupts[0].value or {}
            status: Status = "awaiting_approval"
            response = HOLDING_PATIENT if values.get("audience") == "patient" else HOLDING_CLINICIAN
            approval_id, approval_status = value.get("approval_id"), "pending"
            results = [AgentResult.model_validate(r) for r in values.get("results") or []]
            draft = merge_results(results)
        else:
            status = values.get("status") if values.get("status") in Status.__args__ else "answered"  # type: ignore[attr-defined]
            response = values.get("response") or ""
            approval = values.get("approval") or {}
            approval_id, approval_status = approval.get("id"), approval.get("status")
        return SupervisorOutcome(
            run_id=values.get("run_id", ""), thread_id=values.get("thread_id", ""), conversation_id=values.get("conversation_id", ""),
            patient_id=values.get("patient_id", ""), status=status, response=response, intent=route.get("intent") or values.get("intent"),
            agents=route.get("agents", []), route_method=route.get("method"),
            findings=[Finding.model_validate(f) for f in draft.get("findings", [])],
            citations=[SourceRef.model_validate(c) for c in draft.get("citations", [])],
            approval_id=approval_id, approval_status=approval_status, escalation=values.get("escalation"),
            guard=values.get("guard"), timings=[t for t in values.get("timings") or [] if isinstance(t, dict)],
            total_ms=round(total_ms, 2),
        )


# ----------------------------------------------------------------------------- checkpointers
async def create_checkpointer(database_url: str | None = None, sqlite_path: str | None = None):
    """Return `(checkpointer, aclose)`: AsyncPostgresSaver, AsyncSqliteSaver, or InMemorySaver."""
    if database_url:
        from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

        from careloop.db import connect_async_pool

        pool = await connect_async_pool(database_url)
        saver = AsyncPostgresSaver(pool)
        await saver.setup()
        return saver, pool.close
    if sqlite_path:
        import aiosqlite
        from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

        conn = await aiosqlite.connect(sqlite_path)
        saver = AsyncSqliteSaver(conn)
        await saver.setup()
        return saver, conn.close
    from langgraph.checkpoint.memory import InMemorySaver

    async def _noop() -> None:
        return None

    return InMemorySaver(), _noop
