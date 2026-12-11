"""FastAPI application: REST + Server-Sent Events over the CareLoop runtime.

Auth is bearer-token based with three roles (clinician, patient, admin) configured through env
(`careloop.config`). Patient tokens can be bound to one patient id; a patient principal can only
ever reach its own patient's endpoints. Every mutating call is audited.

SSE chat events: `node`, `finding`, `escalation`, `approval`, `token`, `done` (and `error`).
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Any, Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field

from careloop import __version__
from careloop.approvals import ApprovalConflict, Decision, outbox
from careloop.config import Settings, get_settings
from careloop.goals.heartbeat import run_heartbeat
from careloop.interfaces import call_tool, coerce_summary
from careloop.memory.buffer import append_note, list_buffer
from careloop.memory.consolidation import consolidate, forget_fact, list_facts
from careloop.memory.store import IsolationError, validate_patient_id
from careloop.models import MemoryNote
from careloop.runtime import Runtime, build_runtime

log = logging.getLogger(__name__)


# ----------------------------------------------------------------------------- auth
class Principal(BaseModel):
    role: Literal["clinician", "patient", "admin"]
    patient_id: str | None = None
    subject: str

    @property
    def actor(self) -> str:
        return self.subject


def _runtime(request: Request) -> Runtime:
    rt = getattr(request.app.state, "runtime", None)
    if rt is None:
        raise HTTPException(503, "runtime not ready")
    return rt


def principal(request: Request) -> Principal:
    settings: Settings = request.app.state.settings
    header = request.headers.get("authorization", "")
    scheme, _, token = header.partition(" ")
    if scheme.lower() != "bearer" or not token:
        raise HTTPException(401, "missing bearer token", headers={"WWW-Authenticate": "Bearer"})
    grant = settings.grant_for(token.strip())
    if grant is None:
        raise HTTPException(401, "invalid token", headers={"WWW-Authenticate": "Bearer"})
    fingerprint = hashlib.sha256(token.encode()).hexdigest()[:8]
    return Principal(role=grant.role, patient_id=grant.patient_id, subject=f"{grant.role}:{fingerprint}")  # type: ignore[arg-type]


def require(*roles: str):
    def dependency(p: Annotated[Principal, Depends(principal)]) -> Principal:
        if p.role not in roles:
            raise HTTPException(403, f"role {p.role} may not access this endpoint")
        return p
    return dependency


ClinicianDep = Annotated[Principal, Depends(require("clinician", "admin"))]
AnyoneDep = Annotated[Principal, Depends(require("clinician", "admin", "patient"))]
AdminDep = Annotated[Principal, Depends(require("admin"))]
DeciderDep = Annotated[Principal, Depends(require("clinician"))]


def patient_scope(patient_id: str, p: Principal) -> str:
    try:
        validate_patient_id(patient_id)
    except IsolationError as exc:
        raise HTTPException(422, str(exc)) from exc
    if p.role == "patient" and p.patient_id not in (None, patient_id):
        raise HTTPException(403, "patients can only access their own record")
    return patient_id


# ----------------------------------------------------------------------------- request models
class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    channel: str = Field(default="chat", pattern=r"^[a-z0-9_-]{1,32}$")
    stream: bool = True


class BriefIn(BaseModel):
    question: str = Field(default="Pre-visit brief", max_length=2000)


class GoalIn(BaseModel):
    title: str = Field(min_length=3, max_length=200)
    metric_code: str | None = Field(default=None, max_length=32)
    target: float | None = None
    comparator: Literal["lt", "le", "gt", "ge", "eq"] | None = None
    due: str | None = None


class GoalPatch(BaseModel):
    title: str | None = None
    metric_code: str | None = None
    target: float | None = None
    comparator: Literal["lt", "le", "gt", "ge", "eq"] | None = None
    due: str | None = None
    status: Literal["active", "met", "blocked", "dropped"] | None = None


class MemoryIn(BaseModel):
    text: str = Field(min_length=3, max_length=1000)
    kind: Literal["preference", "fact", "correction", "event"] = "fact"


class ForgetIn(BaseModel):
    reason: str = Field(default="requested", max_length=300)


class DecisionIn(BaseModel):
    decision: Literal["approve", "edit", "reject"]
    text: str | None = Field(default=None, max_length=8000)
    note: str | None = Field(default=None, max_length=1000)


class AdoptIn(BaseModel):
    settings: dict[str, Any] = Field(default_factory=dict)


class SubagentIn(BaseModel):
    payload: dict[str, Any] = Field(default_factory=dict)


# ----------------------------------------------------------------------------- app
def _sse(event: str, data: Any) -> bytes:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n".encode()


def create_app(runtime: Runtime | None = None, *, settings: Settings | None = None) -> FastAPI:
    settings = settings or (runtime.settings if runtime else get_settings())

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        owned = app.state.runtime is None
        if owned:
            app.state.runtime = await build_runtime(settings)
        try:
            yield
        finally:
            if owned:
                await app.state.runtime.aclose()

    app = FastAPI(title="CareLoop", version=__version__, lifespan=lifespan,
                  description="Persistent, clinician-in-the-loop healthcare agents. Decision support only; not a medical device.")
    app.state.runtime = runtime
    app.state.settings = settings
    app.add_middleware(CORSMiddleware, allow_origins=list(settings.cors_origins), allow_credentials=False,
                       allow_methods=["GET", "POST", "PATCH", "DELETE"], allow_headers=["Authorization", "Content-Type"])

    @app.exception_handler(IsolationError)
    async def _isolation(_: Request, exc: IsolationError):
        return JSONResponse({"detail": str(exc)}, status_code=422)

    # -- health / meta -------------------------------------------------------
    @app.get("/health")
    async def health(request: Request):
        rt = getattr(request.app.state, "runtime", None)
        return {
            "status": "ok" if rt else "starting", "version": __version__,
            "llm": rt.llm.mode if rt else None, "storage": rt.backend if rt else None,
            "checkpointer": rt.checkpointer_kind if rt else None, "clinical_tools": bool(rt and rt.tools is not None),
            "auth": "dev-tokens" if settings.uses_dev_tokens else "configured",
            "disclaimer": "Decision support for clinicians. Not a medical device.",
        }

    @app.get("/metrics")
    async def metrics(request: Request, p: AdminDep, format: Literal["json", "prometheus"] = "json"):
        rt = _runtime(request)
        rt.metrics.inc("api.metrics")
        if format == "prometheus":
            return PlainTextResponse(rt.metrics.prometheus())
        return {**rt.metrics.snapshot(), "llm": {"calls": rt.llm.stats.calls, "fallbacks": rt.llm.stats.fallbacks},
                "approvals_pending": len(await asyncio.to_thread(rt.approvals.pending))}

    @app.get("/agents")
    async def agents(request: Request, p: ClinicianDep):
        rt = _runtime(request)
        return {"agents": rt.registry.describe(), "subagents": rt.subagents.kinds()}

    @app.get("/agents/graph")
    async def agents_graph(request: Request, p: ClinicianDep):
        return {"mermaid": _runtime(request).supervisor.mermaid()}

    # -- patients ------------------------------------------------------------
    async def _tools(rt: Runtime):
        if rt.tools is None:
            raise HTTPException(503, "clinical tools are not configured")
        return rt.tools

    @app.get("/patients")
    async def patients(request: Request, p: ClinicianDep):
        rt = _runtime(request)
        return {"patients": await call_tool((await _tools(rt)).list_patients)}

    @app.get("/patients/{patient_id}/summary")
    async def summary(patient_id: str, request: Request, p: AnyoneDep):
        patient_scope(patient_id, p)
        rt = _runtime(request)
        tools = await _tools(rt)
        try:
            data = coerce_summary(await call_tool(tools.patient_summary, patient_id))
        except KeyError as exc:
            raise HTTPException(404, "patient not found") from exc
        rt.audit.append(p.actor, "patient.summary.read", patient_id=patient_id)
        return data.model_dump(mode="json")

    @app.post("/patients/{patient_id}/chat")
    async def chat(patient_id: str, body: ChatIn, request: Request, p: AnyoneDep):
        patient_scope(patient_id, p)
        rt = _runtime(request)
        rt.metrics.inc(f"api.chat.{p.role}")
        if not body.stream:
            outcome = await rt.supervisor.run(patient_id, body.message, role=p.role if p.role == "patient" else "clinician",
                                              channel=body.channel, actor=p.actor)
            return outcome.model_dump(mode="json")

        async def events() -> AsyncIterator[bytes]:
            try:
                async for ev in rt.supervisor.stream(patient_id, body.message, role=p.role if p.role == "patient" else "clinician",
                                                     channel=body.channel, actor=p.actor):
                    yield _sse(ev["event"], ev["data"])
            except Exception as exc:  # never leak internals into the stream
                log.exception("chat stream failed")
                yield _sse("error", {"message": "The assistant hit an internal error. Your care team has not been notified automatically.",
                                     "type": type(exc).__name__})

        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.get("/patients/{patient_id}/conversation")
    async def conversation(patient_id: str, request: Request, p: AnyoneDep, channel: str = "chat"):
        patient_scope(patient_id, p)
        return {"turns": await asyncio.to_thread(_runtime(request).supervisor.conversation, patient_id, channel)}

    @app.get("/patients/{patient_id}/outbox")
    async def patient_outbox(patient_id: str, request: Request, p: AnyoneDep):
        patient_scope(patient_id, p)
        return {"messages": await asyncio.to_thread(outbox, _runtime(request).store, patient_id)}

    @app.post("/patients/{patient_id}/brief")
    async def brief(patient_id: str, request: Request, p: ClinicianDep, body: BriefIn | None = None):
        patient_scope(patient_id, p)
        rt = _runtime(request)
        outcome = await rt.supervisor.run(patient_id, (body or BriefIn()).question, role="clinician", channel="brief",
                                          intent="brief", actor=p.actor)
        return outcome.model_dump(mode="json")

    # -- goals ---------------------------------------------------------------
    @app.get("/patients/{patient_id}/goals")
    async def list_goals(patient_id: str, request: Request, p: AnyoneDep):
        patient_scope(patient_id, p)
        goals = await asyncio.to_thread(_runtime(request).goals.list, patient_id)
        return {"goals": [g.model_dump(mode="json") for g in goals]}

    @app.post("/patients/{patient_id}/goals", status_code=201)
    async def create_goal(patient_id: str, body: GoalIn, request: Request, p: ClinicianDep):
        patient_scope(patient_id, p)
        try:
            goal = await asyncio.to_thread(_runtime(request).goals.create, patient_id, body.title, metric_code=body.metric_code,
                                           target=body.target, comparator=body.comparator, due=body.due, actor=p.actor)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return goal.model_dump(mode="json")

    @app.patch("/patients/{patient_id}/goals/{goal_id}")
    async def update_goal(patient_id: str, goal_id: str, body: GoalPatch, request: Request, p: ClinicianDep):
        patient_scope(patient_id, p)
        try:
            goal = await asyncio.to_thread(_runtime(request).goals.update, patient_id, goal_id, actor=p.actor,
                                           **body.model_dump(exclude_none=True))
        except KeyError as exc:
            raise HTTPException(404, "goal not found") from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return goal.model_dump(mode="json")

    @app.post("/patients/{patient_id}/goals/from-careplan")
    async def goals_from_careplan(patient_id: str, request: Request, p: ClinicianDep):
        patient_scope(patient_id, p)
        rt = _runtime(request)
        summary_ = coerce_summary(await call_tool((await _tools(rt)).patient_summary, patient_id))
        created = await asyncio.to_thread(rt.goals.ensure_from_summary, summary_, actor=p.actor)
        return {"created": [g.model_dump(mode="json") for g in created]}

    @app.post("/patients/{patient_id}/heartbeat")
    async def heartbeat(patient_id: str, request: Request, p: ClinicianDep):
        patient_scope(patient_id, p)
        rt = _runtime(request)
        result = await asyncio.to_thread(run_heartbeat, patient_id, tools=rt.tools, store=rt.store, audit=rt.audit,
                                         approvals=rt.approvals)
        return result.model_dump(mode="json")

    # -- memory --------------------------------------------------------------
    @app.get("/patients/{patient_id}/memory")
    async def memory(patient_id: str, request: Request, p: AnyoneDep, include_inactive: bool = False):
        patient_scope(patient_id, p)
        store = _runtime(request).store
        facts = await asyncio.to_thread(list_facts, store, patient_id, include_inactive=include_inactive and p.role != "patient")
        buffer = await asyncio.to_thread(list_buffer, store, patient_id)
        return {"facts": facts, "buffer": buffer}

    @app.post("/patients/{patient_id}/memory", status_code=201)
    async def add_memory(patient_id: str, body: MemoryIn, request: Request, p: AnyoneDep):
        patient_scope(patient_id, p)
        rt = _runtime(request)
        note = await asyncio.to_thread(append_note, rt.store, MemoryNote(patient_id=patient_id, text=body.text, kind=body.kind, source=p.actor))
        rt.audit.append(p.actor, "memory.append", patient_id=patient_id, resource=note.id, detail={"kind": body.kind})
        return note.model_dump(mode="json")

    @app.delete("/patients/{patient_id}/memory/{fact_id}")
    async def forget(patient_id: str, fact_id: str, request: Request, p: AnyoneDep, body: ForgetIn | None = None):
        patient_scope(patient_id, p)
        rt = _runtime(request)
        try:
            fact = await asyncio.to_thread(forget_fact, rt.store, patient_id, fact_id, actor=p.actor,
                                           reason=(body or ForgetIn()).reason, audit=rt.audit)
        except KeyError as exc:
            raise HTTPException(404, "memory fact not found") from exc
        return {"id": fact_id, "status": fact["status"]}

    @app.post("/patients/{patient_id}/memory/consolidate")
    async def consolidate_now(patient_id: str, request: Request, p: ClinicianDep):
        patient_scope(patient_id, p)
        rt = _runtime(request)
        report = await asyncio.to_thread(consolidate, rt.store, patient_id, audit=rt.audit, embedder=rt.store_handle.embedder)
        return report.model_dump(mode="json")

    # -- approvals -----------------------------------------------------------
    @app.get("/approvals")
    async def approvals(request: Request, p: ClinicianDep, status: str | None = Query(default="pending"), patient_id: str | None = None):
        rt = _runtime(request)
        status = None if status in (None, "all") else status
        items = await asyncio.to_thread(rt.approvals.list, status=status, patient_id=patient_id)
        return {"approvals": [a.model_dump(mode="json") for a in items]}

    @app.get("/approvals/{approval_id}")
    async def approval(approval_id: str, request: Request, p: ClinicianDep):
        item = await asyncio.to_thread(_runtime(request).approvals.get, approval_id)
        if item is None:
            raise HTTPException(404, "approval not found")
        return item.model_dump(mode="json")

    @app.post("/approvals/{approval_id}/decision")
    async def decide(approval_id: str, body: DecisionIn, request: Request, p: DeciderDep):
        rt = _runtime(request)
        try:
            outcome = await rt.approvals.decide(approval_id, Decision(action=body.decision, text=body.text, note=body.note), actor=p.actor)
        except KeyError as exc:
            raise HTTPException(404, "approval not found") from exc
        except ApprovalConflict as exc:
            raise HTTPException(409, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        rt.metrics.inc(f"approvals.{body.decision}")
        return outcome.model_dump(mode="json")

    # -- audit ---------------------------------------------------------------
    @app.get("/audit")
    async def audit(request: Request, p: AdminDep, patient_id: str | None = None, limit: int = Query(100, ge=1, le=1000),
                    after_seq: int = Query(0, ge=0)):
        rows = await asyncio.to_thread(_runtime(request).audit.entries, patient_id=patient_id, limit=limit, after_seq=after_seq)
        return {"entries": [e.model_dump(mode="json") for e in rows]}

    @app.get("/audit/verify")
    async def audit_verify(request: Request, p: AdminDep):
        return (await asyncio.to_thread(_runtime(request).audit.verify)).model_dump(mode="json")

    # -- playbooks -----------------------------------------------------------
    @app.get("/playbooks")
    async def playbooks(request: Request, p: ClinicianDep):
        return {"playbooks": [pb.public() for pb in _runtime(request).playbooks.values()]}

    @app.get("/patients/{patient_id}/playbooks")
    async def patient_playbooks(patient_id: str, request: Request, p: ClinicianDep):
        patient_scope(patient_id, p)
        items = await asyncio.to_thread(_runtime(request).scheduler.adoptions, patient_id)
        return {"adoptions": [a.model_dump(mode="json") for a in items]}

    @app.post("/patients/{patient_id}/playbooks/{name}")
    async def adopt(patient_id: str, name: str, request: Request, p: ClinicianDep, body: AdoptIn | None = None):
        patient_scope(patient_id, p)
        try:
            adoption = await asyncio.to_thread(_runtime(request).scheduler.adopt, patient_id, name, (body or AdoptIn()).settings, actor=p.actor)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return adoption.model_dump(mode="json")

    @app.delete("/patients/{patient_id}/playbooks/{name}")
    async def unadopt(patient_id: str, name: str, request: Request, p: ClinicianDep):
        patient_scope(patient_id, p)
        removed = await asyncio.to_thread(_runtime(request).scheduler.unadopt, patient_id, name, actor=p.actor)
        if not removed:
            raise HTTPException(404, "playbook not adopted")
        return {"removed": True}

    # -- background subagents --------------------------------------------------
    @app.post("/patients/{patient_id}/subagents/{kind}", status_code=202)
    async def submit_subagent(patient_id: str, kind: str, body: SubagentIn, request: Request, p: ClinicianDep):
        patient_scope(patient_id, p)
        try:
            task = await _runtime(request).subagents.submit(kind, patient_id, body.payload)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        return task.model_dump(mode="json")

    @app.get("/patients/{patient_id}/subagents/{task_id}")
    async def get_subagent(patient_id: str, task_id: str, request: Request, p: ClinicianDep):
        patient_scope(patient_id, p)
        task = _runtime(request).subagents.get(task_id, patient_id)
        if task is None:
            raise HTTPException(404, "task not found")
        return task.model_dump(mode="json")

    # -- web UI (static console + patient chat; the pages call the API above with a bearer token) --
    from careloop.ui import mount_ui

    mount_ui(app)

    return app


def app_factory() -> FastAPI:
    """Uvicorn factory: `uvicorn careloop.api:app_factory --factory`."""
    from careloop.observability import setup_logging

    settings = get_settings()
    setup_logging(settings.log_level)
    return create_app(settings=settings)
