"""Background subagents (researcher / reviewer style) that run while the conversation continues.

A subagent is an async (or sync) function `fn(ctx: SubagentContext) -> dict`. `SubagentRunner`
runs submissions as asyncio tasks with bounded concurrency and a timeout, tracks status
(`queued -> running -> succeeded | failed | cancelled | timed_out`), persists every transition to
the patient-scoped store (`("patient", <id>, "subagents")`) so results survive a restart, and
calls an optional `on_done` callback (e.g. to push a `finding` event or write memory).

Ships with a deterministic `reviewer` (citation / number grounding check built on the output
guard). The PubMed `researcher` arrives with the evidence agent and registers itself here.
"""
from __future__ import annotations

import asyncio
import inspect
import logging
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from careloop.agents.registry import AgentDeps
from careloop.memory.store import patient_ns, validate_patient_id
from careloop.models import SourceRef
from careloop.safety.output_guard import guard_output

log = logging.getLogger(__name__)

TaskStatus = Literal["queued", "running", "succeeded", "failed", "cancelled", "timed_out"]
TERMINAL = {"succeeded", "failed", "cancelled", "timed_out"}


class SubagentTask(BaseModel):
    id: str
    kind: str
    patient_id: str
    status: TaskStatus = "queued"
    payload: dict[str, Any] = Field(default_factory=dict)
    result: dict[str, Any] | None = None
    error: str | None = None
    progress: str | None = None
    parent_run_id: str | None = None
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    started_at: str | None = None
    finished_at: str | None = None


@dataclass
class SubagentContext:
    task_id: str
    patient_id: str
    payload: dict[str, Any]
    deps: AgentDeps
    report_progress: Callable[[str], None] = field(default=lambda _msg: None)


SubagentFn = Callable[[SubagentContext], Awaitable[dict[str, Any]] | dict[str, Any]]


@dataclass
class _Registered:
    fn: SubagentFn
    description: str
    timeout_s: float | None


class SubagentRunner:
    def __init__(self, *, store=None, deps: AgentDeps | None = None, max_concurrency: int = 4, timeout_s: float = 300.0, audit=None):
        self.store = store
        self.deps = deps or AgentDeps(store=store)
        self.audit = audit
        self.timeout_s = timeout_s
        self._registry: dict[str, _Registered] = {}
        self._tasks: dict[str, SubagentTask] = {}
        self._handles: dict[str, asyncio.Task] = {}
        self._max_concurrency = max_concurrency
        self._semaphore: asyncio.Semaphore | None = None
        register_builtin_subagents(self)

    # -- registry
    def register(self, kind: str, fn: SubagentFn, *, description: str = "", timeout_s: float | None = None, replace: bool = False) -> None:
        if kind in self._registry and not replace:
            raise ValueError(f"subagent {kind!r} already registered")
        self._registry[kind] = _Registered(fn, description, timeout_s)

    def kinds(self) -> dict[str, str]:
        return {k: r.description for k, r in self._registry.items()}

    # -- lifecycle
    async def submit(self, kind: str, patient_id: str, payload: dict[str, Any] | None = None, *,
                     parent_run_id: str | None = None,
                     on_done: Callable[[SubagentTask], Any] | None = None) -> SubagentTask:
        validate_patient_id(patient_id)
        if kind not in self._registry:
            raise KeyError(f"unknown subagent {kind!r}; registered: {sorted(self._registry)}")
        if self._semaphore is None:
            self._semaphore = asyncio.Semaphore(self._max_concurrency)
        task = SubagentTask(id=uuid.uuid4().hex, kind=kind, patient_id=patient_id, payload=payload or {}, parent_run_id=parent_run_id)
        self._save(task)
        self._handles[task.id] = asyncio.create_task(self._run(task, on_done), name=f"subagent:{kind}:{task.id}")
        if self.audit:
            self.audit.append("system:subagents", "subagent.submit", patient_id=patient_id, resource=task.id, detail={"kind": kind})
        return task.model_copy()

    async def _run(self, task: SubagentTask, on_done) -> None:
        reg = self._registry[task.kind]
        assert self._semaphore is not None
        async with self._semaphore:
            task.status, task.started_at = "running", datetime.now(UTC).isoformat()
            self._save(task)

            def progress(msg: str) -> None:
                task.progress = msg
                self._save(task)

            ctx = SubagentContext(task_id=task.id, patient_id=task.patient_id, payload=task.payload, deps=self.deps, report_progress=progress)
            try:
                coro = reg.fn(ctx) if inspect.iscoroutinefunction(reg.fn) else asyncio.to_thread(reg.fn, ctx)
                out = await asyncio.wait_for(coro, timeout=reg.timeout_s or self.timeout_s)
                if inspect.isawaitable(out):
                    out = await out
                task.result, task.status = dict(out or {}), "succeeded"
            except asyncio.CancelledError:
                task.status = "cancelled"
            except TimeoutError:
                task.status, task.error = "timed_out", f"exceeded {reg.timeout_s or self.timeout_s:.0f}s"
            except Exception as exc:
                log.exception("subagent %s failed", task.kind)
                task.status, task.error = "failed", f"{type(exc).__name__}: {exc}"
            task.finished_at = datetime.now(UTC).isoformat()
            self._save(task)
        if on_done is not None:
            try:
                res = on_done(task.model_copy())
                if inspect.isawaitable(res):
                    await res
            except Exception:
                log.exception("subagent on_done callback failed")

    def _save(self, task: SubagentTask) -> None:
        self._tasks[task.id] = task
        if self.store is not None:
            self.store.put(patient_ns(task.patient_id, "subagents"), task.id, task.model_dump(mode="json"), index=False)

    # -- queries
    def get(self, task_id: str, patient_id: str | None = None) -> SubagentTask | None:
        if task_id in self._tasks:
            task = self._tasks[task_id]
            return task.model_copy() if patient_id in (None, task.patient_id) else None
        if self.store is not None and patient_id is not None:
            item = self.store.get(patient_ns(patient_id, "subagents"), task_id)
            if item is not None and item.value.get("patient_id") == patient_id:
                return SubagentTask.model_validate(item.value)
        return None

    def list(self, patient_id: str) -> list[SubagentTask]:
        validate_patient_id(patient_id)
        tasks = {t.id: t for t in self._tasks.values() if t.patient_id == patient_id}
        if self.store is not None:
            for item in self.store.search(patient_ns(patient_id, "subagents"), limit=200):
                if item.value.get("patient_id") == patient_id and item.key not in tasks:
                    tasks[item.key] = SubagentTask.model_validate(item.value)
        return sorted(tasks.values(), key=lambda t: t.created_at)

    async def wait(self, task_id: str, timeout: float | None = None) -> SubagentTask:
        handle = self._handles.get(task_id)
        if handle is not None:
            await asyncio.wait_for(asyncio.shield(handle), timeout=timeout)
        task = self.get(task_id)
        if task is None:
            raise KeyError(task_id)
        return task

    def cancel(self, task_id: str) -> bool:
        handle = self._handles.get(task_id)
        if handle is None or handle.done():
            return False
        handle.cancel()
        return True

    async def shutdown(self) -> None:
        pending = [h for h in self._handles.values() if not h.done()]
        for h in pending:
            h.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)


# ----------------------------------------------------------------------------- built-in reviewer
def review_citations(ctx: SubagentContext) -> dict[str, Any]:
    """Reviewer: checks a draft answer's claims against its citations and the supplied source texts."""
    p = ctx.payload
    citations = [SourceRef.model_validate(c) for c in p.get("citations", [])]
    ctx.report_progress(f"checking {len(citations)} citation(s)")
    result = guard_output(p.get("answer", ""), citations, p.get("context_texts", []), audience=p.get("audience", "clinician"))
    supported = result.cited_claims / result.claims if result.claims else 1.0
    return {
        "ok": result.ok, "claims": result.claims, "cited_claims": result.cited_claims,
        "supported_fraction": round(supported, 3), "issues": [i.model_dump() for i in result.issues],
    }


def register_builtin_subagents(runner: SubagentRunner) -> None:
    runner.register("reviewer", review_citations, description="Citation and number grounding check of a draft answer",
                    timeout_s=30, replace=True)
