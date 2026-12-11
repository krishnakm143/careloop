"""Composition root: builds every CareLoop component from `Settings` exactly once.

Postgres when `DATABASE_URL` is set (one sync pool shared by store / audit / approvals, one async
pool for the checkpointer, migrations applied on start), in-memory otherwise. The API, the worker
and the CLI all go through `build_runtime`, so they are wired identically.
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Any

from careloop.agents.registry import AgentRegistry, build_default_registry
from careloop.agents.subagents import SubagentRunner
from careloop.agents.supervisor import Supervisor, create_checkpointer
from careloop.approvals import ApprovalService, InMemoryApprovalRepository, PostgresApprovalRepository
from careloop.audit import InMemoryAuditLog, PostgresAuditLog
from careloop.config import Settings, get_settings
from careloop.goals.goals import GoalStore
from careloop.goals.heartbeat import run_heartbeat
from careloop.interfaces import call_tool
from careloop.llm import LLMClient
from careloop.memory.consolidation import consolidate_all
from careloop.memory.store import StoreHandle, create_store
from careloop.observability import Metrics
from careloop.playbooks.loader import Playbook, load_playbooks
from careloop.playbooks.scheduler import PlaybookScheduler
from careloop.safety.phi import register_names

log = logging.getLogger(__name__)
_UNSET: Any = object()


@dataclass
class Runtime:
    settings: Settings
    store_handle: StoreHandle
    audit: Any
    approvals: ApprovalService
    registry: AgentRegistry
    supervisor: Supervisor
    tools: Any
    llm: LLMClient
    metrics: Metrics
    subagents: SubagentRunner
    playbooks: dict[str, Playbook]
    scheduler: PlaybookScheduler
    backend: str = "memory"
    checkpointer_kind: str = "memory"
    _closers: list = field(default_factory=list)

    @property
    def store(self):
        return self.store_handle.store

    @property
    def goals(self) -> GoalStore:
        return GoalStore(self.store, self.audit)

    async def aclose(self) -> None:
        await self.subagents.shutdown()
        self.scheduler.shutdown()
        for closer in reversed(self._closers):
            try:
                res = closer()
                if asyncio.iscoroutine(res):
                    await res
            except Exception:  # pragma: no cover - best-effort shutdown
                log.exception("error during runtime shutdown")
        self.store_handle.close()


class RuntimeJobRunner:
    """Executes scheduled jobs against a runtime (used by `careloop worker`)."""

    def __init__(self, runtime: Runtime):
        self.rt = runtime

    async def heartbeat(self, patient_id: str):
        rt = self.rt
        result = await asyncio.to_thread(run_heartbeat, patient_id, tools=rt.tools, store=rt.store, audit=rt.audit,
                                         approvals=rt.approvals)
        rt.metrics.inc(f"heartbeat.{result.decision}")
        return result

    async def consolidation(self):
        reports = await asyncio.to_thread(consolidate_all, self.rt.store, audit=self.rt.audit, embedder=self.rt.store_handle.embedder)
        self.rt.metrics.inc("consolidation.runs")
        return reports

    async def playbook(self, patient_id: str, playbook: Playbook, settings: dict[str, Any]):
        outcome = await self.rt.supervisor.run(
            patient_id, playbook.render(settings), role="system", channel="playbook", actor=f"playbook:{playbook.name}",
            playbook={"name": playbook.name, "agent": playbook.agent, "audience": playbook.audience,
                      "approval_required": playbook.approval_required, "settings": settings},
        )
        self.rt.metrics.inc(f"playbook.{playbook.name}.{outcome.status}")
        return outcome


def _default_tools(settings: Settings, audit: Any):
    """`careloop.mcp_client.ClinicalTools` with an audit hook recording every tool call."""
    try:
        from careloop.mcp_client import ClinicalTools  # provided by the clinical layer
    except ImportError:
        log.warning("careloop.mcp_client not available; running without clinical tools")
        return None

    def on_call(tool: str, args: dict[str, Any], elapsed_ms: float, error: str | None) -> None:
        audit.append("system:tools", f"tool.{tool}", patient_id=args.get("patient_id"),
                     detail={"ms": round(elapsed_ms, 1), "error": error, "args": sorted(args)})

    try:
        return ClinicalTools(on_call=on_call)
    except Exception:
        log.exception("could not initialise ClinicalTools; running without clinical tools")
        return None


async def build_runtime(
    settings: Settings | None = None, *, tools: Any = _UNSET, registry: AgentRegistry | None = None,
    llm: LLMClient | None = None, scheduler=None,
) -> Runtime:
    settings = settings or get_settings()
    closers: list = []
    llm = llm or LLMClient(offline=settings.llm_offline)
    metrics = Metrics()
    owns_tools = tools is _UNSET

    if settings.database_url:
        from careloop.db import connect_pool, migrate

        pool = await asyncio.to_thread(connect_pool, settings.database_url)
        closers.append(pool.close)
        await asyncio.to_thread(migrate, pool)
        handle = await asyncio.to_thread(create_store, None, dims=settings.embed_dims, pool=pool)
        audit = PostgresAuditLog(pool)
        repo = PostgresApprovalRepository(pool)
        backend = "postgres"
    else:
        handle = create_store(None, dims=settings.embed_dims)
        audit = InMemoryAuditLog()
        repo = InMemoryApprovalRepository()
        backend = "memory"

    if owns_tools:
        tools = _default_tools(settings, audit)
        if tools is not None and hasattr(tools, "close"):
            closers.append(tools.close)

    checkpointer, close_cp = await create_checkpointer(settings.database_url, settings.sqlite_path)
    closers.append(close_cp)
    cp_kind = "postgres" if settings.database_url else "sqlite" if settings.sqlite_path else "memory"

    approvals = ApprovalService(repo, audit, store=handle.store)
    registry = registry or build_default_registry()
    subagents = SubagentRunner(store=handle.store, audit=audit)
    if "evidence" in registry:  # the PubMed researcher ships with the evidence agent
        from careloop.agents.evidence import register_subagents as register_evidence_subagents

        register_evidence_subagents(subagents)
    supervisor = Supervisor(registry=registry, store=handle.store, approvals=approvals, audit=audit, tools=tools, llm=llm,
                            checkpointer=checkpointer, metrics=metrics, subagents=subagents,
                            agent_timeout_s=settings.agent_timeout_s)
    subagents.deps.tools, subagents.deps.llm = tools, llm
    playbooks = load_playbooks(settings.skills_dir)
    runtime = Runtime(
        settings=settings, store_handle=handle, audit=audit, approvals=approvals, registry=registry, supervisor=supervisor,
        tools=tools, llm=llm, metrics=metrics, subagents=subagents, playbooks=playbooks,
        scheduler=PlaybookScheduler(handle.store, playbooks, None, scheduler=scheduler, timezone=settings.timezone,
                                    heartbeat_minutes=settings.heartbeat_minutes,
                                    consolidation_cron=settings.consolidation_cron, audit=audit),
        backend=backend, checkpointer_kind=cp_kind, _closers=closers,
    )
    runtime.scheduler.runner = RuntimeJobRunner(runtime)
    if tools is not None:
        try:
            patients = await call_tool(tools.list_patients)
            register_names(p.get("name") for p in patients if isinstance(p, dict) and p.get("name"))
        except Exception as exc:
            log.warning("could not list patients for PHI name registry: %s", exc)
    return runtime
