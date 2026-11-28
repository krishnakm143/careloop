"""Per-patient scheduling of heartbeats, playbooks and the nightly consolidation.

Source of truth is the *adoption record* in the store (`("patient", <id>, "playbooks")`), holding
per-patient settings; APScheduler's job list is a projection of it. `sync()` rebuilds that
projection idempotently (deterministic job ids, unchanged jobs keep their next run time, orphans
are removed), so restarting the worker, or calling `adopt` twice, never duplicates a schedule.

Job ids: `heartbeat:<patient>`, `playbook:<patient>:<name>`, `consolidation:nightly`.

Cron expressions use standard crontab semantics (day-of-week 0/7 = Sunday). APScheduler 3.x
numbers weekdays from Monday, so numeric weekdays are translated to names before scheduling.
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
from datetime import UTC, datetime, timedelta
from typing import Any, Protocol
from zoneinfo import ZoneInfo

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.schedulers.base import BaseScheduler
from apscheduler.triggers.interval import IntervalTrigger
from langgraph.store.base import BaseStore
from pydantic import BaseModel, Field

from careloop.audit import AuditLog
from careloop.memory.store import patient_ns, validate_patient_id
from careloop.playbooks.loader import Playbook, cron_trigger

log = logging.getLogger(__name__)

CONSOLIDATION_JOB = "consolidation:nightly"
_ANCHOR = datetime(2026, 1, 1)


# ----------------------------------------------------------------------------- triggers
def heartbeat_trigger(patient_id: str, minutes: int, tz: str) -> IntervalTrigger:
    """Interval trigger with a deterministic per-patient phase, so heartbeats spread over the hour."""
    offset = int.from_bytes(hashlib.blake2b(patient_id.encode(), digest_size=4).digest(), "big") % (minutes * 60)
    start = _ANCHOR.replace(tzinfo=ZoneInfo(tz)) + timedelta(seconds=offset)
    return IntervalTrigger(minutes=minutes, start_date=start, timezone=tz)


def ensure_job(scheduler: BaseScheduler, job_id: str, func, trigger, *, kwargs: dict[str, Any] | None = None,
               name: str | None = None) -> str:
    """Add or update a job idempotently. Returns 'added', 'replaced' or 'unchanged'."""
    kwargs = kwargs or {}
    existing = scheduler.get_job(job_id)
    if existing is not None and repr(existing.trigger) == repr(trigger) and existing.kwargs == kwargs:
        return "unchanged"
    if existing is not None:
        scheduler.remove_job(job_id)  # also works for jobs pending before scheduler start
    scheduler.add_job(func, trigger, id=job_id, name=name or job_id, kwargs=kwargs, replace_existing=True,
                      coalesce=True, max_instances=1, misfire_grace_time=3600)
    return "added" if existing is None else "replaced"


# ----------------------------------------------------------------------------- models
class Adoption(BaseModel):
    patient_id: str
    playbook: str
    settings: dict[str, Any] = Field(default_factory=dict)
    enabled: bool = True
    adopted_at: str
    adopted_by: str
    expires_at: str | None = None
    last_run_at: str | None = None
    runs: int = 0

    def expired(self, now: datetime | None = None) -> bool:
        return bool(self.expires_at and datetime.fromisoformat(self.expires_at) <= (now or datetime.now(UTC)))


class SyncReport(BaseModel):
    added: list[str] = Field(default_factory=list)
    replaced: list[str] = Field(default_factory=list)
    unchanged: list[str] = Field(default_factory=list)
    removed: list[str] = Field(default_factory=list)

    def record(self, job_id: str, outcome: str) -> None:
        getattr(self, outcome).append(job_id)


class JobRunner(Protocol):
    async def heartbeat(self, patient_id: str) -> Any: ...

    async def consolidation(self) -> Any: ...

    async def playbook(self, patient_id: str, playbook: Playbook, settings: dict[str, Any]) -> Any: ...


# ----------------------------------------------------------------------------- scheduler
class PlaybookScheduler:
    def __init__(
        self, store: BaseStore, playbooks: dict[str, Playbook], runner: JobRunner | None = None, *,
        scheduler: BaseScheduler | None = None, timezone: str = "Asia/Kolkata", heartbeat_minutes: int = 60,
        consolidation_cron: str = "0 2 * * *", audit: AuditLog | None = None,
    ):
        self.store = store
        self.playbooks = playbooks
        self.runner = runner
        self.tz = timezone
        self.scheduler = scheduler or AsyncIOScheduler(timezone=timezone)
        self.heartbeat_minutes = heartbeat_minutes
        self.consolidation_cron = consolidation_cron
        self.audit = audit
        cron_trigger(consolidation_cron, timezone)  # validate early

    # -- adoption records ---------------------------------------------------
    def _ns(self, patient_id: str):
        return patient_ns(patient_id, "playbooks")

    def adoption(self, patient_id: str, name: str) -> Adoption | None:
        item = self.store.get(self._ns(patient_id), name)
        if item is None or item.value.get("patient_id") != patient_id:
            return None
        return Adoption.model_validate(item.value)

    def adoptions(self, patient_id: str | None = None) -> list[Adoption]:
        if patient_id is not None:
            items = self.store.search(self._ns(patient_id), limit=200)
            return [Adoption.model_validate(i.value) for i in items if i.value.get("patient_id") == patient_id]
        out: list[Adoption] = []
        for ns in self.store.list_namespaces(prefix=("patient",), suffix=("playbooks",), limit=100_000):
            if len(ns) == 3:
                out.extend(self.adoptions(ns[1]))
        return out

    def adopt(self, patient_id: str, name: str, settings: dict[str, Any] | None = None, *, actor: str = "clinician") -> Adoption:
        validate_patient_id(patient_id)
        pb = self.playbooks.get(name)
        if pb is None:
            raise KeyError(f"unknown playbook {name!r}")
        if pb.scope != "patient" or pb.schedule is None:
            raise ValueError(f"playbook {name!r} is not a schedulable per-patient playbook")
        settings = dict(settings or {})
        unknown = set(settings) - set(pb.settings) - {"schedule"}
        if unknown:
            raise ValueError(f"unknown settings for {name}: {sorted(unknown)}")
        if "schedule" in settings:
            cron_trigger(settings["schedule"], self.tz)  # validate per-patient schedule override
        existing = self.adoption(patient_id, name)
        now = datetime.now(UTC)
        adopted_at = datetime.fromisoformat(existing.adopted_at) if existing and existing.enabled else now
        merged = {**pb.settings, **(existing.settings if existing else {}), **settings}
        adoption = Adoption(
            patient_id=patient_id, playbook=name, settings=merged, enabled=True, adopted_at=adopted_at.isoformat(),
            adopted_by=existing.adopted_by if existing and existing.enabled else actor,
            expires_at=(adopted_at + timedelta(days=pb.active_for_days)).isoformat() if pb.active_for_days else None,
            last_run_at=existing.last_run_at if existing else None, runs=existing.runs if existing else 0,
        )
        self.store.put(self._ns(patient_id), name, adoption.model_dump(mode="json"), index=False)
        if self.audit:
            self.audit.append(actor, "playbook.adopt", patient_id=patient_id, resource=name, detail={"settings": merged})
        self._ensure_playbook_job(adoption)
        self.ensure_heartbeat(patient_id)
        return adoption

    def unadopt(self, patient_id: str, name: str, *, actor: str = "clinician") -> bool:
        adoption = self.adoption(patient_id, name)
        if adoption is None or not adoption.enabled:
            return False
        adoption.enabled = False
        self.store.put(self._ns(patient_id), name, adoption.model_dump(mode="json"), index=False)
        job_id = f"playbook:{patient_id}:{name}"
        if self.scheduler.get_job(job_id):
            self.scheduler.remove_job(job_id)
        if self.audit:
            self.audit.append(actor, "playbook.unadopt", patient_id=patient_id, resource=name)
        return True

    # -- jobs ---------------------------------------------------------------
    def _job_func(self):
        if isinstance(self.scheduler, AsyncIOScheduler):
            return self._execute
        return self._execute_sync

    def _ensure_playbook_job(self, adoption: Adoption) -> str:
        pb = self.playbooks[adoption.playbook]
        job_id = f"playbook:{adoption.patient_id}:{adoption.playbook}"
        if not adoption.enabled or adoption.expired():
            if self.scheduler.get_job(job_id):
                self.scheduler.remove_job(job_id)
                return "removed"
            return "unchanged"
        expr = adoption.settings.get("schedule") or pb.schedule
        end = datetime.fromisoformat(adoption.expires_at) if adoption.expires_at else None
        return ensure_job(self.scheduler, job_id, self._job_func(), cron_trigger(expr, self.tz, end_date=end),
                          kwargs={"kind": "playbook", "patient_id": adoption.patient_id, "playbook": adoption.playbook})

    def ensure_heartbeat(self, patient_id: str) -> str:
        """Exactly one heartbeat schedule per patient (idempotent)."""
        validate_patient_id(patient_id)
        return ensure_job(self.scheduler, f"heartbeat:{patient_id}", self._job_func(),
                          heartbeat_trigger(patient_id, self.heartbeat_minutes, self.tz),
                          kwargs={"kind": "heartbeat", "patient_id": patient_id})

    def ensure_consolidation(self) -> str:
        return ensure_job(self.scheduler, CONSOLIDATION_JOB, self._job_func(), cron_trigger(self.consolidation_cron, self.tz),
                          kwargs={"kind": "consolidation"})

    def sync(self, patient_ids: list[str] | tuple[str, ...] = ()) -> SyncReport:
        report = SyncReport()
        wanted = {CONSOLIDATION_JOB}
        report.record(CONSOLIDATION_JOB, self.ensure_consolidation())
        adoptions = self.adoptions()
        active_patients = set(patient_ids) | {a.patient_id for a in adoptions if a.enabled}
        for pid in sorted(active_patients):
            job_id = f"heartbeat:{pid}"
            wanted.add(job_id)
            report.record(job_id, self.ensure_heartbeat(pid))
        for adoption in adoptions:
            if adoption.playbook not in self.playbooks:
                log.warning("adoption of unknown playbook %s for %s ignored", adoption.playbook, adoption.patient_id)
                continue
            job_id = f"playbook:{adoption.patient_id}:{adoption.playbook}"
            outcome = self._ensure_playbook_job(adoption)
            if outcome != "removed" and adoption.enabled and not adoption.expired():
                wanted.add(job_id)
            report.record(job_id, outcome)
        for job in self.scheduler.get_jobs():
            if job.id.split(":", 1)[0] in {"heartbeat", "playbook", "consolidation"} and job.id not in wanted:
                self.scheduler.remove_job(job.id)
                report.record(job.id, "removed")
        return report

    def jobs(self) -> list[dict[str, Any]]:
        out = []
        for job in self.scheduler.get_jobs():
            nrt = getattr(job, "next_run_time", None)
            out.append({"id": job.id, "trigger": str(job.trigger), "next_run_time": nrt.isoformat() if nrt else None,
                        "kwargs": dict(job.kwargs)})
        return sorted(out, key=lambda j: j["id"])

    async def run_now(self, job_id: str) -> Any:
        job = self.scheduler.get_job(job_id)
        if job is None:
            raise KeyError(job_id)
        return await self._execute(**job.kwargs)

    def start(self, *, paused: bool = False) -> None:
        if not self.scheduler.running:
            self.scheduler.start(paused=paused)

    def shutdown(self) -> None:
        if self.scheduler.running:
            self.scheduler.shutdown(wait=False)

    # -- execution ----------------------------------------------------------
    def _execute_sync(self, **kwargs: Any) -> Any:
        return asyncio.run(self._execute(**kwargs))

    async def _execute(self, kind: str, patient_id: str | None = None, playbook: str | None = None) -> Any:
        if self.runner is None:
            log.warning("no job runner configured; skipping %s job", kind)
            return None
        try:
            if kind == "heartbeat":
                result = await self.runner.heartbeat(patient_id)  # type: ignore[arg-type]
            elif kind == "consolidation":
                result = await self.runner.consolidation()
            elif kind == "playbook":
                adoption = self.adoption(patient_id, playbook)  # type: ignore[arg-type]
                if adoption is None or not adoption.enabled or adoption.expired():
                    job_id = f"playbook:{patient_id}:{playbook}"
                    if self.scheduler.get_job(job_id):
                        self.scheduler.remove_job(job_id)
                    return None
                result = await self.runner.playbook(patient_id, self.playbooks[playbook], adoption.settings)  # type: ignore[arg-type,index]
                adoption.last_run_at, adoption.runs = datetime.now(UTC).isoformat(), adoption.runs + 1
                self.store.put(self._ns(patient_id), playbook, adoption.model_dump(mode="json"), index=False)  # type: ignore[arg-type]
            else:
                raise ValueError(f"unknown job kind {kind!r}")
        except Exception as exc:
            log.exception("scheduled %s job failed (patient=%s playbook=%s)", kind, patient_id, playbook)
            if self.audit:
                self.audit.append("system:scheduler", "job.error", patient_id=patient_id, resource=playbook or kind,
                                  detail={"kind": kind, "error": type(exc).__name__})
            return None
        return result

