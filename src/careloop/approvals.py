"""Clinician approval queue and resume of interrupted LangGraph threads.

Flow:
1. The supervisor's `approval` node calls `ApprovalService.submit(...)` with a deterministic id
   (derived from the run id), then `interrupt({...approval_id...})`. Because LangGraph re-runs a
   node from the top on resume, `submit` is idempotent: it never resets a decided request.
2. A clinician lists `pending()` and calls `decide(id, Decision(action=approve|edit|reject, ...))`.
3. `decide` transitions the request atomically (`pending` -> `approved|edited|rejected`; a second
   decision is rejected with `ApprovalConflict`), audits it, delivers approved patient messages to
   the patient outbox, and resumes the thread with `Command(resume=...)` through the registered
   resumer (the supervisor). Requests without an interrupted thread (e.g. heartbeat nudges) are
   simply decided and delivered.
"""
from __future__ import annotations

import logging
import threading
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any, Literal, Protocol

from langgraph.store.base import BaseStore
from pydantic import BaseModel

from careloop.audit import AuditLog
from careloop.memory.store import patient_ns
from careloop.models import ApprovalRequest

log = logging.getLogger(__name__)

Action = Literal["approve", "edit", "reject"]
_STATUS_FOR = {"approve": "approved", "edit": "edited", "reject": "rejected"}


class ApprovalConflict(RuntimeError):
    """The request was already decided (or does not accept this decision)."""


class Decision(BaseModel):
    action: Action
    text: str | None = None  # required for "edit"
    note: str | None = None


class DecisionOutcome(BaseModel):
    approval: ApprovalRequest
    resumed: bool = False
    result: dict[str, Any] | None = None
    resume_error: str | None = None


# ----------------------------------------------------------------------------- repositories
class ApprovalRepository(Protocol):
    def add_if_absent(self, req: ApprovalRequest) -> tuple[ApprovalRequest, bool]: ...

    def get(self, approval_id: str) -> ApprovalRequest | None: ...

    def list(self, *, status: str | None = None, patient_id: str | None = None, limit: int = 200) -> list[ApprovalRequest]: ...

    def transition(self, updated: ApprovalRequest, *, from_status: str = "pending") -> bool: ...


class InMemoryApprovalRepository:
    def __init__(self) -> None:
        self._items: dict[str, ApprovalRequest] = {}
        self._lock = threading.Lock()

    def add_if_absent(self, req: ApprovalRequest) -> tuple[ApprovalRequest, bool]:
        with self._lock:
            if req.id in self._items:
                return self._items[req.id], False
            self._items[req.id] = req.model_copy(deep=True)
            return req, True

    def get(self, approval_id: str) -> ApprovalRequest | None:
        item = self._items.get(approval_id)
        return item.model_copy(deep=True) if item else None

    def list(self, *, status=None, patient_id=None, limit=200) -> list[ApprovalRequest]:
        rows = [r for r in self._items.values() if (status is None or r.status == status)
                and (patient_id is None or r.patient_id == patient_id)]
        return [r.model_copy(deep=True) for r in sorted(rows, key=lambda r: r.created_at)[:limit]]

    def transition(self, updated: ApprovalRequest, *, from_status: str = "pending") -> bool:
        with self._lock:
            current = self._items.get(updated.id)
            if current is None or current.status != from_status:
                return False
            self._items[updated.id] = updated.model_copy(deep=True)
            return True


class PostgresApprovalRepository:
    def __init__(self, pool):
        self.pool = pool

    @staticmethod
    def _row(payload: dict) -> ApprovalRequest:
        return ApprovalRequest.model_validate(payload)

    def add_if_absent(self, req: ApprovalRequest) -> tuple[ApprovalRequest, bool]:
        from psycopg.types.json import Jsonb

        with self.pool.connection() as conn:
            row = conn.execute(
                "INSERT INTO careloop_approvals (id, patient_id, thread_id, agent, kind, status, created_at, payload) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s) ON CONFLICT (id) DO NOTHING RETURNING id",
                (req.id, req.patient_id, req.thread_id, req.agent, req.kind, req.status, req.created_at,
                 Jsonb(req.model_dump(mode="json"))),
            ).fetchone()
        if row:
            return req, True
        existing = self.get(req.id)
        assert existing is not None
        return existing, False

    def get(self, approval_id: str) -> ApprovalRequest | None:
        with self.pool.connection() as conn:
            row = conn.execute("SELECT payload FROM careloop_approvals WHERE id = %s", (approval_id,)).fetchone()
        return self._row(row["payload"]) if row else None

    def list(self, *, status=None, patient_id=None, limit=200) -> list[ApprovalRequest]:
        where, params = [], []
        if status:
            where.append("status = %s")
            params.append(status)
        if patient_id:
            where.append("patient_id = %s")
            params.append(patient_id)
        clause = f"WHERE {' AND '.join(where)}" if where else ""
        with self.pool.connection() as conn:
            rows = conn.execute(f"SELECT payload FROM careloop_approvals {clause} ORDER BY created_at ASC LIMIT %s",
                                (*params, limit)).fetchall()
        return [self._row(r["payload"]) for r in rows]

    def transition(self, updated: ApprovalRequest, *, from_status: str = "pending") -> bool:
        from psycopg.types.json import Jsonb

        with self.pool.connection() as conn:
            row = conn.execute(
                "UPDATE careloop_approvals SET status = %s, decided_at = now(), payload = %s "
                "WHERE id = %s AND status = %s RETURNING id",
                (updated.status, Jsonb(updated.model_dump(mode="json")), updated.id, from_status),
            ).fetchone()
        return row is not None


# ----------------------------------------------------------------------------- service
Resumer = Callable[[str, dict[str, Any]], Awaitable[dict[str, Any] | None]]


class ApprovalService:
    def __init__(self, repo: ApprovalRepository, audit: AuditLog, store: BaseStore | None = None):
        self.repo = repo
        self.audit = audit
        self.store = store
        self._resumer: Resumer | None = None

    def attach_resumer(self, resumer: Resumer) -> None:
        self._resumer = resumer

    # -- queue
    def submit(self, req: ApprovalRequest, *, actor: str = "system:supervisor") -> ApprovalRequest:
        stored, created = self.repo.add_if_absent(req)
        if created:
            self.audit.append(actor, "approval.request", patient_id=req.patient_id, resource=req.id,
                              detail={"agent": req.agent, "kind": req.kind, "thread_id": req.thread_id})
        return stored

    def get(self, approval_id: str) -> ApprovalRequest | None:
        return self.repo.get(approval_id)

    def pending(self, patient_id: str | None = None) -> list[ApprovalRequest]:
        return self.repo.list(status="pending", patient_id=patient_id)

    def list(self, *, status: str | None = None, patient_id: str | None = None) -> list[ApprovalRequest]:
        return self.repo.list(status=status, patient_id=patient_id)

    # -- decisions
    async def decide(self, approval_id: str, decision: Decision, *, actor: str) -> DecisionOutcome:
        req = self.repo.get(approval_id)
        if req is None:
            raise KeyError(approval_id)
        if req.status != "pending":
            raise ApprovalConflict(f"approval {approval_id} already {req.status}")
        if decision.action == "edit" and not (decision.text and decision.text.strip()):
            raise ValueError("an edit decision requires the edited text")
        final_text = {"approve": req.draft, "edit": (decision.text or "").strip(), "reject": None}[decision.action]
        updated = req.model_copy(update={
            "status": _STATUS_FOR[decision.action], "decided_by": actor, "decision_note": decision.note,
            "final_text": final_text,
        })
        if not self.repo.transition(updated):
            raise ApprovalConflict(f"approval {approval_id} was decided concurrently")
        self.audit.append(actor, f"approval.{decision.action}", patient_id=req.patient_id, resource=req.id,
                          detail={"kind": req.kind, "agent": req.agent, "note": decision.note or "",
                                  "edited": decision.action == "edit"})
        if final_text and req.kind == "patient_message":
            self._deliver(updated)

        outcome = DecisionOutcome(approval=updated)
        if self._resumer is not None:
            payload = {"approval_id": req.id, "decision": decision.action, "final_text": final_text,
                       "decided_by": actor, "note": decision.note}
            try:
                result = await self._resumer(req.thread_id, payload)
                outcome.resumed, outcome.result = result is not None, result
            except Exception as exc:  # decision is recorded; resume can be retried
                log.exception("resume failed for approval %s", req.id)
                outcome.resume_error = f"{type(exc).__name__}: {exc}"
        return outcome

    def _deliver(self, req: ApprovalRequest) -> None:
        if self.store is None:
            return
        self.store.put(patient_ns(req.patient_id, "outbox"), req.id, {
            "patient_id": req.patient_id, "approval_id": req.id, "text": req.final_text, "agent": req.agent,
            "approved_by": req.decided_by, "delivered_at": datetime.now(UTC).isoformat(),
        }, index=False)


def outbox(store: BaseStore, patient_id: str, limit: int = 50) -> list[dict]:
    items = store.search(patient_ns(patient_id, "outbox"), limit=limit)
    rows = [i.value for i in items if i.value.get("patient_id") == patient_id]
    return sorted(rows, key=lambda r: r.get("delivered_at") or "")
