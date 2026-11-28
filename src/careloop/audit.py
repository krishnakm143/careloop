"""Append-only, hash-chained audit log.

Every entry stores `hash = sha256(canonical_json(seq, ts, actor, action, patient_id, resource,
detail, prev_hash))`, with `prev_hash` the hash of the previous entry (genesis: 64 zeros). Any
edit, deletion or re-ordering of past entries breaks the chain, and `verify()` reports the first
broken sequence number.

In Postgres the table additionally rejects UPDATE / DELETE / TRUNCATE with a trigger, and writers
serialise on an advisory transaction lock so concurrent appends cannot fork the chain. Details are
PHI-redacted *before* hashing, so the log itself never holds raw identifiers.
"""
from __future__ import annotations

import hashlib
import json
import threading
from datetime import UTC, datetime
from typing import Any, Protocol

from pydantic import BaseModel, Field

from careloop.safety.phi import PHIRedactor, default_redactor

GENESIS = "0" * 64


class AuditEntry(BaseModel):
    seq: int
    ts: str
    actor: str
    action: str
    patient_id: str | None = None
    resource: str | None = None
    detail: dict[str, Any] = Field(default_factory=dict)
    prev_hash: str
    hash: str


class AuditVerification(BaseModel):
    ok: bool
    checked: int
    head_hash: str = GENESIS
    broken_at: int | None = None
    reason: str | None = None


def _canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def compute_hash(seq: int, ts: str, actor: str, action: str, patient_id: str | None, resource: str | None,
                 detail: dict[str, Any], prev_hash: str) -> str:
    payload = _canonical({
        "seq": seq, "ts": ts, "actor": actor, "action": action, "patient_id": patient_id,
        "resource": resource, "detail": detail, "prev_hash": prev_hash,
    })
    return hashlib.sha256(payload.encode()).hexdigest()


def _verify_entries(entries) -> AuditVerification:
    prev, expected_seq, checked = GENESIS, 1, 0
    for e in entries:
        if e.seq != expected_seq:
            return AuditVerification(ok=False, checked=checked, head_hash=prev, broken_at=expected_seq,
                                     reason=f"sequence gap: expected {expected_seq}, found {e.seq}")
        if e.prev_hash != prev:
            return AuditVerification(ok=False, checked=checked, head_hash=prev, broken_at=e.seq, reason="prev_hash mismatch")
        recomputed = compute_hash(e.seq, e.ts, e.actor, e.action, e.patient_id, e.resource, e.detail, e.prev_hash)
        if recomputed != e.hash:
            return AuditVerification(ok=False, checked=checked, head_hash=prev, broken_at=e.seq, reason="entry content altered")
        prev, expected_seq, checked = e.hash, expected_seq + 1, checked + 1
    return AuditVerification(ok=True, checked=checked, head_hash=prev)


class AuditLog(Protocol):
    def append(self, actor: str, action: str, *, patient_id: str | None = None, resource: str | None = None,
               detail: dict[str, Any] | None = None) -> AuditEntry: ...

    def entries(self, *, patient_id: str | None = None, limit: int = 100, after_seq: int = 0) -> list[AuditEntry]: ...

    def verify(self) -> AuditVerification: ...


class _Base:
    def __init__(self, redactor: PHIRedactor | None = None):
        self.redactor = redactor or default_redactor()

    def _prepare(self, detail: dict[str, Any] | None) -> tuple[str, dict[str, Any]]:
        ts = datetime.now(UTC).isoformat(timespec="microseconds")
        clean = json.loads(_canonical(self.redactor.redact_obj(detail or {})))
        return ts, clean


class InMemoryAuditLog(_Base):
    def __init__(self, redactor: PHIRedactor | None = None):
        super().__init__(redactor)
        self._entries: list[AuditEntry] = []
        self._lock = threading.Lock()

    def append(self, actor, action, *, patient_id=None, resource=None, detail=None) -> AuditEntry:
        ts, clean = self._prepare(detail)
        with self._lock:
            seq = len(self._entries) + 1
            prev = self._entries[-1].hash if self._entries else GENESIS
            h = compute_hash(seq, ts, actor, action, patient_id, resource, clean, prev)
            entry = AuditEntry(seq=seq, ts=ts, actor=actor, action=action, patient_id=patient_id,
                               resource=resource, detail=clean, prev_hash=prev, hash=h)
            self._entries.append(entry)
            return entry

    def entries(self, *, patient_id=None, limit=100, after_seq=0) -> list[AuditEntry]:
        rows = [e for e in self._entries if e.seq > after_seq and (patient_id is None or e.patient_id == patient_id)]
        return rows[-limit:] if after_seq == 0 else rows[:limit]

    def verify(self) -> AuditVerification:
        return _verify_entries(list(self._entries))


class PostgresAuditLog(_Base):
    _LOCK_KEY = 0x0CA4E100  # constant advisory lock id for the audit chain

    def __init__(self, pool, redactor: PHIRedactor | None = None):
        super().__init__(redactor)
        self.pool = pool

    def append(self, actor, action, *, patient_id=None, resource=None, detail=None) -> AuditEntry:
        from psycopg.types.json import Jsonb

        ts, clean = self._prepare(detail)
        with self.pool.connection() as conn, conn.transaction():
            conn.execute("SELECT pg_advisory_xact_lock(%s)", (self._LOCK_KEY,))
            last = conn.execute("SELECT seq, hash FROM careloop_audit ORDER BY seq DESC LIMIT 1").fetchone()
            seq = (last["seq"] + 1) if last else 1
            prev = last["hash"] if last else GENESIS
            h = compute_hash(seq, ts, actor, action, patient_id, resource, clean, prev)
            conn.execute(
                "INSERT INTO careloop_audit (seq, ts, actor, action, patient_id, resource, detail, prev_hash, hash) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)",
                (seq, ts, actor, action, patient_id, resource, Jsonb(clean), prev, h),
            )
        return AuditEntry(seq=seq, ts=ts, actor=actor, action=action, patient_id=patient_id, resource=resource,
                          detail=clean, prev_hash=prev, hash=h)

    def entries(self, *, patient_id=None, limit=100, after_seq=0) -> list[AuditEntry]:
        where, params = ["seq > %s"], [after_seq]
        if patient_id is not None:
            where.append("patient_id = %s")
            params.append(patient_id)
        order = "DESC" if after_seq == 0 else "ASC"
        sql = f"SELECT * FROM careloop_audit WHERE {' AND '.join(where)} ORDER BY seq {order} LIMIT %s"
        with self.pool.connection() as conn:
            rows = conn.execute(sql, (*params, limit)).fetchall()
        out = [AuditEntry(**r) for r in rows]
        return sorted(out, key=lambda e: e.seq)

    def verify(self) -> AuditVerification:
        def stream():
            # server-side cursor inside a transaction: constant memory for long chains
            with self.pool.connection() as conn, conn.transaction(), conn.cursor(name="careloop_audit_verify") as cur:
                cur.itersize = 2000
                cur.execute("SELECT * FROM careloop_audit ORDER BY seq ASC")
                for row in cur:
                    yield AuditEntry(**row)

        return _verify_entries(stream())
