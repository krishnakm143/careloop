"""Append-only, hash-chained audit log: tamper detection on both backends."""
import psycopg
import pytest

from careloop.audit import GENESIS, InMemoryAuditLog, PostgresAuditLog, compute_hash
from careloop.db import connect_pool, migrate


def _fill(log, n=5):
    for i in range(n):
        log.append("clinician:abc", "approval.approve", patient_id="pat-a", resource=f"r{i}",
                   detail={"i": i, "note": "called Ada at 617-555-0142"})


def test_chain_verifies_and_redacts():
    log = InMemoryAuditLog()
    _fill(log)
    result = log.verify()
    assert result.ok and result.checked == 5
    entries = log.entries()
    assert entries[0].prev_hash == GENESIS and entries[1].prev_hash == entries[0].hash
    assert "[PHONE]" in entries[0].detail["note"]  # PHI redacted before hashing


@pytest.mark.parametrize("tamper", ["edit", "delete", "reorder"])
def test_in_memory_tamper_detected(tamper):
    log = InMemoryAuditLog()
    _fill(log)
    if tamper == "edit":
        log._entries[2] = log._entries[2].model_copy(update={"actor": "attacker"})
        broken = 3
    elif tamper == "delete":
        del log._entries[2]
        broken = 3
    else:
        log._entries[1], log._entries[2] = log._entries[2], log._entries[1]
        broken = 2
    result = log.verify()
    assert not result.ok and result.broken_at == broken


def test_recomputing_hash_after_edit_still_breaks_chain():
    log = InMemoryAuditLog()
    _fill(log)
    e = log._entries[1]
    forged_detail = {"i": 99}
    forged = e.model_copy(update={"detail": forged_detail, "hash": compute_hash(e.seq, e.ts, e.actor, e.action, e.patient_id,
                                                                                    e.resource, forged_detail, e.prev_hash)})
    log._entries[1] = forged
    result = log.verify()
    assert not result.ok and result.broken_at == 3 and result.reason == "prev_hash mismatch"


def test_entries_filter_by_patient():
    log = InMemoryAuditLog()
    log.append("a", "x", patient_id="pat-a")
    log.append("a", "x", patient_id="pat-b")
    assert [e.patient_id for e in log.entries(patient_id="pat-b")] == ["pat-b"]


@pytest.mark.postgres
def test_postgres_append_only_and_tamper_detection(pg_url):
    pool = connect_pool(pg_url)
    try:
        migrate(pool)
        log = PostgresAuditLog(pool)
        _fill(log, 4)
        assert log.verify().ok and log.verify().checked == 4
        with pool.connection() as conn:
            with pytest.raises(psycopg.errors.RaiseException):
                conn.execute("UPDATE careloop_audit SET actor = 'attacker' WHERE seq = 2")
            with pytest.raises(psycopg.errors.RaiseException):
                conn.execute("DELETE FROM careloop_audit WHERE seq = 2")
            # a DBA bypassing the trigger is still caught by the hash chain
            conn.execute("ALTER TABLE careloop_audit DISABLE TRIGGER careloop_audit_no_mutation")
            conn.execute("UPDATE careloop_audit SET detail = '{\"i\": 42}'::jsonb WHERE seq = 2")
        result = log.verify()
        assert not result.ok and result.broken_at == 2 and result.reason == "entry content altered"
    finally:
        pool.close()


@pytest.mark.postgres
def test_postgres_concurrent_appends_keep_one_chain(pg_url):
    from concurrent.futures import ThreadPoolExecutor

    pool = connect_pool(pg_url, max_size=8)
    try:
        migrate(pool)
        log = PostgresAuditLog(pool)
        with ThreadPoolExecutor(8) as ex:
            list(ex.map(lambda i: log.append("worker", "tick", detail={"i": i}), range(40)))
        result = log.verify()
        assert result.ok and result.checked == 40
    finally:
        pool.close()
