"""Postgres-backed runtime: approvals and interrupted threads survive a process restart."""
import pytest
from core_support import FakeClinicalTools

from careloop.approvals import Decision
from careloop.config import Settings
from careloop.memory.store import search_memory
from careloop.runtime import build_runtime

pytestmark = pytest.mark.postgres


@pytest.mark.asyncio
async def test_interrupt_survives_restart_and_resumes(pg_url):
    settings = Settings.from_env({"DATABASE_URL": pg_url, "LLM_OFFLINE": "1"})
    rt = await build_runtime(settings, tools=FakeClinicalTools())
    assert rt.backend == "postgres" and rt.checkpointer_kind == "postgres"
    out = await rt.supervisor.run("pat-a", "What medications am I on? I prefer text messages.")
    assert out.status == "awaiting_approval"
    await rt.aclose()  # "process restart"

    rt2 = await build_runtime(settings, tools=FakeClinicalTools())
    try:
        pending = rt2.approvals.pending("pat-a")
        assert [p.id for p in pending] == [out.approval_id]
        decided = await rt2.approvals.decide(out.approval_id, Decision(action="approve"), actor="clinician:dr")
        assert decided.resumed and decided.result["status"] == "answered"
        assert "Lisinopril" in decided.result["response"]
        assert rt2.approvals.get(out.approval_id).status == "approved"
        assert rt2.audit.verify().ok
        assert any("text messages" in m["text"] for m in search_memory(rt2.store, "pat-a", "text messages"))
        assert search_memory(rt2.store, "pat-b", "text messages") == []
    finally:
        await rt2.aclose()


@pytest.mark.asyncio
async def test_migrations_are_idempotent(pg_url):
    from careloop.db import connect_pool, migrate

    pool = connect_pool(pg_url)
    try:
        assert migrate(pool) == migrate(pool) == 1
    finally:
        pool.close()
