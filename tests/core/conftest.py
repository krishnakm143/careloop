"""Fixtures for core-runtime tests: every store-backed test runs on memory AND Postgres (when available)."""
import pytest

from careloop.memory.store import create_store


@pytest.fixture(params=["memory", pytest.param("postgres", marks=pytest.mark.postgres)])
def store_handle(request):
    if request.param == "memory":
        handle = create_store()
    else:
        handle = create_store(request.getfixturevalue("pg_url"))
    yield handle
    handle.close()


@pytest.fixture
def store(store_handle):
    return store_handle.store


@pytest.fixture
def audit_log(request, store_handle):
    from careloop.audit import InMemoryAuditLog, PostgresAuditLog

    if store_handle.backend == "memory":
        return InMemoryAuditLog()
    from careloop.db import migrate

    pool = store_handle.store.conn
    migrate(pool)
    return PostgresAuditLog(pool)
