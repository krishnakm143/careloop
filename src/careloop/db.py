"""Postgres plumbing shared by the store, checkpointer, approvals and audit log.

* One `ConnectionPool` per process (sync) for the store / repositories, and an
  `AsyncConnectionPool` for the LangGraph async checkpointer.
* Schema migrations for CareLoop's own tables are versioned and serialised with an advisory lock,
  so the API and the worker can start concurrently.
* A schema can be selected with the libpq `options` URL parameter
  (`...?options=-csearch_path%3Dmyschema,public`); tests use that to get a throwaway schema.
"""
from __future__ import annotations

import logging

from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool, ConnectionPool

log = logging.getLogger(__name__)

_CONN_KWARGS = {"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row}

MIGRATIONS: list[tuple[int, str]] = [
    (
        1,
        """
        CREATE TABLE IF NOT EXISTS careloop_approvals (
            id          TEXT PRIMARY KEY,
            patient_id  TEXT NOT NULL,
            thread_id   TEXT NOT NULL,
            agent       TEXT NOT NULL,
            kind        TEXT NOT NULL,
            status      TEXT NOT NULL,
            created_at  TIMESTAMPTZ NOT NULL,
            decided_at  TIMESTAMPTZ,
            payload     JSONB NOT NULL
        );
        CREATE INDEX IF NOT EXISTS careloop_approvals_status_idx ON careloop_approvals (status, created_at);
        CREATE INDEX IF NOT EXISTS careloop_approvals_patient_idx ON careloop_approvals (patient_id, created_at);

        CREATE TABLE IF NOT EXISTS careloop_audit (
            seq         BIGINT PRIMARY KEY,
            ts          TEXT NOT NULL,
            actor       TEXT NOT NULL,
            action      TEXT NOT NULL,
            patient_id  TEXT,
            resource    TEXT,
            detail      JSONB NOT NULL,
            prev_hash   TEXT NOT NULL,
            hash        TEXT NOT NULL UNIQUE
        );
        CREATE INDEX IF NOT EXISTS careloop_audit_patient_idx ON careloop_audit (patient_id, seq);

        CREATE OR REPLACE FUNCTION careloop_audit_immutable() RETURNS trigger AS $$
        BEGIN
            RAISE EXCEPTION 'careloop_audit is append-only (% blocked)', TG_OP;
        END
        $$ LANGUAGE plpgsql;

        DROP TRIGGER IF EXISTS careloop_audit_no_mutation ON careloop_audit;
        CREATE TRIGGER careloop_audit_no_mutation BEFORE UPDATE OR DELETE ON careloop_audit
            FOR EACH ROW EXECUTE FUNCTION careloop_audit_immutable();
        DROP TRIGGER IF EXISTS careloop_audit_no_truncate ON careloop_audit;
        CREATE TRIGGER careloop_audit_no_truncate BEFORE TRUNCATE ON careloop_audit
            FOR EACH STATEMENT EXECUTE FUNCTION careloop_audit_immutable();
        """,
    ),
]


def connect_pool(url: str, *, min_size: int = 1, max_size: int = 10) -> ConnectionPool:
    pool = ConnectionPool(url, min_size=min_size, max_size=max_size, kwargs=dict(_CONN_KWARGS), open=True)
    pool.wait(timeout=10)
    return pool


async def connect_async_pool(url: str, *, min_size: int = 1, max_size: int = 10) -> AsyncConnectionPool:
    pool = AsyncConnectionPool(url, min_size=min_size, max_size=max_size, kwargs=dict(_CONN_KWARGS), open=False)
    await pool.open(wait=True, timeout=10)
    return pool


def migrate(pool: ConnectionPool) -> int:
    """Apply pending CareLoop migrations; returns the schema version after migrating."""
    with pool.connection() as conn:
        conn.execute("SELECT pg_advisory_lock(hashtext('careloop_migrations'))")
        try:
            conn.execute("CREATE TABLE IF NOT EXISTS careloop_migrations (version INT PRIMARY KEY, applied_at TIMESTAMPTZ DEFAULT now())")
            row = conn.execute("SELECT COALESCE(MAX(version), 0) AS v FROM careloop_migrations").fetchone()
            current = int(row["v"]) if row else 0
            for version, ddl in MIGRATIONS:
                if version <= current:
                    continue
                with conn.transaction():
                    conn.execute(ddl, prepare=False)  # multi-statement DDL cannot be prepared
                    conn.execute("INSERT INTO careloop_migrations (version) VALUES (%s)", (version,))
                log.info("applied careloop migration %s", version)
                current = version
            return current
        finally:
            conn.execute("SELECT pg_advisory_unlock(hashtext('careloop_migrations'))")
