"""Operational CLI commands: `careloop migrate` and `careloop seed`.

Both are idempotent and safe to run on every container start (see `scripts/entrypoint.sh`).

* `migrate`: applies CareLoop's own migrations, the LangGraph store tables (pgvector extension included) and
  the LangGraph checkpointer tables. Serialised with an advisory lock so concurrent starts do not race.
* `seed`: makes the demo data usable. The Synthea bundles in `data/synthea` are read in place by the bundled
  FHIR store, so seeding means (1) creating the default care-plan goals for every demo patient and (2),
  with `--fhir-url`, loading the bundles into a FHIR R4 server such as the HAPI container (skipping
  patients that are already there).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
from pathlib import Path

log = logging.getLogger(__name__)

BOOTSTRAP_LOCK = "careloop_bootstrap"
SYNTHEA_ID_SYSTEM = "https://github.com/synthetichealth/synthea"


def add_parsers(sub: argparse._SubParsersAction) -> None:
    sub.add_parser(
        "migrate", help="apply database migrations (CareLoop tables, memory store, checkpointer); idempotent"
    )
    s = sub.add_parser(
        "seed", help="create demo goals for the Synthea patients; optionally load bundles into a FHIR server"
    )
    s.add_argument("--limit", type=int, default=None, help="only the first N patients")
    s.add_argument("--no-goals", action="store_true", help="skip creating demo goals")
    s.add_argument(
        "--fhir-wait",
        type=float,
        default=180.0,
        help="seconds to wait for the FHIR server's /metadata before loading (default 180; HAPI takes a while to start)",
    )
    s.add_argument(
        "--fhir-url",
        default=os.environ.get("CARELOOP_SEED_FHIR_URL") or None,
        help="also POST data/synthea bundles to this FHIR R4 base URL (e.g. http://localhost:8090/fhir)",
    )


def run(args: argparse.Namespace) -> int:
    if args.command == "migrate":
        return asyncio.run(_migrate())
    return asyncio.run(_seed(args))


# ----------------------------------------------------------------------------- migrate
def _try_lock(conn) -> bool:
    row = conn.execute("SELECT pg_try_advisory_lock(hashtext(%s))", (BOOTSTRAP_LOCK,)).fetchone()
    return bool(row[0])


async def _migrate_pg(url: str) -> int:
    import psycopg

    from careloop.agents.supervisor import create_checkpointer
    from careloop.db import connect_pool, migrate
    from careloop.memory.store import create_store

    # The lock is polled (pg_try_advisory_lock) rather than waited on: setup runs CREATE INDEX CONCURRENTLY,
    # which waits for every in-flight statement, so a peer blocked inside pg_advisory_lock() would deadlock it.
    lock_conn = await asyncio.to_thread(psycopg.connect, url, autocommit=True)
    pool = await asyncio.to_thread(connect_pool, url, min_size=1, max_size=2)
    try:
        while not (await asyncio.to_thread(_try_lock, lock_conn)):
            await asyncio.sleep(0.5)
        try:
            version = await asyncio.to_thread(migrate, pool)
            await asyncio.to_thread(create_store, pool=pool)  # PostgresStore.setup(): CREATE EXTENSION vector + tables
            _saver, close = await create_checkpointer(url)  # AsyncPostgresSaver.setup() is idempotent
            await close()
        finally:
            await asyncio.to_thread(lock_conn.execute, "SELECT pg_advisory_unlock(hashtext(%s))", (BOOTSTRAP_LOCK,))
    finally:
        await asyncio.to_thread(pool.close)
        await asyncio.to_thread(lock_conn.close)
    return version


async def _migrate() -> int:
    from careloop.config import get_settings

    url = get_settings().database_url
    if not url:
        print("careloop migrate: DATABASE_URL is not set; nothing to migrate (in-memory mode).", file=sys.stderr)
        return 0
    version = await _migrate_pg(url)
    print(f"careloop migrate: schema at version {version}; store and checkpointer tables ready", flush=True)
    return 0


# ----------------------------------------------------------------------------- seed
async def _seed(args: argparse.Namespace) -> int:
    from careloop.config import get_settings
    from careloop.interfaces import call_tool
    from careloop.mcp_client import ClinicalTools

    settings = get_settings()
    if args.fhir_url:  # load first, so a FHIR_BASE_URL pointing at this server already has patients to list
        await asyncio.to_thread(_push_bundles, args.fhir_url, args.limit, args.fhir_wait)
    tools = ClinicalTools()
    try:
        patients = await call_tool(tools.list_patients)
        ids = [p.get("patient_id") or p.get("id") for p in patients]
        ids = [i for i in ids if i][: args.limit]
        print(f"careloop seed: {len(ids)} synthetic patient(s) available", flush=True)

        if not args.no_goals:
            if not settings.database_url:
                print("careloop seed: DATABASE_URL is not set; goals would not persist, skipping.", file=sys.stderr)
            else:
                await _migrate_pg(settings.database_url)
                created = await _seed_goals(settings.database_url, tools, ids)
                print(f"careloop seed: {created} goal(s) created, {len(ids)} patient(s) checked", flush=True)
    finally:
        close = getattr(tools, "close", None)
        if close:
            close()
    return 0


async def _seed_goals(url: str, tools, ids: list[str]) -> int:
    from careloop.audit import PostgresAuditLog
    from careloop.db import connect_pool
    from careloop.goals.goals import GoalStore
    from careloop.interfaces import call_tool, coerce_summary
    from careloop.memory.store import create_store

    pool = await asyncio.to_thread(connect_pool, url, min_size=1, max_size=2)
    try:
        handle = await asyncio.to_thread(create_store, None, pool=pool)
        goals = GoalStore(handle.store, PostgresAuditLog(pool))
        created = 0
        for pid in ids:
            summary = coerce_summary(await call_tool(tools.patient_summary, pid))
            created += len(await asyncio.to_thread(goals.ensure_from_summary, summary, actor="system:seed"))
        return created
    finally:
        await asyncio.to_thread(pool.close)


def _wait_for_fhir(base: str, timeout: float) -> None:
    import time

    import httpx

    deadline = time.monotonic() + timeout
    while True:
        try:
            if httpx.get(f"{base}/metadata", params={"_summary": "true"}, timeout=10.0).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        if time.monotonic() >= deadline:
            raise RuntimeError(f"FHIR server at {base} did not become ready within {timeout:.0f}s")
        print("careloop seed: waiting for the FHIR server...", flush=True)
        time.sleep(5)


def _push_bundles(base_url: str, limit: int | None = None, wait_s: float = 180.0) -> None:
    """POST the shared organisations/practitioners batch, then each patient's transaction bundle."""
    import httpx

    data_dir = Path(os.environ.get("CARELOOP_SYNTHEA_DIR") or Path(__file__).resolve().parents[2] / "data" / "synthea")
    base = base_url.rstrip("/")
    _wait_for_fhir(base, wait_s)
    ids = [
        p.stem for p in sorted(data_dir.glob("*.json")) if p.stem != "manifest" and not p.stem.startswith("shared_")
    ][:limit]
    headers = {"Content-Type": "application/fhir+json", "Accept": "application/fhir+json"}
    with httpx.Client(timeout=300.0) as client:
        shared = data_dir / "shared_organizations_practitioners.json"
        if shared.exists():  # entries use ifNoneExist, so re-posting is a no-op
            r = client.post(base, content=shared.read_bytes(), headers=headers)
            r.raise_for_status()
            print("careloop seed: shared organisations/practitioners loaded", flush=True)
        loaded = skipped = 0
        for pid in ids:
            probe = client.get(
                f"{base}/Patient",
                params={"identifier": f"{SYNTHEA_ID_SYSTEM}|{pid}", "_summary": "count"},
                headers={"Accept": "application/fhir+json"},
            )
            probe.raise_for_status()
            if probe.json().get("total", 0) > 0:
                skipped += 1
                continue
            path = data_dir / f"{pid}.json"
            if not path.exists():
                log.warning("no bundle file for %s", pid)
                continue
            r = client.post(base, content=path.read_bytes(), headers=headers)
            if r.status_code >= 400:
                detail = (
                    json.dumps(r.json())[:300]
                    if r.headers.get("content-type", "").startswith("application/")
                    else r.text[:300]
                )
                raise RuntimeError(f"FHIR server rejected bundle {pid}: HTTP {r.status_code} {detail}")
            loaded += 1
            print(f"careloop seed: loaded bundle {pid}", flush=True)
    print(f"careloop seed: FHIR server at {base}: {loaded} loaded, {skipped} already present", flush=True)
