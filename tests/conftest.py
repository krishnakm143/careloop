"""Test configuration.

* Tests run offline: the LLM is forced into heuristic mode.
* Tests marked `postgres` need DATABASE_URL; each gets a throwaway schema (dropped afterwards) via
  the `pg_url` fixture, so they never touch real data and can run in parallel CI jobs.
"""
from __future__ import annotations

import os
import sys
import uuid
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import pytest

sys.path.insert(0, str(Path(__file__).parent))
os.environ.setdefault("LLM_OFFLINE", "1")

DATABASE_URL = os.environ.get("DATABASE_URL")


def pytest_collection_modifyitems(config, items):
    if DATABASE_URL:
        return
    skip = pytest.mark.skip(reason="DATABASE_URL not set (Postgres + pgvector integration test)")
    for item in items:
        if "postgres" in item.keywords:
            item.add_marker(skip)


def _with_search_path(url: str, schema: str) -> str:
    parts = urlsplit(url)
    query = [(k, v) for k, v in parse_qsl(parts.query) if k != "options"]
    query.append(("options", f"-csearch_path={schema},public"))
    return urlunsplit(parts._replace(query=urlencode(query)))


@pytest.fixture
def pg_url():
    if not DATABASE_URL:
        pytest.skip("DATABASE_URL not set")
    import psycopg

    schema = f"cl_test_{uuid.uuid4().hex[:12]}"
    with psycopg.connect(DATABASE_URL, autocommit=True) as conn:
        conn.execute(f'CREATE SCHEMA "{schema}"')
    try:
        yield _with_search_path(DATABASE_URL, schema)
    finally:
        with psycopg.connect(DATABASE_URL, autocommit=True) as conn:
            conn.execute(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')
