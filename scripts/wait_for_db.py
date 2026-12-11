"""Block until Postgres accepts connections (used by scripts/entrypoint.sh and the Makefile).

    python scripts/wait_for_db.py [--timeout SECONDS]

Reads DATABASE_URL. Exits 0 immediately when it is unset (in-memory mode), 0 once a connection
succeeds, and 1 when the timeout elapses. Needs only psycopg, which is a dependency of careloop.
"""

from __future__ import annotations

import argparse
import os
import sys
import time


def wait(url: str, timeout: float, interval: float = 1.0) -> bool:
    import psycopg

    deadline = time.monotonic() + timeout
    attempt = 0
    while True:
        attempt += 1
        try:
            with psycopg.connect(url, connect_timeout=3) as conn:
                conn.execute("SELECT 1")
            print(f"wait_for_db: database is ready (attempt {attempt})", flush=True)
            return True
        except psycopg.Error as exc:
            if time.monotonic() >= deadline:
                print(f"wait_for_db: gave up after {timeout:.0f}s: {str(exc).strip().splitlines()[0]}", file=sys.stderr)
                return False
            if attempt == 1 or attempt % 5 == 0:
                print("wait_for_db: waiting for the database...", flush=True)
            time.sleep(interval)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--timeout", type=float, default=float(os.environ.get("CARELOOP_DB_WAIT_S", "60")))
    args = ap.parse_args()
    url = os.environ.get("DATABASE_URL")
    if not url:
        print("wait_for_db: DATABASE_URL not set, skipping", flush=True)
        return 0
    return 0 if wait(url, args.timeout) else 1


if __name__ == "__main__":
    sys.exit(main())
