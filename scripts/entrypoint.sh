#!/bin/sh
# Container entrypoint: wait for Postgres, migrate (idempotent), optionally seed, then exec the command.
#
#   CARELOOP_AUTO_MIGRATE   1 (default) = wait for the database and run `careloop migrate` before serve/worker
#   CARELOOP_SEED           1 = also run `careloop seed` (demo goals for the bundled Synthea patients)
#   CARELOOP_DB_WAIT_S      seconds to wait for Postgres (default 60)
#
# `entrypoint.sh prepare` runs only the wait + migrate (+ seed) steps and exits; docker-compose uses it
# for a one-shot `migrate` service that api and worker wait for, so first-time setup never races.
# Migrations are also serialised with a Postgres advisory lock, so concurrent starts stay safe.
# Only `careloop serve` and `careloop worker` trigger the preparation implicitly; every other command
# (shell, evaluate, mcp, migrate, seed, chat...) is executed exactly as given.
set -eu

here=$(dirname "$0")

prepare() {
    if [ -z "${DATABASE_URL:-}" ]; then
        echo "entrypoint: DATABASE_URL not set; running in-memory, nothing to migrate"
        return 0
    fi
    python "$here/wait_for_db.py"
    careloop migrate
    if [ "${CARELOOP_SEED:-0}" = "1" ]; then
        careloop seed
    fi
}

if [ "${1:-}" = "prepare" ]; then
    prepare
    exit 0
fi

if [ "${1:-}" = "careloop" ] && [ "${CARELOOP_AUTO_MIGRATE:-1}" = "1" ]; then
    case "${2:-}" in
        serve | worker) prepare ;;
    esac
fi

exec "$@"
