"""Entry point for `careloop evaluate` and `python -m careloop.evaluate` (suites live in `careloop.evals`)."""
from __future__ import annotations

import sys

from careloop.evals.runner import main

__all__ = ["main"]

if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main(sys.argv[1:]))
