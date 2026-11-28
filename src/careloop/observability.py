"""Logging with PHI redaction, and a small in-process metrics registry.

`setup_logging()` installs a `PHIRedactingFilter` on the root handler so *every* log record (ours,
uvicorn's, LangGraph's) is redacted before it is formatted. Metrics are deliberately simple
(counters + bounded latency samples with p50/p95) and exported as JSON and Prometheus text.
"""
from __future__ import annotations

import logging
import sys
import threading
from collections import defaultdict, deque

from careloop.safety.phi import PHIRedactingFilter, PHIRedactor


def setup_logging(level: str = "INFO", redactor: PHIRedactor | None = None) -> None:
    root = logging.getLogger()
    root.setLevel(level)
    handler = next((h for h in root.handlers if getattr(h, "_careloop", False)), None)
    if handler is None:
        handler = logging.StreamHandler(sys.stderr)
        handler._careloop = True  # type: ignore[attr-defined]
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        root.addHandler(handler)
    if not any(isinstance(f, PHIRedactingFilter) for f in handler.filters):
        handler.addFilter(PHIRedactingFilter(redactor))
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access", "apscheduler"):
        lg = logging.getLogger(name)
        for h in lg.handlers:
            if not any(isinstance(f, PHIRedactingFilter) for f in h.filters):
                h.addFilter(PHIRedactingFilter(redactor))


def _percentile(samples: list[float], q: float) -> float:
    if not samples:
        return 0.0
    ordered = sorted(samples)
    k = max(0, min(len(ordered) - 1, round(q * (len(ordered) - 1))))
    return ordered[k]


class Metrics:
    def __init__(self, max_samples: int = 2000):
        self._lock = threading.Lock()
        self._counters: dict[str, int] = defaultdict(int)
        self._latency: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=max_samples))

    def inc(self, name: str, value: int = 1) -> None:
        with self._lock:
            self._counters[name] += value

    def observe(self, name: str, ms: float) -> None:
        with self._lock:
            self._latency[name].append(ms)

    def snapshot(self) -> dict:
        with self._lock:
            latency = {
                name: {"count": len(s), "p50_ms": round(_percentile(list(s), 0.5), 2), "p95_ms": round(_percentile(list(s), 0.95), 2)}
                for name, s in self._latency.items()
            }
            return {"counters": dict(self._counters), "latency": latency}

    def prometheus(self) -> str:
        snap = self.snapshot()
        lines = []
        for name, value in sorted(snap["counters"].items()):
            metric = "careloop_" + name.replace(".", "_").replace("-", "_").replace(":", "_")
            lines += [f"# TYPE {metric} counter", f"{metric} {value}"]
        for name, stats in sorted(snap["latency"].items()):
            metric = "careloop_latency_ms"
            label = name.replace('"', "")
            lines.append(f'{metric}{{name="{label}",quantile="0.5"}} {stats["p50_ms"]}')
            lines.append(f'{metric}{{name="{label}",quantile="0.95"}} {stats["p95_ms"]}')
            lines.append(f'{metric}_count{{name="{label}"}} {stats["count"]}')
        return "\n".join(lines) + "\n"
