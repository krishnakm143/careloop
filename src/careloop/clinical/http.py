"""Shared HTTP layer for every external clinical API (RxNav, openFDA, E-utilities, ClinicalTrials.gov, FHIR).

Features
--------
* **Timeouts + retries**: exponential backoff with jitter on 429/5xx and transport errors; honours
  ``Retry-After``.
* **Polite per-host rate limiting**: a minimum interval between network requests per host (NCBI
  allows 3 req/s without an API key, openFDA 240 req/min, RxNav 20 req/s).
* **On-disk response cache** (live/auto modes) with a TTL, so repeated agent runs do not hammer
  public services.
* **Record / replay fixtures** controlled by ``CARELOOP_FIXTURES``:

  ``live``    network only (plus the disk cache); fixtures are neither read nor written.
  ``record``  always hit the network and (over)write a fixture for every response.
  ``replay``  never touch the network; read fixtures from ``tests/fixtures/http`` and raise
              :class:`FixtureMissingError` if one is missing.
  ``auto``    replay when a fixture exists, otherwise go live (handy for offline demos).

  When the variable is unset the mode is ``replay`` under pytest and ``live`` otherwise, so the test
  suite can never silently reach the network.

Fixtures are keyed by ``sha256(method + normalised URL + sorted params + body)`` and stored as small
JSON files (gzip-compressed above 48 KiB) under ``<fixtures>/<host>/<key>.json[.gz]``. Volatile or
secret params (``api_key``, ``tool``, ``email``) are excluded from the key and never written to disk.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import logging
import os
import random
import re
import sys
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit, urlunsplit

import httpx

log = logging.getLogger(__name__)

Mode = Literal["live", "record", "replay", "auto"]
MODES: tuple[str, ...] = ("live", "record", "replay", "auto")

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_FIXTURES_DIR = PROJECT_ROOT / "tests" / "fixtures" / "http"
DEFAULT_CACHE_DIR = Path(os.getenv("XDG_CACHE_HOME", Path.home() / ".cache")) / "careloop" / "http"

#: params that never participate in fixture keys and are never persisted
VOLATILE_PARAMS = frozenset({"api_key", "tool", "email"})
RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
#: statuses that are a legitimate, cacheable answer (openFDA answers 404 for "no matches")
CACHEABLE_STATUSES = frozenset({200, 404})
GZIP_THRESHOLD = 48 * 1024
USER_AGENT = "CareLoop/0.1 (clinical decision-support research; +https://github.com/krishnakm143/careloop)"

#: minimum seconds between requests per host (polite defaults; documented public limits)
DEFAULT_RATE_LIMITS: dict[str, float] = {
    "eutils.ncbi.nlm.nih.gov": 0.34,  # 3 req/s without an API key
    "rxnav.nlm.nih.gov": 0.06,  # 20 req/s
    "api.fda.gov": 0.25,  # 240 req/min without a key
    "clinicaltrials.gov": 0.2,
    "hapi.fhir.org": 0.2,
}
DEFAULT_MIN_INTERVAL = 0.1


class HttpError(RuntimeError):
    """Raised when a request ultimately fails (after retries) or returns an unexpected status."""

    def __init__(self, message: str, status: int | None = None, url: str | None = None):
        super().__init__(message)
        self.status = status
        self.url = url


class FixtureMissingError(HttpError):
    """Replay mode was asked for a response that was never recorded."""


def resolve_mode(mode: str | None = None) -> Mode:
    value = (mode or os.getenv("CARELOOP_FIXTURES") or "").strip().lower()
    if not value:
        value = "replay" if ("pytest" in sys.modules or "PYTEST_CURRENT_TEST" in os.environ) else "live"
    if value not in MODES:
        raise ValueError(f"CARELOOP_FIXTURES must be one of {MODES}, got {value!r}")
    return value  # type: ignore[return-value]


def normalize_url(url: str) -> str:
    parts = urlsplit(url)
    path = parts.path.rstrip("/") or "/"
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), path, parts.query, ""))


def _clean_params(params: Mapping[str, Any] | None) -> list[tuple[str, str]]:
    if not params:
        return []
    out: list[tuple[str, str]] = []
    for k, v in params.items():
        if v is None or k in VOLATILE_PARAMS:
            continue
        if isinstance(v, (list, tuple)):
            out.extend((k, str(x)) for x in v)
        else:
            out.append((k, str(v)))
    return sorted(out)


def fixture_key(method: str, url: str, params: Mapping[str, Any] | None = None, body: Any = None) -> str:
    payload = json.dumps(
        {
            "m": method.upper(),
            "u": normalize_url(url),
            "p": _clean_params(params),
            "b": body if body is None or isinstance(body, str) else json.dumps(body, sort_keys=True),
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode()).hexdigest()


@dataclass
class Response:
    """A transport-agnostic response (network, cache or fixture)."""

    status: int
    text: str
    url: str
    headers: dict[str, str] = field(default_factory=dict)
    origin: Literal["network", "cache", "fixture"] = "network"

    def json(self) -> Any:
        return json.loads(self.text)

    @property
    def ok(self) -> bool:
        return 200 <= self.status < 300


class RateLimiter:
    """Thread-safe minimum-interval limiter keyed by host."""

    def __init__(self, limits: Mapping[str, float] | None = None, default: float = DEFAULT_MIN_INTERVAL,
                 clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep):
        self.limits = dict(DEFAULT_RATE_LIMITS if limits is None else limits)
        self.default = default
        self._clock = clock
        self._sleep = sleep
        self._next: dict[str, float] = {}
        self._lock = threading.Lock()

    def interval(self, host: str) -> float:
        return self.limits.get(host, self.default)

    def wait(self, host: str) -> float:
        with self._lock:
            now = self._clock()
            at = max(now, self._next.get(host, 0.0))
            self._next[host] = at + self.interval(host)
        delay = at - now
        if delay > 0:
            self._sleep(delay)
        return delay


class DiskCache:
    """Tiny content-addressed response cache (one JSON file per key)."""

    def __init__(self, root: Path, ttl_seconds: float):
        self.root = Path(root)
        self.ttl = ttl_seconds

    def _path(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.json"

    def get(self, key: str) -> Response | None:
        path = self._path(key)
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            return None
        if self.ttl >= 0 and time.time() - data.get("stored_at", 0) > self.ttl:
            return None
        return Response(data["status"], data["text"], data["url"], data.get("headers", {}), origin="cache")

    def put(self, key: str, resp: Response) -> None:
        path = self._path(key)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"status": resp.status, "text": resp.text, "url": resp.url,
                                       "headers": resp.headers, "stored_at": time.time()}))
            tmp.replace(path)
        except OSError as exc:  # cache is best-effort
            log.debug("cache write failed: %s", exc)


_EMAIL_RE = re.compile(r"[\w.%+-]+@[\w-]+(?:\.[\w-]+)+")
_PHONE_RE = re.compile(r"(?<![\w-])(?:\+?1[-. ])?(?:\(\d{3}\) ?|\d{3}[-. ])(?:\d{3}|[A-Z]{3})[-. ](?:\d{4}|[A-Z]{4})(?![\w-])")
_PII_KEYS = ("phone", "email", "telecom")


def redact_pii(body: Any) -> Any:
    """Scrub contact details from recorded bodies (trial contacts, author affiliations): values of keys that
    name a phone/e-mail are replaced and e-mail addresses inside any string are masked. Fixtures stay real
    API responses, minus personal contact data."""
    if isinstance(body, dict):
        return {k: ("[redacted]" if any(p in k.lower() for p in _PII_KEYS) else redact_pii(v)) for k, v in body.items()}
    if isinstance(body, list):
        return [redact_pii(v) for v in body]
    if isinstance(body, str):
        if "@" in body:  # guard: the e-mail regex backtracks badly on long strings without '@'
            body = _EMAIL_RE.sub("[email redacted]", body)
        return _PHONE_RE.sub("[phone redacted]", body)
    return body


class FixtureStore:
    """Recorded real responses used for offline, deterministic tests (contact details redacted)."""

    def __init__(self, root: Path):
        self.root = Path(root)

    def _paths(self, host: str, key: str) -> tuple[Path, Path]:
        base = self.root / host / key[:16]
        return base.with_suffix(".json"), Path(str(base) + ".json.gz")

    def get(self, host: str, key: str) -> Response | None:
        plain, gz = self._paths(host, key)
        if plain.exists():
            data = json.loads(plain.read_text())
        elif gz.exists():
            data = json.loads(gzip.decompress(gz.read_bytes()))
        else:
            return None
        body = data["body"]
        text = body if isinstance(body, str) else json.dumps(body)
        return Response(data["status"], text, data["request"]["url"], data.get("headers", {}), origin="fixture")

    def put(self, host: str, key: str, method: str, url: str, params: Mapping[str, Any] | None,
            resp: Response) -> Path:
        plain, gz = self._paths(host, key)
        plain.parent.mkdir(parents=True, exist_ok=True)
        try:
            body: Any = json.loads(resp.text)
        except ValueError:
            body = resp.text
        body = redact_pii(body)
        record = {
            "request": {"method": method.upper(), "url": normalize_url(url), "params": dict(_clean_params(params))},
            "status": resp.status,
            "headers": {k: v for k, v in resp.headers.items() if k.lower() == "content-type"},
            "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "body": body,
        }
        raw = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
        if len(raw) > GZIP_THRESHOLD:
            gz.write_bytes(gzip.compress(raw.encode(), mtime=0))
            plain.unlink(missing_ok=True)
            return gz
        plain.write_text(raw)
        gz.unlink(missing_ok=True)
        return plain


class HttpClient:
    """Sync HTTP client used by every clinical API module.

    ``transport`` lets tests inject :class:`httpx.MockTransport`; ``sleep`` lets them skip backoff waits.
    """

    def __init__(
        self,
        *,
        mode: str | None = None,
        fixtures_dir: str | Path | None = None,
        cache_dir: str | Path | None = None,
        cache_ttl: float | None = None,
        use_cache: bool | None = None,
        timeout: float = 30.0,
        max_retries: int = 4,
        backoff_base: float = 0.5,
        backoff_max: float = 20.0,
        rate_limits: Mapping[str, float] | None = None,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        headers: Mapping[str, str] | None = None,
    ):
        self.mode: Mode = resolve_mode(mode)
        self.fixtures = FixtureStore(Path(fixtures_dir or os.getenv("CARELOOP_FIXTURES_DIR") or DEFAULT_FIXTURES_DIR))
        if use_cache is None:
            use_cache = os.getenv("CARELOOP_HTTP_CACHE", "1").lower() not in {"0", "false", "no"}
        ttl = cache_ttl if cache_ttl is not None else float(os.getenv("CARELOOP_HTTP_CACHE_TTL", 7 * 24 * 3600))
        self.cache = DiskCache(Path(cache_dir or os.getenv("CARELOOP_HTTP_CACHE_DIR") or DEFAULT_CACHE_DIR), ttl) \
            if use_cache else None
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self.backoff_max = backoff_max
        self._sleep = sleep
        self.limiter = RateLimiter(rate_limits, sleep=sleep)
        self._timeout = httpx.Timeout(timeout, connect=min(10.0, timeout))
        self._transport = transport
        self._headers = {"User-Agent": USER_AGENT, "Accept": "application/json, */*;q=0.5", **(headers or {})}
        self._client: httpx.Client | None = None
        self._lock = threading.Lock()
        self.stats = {"network": 0, "cache": 0, "fixture": 0, "retries": 0}

    # -- plumbing -----------------------------------------------------------------------------------
    @property
    def client(self) -> httpx.Client:
        with self._lock:
            if self._client is None:
                self._client = httpx.Client(timeout=self._timeout, headers=self._headers, transport=self._transport,
                                            follow_redirects=True)
            return self._client

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None

    def __enter__(self) -> HttpClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _backoff(self, attempt: int, retry_after: str | None) -> float:
        if retry_after:
            try:
                return min(float(retry_after), self.backoff_max)
            except ValueError:
                pass
        base = min(self.backoff_base * (2 ** attempt), self.backoff_max)
        return base * (0.5 + random.random() / 2)

    def _network(self, method: str, url: str, params: Mapping[str, Any] | None, json_body: Any,
                 headers: Mapping[str, str] | None) -> Response:
        host = urlsplit(url).netloc.lower()
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            self.limiter.wait(host)
            try:
                r = self.client.request(method, url, params=_clean_params_keep_secrets(params), json=json_body,
                                        headers=dict(headers or {}))
            except httpx.TransportError as exc:
                last_exc = exc
                if attempt >= self.max_retries:
                    break
                self.stats["retries"] += 1
                delay = self._backoff(attempt, None)
                log.warning("%s %s transport error (%s); retry %d in %.1fs", method, url, exc, attempt + 1, delay)
                self._sleep(delay)
                continue
            self.stats["network"] += 1
            if r.status_code in RETRY_STATUSES and attempt < self.max_retries:
                self.stats["retries"] += 1
                delay = self._backoff(attempt, r.headers.get("Retry-After"))
                log.warning("%s %s -> %d; retry %d in %.1fs", method, url, r.status_code, attempt + 1, delay)
                self._sleep(delay)
                continue
            return Response(r.status_code, r.text, str(r.request.url.copy_remove_param("api_key")),
                            {"content-type": r.headers.get("content-type", "")})
        raise HttpError(f"{method} {url} failed after {self.max_retries + 1} attempts: {last_exc}", url=url)

    # -- public API ---------------------------------------------------------------------------------
    def request(self, method: str, url: str, params: Mapping[str, Any] | None = None, *, json_body: Any = None,
                headers: Mapping[str, str] | None = None) -> Response:
        method = method.upper()
        host = urlsplit(url).netloc.lower()
        key = fixture_key(method, url, params, json_body)
        cacheable = method == "GET"

        if self.mode in ("replay", "auto"):
            hit = self.fixtures.get(host, key)
            if hit is not None:
                self.stats["fixture"] += 1
                return hit
            if self.mode == "replay":
                raise FixtureMissingError(
                    f"No recorded fixture for {method} {normalize_url(url)} params={dict(_clean_params(params))} "
                    f"(key {key[:16]}). Re-record with CARELOOP_FIXTURES=record.", url=url)

        if self.cache is not None and cacheable and self.mode in ("live", "auto"):
            hit = self.cache.get(key)
            if hit is not None:
                self.stats["cache"] += 1
                return hit

        resp = self._network(method, url, params, json_body, headers)
        if resp.status in CACHEABLE_STATUSES:
            if self.mode == "record":
                path = self.fixtures.put(host, key, method, url, params, resp)
                log.info("recorded %s %s -> %s", method, url, path)
            if self.cache is not None and cacheable:
                self.cache.put(key, resp)
        return resp

    def get(self, url: str, params: Mapping[str, Any] | None = None, **kw: Any) -> Response:
        return self.request("GET", url, params, **kw)

    def get_json(self, url: str, params: Mapping[str, Any] | None = None, *, ok: tuple[int, ...] = (200,),
                 headers: Mapping[str, str] | None = None) -> Any:
        resp = self.get(url, params, headers=headers)
        if resp.status not in ok:
            raise HttpError(f"GET {url} -> HTTP {resp.status}: {resp.text[:200]}", status=resp.status, url=url)
        if resp.status == 404 and 404 in ok:
            try:
                return resp.json()
            except ValueError:
                return {}
        return resp.json()

    def get_text(self, url: str, params: Mapping[str, Any] | None = None, *, ok: tuple[int, ...] = (200,)) -> str:
        resp = self.get(url, params)
        if resp.status not in ok:
            raise HttpError(f"GET {url} -> HTTP {resp.status}: {resp.text[:200]}", status=resp.status, url=url)
        return resp.text


def _clean_params_keep_secrets(params: Mapping[str, Any] | None) -> list[tuple[str, str]] | None:
    """Params actually sent on the wire (secrets included, ``None`` dropped)."""
    if not params:
        return None
    out: list[tuple[str, str]] = []
    for k, v in params.items():
        if v is None:
            continue
        if isinstance(v, (list, tuple)):
            out.extend((k, str(x)) for x in v)
        else:
            out.append((k, str(v)))
    return out


_default: HttpClient | None = None
_default_lock = threading.Lock()


def default_client() -> HttpClient:
    """Process-wide shared client (re-created if CARELOOP_FIXTURES changes, e.g. between tests)."""
    global _default
    with _default_lock:
        if _default is None or _default.mode != resolve_mode():
            _default = HttpClient()
        return _default


def reset_default_client() -> None:
    global _default
    with _default_lock:
        if _default is not None:
            _default.close()
        _default = None
