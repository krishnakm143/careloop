"""HTTP layer: retries/backoff, rate limiting, disk cache, record/replay fixtures (all with a mock transport)."""
from __future__ import annotations

import gzip
import json

import httpx
import pytest

from careloop.clinical.http import (
    FixtureMissingError,
    HttpClient,
    HttpError,
    RateLimiter,
    fixture_key,
    resolve_mode,
)

URL = "https://api.example.org/v1/things"


class Recorder:
    """Mock transport handler returning a scripted sequence of responses and remembering requests."""

    def __init__(self, *responses: httpx.Response):
        self.responses = list(responses)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]


def client(handler, tmp_path, mode="live", **kw) -> tuple[HttpClient, list[float]]:
    sleeps: list[float] = []
    c = HttpClient(mode=mode, transport=httpx.MockTransport(handler), fixtures_dir=tmp_path / "fx",
                   cache_dir=tmp_path / "cache", use_cache=kw.pop("use_cache", False), sleep=sleeps.append,
                   rate_limits={}, **kw)
    return c, sleeps


def test_retries_on_5xx_then_succeeds(tmp_path):
    rec = Recorder(httpx.Response(503), httpx.Response(502), httpx.Response(200, json={"ok": True}))
    c, sleeps = client(rec, tmp_path)
    assert c.get_json(URL, {"q": "x"}) == {"ok": True}
    assert len(rec.requests) == 3
    assert c.stats["retries"] == 2
    assert len([s for s in sleeps if s > 0]) >= 2  # backed off twice


def test_honours_retry_after_on_429(tmp_path):
    rec = Recorder(httpx.Response(429, headers={"Retry-After": "3"}), httpx.Response(200, json={}))
    c, sleeps = client(rec, tmp_path)
    c.get_json(URL)
    assert 3.0 in sleeps


def test_gives_up_after_max_retries(tmp_path):
    rec = Recorder(httpx.Response(500))
    c, _ = client(rec, tmp_path, max_retries=2)
    with pytest.raises(HttpError) as ei:
        c.get_json(URL)
    assert ei.value.status == 500
    assert len(rec.requests) == 3


def test_transport_errors_are_retried(tmp_path):
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        if calls["n"] < 3:
            raise httpx.ConnectError("boom", request=request)
        return httpx.Response(200, json={"n": calls["n"]})

    c, _ = client(handler, tmp_path)
    assert c.get_json(URL) == {"n": 3}


def test_404_is_not_retried_and_can_be_accepted(tmp_path):
    rec = Recorder(httpx.Response(404, json={"error": {"code": "NOT_FOUND"}}))
    c, _ = client(rec, tmp_path)
    assert c.get_json(URL, ok=(200, 404)) == {"error": {"code": "NOT_FOUND"}}
    assert len(rec.requests) == 1
    with pytest.raises(HttpError):
        c.get_json(URL)


def test_disk_cache_serves_repeat_calls(tmp_path):
    rec = Recorder(httpx.Response(200, json={"v": 1}))
    c, _ = client(rec, tmp_path, use_cache=True)
    assert c.get_json(URL, {"a": 1}) == {"v": 1}
    assert c.get_json(URL, {"a": 1}) == {"v": 1}
    assert len(rec.requests) == 1 and c.stats["cache"] == 1
    c.get_json(URL, {"a": 2})  # different params -> different key
    assert len(rec.requests) == 2


def test_record_then_replay_roundtrip(tmp_path):
    rec = Recorder(httpx.Response(200, json={"hello": "world"}))
    recorder, _ = client(rec, tmp_path, mode="record")
    recorder.get_json(URL, {"q": "warfarin", "api_key": "SECRET"})
    files = list((tmp_path / "fx").rglob("*.json*"))
    assert len(files) == 1
    assert "SECRET" not in files[0].read_text()  # secrets never persisted

    def no_network(request):  # pragma: no cover - must not be called
        raise AssertionError("replay touched the network")

    replayer, _ = client(no_network, tmp_path, mode="replay")
    # api_key is excluded from the key, so a different key value still hits the fixture
    assert replayer.get_json(URL, {"api_key": "OTHER", "q": "warfarin"}) == {"hello": "world"}
    assert replayer.stats["fixture"] == 1


def test_replay_missing_fixture_fails_loudly(tmp_path):
    c, _ = client(Recorder(httpx.Response(200)), tmp_path, mode="replay")
    with pytest.raises(FixtureMissingError, match="CARELOOP_FIXTURES=record"):
        c.get_json(URL, {"q": "never-recorded"})


def test_auto_mode_prefers_fixture_then_network(tmp_path):
    rec = Recorder(httpx.Response(200, json={"src": "net"}))
    rec_client, _ = client(Recorder(httpx.Response(200, json={"src": "fixture"})), tmp_path, mode="record")
    rec_client.get_json(URL, {"x": 1})
    auto, _ = client(rec, tmp_path, mode="auto")
    assert auto.get_json(URL, {"x": 1}) == {"src": "fixture"}
    assert auto.get_json(URL, {"x": 2}) == {"src": "net"}


def test_large_fixtures_are_gzipped(tmp_path):
    big = {"data": "x" * 100_000}
    c, _ = client(Recorder(httpx.Response(200, json=big)), tmp_path, mode="record")
    c.get_json(URL)
    (path,) = list((tmp_path / "fx").rglob("*"))[-1:]
    assert path.suffix == ".gz"
    assert json.loads(gzip.decompress(path.read_bytes()))["body"] == big


def test_fixture_key_normalisation():
    a = fixture_key("get", "HTTPS://API.example.org/v1/things/", {"b": 2, "a": 1, "tool": "x"})
    b = fixture_key("GET", "https://api.example.org/v1/things", {"a": "1", "b": "2"})
    assert a == b
    assert a != fixture_key("GET", URL, {"a": 1, "b": 3})
    assert a != fixture_key("POST", URL, {"a": 1, "b": 2})


def test_rate_limiter_spaces_requests_per_host():
    now = {"t": 100.0}
    slept: list[float] = []

    def sleep(s):
        slept.append(s)
        now["t"] += s

    rl = RateLimiter({"eutils.ncbi.nlm.nih.gov": 0.34}, clock=lambda: now["t"], sleep=sleep)
    for _ in range(4):
        rl.wait("eutils.ncbi.nlm.nih.gov")
    assert slept == pytest.approx([0.34, 0.34, 0.34])  # <= 3 req/s
    rl.wait("other.host")  # independent host, default interval, no wait the first time
    assert len(slept) == 3


def test_mode_resolution(monkeypatch):
    monkeypatch.setenv("CARELOOP_FIXTURES", "record")
    assert resolve_mode() == "record"
    monkeypatch.delenv("CARELOOP_FIXTURES")
    assert resolve_mode() == "replay"  # under pytest the default is offline replay
    with pytest.raises(ValueError):
        resolve_mode("sometimes")


def test_recorded_fixtures_redact_contact_details(tmp_path):
    body = {"centralContacts": [{"name": "Study Desk", "phone": "617-000-0000", "email": "desk@hospital.example"}],
            "affiliation": "Dept of Medicine, Boston. someone@uni.example"}
    c, _ = client(Recorder(httpx.Response(200, json=body)), tmp_path, mode="record")
    c.get_json(URL)
    text = next((tmp_path / "fx").rglob("*.json")).read_text()
    assert "617-000-0000" not in text and "@" not in text
    assert "Study Desk" in text and "Dept of Medicine" in text
