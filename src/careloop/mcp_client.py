"""``ClinicalTools``: the interface CareLoop agents use for clinical data and knowledge.

Two transports, selected by ``CARELOOP_TOOLS`` (or the ``transport`` argument):

* ``inprocess`` (default): calls :mod:`careloop.clinical.tools` directly — no subprocess, ideal for tests.
* ``mcp``: talks to the CareLoop MCP server through the official MCP client SDK — spawning
  ``python -m careloop.mcp_server`` over stdio, or attaching to a running streamable-HTTP server when
  ``CARELOOP_MCP_URL`` is set (e.g. ``http://127.0.0.1:8765/mcp``).

Both transports exchange the same JSON produced by the same tool functions, and results are parsed into
the same Pydantic models, so the agents cannot tell them apart (``tests/clinical/test_transport_parity.py``).

An optional ``on_call(tool, args, elapsed_ms, error)`` hook lets the audit log record every tool call.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import threading
import time
from collections.abc import Callable, Iterable
from concurrent.futures import Future
from typing import Any, Protocol

from careloop.clinical.drug_knowledge import BeersHit, InteractionHit, MedRef, RenalHit
from careloop.clinical.openfda import DrugLabel
from careloop.clinical.pubmed import PubMedArticle
from careloop.clinical.rxnorm import DrugConcept
from careloop.clinical.trials import Trial
from careloop.models import MedItem, ObsItem, PatientSummary

log = logging.getLogger(__name__)

#: environment variables forwarded to a spawned stdio server (the MCP SDK passes only a minimal env)
FORWARD_ENV_PREFIXES = ("CARELOOP_", "FHIR_", "NCBI_", "XDG_", "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "SSL_CERT",
                        "REQUESTS_CA_BUNDLE", "PYTHONPATH", "http_proxy", "https_proxy", "no_proxy")

OnCall = Callable[[str, dict, float, str | None], None]


class ToolCallError(RuntimeError):
    """A tool reported an error (unknown patient, bad argument, upstream API failure...)."""


class Transport(Protocol):
    name: str

    def call(self, tool: str, args: dict[str, Any]) -> dict[str, Any]: ...

    def list_tools(self) -> list[str]: ...

    def close(self) -> None: ...


# ----------------------------------------------------------------------------------------------------
# transports
# ----------------------------------------------------------------------------------------------------
class InProcessTransport:
    name = "inprocess"

    def call(self, tool: str, args: dict[str, Any]) -> dict[str, Any]:
        from careloop.clinical import tools as T

        fn = T.TOOLS.get(tool)
        if fn is None:
            raise ToolCallError(f"unknown tool {tool!r}")
        try:
            result = fn(**args)
        except KeyError as exc:
            raise ToolCallError(f"not found: {exc.args[0] if exc.args else exc}") from exc
        except (ValueError, RuntimeError) as exc:  # bad arguments, HttpError / FixtureMissingError
            raise ToolCallError(str(exc)) from exc
        # JSON round-trip so in-process results are byte-for-byte what MCP would carry
        return json.loads(json.dumps(result))

    def list_tools(self) -> list[str]:
        from careloop.clinical import tools as T

        return list(T.TOOLS)

    def close(self) -> None:
        return None


class McpTransport:
    """MCP client running on a private event loop thread so the agent-facing API stays synchronous."""

    name = "mcp"

    def __init__(self, url: str | None = None, command: str | None = None, args: list[str] | None = None,
                 env: dict[str, str] | None = None, timeout: float = 180.0, extra_env: dict[str, str] | None = None):
        self.url = url if url is not None else os.getenv("CARELOOP_MCP_URL") or None
        self.command = command or sys.executable
        self.args = args if args is not None else ["-m", "careloop.mcp_server"]
        self.env = env if env is not None else {k: v for k, v in os.environ.items()
                                                if k.startswith(FORWARD_ENV_PREFIXES)}
        self.env.update(extra_env or {})
        self.timeout = timeout
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._session: Any = None
        self._ready = threading.Event()
        self._stop: asyncio.Event | None = None
        self._error: BaseException | None = None
        self._lock = threading.Lock()

    # -- lifecycle -----------------------------------------------------------------------------------
    def _start(self) -> None:
        with self._lock:
            if self._thread is not None:
                return
            self._loop = asyncio.new_event_loop()
            self._thread = threading.Thread(target=self._loop.run_forever, name="careloop-mcp-client", daemon=True)
            self._thread.start()
            asyncio.run_coroutine_threadsafe(self._runner(), self._loop)
        if not self._ready.wait(self.timeout):
            raise ToolCallError("timed out connecting to the CareLoop MCP server")
        if self._error is not None:
            raise ToolCallError(f"could not start MCP session: {self._error!r}") from self._error

    async def _runner(self) -> None:
        self._stop = asyncio.Event()
        try:
            try:
                from mcp import Client  # mcp >= 2
            except ImportError:  # pragma: no cover - mcp 1.x
                Client = None  # type: ignore[assignment]  # noqa: N806
            if Client is not None:
                from mcp import StdioServerParameters

                target: Any = self.url or StdioServerParameters(command=self.command, args=self.args, env=self.env)
                async with Client(target, read_timeout_seconds=self.timeout) as client:
                    self._session = client
                    self._ready.set()
                    await self._stop.wait()
            else:  # pragma: no cover - mcp 1.x path
                await self._runner_v1()
        except BaseException as exc:  # surface start-up failures to the caller thread
            self._error = exc
            self._ready.set()
        finally:
            self._session = None

    async def _runner_v1(self) -> None:  # pragma: no cover - exercised only with mcp 1.x installed
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        if self.url:
            from mcp.client.streamable_http import streamablehttp_client

            cm: Any = streamablehttp_client(self.url)
        else:
            cm = stdio_client(StdioServerParameters(command=self.command, args=self.args, env=self.env))
        async with cm as streams:
            read, write = streams[0], streams[1]
            async with ClientSession(read, write) as session:
                await session.initialize()
                self._session = session
                self._ready.set()
                assert self._stop is not None
                await self._stop.wait()

    def _submit(self, coro: Any) -> Any:
        self._start()
        assert self._loop is not None
        fut: Future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return fut.result(self.timeout)

    def close(self) -> None:
        if self._loop is None:
            return
        if self._stop is not None:
            self._loop.call_soon_threadsafe(self._stop.set)
        deadline = time.monotonic() + 10
        while self._session is not None and time.monotonic() < deadline:
            time.sleep(0.02)
        self._loop.call_soon_threadsafe(self._loop.stop)
        if self._thread is not None:
            self._thread.join(timeout=5)
        self._loop = self._thread = None
        self._ready.clear()

    # -- calls ---------------------------------------------------------------------------------------
    def list_tools(self) -> list[str]:
        async def _list() -> list[str]:
            res = await self._session.list_tools()
            return [t.name for t in res.tools]

        return self._submit(_list())

    def list_tool_specs(self) -> list[dict[str, Any]]:
        async def _list() -> list[dict[str, Any]]:
            res = await self._session.list_tools()
            out = []
            for t in res.tools:
                schema = getattr(t, "input_schema", None) or getattr(t, "inputSchema", None)
                out.append({"name": t.name, "description": t.description, "input_schema": schema})
            return out

        return self._submit(_list())

    def call(self, tool: str, args: dict[str, Any]) -> dict[str, Any]:
        async def _call() -> Any:
            return await self._session.call_tool(tool, args)

        res = self._submit(_call())
        is_error = getattr(res, "is_error", None)
        if is_error is None:
            is_error = getattr(res, "isError", False)
        texts = [c.text for c in (res.content or []) if getattr(c, "type", "") == "text"]
        if is_error:
            raise ToolCallError(" ".join(texts) or f"tool {tool} failed")
        structured = getattr(res, "structured_content", None)
        if structured is None:
            structured = getattr(res, "structuredContent", None)
        if structured is not None:
            return structured
        return json.loads(texts[0]) if texts else {}


def make_transport(kind: str | None = None) -> Transport:
    kind = (kind or os.getenv("CARELOOP_TOOLS") or "inprocess").strip().lower()
    if kind in ("inprocess", "in-process", "local"):
        return InProcessTransport()
    if kind == "mcp":
        return McpTransport()
    raise ValueError(f"CARELOOP_TOOLS must be 'inprocess' or 'mcp', got {kind!r}")


# ----------------------------------------------------------------------------------------------------
# agent-facing API
# ----------------------------------------------------------------------------------------------------
def _med_payload(meds: Iterable[Any]) -> list[Any]:
    out: list[Any] = []
    for m in meds:
        if isinstance(m, str):
            out.append(m)
        elif isinstance(m, MedItem):
            out.append({"name": m.name, "rxcui": m.rxcui, "dose": m.dose, "source": m.source.model_dump(mode="json")})
        else:
            out.append(MedRef.coerce(m).model_dump(mode="json", exclude_none=True))
    return out


class ClinicalTools:
    """Synchronous facade over the clinical tool set (FHIR, RxNorm, openFDA, PubMed, trials, knowledge)."""

    def __init__(self, transport: str | Transport | None = None, on_call: OnCall | None = None):
        self.transport: Transport = transport if (transport is not None and not isinstance(transport, str)) \
            else make_transport(transport)
        self.on_call = on_call

    def __enter__(self) -> ClinicalTools:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        self.transport.close()

    @property
    def transport_name(self) -> str:
        return self.transport.name

    def call(self, tool: str, **args: Any) -> dict[str, Any]:
        """Raw JSON call (what an LLM tool-use loop would do)."""
        t0 = time.perf_counter()
        err: str | None = None
        try:
            return self.transport.call(tool, args)
        except Exception as exc:
            err = str(exc)
            raise
        finally:
            if self.on_call is not None:
                try:
                    self.on_call(tool, args, (time.perf_counter() - t0) * 1000, err)
                except Exception:  # an audit hook must never break a tool call
                    log.exception("on_call hook failed")

    def tools(self) -> list[str]:
        return self.transport.list_tools()

    # -- FHIR ----------------------------------------------------------------------------------------
    def list_patients(self) -> list[dict]:
        return self.call("fhir_list_patients")["patients"]

    def patient_summary(self, patient_id: str, *, obs_per_code: int | None = 5, key_labs_only: bool = False,
                        include_inactive_meds: bool = False, encounter_limit: int = 15) -> PatientSummary:
        data = self.call("fhir_patient_summary", patient_id=patient_id, obs_per_code=obs_per_code,
                         key_labs_only=key_labs_only, include_inactive_meds=include_inactive_meds,
                         encounter_limit=encounter_limit)
        return PatientSummary.model_validate(data)

    def new_observations(self, patient_id: str, since_iso: str | None = None) -> list[ObsItem]:
        data = self.call("fhir_new_observations", patient_id=patient_id, since_iso=since_iso)
        return [ObsItem.model_validate(o) for o in data["observations"]]

    # -- drugs ---------------------------------------------------------------------------------------
    def normalize_drug(self, name: str, rxcui: str | None = None) -> DrugConcept:
        return DrugConcept.model_validate(self.call("rxnorm_normalize", name=name, rxcui=rxcui))

    def label(self, ingredient: str | None = None, rxcui: str | None = None) -> DrugLabel | None:
        data = self.call("openfda_label", ingredient=ingredient, rxcui=rxcui, full=True)
        if not data.get("found"):
            return None
        data.pop("found", None)
        return DrugLabel.model_validate(data)

    def label_sections(self, ingredient: str, sections: list[str] | None = None,
                       max_chars: int | None = 6000) -> dict[str, Any]:
        """LLM-sized label view: selected sections, truncated."""
        return self.call("openfda_label", ingredient=ingredient, sections=sections, max_chars=max_chars)

    def interactions(self, meds: Iterable[Any], normalize: bool = True) -> list[InteractionHit]:
        data = self.call("knowledge_interactions", meds=_med_payload(meds), normalize=normalize)
        return [InteractionHit.model_validate(h) for h in data["hits"]]

    def renal_flags(self, egfr: float | None, meds: Iterable[Any], normalize: bool = True) -> list[RenalHit]:
        if egfr is None:
            return []
        data = self.call("knowledge_renal", egfr=float(egfr), meds=_med_payload(meds), normalize=normalize)
        return [RenalHit.model_validate(h) for h in data["hits"]]

    def beers_flags(self, age: int | None, meds: Iterable[Any], normalize: bool = True) -> list[BeersHit]:
        if age is None:
            return []
        data = self.call("knowledge_beers", age=int(age), meds=_med_payload(meds), normalize=normalize)
        return [BeersHit.model_validate(h) for h in data["hits"]]

    # -- literature / trials -------------------------------------------------------------------------
    def pubmed_search(self, query: str, n: int = 5, mindate: str | None = None) -> list[PubMedArticle]:
        data = self.call("pubmed_search", query=query, n=n, mindate=mindate)
        return [PubMedArticle.model_validate(a) for a in data["articles"]]

    def pubmed_fetch(self, pmids: Iterable[str]) -> list[PubMedArticle]:
        data = self.call("pubmed_fetch", pmids=[str(p) for p in pmids])
        return [PubMedArticle.model_validate(a) for a in data["articles"]]

    def trials_search(self, condition: str, *, location: str | None = None, age: float | None = None,
                      sex: str | None = None, recruiting: bool = True, term: str | None = None,
                      n: int = 10) -> list[Trial]:
        data = self.call("trials_search", condition=condition, location=location, age=age, sex=sex,
                         recruiting=recruiting, term=term, n=n)
        return [Trial.model_validate(t) for t in data["trials"]]


_default_tools: ClinicalTools | None = None
_default_lock = threading.Lock()


def default_tools() -> ClinicalTools:
    """Process-wide ClinicalTools using the transport chosen by CARELOOP_TOOLS."""
    global _default_tools
    with _default_lock:
        if _default_tools is None:
            _default_tools = ClinicalTools()
        return _default_tools
