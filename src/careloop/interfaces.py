"""Structural interfaces CareLoop's runtime depends on, plus small async helpers.

`ClinicalTools` is implemented by `careloop.mcp_client.ClinicalTools` (MCP or in-process). The core
runtime only relies on this protocol, so tests can pass a fake and the MCP transport stays an
implementation detail. Methods may be sync or async; call them through `call_tool`.
"""
from __future__ import annotations

import asyncio
import inspect
from collections.abc import Callable
from typing import Any, Protocol, runtime_checkable

from careloop.models import ObsItem, PatientSummary


@runtime_checkable
class ClinicalTools(Protocol):
    def patient_summary(self, patient_id: str) -> PatientSummary: ...

    def list_patients(self) -> list[dict]: ...

    def new_observations(self, patient_id: str, since_iso: str | None) -> list[ObsItem]: ...


async def call_tool(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Call a sync-or-async tool without blocking the event loop."""
    if inspect.iscoroutinefunction(fn):
        return await fn(*args, **kwargs)
    result = await asyncio.to_thread(fn, *args, **kwargs)
    if inspect.isawaitable(result):
        return await result
    return result


def call_tool_sync(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Call a sync-or-async tool from synchronous code (worker threads, CLI)."""
    result = fn(*args, **kwargs)
    if inspect.isawaitable(result):
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(_await(result))
        raise RuntimeError("call_tool_sync used inside a running event loop; use `await call_tool(...)`")
    return result


async def _await(awaitable):
    return await awaitable


def coerce_summary(value: Any) -> PatientSummary:
    return value if isinstance(value, PatientSummary) else PatientSummary.model_validate(value)


def coerce_observations(values: Any) -> list[ObsItem]:
    return [v if isinstance(v, ObsItem) else ObsItem.model_validate(v) for v in (values or [])]
