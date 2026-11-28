"""Domain-agent registry: the plug-in point for CareLoop's domain agents.

A domain agent is either
* a callable `(ctx: AgentContext, deps: AgentDeps) -> AgentResult` (sync or async), or
* a compiled LangGraph subgraph whose input state has `context` (the `AgentContext` as a dict) and
  whose output state has `result` (an `AgentResult` or its dict). `deps` reach the subgraph through
  `config["configurable"]["careloop_deps"]` (see `deps_from_config`).

Register with `registry.register(AgentSpec(...))`, the `@registry.agent(...)` decorator, or
`registry.register_graph(name, compiled_graph, ...)`. Agent modules shipped in
`careloop.agents.<name>` are discovered by `discover_agents()` if they expose
`register(registry: AgentRegistry) -> None`.

Contract every agent must honour (enforced downstream by the supervisor):
* Cite every clinical claim inline with `cite(source_ref)` markers and return those refs in
  `AgentResult.citations`; put the source snippet in `SourceRef.label` so numbers can be checked.
* Set `needs_approval=True` (+ `approval_kind`) for anything that would reach a patient with
  clinical content, any medication change, letter or order. The supervisor interrupts on it.
* Never decide emergencies; red flags are handled before agents run.
"""
from __future__ import annotations

import importlib
import inspect
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from careloop.models import AgentResult, ApprovalKind, Goal, PatientSummary

log = logging.getLogger(__name__)

Audience = Literal["patient", "clinician"]
PHASE2_AGENT_MODULES = ("care_coordinator", "med_safety", "evidence", "trial_scout", "documentation")


class AgentContext(BaseModel):
    """Everything an agent may read. Serialisable, so it can cross subgraph / process boundaries."""

    model_config = ConfigDict(extra="allow")

    patient_id: str
    thread_id: str
    run_id: str
    message: str
    audience: Audience
    role: str
    intent: str
    summary: PatientSummary | None = None
    memories: list[dict[str, Any]] = Field(default_factory=list)
    goals: list[Goal] = Field(default_factory=list)
    history: list[dict[str, Any]] = Field(default_factory=list)
    playbook: dict[str, Any] | None = None
    flags: dict[str, Any] = Field(default_factory=dict)


@dataclass
class AgentDeps:
    """Non-serialisable collaborators handed to agents (never stored in graph state)."""

    tools: Any = None  # careloop.interfaces.ClinicalTools
    llm: Any = None  # careloop.llm.LLMClient
    store: Any = None  # langgraph BaseStore
    subagents: Any = None  # careloop.agents.subagents.SubagentRunner
    emit: Callable[[dict[str, Any]], None] = lambda event: None  # stream custom events (token/finding)


def deps_from_config(config: dict[str, Any] | None) -> AgentDeps:
    """For subgraph agents: recover `AgentDeps` from the RunnableConfig."""
    return ((config or {}).get("configurable") or {}).get("careloop_deps") or AgentDeps()


AgentRunner = Callable[[AgentContext, AgentDeps], Any]


@dataclass
class AgentSpec:
    name: str
    description: str
    runner: AgentRunner | None = None
    graph: Any = None  # compiled LangGraph (alternative to runner)
    intents: tuple[str, ...] = ()
    keywords: tuple[str, ...] = ()
    audiences: tuple[Audience, ...] = ("patient", "clinician")
    in_brief: bool = False
    timeout_s: float | None = None
    default_approval_kind: ApprovalKind | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if (self.runner is None) == (self.graph is None):
            raise ValueError(f"agent {self.name!r} needs exactly one of runner= or graph=")
        if not self.name.isidentifier():
            raise ValueError(f"agent name {self.name!r} must be a python identifier")

    @property
    def kind(self) -> str:
        return "subgraph" if self.graph is not None else ("async" if inspect.iscoroutinefunction(self.runner) else "callable")

    def describe(self) -> dict[str, Any]:
        return {"name": self.name, "description": self.description, "kind": self.kind, "intents": list(self.intents),
                "keywords": list(self.keywords), "audiences": list(self.audiences), "in_brief": self.in_brief}


class AgentRegistry:
    def __init__(self) -> None:
        self._agents: dict[str, AgentSpec] = {}

    # -- registration
    def register(self, spec: AgentSpec, *, replace: bool = False) -> AgentSpec:
        if spec.name in self._agents and not replace:
            raise ValueError(f"agent {spec.name!r} already registered (pass replace=True to override)")
        self._agents[spec.name] = spec
        log.debug("registered agent %s (%s)", spec.name, spec.kind)
        return spec

    def agent(self, name: str, description: str, **meta: Any) -> Callable[[AgentRunner], AgentRunner]:
        replace = meta.pop("replace", False)

        def decorator(fn: AgentRunner) -> AgentRunner:
            self.register(AgentSpec(name=name, description=description, runner=fn, **meta), replace=replace)
            return fn
        return decorator

    def register_graph(self, name: str, graph: Any, description: str, **meta: Any) -> AgentSpec:
        replace = meta.pop("replace", False)
        return self.register(AgentSpec(name=name, description=description, graph=graph, **meta), replace=replace)

    def unregister(self, name: str) -> None:
        self._agents.pop(name, None)

    # -- lookup
    def get(self, name: str) -> AgentSpec | None:
        return self._agents.get(name)

    def __contains__(self, name: object) -> bool:
        return name in self._agents

    def names(self) -> list[str]:
        return list(self._agents)

    def available(self, audience: Audience) -> list[AgentSpec]:
        return [s for s in self._agents.values() if audience in s.audiences]

    def for_intent(self, intent: str, audience: Audience) -> list[AgentSpec]:
        return [s for s in self.available(audience) if intent in s.intents]

    def brief_agents(self, audience: Audience = "clinician") -> list[AgentSpec]:
        return [s for s in self.available(audience) if s.in_brief]

    def describe(self) -> list[dict[str, Any]]:
        return [s.describe() for s in self._agents.values()]

    def copy(self) -> AgentRegistry:
        clone = AgentRegistry()
        clone._agents = dict(self._agents)
        return clone


def discover_agents(registry: AgentRegistry, modules: Sequence[str] = PHASE2_AGENT_MODULES) -> list[str]:
    """Import optional agent modules and let each register itself. Missing modules are skipped."""
    loaded = []
    for mod_name in modules:
        try:
            module = importlib.import_module(f"careloop.agents.{mod_name}")
        except ModuleNotFoundError as exc:
            if exc.name == f"careloop.agents.{mod_name}":
                continue
            raise
        hook = getattr(module, "register", None)
        if callable(hook):
            hook(registry)
            loaded.append(mod_name)
    return loaded


def coerce_result(value: Any, agent: str) -> AgentResult:
    if isinstance(value, AgentResult):
        return value
    if isinstance(value, dict) and "result" in value and not {"answer"} <= set(value):
        value = value["result"]
    if isinstance(value, AgentResult):
        return value
    if isinstance(value, dict):
        return AgentResult.model_validate({"agent": agent, **value})
    raise TypeError(f"agent {agent!r} returned {type(value).__name__}, expected AgentResult")


def build_default_registry(*, discover: bool = True) -> AgentRegistry:
    """Registry with the built-in `general` agent plus any discovered domain agents."""
    from careloop.agents.general import register as register_general

    registry = AgentRegistry()
    register_general(registry)
    if discover:
        discover_agents(registry)
    return registry
