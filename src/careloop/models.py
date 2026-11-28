"""Shared contracts. Every clinical item carries a SourceRef so outputs stay grounded."""
from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


def utcnow() -> datetime:
    return datetime.now(UTC)


class SourceRef(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["fhir", "openfda", "pubmed", "trial", "rxnorm", "rule", "memory"]
    id: str
    url: str | None = None
    label: str | None = None


class CodedItem(BaseModel):
    code: str | None = None
    system: str | None = None
    display: str
    status: str | None = None
    onset: str | None = None
    source: SourceRef


class MedItem(BaseModel):
    name: str
    rxcui: str | None = None
    dose: str | None = None
    frequency: str | None = None
    status: str = "active"
    authored: str | None = None
    source: SourceRef


class ObsItem(BaseModel):
    code: str
    display: str
    value: float | str | None = None
    unit: str | None = None
    date: str | None = None
    source: SourceRef


class PatientSummary(BaseModel):
    patient_id: str
    name_redacted: str
    age: int | None = None
    sex: str | None = None
    conditions: list[CodedItem] = Field(default_factory=list)
    medications: list[MedItem] = Field(default_factory=list)
    observations: list[ObsItem] = Field(default_factory=list)
    allergies: list[CodedItem] = Field(default_factory=list)
    encounters: list[CodedItem] = Field(default_factory=list)
    careplans: list[CodedItem] = Field(default_factory=list)

    def latest(self, code: str) -> ObsItem | None:
        obs = [o for o in self.observations if o.code == code and o.value is not None]
        return max(obs, key=lambda o: o.date or "", default=None)


Severity = Literal["info", "warn", "high", "critical"]


class Finding(BaseModel):
    severity: Severity
    title: str
    detail: str
    evidence: list[SourceRef] = Field(default_factory=list)
    recommendation: str | None = None
    category: str | None = None


class NodeTiming(BaseModel):
    node: str
    ms: float


class Goal(BaseModel):
    id: str
    patient_id: str
    title: str
    metric_code: str | None = None  # LOINC code evaluated by the heartbeat
    target: float | None = None
    comparator: Literal["lt", "le", "gt", "ge", "eq"] | None = None
    due: str | None = None
    status: Literal["active", "met", "blocked", "dropped"] = "active"
    history: list[dict] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utcnow)


ApprovalKind = Literal["patient_message", "med_change", "letter", "order"]


class ApprovalRequest(BaseModel):
    id: str
    patient_id: str
    thread_id: str
    agent: str
    kind: ApprovalKind
    draft: str
    findings: list[Finding] = Field(default_factory=list)
    citations: list[SourceRef] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utcnow)
    status: Literal["pending", "approved", "edited", "rejected"] = "pending"
    decided_by: str | None = None
    decision_note: str | None = None
    final_text: str | None = None


class AgentResult(BaseModel):
    agent: str
    answer: str
    findings: list[Finding] = Field(default_factory=list)
    citations: list[SourceRef] = Field(default_factory=list)
    needs_approval: bool = False
    approval_kind: ApprovalKind | None = None
    trace: list[NodeTiming] = Field(default_factory=list)


class MemoryNote(BaseModel):
    patient_id: str
    text: str
    kind: Literal["preference", "fact", "correction", "event"] = "fact"
    source: str = "conversation"
    created_at: datetime = Field(default_factory=utcnow)
    superseded_by: str | None = None
    id: str | None = None


class GoalEvaluation(BaseModel):
    """Outcome of evaluating one goal against observation history (produced by the heartbeat)."""

    goal_id: str
    title: str
    status_before: str
    status_after: str
    latest_value: float | None = None
    latest_date: str | None = None
    target: float | None = None
    comparator: str | None = None
    trend: Literal["improving", "worsening", "flat", "unknown"] = "unknown"
    met: bool = False
    overdue: bool = False
    changed: bool = False
    new_points: int = 0
    note: str = ""
    evidence: list[SourceRef] = Field(default_factory=list)


class HeartbeatResult(BaseModel):
    """One heartbeat tick for one patient. `decision` is quiet unless something actually changed."""

    patient_id: str
    run_at: datetime = Field(default_factory=utcnow)
    since: str | None = None
    decision: Literal["quiet", "nudge", "escalate"] = "quiet"
    reasons: list[str] = Field(default_factory=list)
    new_observations: int = 0
    goal_updates: list[GoalEvaluation] = Field(default_factory=list)
    findings: list[Finding] = Field(default_factory=list)
    message: str | None = None
    approval_id: str | None = None
