"""Care-plan goals: CRUD in the patient-scoped store and progress evaluation from observations.

Goals live in `("patient", <id>, "goals")`, so they inherit the same isolation guarantees as
memory and work identically on Postgres and in memory. A goal tracks one LOINC metric with a
comparator and target (e.g. HbA1c `lt` 7.0); qualitative goals (no metric) are only checked for
being overdue.

Evaluation is pure and idempotent: each observation is folded into `history` once (keyed by its
FHIR resource id), and the status machine is
    active --(latest value satisfies target)--> met
    met    --(latest value no longer satisfies)--> active   (regression)
    active --(due date passed, not met)--> blocked
Dropped goals are never re-evaluated.
"""
from __future__ import annotations

import operator
import uuid
from collections.abc import Iterable
from datetime import UTC, date, datetime
from typing import Any

from langgraph.store.base import BaseStore

from careloop.audit import AuditLog
from careloop.memory.store import patient_ns, validate_patient_id
from careloop.models import Goal, GoalEvaluation, ObsItem, PatientSummary, SourceRef
from careloop.safety.redflags import numeric_value

COMPARATORS = {"lt": operator.lt, "le": operator.le, "gt": operator.gt, "ge": operator.ge, "eq": lambda a, b: abs(a - b) < 1e-9}
COMPARATOR_SYMBOL = {"lt": "<", "le": "<=", "gt": ">", "ge": ">=", "eq": "="}
_GOAL_NS = uuid.UUID("0b8f7a52-3a5f-4b8e-9a43-1f3f7c2d9e10")

# Equivalent LOINC codes for the metrics CareLoop tracks most often.
METRIC_ALIASES: dict[str, set[str]] = {
    "4548-4": {"4548-4", "17856-6", "41995-2", "4549-2"},  # HbA1c
    "8480-6": {"8480-6"},  # systolic BP
    "8462-4": {"8462-4"},  # diastolic BP
    "18262-6": {"18262-6", "13457-7", "2089-1"},  # LDL cholesterol
    "39156-5": {"39156-5"},  # BMI
    "29463-7": {"29463-7", "3141-9"},  # body weight
    "33914-3": {"33914-3", "62238-1", "98979-8", "48642-3", "48643-1"},  # eGFR
}

# Conservative default targets proposed from conditions / care plans; a clinician confirms them.
CONDITION_GOALS: list[tuple[tuple[str, ...], dict[str, Any]]] = [
    (("diabetes", "prediabetes", "hyperglycemia"), {"title": "HbA1c below 7.0%", "metric_code": "4548-4", "comparator": "lt", "target": 7.0}),
    (("hypertension", "high blood pressure"), {"title": "Systolic blood pressure below 130 mmHg", "metric_code": "8480-6", "comparator": "lt", "target": 130.0}),
    (("hyperlipidemia", "hypercholesterolemia", "dyslipidemia"), {"title": "LDL cholesterol below 100 mg/dL", "metric_code": "18262-6", "comparator": "lt", "target": 100.0}),
    (("obesity", "body mass index 30", "bmi 30"), {"title": "BMI below 30 kg/m2", "metric_code": "39156-5", "comparator": "lt", "target": 30.0}),
]


def _codes(metric_code: str | None) -> set[str]:
    if not metric_code:
        return set()
    for canonical, aliases in METRIC_ALIASES.items():
        if metric_code in aliases:
            return aliases | {canonical}
    return {metric_code}


def satisfies(value: float, comparator: str, target: float) -> bool:
    return bool(COMPARATORS[comparator](value, target))


def _today(now: datetime | None) -> date:
    return (now or datetime.now(UTC)).date()


def _parse_day(value: str | None) -> date | None:
    if not value:
        return None
    try:
        return date.fromisoformat(value[:10])
    except ValueError:
        return None


# ----------------------------------------------------------------------------- repository
class GoalStore:
    def __init__(self, store: BaseStore, audit: AuditLog | None = None):
        self.store = store
        self.audit = audit

    def _ns(self, patient_id: str):
        return patient_ns(patient_id, "goals")

    def save(self, goal: Goal) -> Goal:
        validate_patient_id(goal.patient_id)
        self.store.put(self._ns(goal.patient_id), goal.id, goal.model_dump(mode="json"), index=False)
        return goal

    def create(
        self, patient_id: str, title: str, *, metric_code: str | None = None, target: float | None = None,
        comparator: str | None = None, due: str | None = None, actor: str = "clinician", goal_id: str | None = None,
        source: SourceRef | None = None,
    ) -> Goal:
        if (metric_code is None) != (comparator is None) or (comparator is not None and target is None):
            raise ValueError("a measurable goal needs metric_code, comparator and target together")
        if comparator is not None and comparator not in COMPARATORS:
            raise ValueError(f"unknown comparator {comparator!r}")
        if due is not None and _parse_day(due) is None:
            raise ValueError("due must be an ISO date (YYYY-MM-DD)")
        goal = Goal(
            id=goal_id or uuid.uuid4().hex, patient_id=patient_id, title=title, metric_code=metric_code, target=target,
            comparator=comparator, due=due,
            history=[{"event": "created", "at": datetime.now(UTC).isoformat(), "by": actor,
                      **({"source": source.model_dump()} if source else {})}],
        )
        self.save(goal)
        if self.audit:
            self.audit.append(actor, "goal.create", patient_id=patient_id, resource=goal.id, detail={"title": title, "metric_code": metric_code})
        return goal

    def get(self, patient_id: str, goal_id: str) -> Goal | None:
        item = self.store.get(self._ns(patient_id), goal_id)
        if item is None or item.value.get("patient_id") != patient_id:
            return None
        return Goal.model_validate(item.value)

    def list(self, patient_id: str, status: str | None = None) -> list[Goal]:
        items = self.store.search(self._ns(patient_id), filter={"status": status} if status else None, limit=500)
        goals = [Goal.model_validate(i.value) for i in items if i.value.get("patient_id") == patient_id]
        return sorted(goals, key=lambda g: g.created_at)

    def update(self, patient_id: str, goal_id: str, *, actor: str = "clinician", **changes: Any) -> Goal:
        goal = self.get(patient_id, goal_id)
        if goal is None:
            raise KeyError(goal_id)
        allowed = {"title", "metric_code", "target", "comparator", "due", "status"}
        unknown = set(changes) - allowed
        if unknown:
            raise ValueError(f"cannot update fields: {sorted(unknown)}")
        changes = {k: v for k, v in changes.items() if v is not None}
        updated = goal.model_copy(update=changes)
        Goal.model_validate(updated.model_dump())  # re-validate literals (status/comparator)
        updated.history.append({"event": "updated", "at": datetime.now(UTC).isoformat(), "by": actor, "changes": changes})
        self.save(updated)
        if self.audit:
            self.audit.append(actor, "goal.update", patient_id=patient_id, resource=goal_id, detail={"changes": changes})
        return updated

    def drop(self, patient_id: str, goal_id: str, *, actor: str, reason: str = "") -> Goal:
        """Soft-delete: the goal stays with its history, but is never evaluated again."""
        goal = self.update(patient_id, goal_id, actor=actor, status="dropped")
        goal.history.append({"event": "dropped", "reason": reason, "by": actor, "at": datetime.now(UTC).isoformat()})
        return self.save(goal)

    def ensure_from_summary(self, summary: PatientSummary, *, actor: str = "system:goals") -> list[Goal]:
        """Create default measurable goals for conditions / care plans (idempotent, one per metric)."""
        existing = {g.metric_code for g in self.list(summary.patient_id) if g.metric_code}
        created = []
        for proposal in suggest_goals(summary):
            if proposal["metric_code"] in existing:
                continue
            goal_id = uuid.uuid5(_GOAL_NS, f"{summary.patient_id}:{proposal['metric_code']}").hex
            if self.get(summary.patient_id, goal_id) is not None:
                continue
            created.append(self.create(
                summary.patient_id, proposal["title"], metric_code=proposal["metric_code"], target=proposal["target"],
                comparator=proposal["comparator"], actor=actor, goal_id=goal_id, source=proposal["source"],
            ))
            existing.add(proposal["metric_code"])
        return created


def suggest_goals(summary: PatientSummary) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in [*summary.careplans, *summary.conditions]:
        if (item.status or "active").lower() not in {"active", "recurrence", "relapse", "unknown"}:
            continue
        text = item.display.lower()
        for keywords, goal in CONDITION_GOALS:
            if goal["metric_code"] not in seen and any(k in text for k in keywords):
                out.append({**goal, "source": item.source})
                seen.add(goal["metric_code"])
    return out


# ----------------------------------------------------------------------------- evaluation
def _direction_good(goal: Goal, prev: float, latest: float) -> str:
    if abs(latest - prev) < 1e-9:
        return "flat"
    if goal.comparator in ("lt", "le"):
        return "improving" if latest < prev else "worsening"
    if goal.comparator in ("gt", "ge"):
        return "improving" if latest > prev else "worsening"
    if goal.target is not None:
        return "improving" if abs(latest - goal.target) < abs(prev - goal.target) else "worsening"
    return "unknown"


def evaluate_goal(goal: Goal, observations: Iterable[ObsItem], *, now: datetime | None = None) -> tuple[Goal, GoalEvaluation]:
    """Fold new observations into the goal and recompute its status. Returns (updated goal, evaluation)."""
    status_before = goal.status
    if goal.status == "dropped":
        return goal, GoalEvaluation(goal_id=goal.id, title=goal.title, status_before="dropped", status_after="dropped",
                                    target=goal.target, comparator=goal.comparator, note="goal dropped; not evaluated")
    history = [dict(h) for h in goal.history]
    known_sources = {h.get("source_id") for h in history if h.get("source_id")}
    codes = _codes(goal.metric_code)
    new_points = []
    for obs in observations:
        val = numeric_value(obs.value)
        if obs.code not in codes or val is None or obs.source.id in known_sources:
            continue
        new_points.append({"event": "observation", "date": obs.date, "value": val, "unit": obs.unit,
                           "source_id": obs.source.id, "source": obs.source.model_dump()})
        known_sources.add(obs.source.id)
    history.extend(sorted(new_points, key=lambda p: p.get("date") or ""))
    points = sorted((h for h in history if h.get("event") == "observation"), key=lambda p: p.get("date") or "")

    latest = points[-1] if points else None
    met = bool(latest and goal.comparator and goal.target is not None and satisfies(latest["value"], goal.comparator, goal.target))
    trend = _direction_good(goal, points[-2]["value"], latest["value"]) if len(points) >= 2 else "unknown"
    due = _parse_day(goal.due)
    overdue = bool(due and due < _today(now) and not met)

    if met:
        status_after = "met"
    elif overdue:
        status_after = "blocked"
    else:
        status_after = "active"
    changed = status_after != status_before
    if changed:
        history.append({"event": "status", "from": status_before, "to": status_after, "at": (now or datetime.now(UTC)).isoformat()})

    note = _describe(goal, latest, met, trend, overdue, status_before, status_after)
    updated = goal.model_copy(update={"status": status_after, "history": history})
    evaluation = GoalEvaluation(
        goal_id=goal.id, title=goal.title, status_before=status_before, status_after=status_after,
        latest_value=latest["value"] if latest else None, latest_date=latest.get("date") if latest else None,
        target=goal.target, comparator=goal.comparator, trend=trend, met=met, overdue=overdue, changed=changed,
        new_points=len(new_points), note=note,
        evidence=[SourceRef.model_validate(latest["source"])] if latest and latest.get("source") else [],
    )
    return updated, evaluation


def _describe(goal: Goal, latest: dict | None, met: bool, trend: str, overdue: bool, before: str, after: str) -> str:
    target = f"{COMPARATOR_SYMBOL.get(goal.comparator or '', '')} {goal.target:g}" if goal.target is not None else ""
    if latest is None:
        base = f"{goal.title}: no measurements yet"
    else:
        unit = f" {latest['unit']}" if latest.get("unit") else ""
        verdict = "meets" if met else "does not yet meet"
        base = f"{goal.title}: latest {latest['value']:g}{unit} ({latest.get('date') or 'undated'}) {verdict} target {target}".rstrip()
        if trend != "unknown":
            base += f", {trend}"
    if overdue:
        base += f"; overdue since {goal.due}"
    if before != after:
        base += f" [status {before} -> {after}]"
    return base
