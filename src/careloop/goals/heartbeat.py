"""Hourly heartbeat for one patient: new data -> goal progress -> quiet / nudge / escalate.

The heartbeat is the "always-on" part of CareLoop, so its default is silence:
* **escalate** when a new observation crosses a deterministic critical-value threshold
  (`safety.redflags.check_observation`); the clinician is alerted, nothing is sent to the patient.
* **nudge** when a goal changes status (met, regressed, became overdue/blocked) or a new reading
  shows progress. The patient-facing nudge is a template, and still goes to the approval queue.
* **quiet** otherwise, including when nothing new arrived.

Idempotent: observations are tracked by FHIR resource id in the heartbeat state, goals fold each
observation once, and approval ids are derived from the triggering data, so re-running a tick (or
two workers racing) cannot double-notify.
"""
from __future__ import annotations

import logging
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

from langgraph.store.base import BaseStore

from careloop.approvals import ApprovalService
from careloop.audit import AuditLog
from careloop.goals.goals import COMPARATOR_SYMBOL, GoalStore, evaluate_goal
from careloop.interfaces import ClinicalTools, call_tool_sync, coerce_observations
from careloop.memory.store import patient_ns, validate_patient_id
from careloop.models import ApprovalRequest, Finding, GoalEvaluation, HeartbeatResult, ObsItem
from careloop.safety.output_guard import cite
from careloop.safety.redflags import check_observation

log = logging.getLogger(__name__)

_HB_NS = uuid.UUID("9a3e6f1d-77c2-4b8a-a1f0-0d2c4e6b8a35")
STATE_KEY = "state"
MAX_SEEN = 2000


def heartbeat_job_id(patient_id: str) -> str:
    return f"heartbeat:{patient_id}"


def ensure_heartbeat_schedule(scheduler, patient_id: str) -> str:
    """Idempotently ensure exactly one heartbeat job for the patient (delegates to PlaybookScheduler)."""
    return scheduler.ensure_heartbeat(patient_id)


def load_state(store: BaseStore, patient_id: str) -> dict[str, Any]:
    item = store.get(patient_ns(patient_id, "heartbeat"), STATE_KEY)
    return dict(item.value) if item else {"patient_id": patient_id, "seen": [], "since": None, "runs": 0}


def _save_state(store: BaseStore, patient_id: str, state: dict[str, Any]) -> None:
    state["seen"] = state.get("seen", [])[-MAX_SEEN:]
    store.put(patient_ns(patient_id, "heartbeat"), STATE_KEY, state, index=False)


def _nudge_text(ev: GoalEvaluation) -> str | None:
    target = f"{COMPARATOR_SYMBOL.get(ev.comparator or '', '')} {ev.target:g}" if ev.target is not None else ""
    value = f"{ev.latest_value:g}" if ev.latest_value is not None else None
    ref = " ".join(cite(e) for e in ev.evidence)
    if ev.status_after == "met" and ev.status_before != "met":
        return f"Good news: your latest reading ({value}, {ev.latest_date}) {ref} meets the goal your care team set ({ev.title}, target {target}). Keep it up!"
    if ev.status_before == "met" and ev.status_after == "active":
        return f"Your latest reading ({value}, {ev.latest_date}) {ref} is outside the goal your care team set ({ev.title}). Your care team will review it with you."
    if ev.status_after == "blocked" and ev.status_before != "blocked":
        return f"The target date for a goal your care team set ({ev.title}) has passed. Would you like to book a check-in to talk about it?"
    if ev.new_points and ev.trend == "improving":
        return f"Nice progress: your latest reading ({value}, {ev.latest_date}) {ref} is moving towards your goal ({ev.title}, target {target})."
    return None


def run_heartbeat(
    patient_id: str, *, tools: ClinicalTools | None, store: BaseStore, audit: AuditLog | None = None,
    approvals: ApprovalService | None = None, now: datetime | None = None, lookback_days: int = 30,
) -> HeartbeatResult:
    validate_patient_id(patient_id)
    now = now or datetime.now(UTC)
    state = load_state(store, patient_id)
    since = state.get("since") or (now - timedelta(days=lookback_days)).date().isoformat()
    result = HeartbeatResult(patient_id=patient_id, run_at=now, since=since)

    observations: list[ObsItem] = []
    if tools is None:
        result.reasons.append("no clinical tools configured")
    else:
        try:
            observations = coerce_observations(call_tool_sync(tools.new_observations, patient_id, since))
        except Exception as exc:
            log.warning("heartbeat could not fetch observations for %s: %s", patient_id, exc)
            result.reasons.append(f"observation fetch failed: {type(exc).__name__}")
    seen = set(state.get("seen", []))
    fresh = [o for o in observations if o.source.id not in seen]
    result.new_observations = len(fresh)

    # 1. deterministic critical values -> clinician escalation
    for obs in fresh:
        hit = check_observation(obs)
        if hit is not None:
            result.findings.append(Finding(
                severity="critical" if hit.level == "emergent" else "high", title=f"{hit.level.title()} value: {hit.matched}",
                detail=f"{hit.sentence} {cite(obs.source)}", evidence=hit.evidence, category="critical_value",
                recommendation="Review today and contact the patient." if hit.level == "urgent" else "Contact the patient now.",
            ))

    # 2. goal progress (also runs without new data: goals can become overdue)
    goal_store = GoalStore(store, audit)
    for goal in goal_store.list(patient_id):
        if goal.status == "dropped":
            continue
        updated, ev = evaluate_goal(goal, fresh, now=now)
        if ev.changed or ev.new_points:
            goal_store.save(updated)
            result.goal_updates.append(ev)

    # 3. decision
    nudges = [(ev, text) for ev in result.goal_updates if (text := _nudge_text(ev))]
    if result.findings:
        result.decision = "escalate"
        result.reasons.append(f"{len(result.findings)} critical/abnormal value(s)")
        result.message = "Heartbeat alert: " + "; ".join(f.title for f in result.findings)
    elif nudges:
        result.decision = "nudge"
        result.reasons += [f"goal '{ev.title}': {ev.status_before} -> {ev.status_after}, trend {ev.trend}" for ev, _ in nudges]
        result.message = "\n".join(text for _, text in nudges)
    else:
        result.reasons.append("nothing changed" if not fresh else "new data, no change worth a message")

    # 4. patient-facing nudges are drafts for the clinician queue (clinical content never goes out unreviewed)
    if result.decision == "nudge" and approvals is not None:
        trigger = ",".join(sorted({e.id for ev, _ in nudges for e in ev.evidence} | {f"{ev.goal_id}:{ev.status_after}" for ev, _ in nudges}))
        approval_id = uuid.uuid5(_HB_NS, f"{patient_id}:{trigger}").hex
        citations = [e for ev, _ in nudges for e in ev.evidence]
        approvals.submit(ApprovalRequest(
            id=approval_id, patient_id=patient_id, thread_id=f"heartbeat:{patient_id}", agent="heartbeat",
            kind="patient_message", draft=result.message or "", citations=citations,
            findings=[Finding(severity="info", title=ev.title, detail=ev.note, evidence=ev.evidence, category="goal") for ev, _ in nudges],
        ), actor="system:heartbeat")
        result.approval_id = approval_id

    # 5. persist state
    if fresh:
        state["seen"] = [*state.get("seen", []), *[o.source.id for o in fresh]]
        latest = max((o.date or "" for o in fresh), default="")
        if latest and latest > (state.get("since") or ""):
            state["since"] = latest[:10]
    state.update(last_run_at=now.isoformat(), last_decision=result.decision, runs=int(state.get("runs", 0)) + 1)
    _save_state(store, patient_id, state)
    if audit is not None:
        audit.append("system:heartbeat", "heartbeat.run", patient_id=patient_id, detail={
            "decision": result.decision, "new_observations": result.new_observations,
            "goal_updates": len(result.goal_updates), "findings": len(result.findings), "approval_id": result.approval_id,
        })
    return result
