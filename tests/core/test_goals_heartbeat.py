"""Goal CRUD + evaluation, and heartbeat quiet / nudge / escalate behaviour."""
from datetime import UTC, datetime

import pytest
from core_support import FakeClinicalTools, obs, summary_a

from careloop.approvals import ApprovalService, InMemoryApprovalRepository
from careloop.audit import InMemoryAuditLog
from careloop.goals.goals import GoalStore, evaluate_goal, satisfies, suggest_goals
from careloop.goals.heartbeat import load_state, run_heartbeat

NOW = datetime(2026, 11, 27, 9, 0, tzinfo=UTC)


@pytest.mark.parametrize(("value", "comp", "target", "expected"), [
    (6.9, "lt", 7.0, True), (7.0, "lt", 7.0, False), (7.0, "le", 7.0, True),
    (60, "gt", 50, True), (50, "ge", 50, True), (5.0, "eq", 5.0, True),
])
def test_comparators(value, comp, target, expected):
    assert satisfies(value, comp, target) is expected


def test_goal_crud_and_validation(store):
    goals = GoalStore(store)
    g = goals.create("pat-a", "HbA1c below 7", metric_code="4548-4", comparator="lt", target=7.0, due="2027-01-31")
    assert goals.get("pat-a", g.id).title == "HbA1c below 7"
    assert goals.get("pat-b", g.id) is None  # isolation
    goals.update("pat-a", g.id, target=6.5, actor="clinician:x")
    assert goals.get("pat-a", g.id).target == 6.5
    goals.drop("pat-a", g.id, actor="clinician:x", reason="patient preference")
    assert goals.get("pat-a", g.id).status == "dropped"
    with pytest.raises(ValueError):
        goals.create("pat-a", "bad", metric_code="4548-4")  # comparator/target missing
    with pytest.raises(ValueError):
        goals.update("pat-a", g.id, history=[])  # not an updatable field


def test_evaluation_status_machine_and_idempotency(store):
    goals = GoalStore(store)
    g = goals.create("pat-a", "HbA1c below 7", metric_code="4548-4", comparator="lt", target=7.0, due="2026-12-31")
    g1, ev1 = evaluate_goal(g, [obs("pat-a", "o1", "4548-4", "HbA1c", 7.6, "%", "2026-09-01")], now=NOW)
    assert (ev1.status_after, ev1.met, ev1.changed) == ("active", False, False)
    g2, ev2 = evaluate_goal(g1, [obs("pat-a", "o2", "4548-4", "HbA1c", 6.8, "%", "2026-11-20")], now=NOW)
    assert (ev2.status_after, ev2.trend, ev2.changed) == ("met", "improving", True)
    assert ev2.evidence[0].id == "Observation/o2"
    g3, ev3 = evaluate_goal(g2, [obs("pat-a", "o2", "4548-4", "HbA1c", 6.8, "%", "2026-11-20")], now=NOW)
    assert ev3.new_points == 0 and not ev3.changed  # the same observation is folded once
    _, ev4 = evaluate_goal(g3, [obs("pat-a", "o3", "4548-4", "HbA1c", 7.4, "%", "2026-11-25")], now=NOW)
    assert (ev4.status_before, ev4.status_after, ev4.trend) == ("met", "active", "worsening")  # regression


def test_overdue_goal_becomes_blocked(store):
    g = GoalStore(store).create("pat-a", "Walk 30 min daily", due="2026-11-01")
    _, ev = evaluate_goal(g, [], now=NOW)
    assert ev.status_after == "blocked" and ev.overdue


def test_alias_codes_count_toward_goal(store):
    g = GoalStore(store).create("pat-a", "HbA1c", metric_code="4548-4", comparator="lt", target=7.0)
    _, ev = evaluate_goal(g, [obs("pat-a", "x", "17856-6", "HbA1c (HPLC)", 6.5, "%", "2026-11-01")], now=NOW)
    assert ev.met


def test_goals_suggested_from_conditions_idempotently(store):
    summary = summary_a()
    proposals = suggest_goals(summary)
    assert {p["metric_code"] for p in proposals} == {"4548-4", "8480-6"}
    goals = GoalStore(store)
    assert len(goals.ensure_from_summary(summary)) == 2
    assert goals.ensure_from_summary(summary) == []


def _components(store):
    audit = InMemoryAuditLog()
    return audit, ApprovalService(InMemoryApprovalRepository(), audit, store=store)


def test_heartbeat_quiet_when_nothing_changed(store):
    tools = FakeClinicalTools()
    audit, approvals = _components(store)
    GoalStore(store).create("pat-a", "HbA1c below 7", metric_code="4548-4", comparator="lt", target=7.0)
    result = run_heartbeat("pat-a", tools=tools, store=store, audit=audit, approvals=approvals, now=NOW)
    assert result.decision == "quiet" and result.new_observations == 0 and result.approval_id is None
    assert approvals.pending() == []


def test_heartbeat_nudges_on_goal_met_then_goes_quiet(store):
    tools = FakeClinicalTools()
    audit, approvals = _components(store)
    GoalStore(store).create("pat-a", "HbA1c below 7", metric_code="4548-4", comparator="lt", target=7.0)
    tools.push("pat-a", obs("pat-a", "new-a1c", "4548-4", "Hemoglobin A1c", 6.7, "%", "2026-11-26"))
    result = run_heartbeat("pat-a", tools=tools, store=store, audit=audit, approvals=approvals, now=NOW)
    assert result.decision == "nudge" and result.goal_updates[0].status_after == "met"
    pending = approvals.pending("pat-a")
    assert len(pending) == 1 and pending[0].kind == "patient_message"
    assert "[fhir:Observation/new-a1c]" in pending[0].draft  # cited, and drafted for approval
    again = run_heartbeat("pat-a", tools=tools, store=store, audit=audit, approvals=approvals, now=NOW)
    assert again.decision == "quiet" and again.new_observations == 0
    assert len(approvals.pending("pat-a")) == 1
    assert load_state(store, "pat-a")["runs"] == 2


def test_heartbeat_escalates_critical_value_without_patient_message(store):
    tools = FakeClinicalTools()
    audit, approvals = _components(store)
    tools.push("pat-a", obs("pat-a", "k1", "2823-3", "Potassium", 6.5, "mmol/L", "2026-11-26"))
    result = run_heartbeat("pat-a", tools=tools, store=store, audit=audit, approvals=approvals, now=NOW)
    assert result.decision == "escalate" and result.findings[0].severity == "critical"
    assert result.findings[0].evidence[0].id == "Observation/k1"
    assert approvals.pending() == []
    assert audit.entries()[-1].detail["decision"] == "escalate"


def test_heartbeat_without_tools_is_quiet(store):
    assert run_heartbeat("pat-a", tools=None, store=store, now=NOW).decision == "quiet"
