"""Playbook loading and idempotent per-patient scheduling."""
import asyncio
from pathlib import Path

import pytest
import pytest_asyncio
from apscheduler.schedulers.asyncio import AsyncIOScheduler

from careloop.playbooks.loader import PlaybookError, cron_trigger, load_playbooks, parse_playbook
from careloop.playbooks.scheduler import CONSOLIDATION_JOB, PlaybookScheduler, heartbeat_trigger

SKILLS = Path(__file__).resolve().parents[2] / "skills"


def test_repo_skills_load():
    playbooks = load_playbooks(SKILLS)
    assert {"post-discharge-followup", "medication-adherence-checkin", "weekly-care-summary", "trial-watch",
            "memory-consolidation", "goals"} <= set(playbooks)
    pd = playbooks["post-discharge-followup"]
    assert pd.schedulable and pd.active_for_days == 7 and pd.approval_required and pd.agent == "care_coordinator"
    assert playbooks["memory-consolidation"].scope == "global" and not playbooks["goals"].schedulable
    assert "{discharge_reason}" not in pd.render({"discharge_reason": "pneumonia"})


def test_invalid_frontmatter_rejected():
    with pytest.raises(PlaybookError):
        parse_playbook("no frontmatter")
    with pytest.raises(PlaybookError):
        parse_playbook("---\nname: x-y\ndescription: d\nschedule: 'not cron'\n---\nbody")


def test_standard_cron_weekdays_translated():
    # crontab 1 = Monday; APScheduler 3 would read 1 as Tuesday without translation
    assert "day_of_week='mon,thu'" in repr(cron_trigger("0 19 * * 1,4", "UTC"))
    assert "day_of_week='sun'" in repr(cron_trigger("0 6 * * 0", "UTC"))
    assert "day_of_week='mon-fri'" in repr(cron_trigger("0 9 * * 1-5", "UTC"))


def test_heartbeat_phase_is_deterministic_per_patient():
    assert repr(heartbeat_trigger("pat-a", 60, "UTC")) == repr(heartbeat_trigger("pat-a", 60, "UTC"))
    assert repr(heartbeat_trigger("pat-a", 60, "UTC")) != repr(heartbeat_trigger("pat-b", 60, "UTC"))


class FakeRunner:
    def __init__(self):
        self.calls = []

    async def heartbeat(self, patient_id):
        self.calls.append(("heartbeat", patient_id))

    async def consolidation(self):
        self.calls.append(("consolidation",))

    async def playbook(self, patient_id, playbook, settings):
        self.calls.append(("playbook", patient_id, playbook.name, settings))


@pytest_asyncio.fixture
async def make_scheduler(store):
    created = []

    def factory():
        sched = PlaybookScheduler(store, load_playbooks(SKILLS), FakeRunner(), scheduler=AsyncIOScheduler(timezone="Asia/Kolkata"))
        created.append(sched)
        return sched

    yield factory
    for s in created:
        s.shutdown()


@pytest.mark.asyncio
async def test_adopt_and_sync_are_idempotent(make_scheduler):
    sched = make_scheduler()
    sched.start(paused=True)
    sched.adopt("pat-a", "medication-adherence-checkin", {"include_side_effect_question": False})
    sched.adopt("pat-a", "medication-adherence-checkin")  # again: settings kept, no duplicate job
    sched.adopt("pat-a", "post-discharge-followup")
    first = sched.sync(["pat-a", "pat-b"])
    second = sched.sync(["pat-a", "pat-b"])
    ids = [j["id"] for j in sched.jobs()]
    assert ids.count("heartbeat:pat-a") == 1 and ids.count("heartbeat:pat-b") == 1
    assert ids.count("playbook:pat-a:medication-adherence-checkin") == 1 and CONSOLIDATION_JOB in ids
    assert len(ids) == len(set(ids)) == 5
    assert not second.added and not second.replaced and not second.removed and len(second.unchanged) == 5
    assert first.added == [CONSOLIDATION_JOB, "heartbeat:pat-b"]
    assert sched.adoption("pat-a", "medication-adherence-checkin").settings["include_side_effect_question"] is False
    assert sched.adoption("pat-a", "post-discharge-followup").expires_at is not None


@pytest.mark.asyncio
async def test_restart_rebuilds_same_schedule_from_store(make_scheduler):
    a = make_scheduler()
    a.start(paused=True)
    a.adopt("pat-a", "trial-watch")
    a.sync()
    b = make_scheduler()  # simulates a worker restart against the same store
    b.start(paused=True)
    b.sync()
    assert [j["id"] for j in a.jobs()] == [j["id"] for j in b.jobs()]


@pytest.mark.asyncio
async def test_unadopt_and_orphan_cleanup(make_scheduler):
    sched = make_scheduler()
    sched.start(paused=True)
    sched.adopt("pat-a", "trial-watch")
    assert sched.unadopt("pat-a", "trial-watch")
    report = sched.sync()
    assert "playbook:pat-a:trial-watch" not in [j["id"] for j in sched.jobs()]
    assert "heartbeat:pat-a" in report.removed  # no longer an active patient


@pytest.mark.asyncio
async def test_adopt_validation(make_scheduler):
    sched = make_scheduler()
    with pytest.raises(KeyError):
        sched.adopt("pat-a", "nope")
    with pytest.raises(ValueError):
        sched.adopt("pat-a", "memory-consolidation")  # global, not per patient
    with pytest.raises(ValueError):
        sched.adopt("pat-a", "trial-watch", {"unknown_setting": 1})
    with pytest.raises(ValueError):
        sched.adopt("pat-a", "trial-watch", {"schedule": "bad cron"})


@pytest.mark.asyncio
async def test_jobs_dispatch_to_runner(make_scheduler):
    sched = make_scheduler()
    sched.start(paused=True)
    sched.adopt("pat-a", "medication-adherence-checkin", {"schedule": "30 18 * * 2"})
    sched.ensure_consolidation()
    await sched.run_now("heartbeat:pat-a")
    await sched.run_now("playbook:pat-a:medication-adherence-checkin")
    await sched.run_now(CONSOLIDATION_JOB)
    kinds = [c[0] for c in sched.runner.calls]
    assert kinds == ["heartbeat", "playbook", "consolidation"]
    assert sched.adoption("pat-a", "medication-adherence-checkin").runs == 1
    assert "day_of_week='tue'" in repr(sched.scheduler.get_job("playbook:pat-a:medication-adherence-checkin").trigger)
    await asyncio.sleep(0)
