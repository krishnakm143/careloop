"""Background subagent runner, settings parsing, CLI parser."""
import asyncio

import pytest

from careloop.agents.subagents import SubagentRunner
from careloop.cli import parse_cli
from careloop.config import Settings, TokenGrant


@pytest.mark.asyncio
async def test_subagent_runs_in_background_and_persists(store):
    runner = SubagentRunner(store=store, max_concurrency=2)
    gate = asyncio.Event()
    done = []

    async def researcher(ctx):
        ctx.report_progress("searching")
        await gate.wait()
        return {"pmids": ["31234567"], "query": ctx.payload["q"]}

    runner.register("researcher", researcher, description="test researcher")
    task = await runner.submit("researcher", "pat-a", {"q": "sglt2"}, on_done=done.append)
    await asyncio.sleep(0.01)
    assert runner.get(task.id).status == "running"  # the conversation continues meanwhile
    gate.set()
    finished = await runner.wait(task.id, timeout=2)
    assert finished.status == "succeeded" and finished.result["pmids"] == ["31234567"] and done
    fresh = SubagentRunner(store=store)  # after a restart results are still readable, per patient only
    assert fresh.get(task.id, "pat-a").status == "succeeded"
    assert fresh.get(task.id, "pat-b") is None and fresh.list("pat-b") == []


@pytest.mark.asyncio
async def test_subagent_failure_timeout_and_reviewer():
    runner = SubagentRunner(timeout_s=0.05)

    def broken(ctx):
        raise RuntimeError("boom")

    async def slow(ctx):
        await asyncio.sleep(1)

    runner.register("broken", broken)
    runner.register("slow", slow)
    t1 = await runner.wait((await runner.submit("broken", "pat-a")).id)
    t2 = await runner.wait((await runner.submit("slow", "pat-a")).id)
    assert (t1.status, t2.status) == ("failed", "timed_out")
    review = await runner.wait((await runner.submit("reviewer", "pat-a", {"answer": "Metformin reduces mortality."})).id)
    assert review.result["ok"] is False and review.result["supported_fraction"] == 0.0
    with pytest.raises(KeyError):
        await runner.submit("unknown", "pat-a")


def test_settings_tokens_and_defaults():
    s = Settings.from_env({"CARELOOP_CLINICIAN_TOKEN": "c1,c2", "CARELOOP_PATIENT_TOKENS": "p1:pat-a,p2", "ANTHROPIC_API_KEY": "sk-secret-value"})
    assert s.grant_for("c2") == TokenGrant("clinician") and s.grant_for("p1") == TokenGrant("patient", "pat-a")
    assert s.grant_for("p2") == TokenGrant("patient", None) and s.grant_for("nope") is None
    assert s.llm_offline is False and "sk-secret-value" not in repr(s)
    dev = Settings.from_env({})
    assert dev.uses_dev_tokens and dev.llm_offline and dev.timezone == "Asia/Kolkata" and dev.consolidation_cron == "0 2 * * *"
    with pytest.raises(ValueError):
        Settings.from_env({"CARELOOP_ENV": "prod"})


def test_cli_parser():
    assert parse_cli(["worker", "--once"]).once
    assert parse_cli(["chat", "--patient", "pat-a"]).role == "patient"
    assert parse_cli(["mcp", "--transport", "stdio"]).rest == ["--transport", "stdio"]
    with pytest.raises(SystemExit):
        parse_cli(["serve", "--bogus"])
