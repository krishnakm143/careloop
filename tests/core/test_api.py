"""FastAPI: bearer-role auth, patient scoping, SSE chat, approvals, goals, memory, audit."""
import json

import pytest
from core_support import FakeClinicalTools
from fastapi.testclient import TestClient

from careloop.config import Settings
from careloop.runtime import build_runtime

ENV = {
    "LLM_OFFLINE": "1", "CARELOOP_CLINICIAN_TOKEN": "tok-clin", "CARELOOP_ADMIN_TOKEN": "tok-admin",
    "CARELOOP_PATIENT_TOKENS": "tok-pat-a:pat-a,tok-pat-b:pat-b",
}
H = {role: {"Authorization": f"Bearer tok-{role}"} for role in ("clin", "admin", "pat-a", "pat-b")}


@pytest.fixture
def client():
    import asyncio

    from careloop.api import create_app

    rt = asyncio.run(build_runtime(Settings.from_env(ENV), tools=FakeClinicalTools()))
    with TestClient(create_app(rt)) as c:
        yield c


def sse(text):
    events = []
    for block in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        events.append((lines["event"], json.loads(lines["data"])))
    return events


def test_health_is_public(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["auth"] == "configured" and body["storage"] == "memory"


@pytest.mark.parametrize(("method", "path"), [
    ("get", "/patients"), ("get", "/approvals"), ("get", "/audit"), ("get", "/agents/graph"), ("get", "/metrics"),
    ("get", "/patients/pat-a/summary"),
])
def test_auth_required(client, method, path):
    assert getattr(client, method)(path).status_code == 401
    assert getattr(client, method)(path, headers={"Authorization": "Bearer nope"}).status_code == 401


def test_role_enforcement(client):
    assert client.get("/patients", headers=H["pat-a"]).status_code == 403
    assert client.get("/audit", headers=H["clin"]).status_code == 403
    assert client.get("/audit", headers=H["admin"]).status_code == 200
    assert client.get("/patients", headers=H["clin"]).json()["patients"][0]["patient_id"] == "pat-a"


def test_patient_tokens_are_bound_to_their_patient(client):
    assert client.get("/patients/pat-a/summary", headers=H["pat-a"]).status_code == 200
    assert client.get("/patients/pat-b/summary", headers=H["pat-a"]).status_code == 403
    assert client.post("/patients/pat-b/chat", headers=H["pat-a"], json={"message": "hi"}).status_code == 403
    assert client.get("/patients/pat-b/memory", headers=H["pat-a"]).status_code == 403
    assert client.get("/patients/bad.id/summary", headers=H["clin"]).status_code == 422


def test_sse_chat_and_approval_flow(client):
    r = client.post("/patients/pat-a/chat", headers=H["pat-a"], json={"message": "What medications am I on?"})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    events = sse(r.text)
    kinds = [k for k, _ in events]
    assert {"node", "approval", "token", "done"} <= set(kinds) and kinds[-1] == "done"
    approval_id = next(d for k, d in events if k == "approval")["approval_id"]

    queue = client.get("/approvals", headers=H["clin"]).json()["approvals"]
    assert [a["id"] for a in queue] == [approval_id]
    assert client.post(f"/approvals/{approval_id}/decision", headers=H["admin"], json={"decision": "approve"}).status_code == 403
    decided = client.post(f"/approvals/{approval_id}/decision", headers=H["clin"], json={"decision": "approve"})
    assert decided.status_code == 200 and decided.json()["result"]["status"] == "answered"
    assert client.post(f"/approvals/{approval_id}/decision", headers=H["clin"], json={"decision": "reject"}).status_code == 409
    assert client.get("/approvals/nope", headers=H["clin"]).status_code == 404
    assert client.get("/patients/pat-a/outbox", headers=H["pat-a"]).json()["messages"][0]["approval_id"] == approval_id
    assert client.get("/audit/verify", headers=H["admin"]).json()["ok"]


def test_escalation_event_over_sse(client):
    events = sse(client.post("/patients/pat-a/chat", headers=H["pat-a"], json={"message": "I have chest pain"}).text)
    esc = next(d for k, d in events if k == "escalation")
    assert esc["level"] == "emergent" and events[-1][1]["status"] == "escalated"


def test_brief_goals_memory_heartbeat_endpoints(client):
    brief = client.post("/patients/pat-a/brief", headers=H["clin"]).json()
    assert brief["intent"] == "brief" and "general" in brief["agents"]
    goal = client.post("/patients/pat-a/goals", headers=H["clin"],
                       json={"title": "HbA1c below 7", "metric_code": "4548-4", "comparator": "lt", "target": 7.0})
    assert goal.status_code == 201
    assert client.post("/patients/pat-a/goals", headers=H["pat-a"], json={"title": "x" * 5}).status_code == 403
    assert client.post("/patients/pat-a/goals", headers=H["clin"], json={"title": "bad goal", "metric_code": "1"}).status_code == 422
    gid = goal.json()["id"]
    assert client.patch(f"/patients/pat-a/goals/{gid}", headers=H["clin"], json={"target": 6.5}).json()["target"] == 6.5
    assert len(client.get("/patients/pat-a/goals", headers=H["pat-a"]).json()["goals"]) == 1
    assert client.post("/patients/pat-a/heartbeat", headers=H["clin"]).json()["decision"] == "quiet"
    created = client.post("/patients/pat-a/memory", headers=H["pat-a"], json={"text": "I take lisinopril with breakfast"})
    assert created.status_code == 201
    report = client.post("/patients/pat-a/memory/consolidate", headers=H["clin"]).json()
    assert report["created"] == 1
    fact_id = client.get("/patients/pat-a/memory", headers=H["pat-a"]).json()["facts"][0]["key"]
    assert client.request("DELETE", f"/patients/pat-a/memory/{fact_id}", headers=H["pat-a"]).json()["status"] == "deleted"
    assert client.get("/patients/pat-b/memory", headers=H["pat-b"]).json() == {"facts": [], "buffer": []}


def test_playbooks_agents_metrics(client):
    names = {p["name"] for p in client.get("/playbooks", headers=H["clin"]).json()["playbooks"]}
    assert "post-discharge-followup" in names
    adopted = client.post("/patients/pat-a/playbooks/trial-watch", headers=H["clin"], json={"settings": {"location": "Pune"}})
    assert adopted.status_code == 200 and adopted.json()["settings"]["location"] == "Pune"
    assert client.post("/patients/pat-a/playbooks/nope", headers=H["clin"]).status_code == 404
    assert client.get("/patients/pat-a/playbooks", headers=H["clin"]).json()["adoptions"][0]["playbook"] == "trial-watch"
    assert client.request("DELETE", "/patients/pat-a/playbooks/trial-watch", headers=H["clin"]).json() == {"removed": True}
    assert "flowchart" in client.get("/agents/graph", headers=H["clin"]).json()["mermaid"] or "graph TD" in client.get(
        "/agents/graph", headers=H["clin"]).json()["mermaid"]
    assert any(a["name"] == "general" for a in client.get("/agents", headers=H["clin"]).json()["agents"])
    assert "counters" in client.get("/metrics", headers=H["admin"]).json()
    assert "careloop_" in client.get("/metrics?format=prometheus", headers=H["admin"]).text


def test_subagent_endpoints(client):
    task = client.post("/patients/pat-a/subagents/reviewer", headers=H["clin"],
                       json={"payload": {"answer": "Metformin reduces mortality.", "citations": []}})
    assert task.status_code == 202
    assert client.post("/patients/pat-a/subagents/nope", headers=H["clin"], json={}).status_code == 404
    got = client.get(f"/patients/pat-a/subagents/{task.json()['id']}", headers=H["clin"])
    assert got.status_code == 200
    assert client.get(f"/patients/pat-b/subagents/{task.json()['id']}", headers=H["clin"]).status_code == 404


@pytest.mark.parametrize("page", ["/console", "/chat/pat-a"])
def test_ui_pages_reference_only_served_assets(client, page):
    """Every script and stylesheet a UI page links must exist (console.js/chat.js were once missing)."""
    import re

    res = client.get(page)
    assert res.status_code == 200 and "Content-Security-Policy" in res.headers
    assets = re.findall(r'(?:src|href)="(/static/ui/[^"]+)"', res.text)
    assert any(a.endswith(".js") for a in assets)
    for asset in assets:
        assert client.get(asset).status_code == 200, asset


def test_ui_modules_import_only_existing_files(client):
    import re

    for name in ("console.js", "chat.js", "patient.js", "results.js", "core.js"):
        src = client.get(f"/static/ui/{name}").text
        for dep in re.findall(r'from "\./([^"]+)"', src):
            assert client.get(f"/static/ui/{dep}").status_code == 200, f"{name} -> {dep}"
