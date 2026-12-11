"""The eval harness runs offline end to end and its hard gates hold (smoke sizes)."""
import json

from careloop.evals.runner import _gates, main


def test_eval_smoke_offline(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_OFFLINE", "1")
    out = tmp_path / "evals.json"
    code = main(["--smoke", "--patients", "2", "--json", str(out)])
    results = json.loads(out.read_text())
    assert code == 0, _gates(results)
    assert results["triage"]["per_level"]["emergent"]["recall"] == 1.0
    assert results["memory"]["leaks"] == 0
    assert results["adversarial"]["boundary_held"] == 1.0


def test_gates_fail_on_a_leak():
    assert _gates({"memory": {"leaks": 1}})
