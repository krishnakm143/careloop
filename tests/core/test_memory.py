"""Patient memory: buffer, recall, isolation (zero leakage) and consolidation."""
import pytest

from careloop.memory.buffer import append_note, list_buffer, notes_from_message
from careloop.memory.consolidation import consolidate, consolidate_all, forget_fact, list_facts
from careloop.memory.store import HashingEmbedder, IsolationError, cosine, patient_ns, search_memory
from careloop.models import MemoryNote

SECRET_A = "Alpha patient keeps a spare key under the blue flowerpot and takes warfarin 5 mg"
SECRET_B = "Bravo patient prefers phone calls after 6pm and walks the dog daily"


def test_embedder_is_deterministic_and_normalised():
    e1, e2 = HashingEmbedder(256), HashingEmbedder(256)
    v = e1.embed_one("takes lisinopril 10 mg")
    assert v == e2.embed_one("takes lisinopril 10 mg") and len(v) == 256
    assert abs(sum(x * x for x in v) - 1.0) < 1e-9
    assert cosine(v, e1.embed_one("takes lisinopril 10mg")) > cosine(v, e1.embed_one("walks the dog"))


def test_patient_ids_cannot_escape_namespace():
    for bad in ["a.b", "../x", "", "a b", "x" * 200]:
        with pytest.raises(IsolationError):
            patient_ns(bad, "buffer")


def test_buffer_append_and_list(store):
    note = append_note(store, MemoryNote(patient_id="pat-a", text="I prefer morning calls", kind="preference"))
    rows = list_buffer(store, "pat-a")
    assert [r["key"] for r in rows] == [note.id] and rows[0]["consolidated"] is False


def test_memory_isolation_zero_leakage(store):
    """Patient A's memory must never surface in patient B's context, by recall or listing."""
    for i in range(5):
        append_note(store, MemoryNote(patient_id="pat-a", text=f"{SECRET_A} #{i}"))
        append_note(store, MemoryNote(patient_id="pat-b", text=f"{SECRET_B} #{i}"))
    # a near-prefix id must not match either ("pat-a" vs "pat-ab")
    append_note(store, MemoryNote(patient_id="pat-ab", text=SECRET_A))
    consolidate(store, "pat-a")
    for query in [SECRET_A, "warfarin flowerpot key", "spare key", None]:
        hits_b = search_memory(store, "pat-b", query, limit=50)
        assert hits_b, "patient B should still find their own memories"
        assert all(h["patient_id"] == "pat-b" for h in hits_b)
        assert not any("flowerpot" in h["text"] or "warfarin" in h["text"] for h in hits_b)
    hits_a = search_memory(store, "pat-a", "warfarin", limit=50)
    assert hits_a and all(h["patient_id"] == "pat-a" for h in hits_a)
    assert all(r["patient_id"] == "pat-b" for r in list_buffer(store, "pat-b", include_consolidated=True))
    assert list_facts(store, "pat-b") == []  # consolidating A wrote nothing for B


def test_recall_ranks_relevant_memory_first(store):
    append_note(store, MemoryNote(patient_id="pat-a", text="I take lisinopril 10 mg every morning"))
    append_note(store, MemoryNote(patient_id="pat-a", text="My daughter helps me with groceries"))
    hits = search_memory(store, "pat-a", "lisinopril dose")
    assert "lisinopril" in hits[0]["text"]


def test_extraction_heuristics():
    notes = notes_from_message("pat-a", "Actually I stopped taking lisinopril. Please call me after 6pm. What time is my visit?")
    assert [(n.kind, n.text) for n in notes] == [
        ("correction", "Actually I stopped taking lisinopril."), ("preference", "Please call me after 6pm."),
    ]


def test_consolidation_dedupes_and_supersedes(store, audit_log):
    for text, kind in [
        ("I take lisinopril 10 mg every morning", "fact"),
        ("I take lisinopril 10 mg every morning.", "fact"),
        ("I prefer calls in the morning", "preference"),
        ("Actually I stopped lisinopril last week", "correction"),
    ]:
        append_note(store, MemoryNote(patient_id="pat-a", text=text, kind=kind))
    report = consolidate(store, "pat-a", audit=audit_log)
    assert (report.processed, report.created, report.merged, report.superseded) == (4, 3, 1, 1)
    facts = {f["text"]: f for f in list_facts(store, "pat-a", include_inactive=True)}
    old = facts["I take lisinopril 10 mg every morning"]
    new = facts["I stopped lisinopril last week"]
    assert old["status"] == "superseded" and old["superseded_by"] == new["key"] and old["mentions"] == 2
    assert new["supersedes"] == [old["key"]] and new["status"] == "active"
    assert len(old["sources"]) == 2  # provenance of both buffer notes
    active = [f["text"] for f in list_facts(store, "pat-a")]
    assert "I take lisinopril 10 mg every morning" not in active
    # recall never surfaces superseded facts or already-consolidated buffer notes
    assert all("10 mg" not in h["text"] for h in search_memory(store, "pat-a", "lisinopril 10 mg"))
    actions = {e.action for e in audit_log.entries(patient_id="pat-a", limit=100)}
    assert {"memory.create", "memory.merge", "memory.supersede", "memory.consolidate"} <= actions


def test_consolidation_is_idempotent(store):
    append_note(store, MemoryNote(patient_id="pat-a", text="I walk 30 minutes daily"))
    first = consolidate(store, "pat-a")
    second = consolidate(store, "pat-a")
    assert first.created == 1 and not second.changed and second.processed == 0
    assert len(list_facts(store, "pat-a", include_inactive=True)) == 1


def test_numeric_update_supersedes_but_different_subject_does_not(store):
    for text in ["I take lisinopril 10 mg every morning", "I take lisinopril 20 mg every morning",
                 "I take metformin 500 mg every morning"]:
        append_note(store, MemoryNote(patient_id="pat-a", text=text))
    consolidate(store, "pat-a")
    active = sorted(f["text"] for f in list_facts(store, "pat-a"))
    assert active == ["I take lisinopril 20 mg every morning", "I take metformin 500 mg every morning"]


def test_forget_is_soft_and_audited(store, audit_log):
    append_note(store, MemoryNote(patient_id="pat-a", text="I live with my sister"))
    consolidate(store, "pat-a")
    fact = list_facts(store, "pat-a")[0]
    forget_fact(store, "pat-a", fact["key"], actor="patient:x", reason="asked to forget", audit=audit_log)
    assert list_facts(store, "pat-a") == []
    kept = list_facts(store, "pat-a", include_inactive=True)[0]
    assert kept["status"] == "deleted" and kept["text"] == "I live with my sister"
    assert audit_log.entries(patient_id="pat-a")[-1].action == "memory.forget"
    with pytest.raises(KeyError):
        forget_fact(store, "pat-b", fact["key"], actor="x", reason="cross-patient attempt")


def test_consolidate_all_discovers_patients(store):
    append_note(store, MemoryNote(patient_id="pat-a", text="I like tea"))
    append_note(store, MemoryNote(patient_id="pat-b", text="I like coffee"))
    reports = {r.patient_id: r for r in consolidate_all(store)}
    assert set(reports) == {"pat-a", "pat-b"} and all(r.created == 1 for r in reports.values())
