"""Nightly memory consolidation ("dreaming"): buffer notes -> long-term facts.

For each patient, unconsolidated buffer notes are processed in chronological order:

1. **Corrections supersede.** A correction ("actually I stopped lisinopril", kind=`correction` or
   correction language) marks every active fact about the same subject (shared salient term and
   cosine >= `subject_threshold`) as `superseded`, pointing at the new fact, with provenance.
2. **Near-duplicates merge.** A note whose cosine similarity to an active fact of the same kind is
   >= `dup_threshold` *and* that carries the same numbers is merged into it (mention count + source
   note id), not duplicated.
3. **Updates supersede.** The same statement with different numbers ("lisinopril 10 mg" -> "20 mg",
   similarity >= `update_threshold`, same salient terms) supersedes the older fact.
4. Otherwise the note becomes a new active fact.

Nothing is hard-deleted: superseded / forgotten facts keep their text, status and provenance, and
each transition is written to the audit log. The run is idempotent: fact ids are derived from the
source note id (uuid5), merges are keyed by note id, and processed notes are flagged
`consolidated`, so re-running (or resuming after a crash) changes nothing.
"""
from __future__ import annotations

import logging
import re
import uuid
from datetime import UTC, datetime
from typing import Any

from langgraph.store.base import BaseStore
from pydantic import BaseModel, Field

from careloop.audit import AuditLog
from careloop.memory.buffer import _CORRECTION, list_buffer
from careloop.memory.store import HashingEmbedder, cosine, patient_ns, validate_patient_id

log = logging.getLogger(__name__)

_FACT_NS = uuid.UUID("6f1c2d8e-8f0a-4b1e-9c55-2c1f7f9f0a11")
_STOP = {
    "actually", "correction", "anymore", "stopped", "taking", "longer", "switched", "changed", "instead", "about",
    "that", "this", "with", "have", "from", "they", "them", "were", "what", "when", "will", "would", "your", "just",
    "really", "still", "also", "been", "dont", "don't", "doesn't", "into", "only", "some", "than", "then", "there",
    "these", "those", "very", "want", "wrong", "right", "since", "take", "takes", "every", "daily", "please", "now",
    # time / frequency words are not subjects ("every morning" must not link unrelated facts)
    "morning", "evening", "night", "afternoon", "week", "weekly", "month", "monthly", "today", "yesterday",
    "tomorrow", "time", "times", "hour", "hours", "minute", "minutes", "twice", "once", "after", "before", "last",
}
_LEADING = re.compile(r"^\s*(?:actually|correction|to correct(?: that)?|update|sorry)[,:\s-]+", re.I)


class ConsolidationReport(BaseModel):
    patient_id: str
    run_at: datetime
    processed: int = 0
    created: int = 0
    merged: int = 0
    superseded: int = 0
    skipped: int = 0
    active_facts: int = 0
    actions: list[dict[str, Any]] = Field(default_factory=list)

    @property
    def changed(self) -> bool:
        return bool(self.created or self.merged or self.superseded)


def _salient(text: str) -> set[str]:
    words = re.findall(r"[a-z][a-z0-9-]{3,}", text.lower())
    return {w.rstrip("s") if len(w) > 4 else w for w in words if w not in _STOP}


def _jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def _numbers(text: str) -> set[str]:
    return {n.rstrip("0").rstrip(".") if "." in n else n for n in re.findall(r"\d+(?:\.\d+)?", text)}


def _fact_id(patient_id: str, note_id: str) -> str:
    return uuid.uuid5(_FACT_NS, f"{patient_id}:{note_id}").hex


def _now() -> str:
    return datetime.now(UTC).isoformat()


def list_facts(store: BaseStore, patient_id: str, *, include_inactive: bool = False, limit: int = 2000) -> list[dict]:
    ns = patient_ns(patient_id, "longterm")
    items = store.search(ns, filter=None if include_inactive else {"status": "active"}, limit=limit)
    rows = [{**i.value, "key": i.key} for i in items if i.value.get("patient_id") == patient_id]
    return sorted(rows, key=lambda r: (r.get("created_at") or "", r["key"]))


def consolidate(
    store: BaseStore,
    patient_id: str,
    *,
    audit: AuditLog | None = None,
    embedder: HashingEmbedder | None = None,
    dup_threshold: float = 0.85,
    update_threshold: float = 0.6,
    subject_threshold: float = 0.15,
    actor: str = "system:consolidation",
) -> ConsolidationReport:
    validate_patient_id(patient_id)
    embedder = embedder or HashingEmbedder()
    report = ConsolidationReport(patient_id=patient_id, run_at=datetime.now(UTC))
    fact_ns, buf_ns = patient_ns(patient_id, "longterm"), patient_ns(patient_id, "buffer")

    facts: dict[str, dict] = {f["key"]: f for f in list_facts(store, patient_id, include_inactive=True)}
    vectors = {k: embedder.embed_one(f["text"]) for k, f in facts.items()}

    def record(action: str, **detail: Any) -> None:
        report.actions.append({"action": action, **detail})
        if audit is not None:
            audit.append(actor, f"memory.{action}", patient_id=patient_id, resource=detail.get("fact_id"), detail=detail)

    def save(fact: dict) -> None:
        value = {k: v for k, v in fact.items() if k != "key"}
        store.put(fact_ns, fact["key"], value)
        facts[fact["key"]] = fact

    for note in list_buffer(store, patient_id):
        note_id = note["key"]
        report.processed += 1
        fact_key = _fact_id(patient_id, note_id)
        already = fact_key in facts or any(note_id in f.get("sources", []) for f in facts.values())
        if already:
            report.skipped += 1
        else:
            text = _LEADING.sub("", note["text"]).strip() or note["text"]
            vec = embedder.embed_one(text)
            is_correction = note.get("kind") == "correction" or bool(_CORRECTION.search(note["text"]))
            active = {k: f for k, f in facts.items() if f.get("status") == "active"}

            if is_correction:
                subject = _salient(text)
                targets = [
                    k for k, f in active.items()
                    if (subject & _salient(f["text"]) and cosine(vec, vectors[k]) >= subject_threshold)
                    or cosine(vec, vectors[k]) >= dup_threshold
                ]
                new_fact = _new_fact(fact_key, patient_id, text, "fact", note, supersedes=targets)
                save(new_fact)
                vectors[fact_key] = vec
                report.created += 1
                record("create", fact_id=fact_key, note_id=note_id, kind="fact", via="correction")
                for k in targets:
                    old = dict(facts[k])
                    old.update(status="superseded", superseded_by=fact_key, updated_at=_now())
                    old.setdefault("provenance", []).append({"action": "superseded", "at": _now(), "by_fact": fact_key, "note_id": note_id})
                    save(old)
                    report.superseded += 1
                    record("supersede", fact_id=k, superseded_by=fact_key, note_id=note_id)
            else:
                kind = note.get("kind") or "fact"
                best_key, best_sim = None, 0.0
                for k, f in active.items():
                    if f.get("kind") != kind:
                        continue
                    sim = cosine(vec, vectors[k])
                    if sim > best_sim:
                        best_key, best_sim = k, sim
                best_text = facts[best_key]["text"] if best_key else ""
                same_numbers = _numbers(text) == _numbers(best_text)
                if best_key is not None and best_sim >= dup_threshold and same_numbers:
                    fact = dict(facts[best_key])
                    fact["sources"] = [*fact.get("sources", []), note_id]
                    fact["mentions"] = int(fact.get("mentions", 1)) + 1
                    fact["last_seen"] = note.get("created_at")
                    fact["updated_at"] = _now()
                    fact.setdefault("provenance", []).append({"action": "merged", "at": _now(), "note_id": note_id, "similarity": round(best_sim, 3)})
                    save(fact)
                    report.merged += 1
                    record("merge", fact_id=best_key, note_id=note_id, similarity=round(best_sim, 3))
                elif (
                    best_key is not None and kind in ("fact", "preference") and best_sim >= update_threshold
                    and not same_numbers and _jaccard(_salient(text), _salient(best_text)) >= 0.6
                ):
                    # same statement with different numbers ("10 mg" -> "20 mg"): newer value wins
                    save(_new_fact(fact_key, patient_id, text, kind, note, supersedes=[best_key]))
                    vectors[fact_key] = vec
                    old = dict(facts[best_key])
                    old.update(status="superseded", superseded_by=fact_key, updated_at=_now())
                    old.setdefault("provenance", []).append({"action": "superseded", "at": _now(), "by_fact": fact_key, "note_id": note_id})
                    save(old)
                    report.created += 1
                    report.superseded += 1
                    record("create", fact_id=fact_key, note_id=note_id, kind=kind, via="update")
                    record("supersede", fact_id=best_key, superseded_by=fact_key, note_id=note_id, similarity=round(best_sim, 3))
                else:
                    save(_new_fact(fact_key, patient_id, text, kind, note))
                    vectors[fact_key] = vec
                    report.created += 1
                    record("create", fact_id=fact_key, note_id=note_id, kind=kind)

        # mark processed last: a crash before this line is safely re-processed (idempotent keys)
        marked = {k: v for k, v in note.items() if k != "key"}
        marked.update(consolidated=True, consolidated_at=_now(), consolidated_into=_owner(facts, note_id))
        store.put(buf_ns, note_id, marked)

    report.active_facts = sum(1 for f in facts.values() if f.get("status") == "active")
    if audit is not None and report.processed:
        audit.append(actor, "memory.consolidate", patient_id=patient_id, detail={
            "processed": report.processed, "created": report.created, "merged": report.merged,
            "superseded": report.superseded, "skipped": report.skipped,
        })
    log.info("consolidated memory for patient %s: %s", patient_id, report.model_dump(exclude={"actions"}))
    return report


def _owner(facts: dict[str, dict], note_id: str) -> str | None:
    for k, f in facts.items():
        if note_id in f.get("sources", []):
            return k
    return None


def _new_fact(key: str, patient_id: str, text: str, kind: str, note: dict, supersedes: list[str] | None = None) -> dict:
    now = _now()
    return {
        "key": key, "id": key, "patient_id": patient_id, "text": text, "kind": kind, "status": "active",
        "created_at": note.get("created_at") or now, "updated_at": now, "last_seen": note.get("created_at"),
        "sources": [note["key"]], "source": note.get("source"), "mentions": 1, "supersedes": supersedes or [],
        "superseded_by": None, "provenance": [{"action": "created", "at": now, "note_id": note["key"]}],
    }


def forget_fact(
    store: BaseStore, patient_id: str, fact_id: str, *, actor: str, reason: str, audit: AuditLog | None = None,
) -> dict:
    """Soft-delete a long-term fact (e.g. a patient or clinician asks to remove it). Audited, reversible."""
    ns = patient_ns(patient_id, "longterm")
    item = store.get(ns, fact_id)
    if item is None or item.value.get("patient_id") != patient_id:
        raise KeyError(fact_id)
    fact = dict(item.value)
    fact.update(status="deleted", updated_at=_now(), deleted_by=actor, deleted_reason=reason)
    fact.setdefault("provenance", []).append({"action": "deleted", "at": _now(), "by": actor, "reason": reason})
    store.put(ns, fact_id, fact)
    if audit is not None:
        audit.append(actor, "memory.forget", patient_id=patient_id, resource=fact_id, detail={"reason": reason})
    return fact


def patients_with_memory(store: BaseStore) -> list[str]:
    """Patient ids that have a memory buffer (used by the nightly run)."""
    namespaces = store.list_namespaces(prefix=("patient",), suffix=("buffer",), limit=100_000)
    return sorted({ns[1] for ns in namespaces if len(ns) == 3})


def consolidate_all(store: BaseStore, patient_ids=None, **kwargs) -> list[ConsolidationReport]:
    patient_ids = patients_with_memory(store) if patient_ids is None else patient_ids
    reports = []
    for pid in patient_ids:
        try:
            reports.append(consolidate(store, pid, **kwargs))
        except Exception:  # one bad patient must not stop the nightly run
            log.exception("consolidation failed for patient %s", pid)
    return reports
