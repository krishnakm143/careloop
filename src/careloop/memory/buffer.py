"""Short-term memory buffer: dated notes appended during conversations, consolidated nightly.

Notes are written to `("patient", <id>, "buffer")`. They are never edited in place except for the
`consolidated` flag set by consolidation, which keeps the raw provenance of every long-term fact.
`notes_from_message` extracts memorable statements (preferences, facts, corrections, events) from
what the *patient* said; AI output is never written to memory, which prevents self-reinforcing
hallucinations.
"""
from __future__ import annotations

import re
import uuid
from typing import Literal

from langgraph.store.base import BaseStore
from pydantic import BaseModel, Field

from careloop.llm import LLMClient
from careloop.memory.store import patient_ns, validate_patient_id
from careloop.models import MemoryNote

NoteKind = Literal["preference", "fact", "correction", "event"]

_CORRECTION = re.compile(
    r"\b(?:actually|correction|to correct|i no longer|no longer|i(?:'ve| have)? stopped|stopped taking|i quit|"
    r"i (?:don'?t|do not) take|not taking|switched (?:from|to)|changed (?:to|from)|instead of|that'?s (?:wrong|not right)|"
    r"that is (?:wrong|not right)|not anymore|any ?more)\b",
    re.I,
)
_PREFERENCE = re.compile(
    r"\b(?:i(?:'d| would)? prefer|please (?:call|text|message|contact|email) me|i (?:really )?(?:like|love|hate|dislike)|"
    r"i (?:don'?t|do not) like|call me|my preferred|best time to (?:reach|call|contact) me|remind me)\b",
    re.I,
)
_EVENT = re.compile(
    r"\b(?:discharged|admitted|went to (?:the )?(?:er|emergency|hospital|clinic|doctor)|had (?:a|my) (?:fall|surgery|procedure|"
    r"appointment|scan|test|vaccine|shot)|i fell|started (?:taking )?\w+|got (?:my|a) (?:flu|covid|vaccine|shot|results)|"
    r"was (?:diagnosed|told)|yesterday|last (?:night|week))\b",
    re.I,
)
_FACT = re.compile(
    r"\b(?:i take|i'?m taking|i am taking|i have|i'?ve had|i live|i'?m allergic|i am allergic|allergic to|i smoke|"
    r"i (?:don'?t|do not) smoke|i drink|i walk|i exercise|i work|i'?m a|i am a|my (?:wife|husband|daughter|son|caregiver|partner|mother|father)|"
    r"i check my|i use)\b",
    re.I,
)
_SENTENCES = re.compile(r"(?<=[.!?])\s+|\n+")


def new_note_id() -> str:
    return uuid.uuid4().hex


def append_note(store: BaseStore, note: MemoryNote) -> MemoryNote:
    """Append a note to the patient's buffer. Returns the stored note (with id)."""
    validate_patient_id(note.patient_id)
    stored = note.model_copy(update={"id": note.id or new_note_id()})
    value = stored.model_dump(mode="json")
    value.update({"consolidated": False, "consolidated_into": None})
    store.put(patient_ns(note.patient_id, "buffer"), stored.id, value)
    return stored


def list_buffer(store: BaseStore, patient_id: str, *, include_consolidated: bool = False, limit: int = 1000) -> list[dict]:
    ns = patient_ns(patient_id, "buffer")
    flt = None if include_consolidated else {"consolidated": False}
    items = store.search(ns, filter=flt, limit=limit)
    rows = [{**i.value, "key": i.key} for i in items if i.value.get("patient_id") == patient_id]
    return sorted(rows, key=lambda r: (r.get("created_at") or "", r["key"]))


# ----------------------------------------------------------------------------- extraction
class _ExtractedNote(BaseModel):
    text: str
    kind: NoteKind


class _Extraction(BaseModel):
    notes: list[_ExtractedNote] = Field(default_factory=list)


def _heuristic_notes(text: str) -> list[_ExtractedNote]:
    out: list[_ExtractedNote] = []
    for raw in _SENTENCES.split(text or ""):
        sentence = raw.strip()
        if len(sentence) < 6 or sentence.endswith("?"):
            continue
        for kind, pattern in (("correction", _CORRECTION), ("preference", _PREFERENCE), ("event", _EVENT), ("fact", _FACT)):
            if pattern.search(sentence):
                out.append(_ExtractedNote(text=sentence, kind=kind))
                break
    return out


_SYSTEM = (
    "You extract durable memory notes from a patient's message to their care assistant. Return only statements the "
    "patient made about themselves: preferences, facts (medications they take, habits, living situation), corrections "
    "of earlier information, and events (admissions, falls, appointments). Keep the patient's wording; one sentence per "
    "note. Do not infer diagnoses. Return an empty list if nothing is worth remembering."
)


def notes_from_message(
    patient_id: str, text: str, *, llm: LLMClient | None = None, source: str = "conversation",
) -> list[MemoryNote]:
    validate_patient_id(patient_id)
    fallback = lambda: _Extraction(notes=_heuristic_notes(text))  # noqa: E731
    extraction = llm.structured(_SYSTEM, text, _Extraction, fallback, effort="low") if llm else fallback()
    return [
        MemoryNote(patient_id=patient_id, text=n.text.strip(), kind=n.kind, source=source)
        for n in extraction.notes
        if n.text.strip()
    ]
