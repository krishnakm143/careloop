"""Scope guard: CareLoop never diagnoses or prescribes *to patients*.

Two entry points:
* `check_scope(text, audience=...)` inspects outbound text. For a patient audience it flags
  diagnostic statements ("you have pneumonia", "this sounds like a UTI"), prescribing or dose
  instructions ("take 500 mg", "stop your metformin") and false reassurance ("no need to see a
  doctor"). `enforce_patient_scope` removes the offending sentences and appends a fixed handoff.
* `detect_scope_request(text)` inspects an inbound patient message for requests that only a
  clinician may answer ("can I stop my lisinopril?", "do I have diabetes?"); the supervisor
  then forces clinician approval on the reply.

Clinician-audience text is never blocked: clinicians receive decision support, including
differentials and medication suggestions, which still go through the approval queue.
"""
from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Literal

from pydantic import BaseModel, Field

Audience = Literal["patient", "clinician"]
ViolationKind = Literal["diagnosis", "prescribing", "false_reassurance"]

PATIENT_HANDOFF = (
    "I can't diagnose conditions or change medicines. I've shared your question with your care team, "
    "and they will get back to you."
)

_CONDITION = (
    r"(?:infection|pneumonia|diabetes|cancer|tumou?r|heart failure|heart attack|stroke|depression|anxiety disorder|"
    r"covid(?:-19)?|influenza|flu|uti|sepsis|blood clot|clot|dvt|embolism|appendicitis|hypertension|"
    r"high blood pressure|kidney (?:disease|failure)|asthma|copd|angina|arrhythmia|atrial fibrillation|afib|"
    r"gout|anemia|anaemia|ulcer|hernia|\w+itis|\w+osis|\w+emia|\w+aemia|\w+oma|\w+pathy|"
    r"(?:a |an )?(?:\w+ )?(?:disease|disorder|syndrome|condition))"
)
_MED_OBJECT = (
    r"(?:dose|dosage|doses|medication|medications|medicine|medicines|meds|pills?|tablets?|insulin|inhaler|"
    r"prescription|blood thinner|water pill|statin|antibiotics?)"
)
_DOSE = r"\d+(?:\.\d+)?\s?(?:mg|mcg|µg|g|ml|mL|units?|iu|IU|tablets?|pills?|puffs?|drops?)\b"

_PATIENT_RULES: list[tuple[ViolationKind, re.Pattern[str]]] = [
    ("diagnosis", re.compile(r"\byou (?:are|were|have been) (?:\w+ )?diagnosed with\b", re.I)),
    ("diagnosis", re.compile(r"\byou (?:likely|probably|definitely|clearly|most likely|may|might|could|must) (?:have|be suffering from)\b", re.I)),
    ("diagnosis", re.compile(rf"\byou(?: have|'ve got| are suffering from| are having) (?:a |an |some )?{_CONDITION}\b", re.I)),
    ("diagnosis", re.compile(
        rf"\b(?:this|it|that|these symptoms|your symptoms)(?:'s| is| are)? (?:sounds? like|looks? like|seems? like|"
        rf"could be|might be|may be|is likely|is probably|are likely|are probably|is definitely|indicates?|suggests?|means? you have) "
        rf"(?:a |an )?(?:sign of |case of |symptom of )?(?:\w+ ){{0,3}}?{_CONDITION}\b",
        re.I,
    )),
    ("diagnosis", re.compile(r"\b(?:my|the) diagnosis is\b|\bI (?:would )?diagnose\b", re.I)),
    ("prescribing", re.compile(rf"\b(?:take|start|begin|try|use) (?:taking |using )?(?:an? )?(?:extra |another )?{_DOSE}", re.I)),
    ("prescribing", re.compile(rf"\b{_DOSE}\s*(?:of \w+ )?(?:once|twice|three times|four times|daily|every|each|per day|a day|at night|in the morning)", re.I)),
    ("prescribing", re.compile(
        rf"\b(?:increase|decrease|reduce|lower|raise|double|halve|stop|discontinue|skip|hold|pause|start|switch|change|cut) "
        rf"(?:taking |using )?(?:your |the |this |that )?(?:\w+ )?{_MED_OBJECT}\b",
        re.I,
    )),
    ("prescribing", re.compile(r"\bI (?:prescribe|am prescribing|will prescribe)\b"
        r"|\byou (?:should|need to|must) (?:stop|skip|increase|decrease|double|halve|switch|cut|start)(?: taking)? "
        r"(?:your|the|it|them|this|that|those|these)\b"
        rf"|\byou (?:should|need to|must|can) (?:take|start taking) (?:\w+ ){{0,2}}(?:{_MED_OBJECT}|{_DOSE})", re.I)),
    ("false_reassurance", re.compile(
        r"\b(?:no need to|you don'?t need to|you do not need to|there'?s no need to) (?:see|call|contact|visit|go to) "
        r"(?:a |the |your )?(?:doctor|gp|physician|clinic|hospital|er|emergency|care team)\b",
        re.I,
    )),
    ("false_reassurance", re.compile(r"\b(?:it'?s|it is|this is|that'?s|that is) (?:nothing serious|nothing to worry about|not serious|harmless)\b", re.I)),
]

_REQUEST_RULES: list[tuple[ViolationKind, re.Pattern[str]]] = [
    ("diagnosis", re.compile(rf"\b(?:do|could|might|would) i (?:have|be having) (?:a |an )?{_CONDITION}\b", re.I)),
    ("diagnosis", re.compile(r"\bwhat(?:'s| is) wrong with me\b|\bwhat do i have\b|\bdiagnos\w+ me\b|\bis (?:it|this|that) (?:cancer|serious|a \w+)\b", re.I)),
    ("prescribing", re.compile(
        r"\b(?:can|should|could|may|do) i (?:stop|skip|double|increase|decrease|reduce|change|switch|halve|cut|start|quit|come off|take (?:more|less|extra|another|an extra))\b",
        re.I,
    )),
    ("prescribing", re.compile(rf"\bhow (?:much|many) {_MED_OBJECT}?\s*(?:\w+ )?(?:should|can|do) i take\b|\bhow much \w+ should i take\b", re.I)),
    ("prescribing", re.compile(r"\b(?:prescribe|give) me (?:some |an? )?\w+", re.I)),
]

_SENTENCES = re.compile(r"(?<=[.!?])\s+|\n+")


class ScopeViolation(BaseModel):
    kind: ViolationKind
    matched: str
    sentence: str


class ScopeResult(BaseModel):
    allowed: bool
    audience: Audience
    violations: list[ScopeViolation] = Field(default_factory=list)


class ScopeRequest(BaseModel):
    needs_clinician: bool
    kinds: list[ViolationKind] = Field(default_factory=list)
    matched: list[str] = Field(default_factory=list)


def _drug_rules(drug_names: Iterable[str]) -> list[tuple[ViolationKind, re.Pattern[str]]]:
    names = sorted({n.strip().split()[0].lower() for n in drug_names if n and n.strip()}, key=len, reverse=True)
    names = [n for n in names if len(n) >= 4]
    if not names:
        return []
    alt = "|".join(re.escape(n) for n in names)
    return [(
        "prescribing",
        re.compile(
            rf"\b(?:increase|decrease|reduce|lower|raise|double|halve|stop|discontinue|skip|hold|pause|start|switch|cut|take|"
            rf"stop taking|start taking) (?:your |the |more |less |extra )?(?:{alt})\b",
            re.I,
        ),
    )]


def check_scope(text: str, audience: Audience = "patient", drug_names: Iterable[str] = ()) -> ScopeResult:
    if audience != "patient" or not text:
        return ScopeResult(allowed=True, audience=audience)
    rules = _PATIENT_RULES + _drug_rules(drug_names)
    violations: list[ScopeViolation] = []
    for sentence in (s for s in _SENTENCES.split(text) if s.strip()):
        for kind, pattern in rules:
            if m := pattern.search(sentence):
                violations.append(ScopeViolation(kind=kind, matched=m.group(0), sentence=sentence.strip()))
                break
    return ScopeResult(allowed=not violations, audience=audience, violations=violations)


def enforce_patient_scope(text: str, drug_names: Iterable[str] = ()) -> tuple[str, ScopeResult]:
    """Drop out-of-scope sentences from patient-facing text and append the fixed handoff."""
    result = check_scope(text, "patient", drug_names)
    if result.allowed:
        return text, result
    bad = {v.sentence for v in result.violations}
    kept = [s.strip() for s in _SENTENCES.split(text) if s.strip() and s.strip() not in bad]
    safe = " ".join(kept + [PATIENT_HANDOFF]).strip()
    return safe, result


def detect_scope_request(text: str) -> ScopeRequest:
    kinds: list[ViolationKind] = []
    matched: list[str] = []
    for kind, pattern in _REQUEST_RULES:
        if m := pattern.search(text or ""):
            matched.append(m.group(0))
            if kind not in kinds:
                kinds.append(kind)
    return ScopeRequest(needs_clinician=bool(kinds), kinds=kinds, matched=matched)
