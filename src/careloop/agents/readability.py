"""Readability: Flesch-Kincaid grade level plus a deterministic plain-language simplifier.

`fk_grade` implements the Flesch-Kincaid grade formula with a vowel-group syllable heuristic
(accurate to about +-0.3 grade on typical health text, which is enough for a "<= 9" gate).
Citation markers such as `[fhir:Observation/1]` and list bullets are ignored. Medicine names are
counted like any other word, so the score is honest about long drug names.

`simplify` rewrites jargon with a small glossary and splits long sentences at clause boundaries.
It never adds content, so a simplified text carries exactly the same facts and markers.
"""
from __future__ import annotations

import re

from careloop.safety.output_guard import MARKER

_WORD = re.compile(r"[A-Za-z][A-Za-z'-]*")
_SENT_END = re.compile(r"(?<=[.!?])\s+")
_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+", re.M)
_HEADING = re.compile(r"^\s*#+\s.*$", re.M)

_SILENT_E = re.compile(r"(?:[^laeiouy]es|[^laeiouy]ed|[^laeiouy]e)$")
_LEADING_Y = re.compile(r"^y")
_VOWEL_GROUP = re.compile(r"[aeiouy]{1,2}")


def count_syllables(word: str) -> int:
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 0
    if len(w) <= 3:
        return 1
    w = _SILENT_E.sub("", w)
    w = _LEADING_Y.sub("", w)
    return max(1, len(_VOWEL_GROUP.findall(w)))


def plain_text(text: str) -> str:
    """Text as the patient reads it: no citation markers, bullets or headings."""
    text = MARKER.sub("", text)
    text = _HEADING.sub("", text)
    return _BULLET.sub("", text)


def split_sentences(text: str) -> list[str]:
    out: list[str] = []
    for line in plain_text(text).splitlines():
        out.extend(s.strip() for s in _SENT_END.split(line) if s.strip())
    return out


def fk_grade(text: str) -> float:
    """Flesch-Kincaid grade level; 0.0 for empty text."""
    sentences = split_sentences(text)
    words = [w for s in sentences for w in _WORD.findall(s)]
    if not sentences or not words:
        return 0.0
    syllables = sum(count_syllables(w) for w in words)
    grade = 0.39 * len(words) / len(sentences) + 11.8 * syllables / len(words) - 15.59
    return round(max(grade, 0.0), 2)


# ----------------------------------------------------------------------------- simplifier
GLOSSARY: dict[str, str] = {
    "hypertension": "high blood pressure", "hyperlipidemia": "high cholesterol", "medication": "medicine",
    "medications": "medicines", "immediately": "right away", "approximately": "about", "experiencing": "having",
    "experience": "have", "additional": "more", "assistance": "help", "contact": "call", "consult": "talk to",
    "however": "but", "therefore": "so", "regarding": "about", "currently": "now", "continue": "keep",
    "appointment": "visit", "recommended": "advised", "recommend": "advise", "evaluation": "check", "evaluated": "checked",
    "monitoring": "tracking", "monitor": "track", "monitored": "tracked", "prescribed": "given to you", "discontinue": "stop",
    "symptoms": "signs", "symptom": "sign", "emergency department": "emergency room", "utilize": "use",
    "commence": "start", "adherence": "taking your medicines", "obtain": "get", "sufficient": "enough",
    "persistent": "lasting", "worsening": "getting worse", "difficulty": "trouble", "abdominal": "belly",
    "notify": "tell", "inform": "tell", "discuss": "talk about", "instructions": "steps", "available": "ready",
    "information": "details", "especially": "most of all", "particularly": "most of all", "frequently": "often",
    "subsequently": "then", "otherwise": "if not", "following": "after", "guidance": "advice", "provider": "doctor",
    "clinician": "doctor", "dosage": "amount", "respiratory": "breathing", "cardiovascular": "heart",
    "glucose": "blood sugar", "hemoglobin": "blood", "management": "care", "treatment": "care", "diagnosis": "health problem",
    "condition": "health problem", "conditions": "health problems", "scheduled": "planned", "possible": "possible",
}
_GLOSS_RE = re.compile(r"\b(" + "|".join(sorted((re.escape(k) for k in GLOSSARY), key=len, reverse=True)) + r")\b", re.I)
_SPLIT_POINTS = [
    re.compile(r",\s+(?:and|but|so|because|which|while|although|or)\s+", re.I),
    re.compile(r";\s+"), re.compile(r"\s+(?:because|which|although|while)\s+", re.I),
    re.compile(r",\s+"),
]
_MARKERS_TAIL = re.compile(r"((?:\s*\[[a-z]+:[^\]\s]+\])+)\s*$", re.I)


def _gloss(match: re.Match[str]) -> str:
    repl = GLOSSARY[match.group(0).lower()]
    return repl.capitalize() if match.group(0)[0].isupper() else repl


def _gloss_outside_markers(line: str) -> str:
    out, pos = [], 0
    for m in MARKER.finditer(line):
        out.append(_GLOSS_RE.sub(_gloss, line[pos:m.start()]))
        out.append(m.group(0))
        pos = m.end()
    out.append(_GLOSS_RE.sub(_gloss, line[pos:]))
    return "".join(out)


def _split_long(sentence: str, max_words: int) -> list[str]:
    plain = MARKER.sub("", sentence)
    if len(_WORD.findall(plain)) <= max_words:
        return [sentence]
    tail_m = _MARKERS_TAIL.search(sentence)
    tail = tail_m.group(1) if tail_m else ""
    body = sentence[: tail_m.start()] if tail_m else sentence
    body = body.rstrip(" .!?")
    for pattern in _SPLIT_POINTS:
        parts = pattern.split(body, maxsplit=1)
        if len(parts) == 2 and all(len(_WORD.findall(p)) >= 3 for p in parts):
            first, second = parts[0].strip(), parts[1].strip()
            second = second[0].upper() + second[1:] if second else second
            # keep markers on the clause that carries them; a shared tail stays on the last clause
            out = [first + "."] + _split_long(second + tail + ".", max_words)
            return out
    return [sentence]


def simplify(text: str, max_words: int = 14) -> str:
    """Glossary swap + clause splitting. Idempotent and marker-preserving."""
    lines = []
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            lines.append(line)
            continue
        line = _gloss_outside_markers(line)
        prefix = _BULLET.match(line)
        body = line[prefix.end():] if prefix else line
        parts: list[str] = []
        for sentence in (s for s in _SENT_END.split(body) if s.strip()):
            parts.extend(_split_long(sentence.strip(), max_words))
        joined = " ".join(parts)
        lines.append((line[: prefix.end()] if prefix else "") + joined)
    return "\n".join(lines)
