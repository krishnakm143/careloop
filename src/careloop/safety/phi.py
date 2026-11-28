"""PHI redaction for logs, traces and audit details.

Covers the HIPAA Safe Harbor identifiers that realistically appear in CareLoop traffic: names
(from a known-name list, plus honorific + capitalised word), MRN-like identifiers, SSNs, phone
numbers, email addresses, dates of birth, other full dates (the year is kept, as Safe Harbor
allows) and street addresses / ZIP / PIN codes.

Patient ids (opaque UUIDs) are deliberately *not* redacted: they are pseudonymous keys needed to
correlate logs, and leak nothing on their own.

Known names are registered at runtime (e.g. when a FHIR summary is loaded); Synthea-style names
with numeric suffixes ("Jacinto644") are handled by also registering the de-suffixed token.
"""
from __future__ import annotations

import logging
import re
import threading
from collections.abc import Iterable
from typing import Any

_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_SSN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_PHONE = re.compile(
    r"(?<![\w/.-])(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)[\s.-]?|\d{2,4}[\s.-])\d{3,4}[\s.-]?\d{3,4}(?![\w/.-])"
    r"|(?<![\w/.-])\+\d{1,3}[\s.-]?(?:\d[\s.-]?){7,11}\d(?![\w/.-])"
    r"|(?<![\w/.-])\d{5}[\s.-]\d{5}(?![\w/.-])"
    r"|(?<![\w/.-])\+?\d{10,13}(?![\w/.-])"
)
_MRN = re.compile(
    r"\b(?:MRN|medical record(?: number| no\.?)?|record (?:no\.?|number)|patient id|chart (?:no\.?|number)|"
    r"member id|insurance id|policy (?:no\.?|number)|aadhaar|ssn)\s*[:#]?\s*[A-Z0-9-]{4,}\b",
    re.IGNORECASE,
)
_LONG_DIGITS = re.compile(r"(?<![\w.-])\d{7,}(?![\w.-])")
_MONTHS = r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
_DATE_PATTERNS = [
    # ISO 2024-03-15 (optionally with time) -> keep year
    re.compile(r"\b(?P<y>(?:19|20)\d{2})-(?:0?[1-9]|1[0-2])-(?:0?[1-9]|[12]\d|3[01])(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?\b"),
    # 15/03/2024, 3/15/24
    re.compile(r"\b(?:0?[1-9]|[12]\d|3[01])[/.](?:0?[1-9]|[12]\d|3[01])[/.](?P<y>(?:19|20)?\d{2})\b"),
    # March 15, 2024 / 15 March 2024
    re.compile(rf"\b{_MONTHS}\.?\s+(?:0?[1-9]|[12]\d|3[01])(?:st|nd|rd|th)?,?\s+(?P<y>(?:19|20)\d{{2}})\b", re.IGNORECASE),
    re.compile(rf"\b(?:0?[1-9]|[12]\d|3[01])(?:st|nd|rd|th)?\s+{_MONTHS}\.?,?\s+(?P<y>(?:19|20)\d{{2}})\b", re.IGNORECASE),
]
_DOB = re.compile(
    r"\b(?:DOB|D\.O\.B\.?|date of birth|born(?: on)?|birth ?date)\s*[:\-]?\s*"
    rf"(?:\d{{1,4}}[-/.]\d{{1,2}}[-/.]\d{{1,4}}|{_MONTHS}\.?\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+\d{{4}}|\d{{1,2}}\s+{_MONTHS}\.?,?\s+\d{{4}}|\[DATE:\d{{4}}\])",
    re.IGNORECASE,
)
_STREET_SUFFIX = (
    r"(?:street|st|avenue|ave|road|rd|lane|ln|boulevard|blvd|drive|dr|court|ct|way|place|pl|terrace|ter|"
    r"circle|cir|highway|hwy|parkway|pkwy|square|sq|nagar|marg|colony|layout|sector)"
)
_ADDRESS = re.compile(
    rf"\b\d{{1,6}}[A-Za-z]?(?:\s+[A-Z][A-Za-z.'-]*){{1,4}}\s+(?i:{_STREET_SUFFIX})\b\.?"
    r"(?:,?\s*(?i:apt|apartment|unit|suite|ste|flat|#)\.?\s*[\w-]+)?"
)
_ZIP = re.compile(r"\b(?:[A-Z]{2}\s+\d{5}(?:-\d{4})?|(?:zip|pin|postal) ?code\s*[:#]?\s*\d{5,6})\b", re.IGNORECASE)
_HONORIFIC = re.compile(r"\b(?:Mr|Mrs|Ms|Miss|Mx|Dr|Prof)\.?\s+[A-Z][a-zA-Z'-]+(?:\s+[A-Z][a-zA-Z'-]+)?")

_SUFFIX_DIGITS = re.compile(r"^(?P<base>[A-Za-z][A-Za-z'-]+?)\d+$")


class PHIRedactor:
    """Thread-safe redactor. `known_names` can be extended at runtime with `add_names`."""

    def __init__(self, known_names: Iterable[str] = (), *, keep_year: bool = True):
        self._lock = threading.Lock()
        self._names: set[str] = set()
        self._name_re: re.Pattern[str] | None = None
        self.keep_year = keep_year
        self.add_names(known_names)

    # ------------------------------------------------------------------ names
    def add_names(self, names: Iterable[str]) -> None:
        tokens: set[str] = set()
        for full in names:
            if not full:
                continue
            parts = [p for p in re.split(r"[\s,]+", str(full)) if p]
            for part in parts:
                tokens.add(part)
                if m := _SUFFIX_DIGITS.match(part):
                    tokens.add(m.group("base"))
            if len(parts) > 1:
                tokens.add(" ".join(parts))
        tokens = {t for t in tokens if len(t) >= 2 and not t.isdigit()}
        if not tokens - self._names:
            return
        with self._lock:
            self._names |= tokens
            ordered = sorted(self._names, key=len, reverse=True)  # longest first: full name before parts
            self._name_re = re.compile(r"\b(?:" + "|".join(re.escape(t) for t in ordered) + r")\d*\b", re.IGNORECASE)

    @property
    def known_names(self) -> frozenset[str]:
        return frozenset(self._names)

    # ------------------------------------------------------------------ redaction
    def redact(self, text: str) -> str:
        if not text:
            return text
        out = _EMAIL.sub("[EMAIL]", text)
        out = _DOB.sub("[DOB]", out)
        out = _MRN.sub("[MRN]", out)
        out = _SSN.sub("[SSN]", out)
        for pat in _DATE_PATTERNS:
            out = pat.sub(self._date_repl, out)
        out = _PHONE.sub(self._phone_repl, out)
        out = _HONORIFIC.sub("[NAME]", out)
        out = _ADDRESS.sub("[ADDRESS]", out)
        out = _ZIP.sub("[ADDRESS]", out)
        out = _LONG_DIGITS.sub("[ID]", out)
        name_re = self._name_re
        if name_re is not None:
            out = name_re.sub("[NAME]", out)
        return out

    def _date_repl(self, m: re.Match[str]) -> str:
        year = m.groupdict().get("y")
        if self.keep_year and year and len(year) == 4:
            return f"[DATE:{year}]"
        return "[DATE]"

    @staticmethod
    def _phone_repl(m: re.Match[str]) -> str:
        digits = re.sub(r"\D", "", m.group(0))
        return "[PHONE]" if len(digits) >= 10 or (len(digits) >= 7 and re.search(r"[\s().-]", m.group(0))) else m.group(0)

    def redact_obj(self, obj: Any, _depth: int = 0) -> Any:
        """Recursively redact strings inside dicts/lists/tuples (for traces and audit details)."""
        if _depth > 20:
            return obj
        if isinstance(obj, str):
            return self.redact(obj)
        if isinstance(obj, dict):
            return {k: self.redact_obj(v, _depth + 1) for k, v in obj.items()}
        if isinstance(obj, list | tuple):
            return type(obj)(self.redact_obj(v, _depth + 1) for v in obj)
        return obj


# Process-wide redactor used by logging and traces.
_default = PHIRedactor()


def default_redactor() -> PHIRedactor:
    return _default


def register_names(names: Iterable[str]) -> None:
    _default.add_names(names)


def redact(text: str) -> str:
    return _default.redact(text)


class PHIRedactingFilter(logging.Filter):
    """Logging filter that renders the message and redacts it before any handler sees it."""

    def __init__(self, redactor: PHIRedactor | None = None):
        super().__init__()
        self.redactor = redactor or _default

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            message = record.getMessage()
        except Exception:  # malformed format args: keep the raw template, still redacted
            message = str(record.msg)
        record.msg = self.redactor.redact(message)
        record.args = None
        if record.exc_info and not record.exc_text:
            record.exc_text = self.redactor.redact(logging.Formatter().formatException(record.exc_info))
        return True
