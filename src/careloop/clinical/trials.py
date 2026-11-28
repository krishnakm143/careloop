"""ClinicalTrials.gov API v2 search (https://clinicaltrials.gov/data-api/api).

Age / sex filtering is done client-side on the parsed eligibility module: the API's
``filter.advanced`` RANGE query silently drops studies that have no ``maximumAge`` (most adult
trials), which would hide relevant studies for older patients.
"""
from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field

from careloop.clinical.http import HttpClient, default_client
from careloop.models import SourceRef

BASE = "https://clinicaltrials.gov/api/v2/studies"
STUDY_URL = "https://clinicaltrials.gov/study/{nct}"
FIELDS = "|".join([
    "IdentificationModule", "StatusModule", "DesignModule", "ConditionsModule", "EligibilityModule",
    "ContactsLocationsModule", "DescriptionModule",
])

_HEAD = r"(?:key\s+|main\s+|general\s+|major\s+)?"
INCL_RE = re.compile(rf"^\s*[#*\-•\d.)\s]*{_HEAD}inclusion\s+criteria\b[^\n:]*:?", re.I | re.M)
EXCL_RE = re.compile(rf"^\s*[#*\-•\d.)\s]*{_HEAD}exclusion\s+criteria\b[^\n:]*:?", re.I | re.M)
BULLET_RE = re.compile(r"^\s*(?:[*\-•·▪◦]|\d{1,3}[.)]|[a-z][.)]|\(?[ivx]{1,4}\))\s+", re.I)


class TrialLocation(BaseModel):
    facility: str | None = None
    city: str | None = None
    state: str | None = None
    country: str | None = None
    status: str | None = None


class Trial(BaseModel):
    nct_id: str
    title: str
    official_title: str | None = None
    status: str | None = None
    phases: list[str] = Field(default_factory=list)
    conditions: list[str] = Field(default_factory=list)
    summary: str | None = None
    eligibility_text: str = ""
    inclusion: list[str] = Field(default_factory=list)
    exclusion: list[str] = Field(default_factory=list)
    min_age_years: float | None = None
    max_age_years: float | None = None
    sex: Literal["ALL", "FEMALE", "MALE"] | str = "ALL"
    healthy_volunteers: bool | None = None
    locations: list[TrialLocation] = Field(default_factory=list)
    location_count: int = 0
    url: str
    source: SourceRef

    @property
    def phase(self) -> str:
        return "/".join(self.phases) if self.phases else "N/A"

    def accepts(self, age: float | None = None, sex: str | None = None) -> bool:
        if age is not None:
            if self.min_age_years is not None and age < self.min_age_years:
                return False
            if self.max_age_years is not None and age > self.max_age_years:
                return False
        if sex and self.sex not in ("ALL", "", None):
            return self.sex.upper() == sex.upper()
        return True


def parse_age(text: str | None) -> float | None:
    """'18 Years' -> 18.0, '6 Months' -> 0.5, 'N/A' / None -> None."""
    if not text:
        return None
    m = re.match(r"\s*(\d+(?:\.\d+)?)\s*(year|month|week|day|hour|minute)", text, re.I)
    if not m:
        return None
    v, unit = float(m.group(1)), m.group(2).lower()
    return round(v / {"year": 1, "month": 12, "week": 52.1775, "day": 365.25, "hour": 8766, "minute": 525960}[unit], 3)


def _unescape(text: str) -> str:
    # CT.gov stores eligibility as Markdown and escapes comparison operators: "\<", "\>", "\="
    return re.sub(r"\\([<>=*_\[\]()~^#+-])", r"\1", text or "")


def _criteria_items(block: str) -> list[str]:
    items: list[str] = []
    cur: list[str] = []
    for raw in block.splitlines():
        line = raw.strip()
        if not line:
            continue
        if BULLET_RE.match(raw) or BULLET_RE.match(line):
            if cur:
                items.append(" ".join(cur))
            cur = [BULLET_RE.sub("", line).strip()]
        elif cur and (raw.startswith("  ") or not line.endswith(":")):
            cur.append(line)  # wrapped continuation or sub-bullet text
        else:
            if cur:
                items.append(" ".join(cur))
            cur = [line]
    if cur:
        items.append(" ".join(cur))
    return [re.sub(r"\s+", " ", i).strip() for i in items if len(i.strip()) > 1]


def split_eligibility(text: str) -> tuple[list[str], list[str]]:
    """Split CT.gov eligibility criteria into (inclusion, exclusion) item lists.

    Handles "Inclusion Criteria:" / "Key Exclusion Criteria" headings, bullets (``*``, ``-``, ``•``,
    ``1.``, ``a)``), numbered lists that continue across the two sections, and wrapped lines. Text before
    the first heading (rare) is treated as inclusion.
    """
    text = _unescape(text).replace("\r\n", "\n")
    inc_m = INCL_RE.search(text)
    exc_m = EXCL_RE.search(text)
    if not inc_m and not exc_m:
        return _criteria_items(text), []
    if exc_m and (not inc_m or exc_m.start() > inc_m.start()):
        inc_block = text[inc_m.end():exc_m.start()] if inc_m else text[:exc_m.start()]
        exc_block = text[exc_m.end():]
    elif exc_m and inc_m:  # exclusion listed first
        exc_block = text[exc_m.end():inc_m.start()]
        inc_block = text[inc_m.end():]
    else:
        inc_block, exc_block = text[inc_m.end():], ""  # type: ignore[union-attr]
    return _criteria_items(inc_block), _criteria_items(exc_block)


def parse_study(study: dict) -> Trial:
    ps = study.get("protocolSection", {})
    ident = ps.get("identificationModule", {})
    status = ps.get("statusModule", {})
    design = ps.get("designModule", {})
    cond = ps.get("conditionsModule", {})
    elig = ps.get("eligibilityModule", {})
    locs = ps.get("contactsLocationsModule", {}).get("locations", []) or []
    desc = ps.get("descriptionModule", {})
    nct = ident.get("nctId", "")
    text = elig.get("eligibilityCriteria", "") or ""
    inc, exc = split_eligibility(text)
    url = STUDY_URL.format(nct=nct)
    title = ident.get("briefTitle") or ident.get("officialTitle") or nct
    return Trial(
        nct_id=nct,
        title=title,
        official_title=ident.get("officialTitle"),
        status=status.get("overallStatus"),
        phases=design.get("phases", []) or [],
        conditions=cond.get("conditions", []) or [],
        summary=desc.get("briefSummary"),
        eligibility_text=_unescape(text),
        inclusion=inc,
        exclusion=exc,
        min_age_years=parse_age(elig.get("minimumAge")),
        max_age_years=parse_age(elig.get("maximumAge")),
        sex=elig.get("sex", "ALL") or "ALL",
        healthy_volunteers=elig.get("healthyVolunteers"),
        locations=[TrialLocation(facility=x.get("facility"), city=x.get("city"), state=x.get("state"),
                                 country=x.get("country"), status=x.get("status")) for x in locs[:25]],
        location_count=len(locs),
        url=url,
        source=SourceRef(kind="trial", id=nct, url=url, label=title[:120]),
    )


class TrialsClient:
    def __init__(self, http: HttpClient | None = None):
        self._http = http

    @property
    def http(self) -> HttpClient:
        return self._http or default_client()

    def search(self, condition: str, *, location: str | None = None, age: float | None = None,
               sex: str | None = None, recruiting: bool = True, term: str | None = None, n: int = 10) -> list[Trial]:
        params: dict = {
            "query.cond": condition,
            "query.locn": location,
            "query.term": term,
            "filter.overallStatus": "RECRUITING" if recruiting else None,
            "pageSize": min(100, max(n * 3, 10)) if (age is not None or sex) else min(100, n),
            "fields": FIELDS,
            "format": "json",
        }
        data = self.http.get_json(BASE, params)
        trials = [parse_study(s) for s in data.get("studies", [])]
        if age is not None or sex:
            trials = [t for t in trials if t.accepts(age, sex)]
        return trials[:n]

    def get(self, nct_id: str) -> Trial:
        data = self.http.get_json(f"{BASE}/{nct_id}", {"fields": FIELDS, "format": "json"})
        return parse_study(data)
