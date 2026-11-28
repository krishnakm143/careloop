"""Output guard: every clinical claim must be grounded.

Checks, sentence by sentence:
1. **Citations.** A sentence that makes a clinical claim (clinical vocabulary, a drug name from the
   patient context, or a number with a clinical unit) must carry a citation marker such as
   `[fhir:Observation/123]`, `[pubmed:31234567]`, `[trial:NCT01234567]`, `[openfda:<set_id>#boxed_warning]`.
2. **No fabricated citations.** Every marker must resolve to a `SourceRef` the agent actually
   returned in `AgentResult.citations`.
3. **Numbers are copied, not invented.** Every clinically meaningful number in the answer must
   appear (allowing for rounding) in the source texts / context the agent was given.
4. **Scope** (patient audience only): no diagnosis, prescribing or false reassurance.

The guard is deterministic and cheap, so it runs on every response, including clinician edits.
"""
from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Literal

from pydantic import BaseModel, Field

from careloop.models import SourceRef
from careloop.safety.scope import Audience, check_scope

IssueKind = Literal["uncited_claim", "unknown_citation", "unsupported_number", "scope"]

MARKER = re.compile(
    r"\[(?P<kind>fhir|openfda|pubmed|trial|rxnorm|rule|memory|pmid|nct):\s*(?P<id>[^\]\s]+)\]", re.IGNORECASE
)
_BARE_PMID = re.compile(r"\bPMID:?\s*(\d{5,9})\b", re.IGNORECASE)
_BARE_NCT = re.compile(r"\b(NCT\d{8})\b")

_CLINICAL_TERMS = re.compile(
    r"\b(?:interact\w*|contraindicat\w*|dos(?:e|es|ing|age)|risk|recommend\w*|guideline\w*|trial|study|studies|"
    r"evidence|hba1c|a1c|egfr|gfr|creatinine|blood pressure|systolic|diastolic|ldl|hdl|cholesterol|glucose|"
    r"potassium|sodium|inr|hemoglobin|haemoglobin|diagnos\w*|treatment|therap\w*|adverse|side effects?|"
    r"warning|eligib\w*|renal|hepatic|clearance|bleeding|hypoglyc\w*|hyperkal\w*|toxicity|mortality|efficacy|"
    r"reduc(?:e|es|ed|tion|ing)|lowers? (?:the )?risk|outcomes?|admissions?|hospitali[sz]ation\w*|associated with|indicated|lab(?:oratory)? result|allerg\w*)\b",
    re.IGNORECASE,
)
_UNIT = r"(?:%|mg|mcg|µg|g|kg|lb|lbs|ml|mL|l|L|mmol|mmol/l|mg/dl|mg/dL|mmhg|mmHg|bpm|units?|iu|IU|ng|pg|meq|mEq|mL/min|ml/min|kg/m2|°[cf]?|years?|yrs?)"
_NUMBER = re.compile(rf"(?<![\w.:/-])(?P<num>\d+(?:\.\d+)?)(?:\s?(?P<unit>{_UNIT})(?![a-zA-Z]))?")
_YEAR = re.compile(r"^(?:19|20)\d{2}$")
_LIST_MARKER = re.compile(r"^\s*(?:\d+[.)]|[-*•])\s+")
_SENTENCES = re.compile(r"(?<=[.!?])\s+(?=[A-Z\[(])|\n+")


class GuardIssue(BaseModel):
    kind: IssueKind
    detail: str
    sentence: str | None = None


class GuardResult(BaseModel):
    ok: bool
    issues: list[GuardIssue] = Field(default_factory=list)
    claims: int = 0
    cited_claims: int = 0
    markers: list[str] = Field(default_factory=list)

    def summary(self) -> str:
        if self.ok:
            return "grounded"
        counts: dict[str, int] = {}
        for issue in self.issues:
            counts[issue.kind] = counts.get(issue.kind, 0) + 1
        return ", ".join(f"{n} {k.replace('_', ' ')}" for k, n in sorted(counts.items()))


def cite(ref: SourceRef) -> str:
    """Canonical inline marker for a source, e.g. `[fhir:Observation/abc]`."""
    return f"[{ref.kind}:{ref.id}]"


def extract_markers(text: str) -> list[tuple[str, str]]:
    out = [(m.group("kind").lower(), m.group("id")) for m in MARKER.finditer(text)]
    out += [("pubmed", pmid) for pmid in _BARE_PMID.findall(MARKER.sub(" ", text))]
    out += [("trial", nct) for nct in _BARE_NCT.findall(MARKER.sub(" ", text))]
    return [("pubmed" if k == "pmid" else "trial" if k == "nct" else k, i) for k, i in out]


def _resolves(kind: str, ident: str, citations: list[SourceRef]) -> bool:
    ident_l = ident.lower().rstrip(".,;")
    for ref in citations:
        if ref.kind != kind:
            continue
        rid = ref.id.lower()
        if rid == ident_l or rid.endswith("/" + ident_l) or ident_l.endswith("/" + rid) or ident_l.split("#")[0] == rid:
            return True
    return False


def _numbers(text: str) -> list[tuple[float, int, str | None, str]]:
    """(value, decimals, unit, raw) for numbers outside citation markers."""
    cleaned = MARKER.sub(" ", text)
    cleaned = _BARE_PMID.sub(" ", cleaned)
    cleaned = _BARE_NCT.sub(" ", cleaned)
    out = []
    for m in _NUMBER.finditer(cleaned):
        raw = m.group("num")
        decimals = len(raw.split(".")[1]) if "." in raw else 0
        out.append((float(raw), decimals, m.group("unit"), m.group(0)))
    # BP-style pairs "140/90": both halves count as numbers
    for m in re.finditer(r"(?<![\w.])(\d{2,3})/(\d{2,3})(?![\w.])", cleaned):
        out.extend([(float(m.group(1)), 0, None, m.group(0)), (float(m.group(2)), 0, None, m.group(0))])
    return out


def _source_numbers(texts: Iterable[str]) -> list[float]:
    values: list[float] = []
    for t in texts:
        for m in re.finditer(r"-?\d+(?:\.\d+)?", t or ""):
            try:
                values.append(abs(float(m.group(0))))
            except ValueError:
                continue
    return values


def _supported(value: float, decimals: int, sources: list[float]) -> bool:
    for s in sources:
        if abs(s - value) < 1e-9 or round(s, decimals) == value:
            return True
    return False


def _is_claim(sentence: str, drug_terms: re.Pattern[str] | None) -> bool:
    s = sentence.strip()
    if not s or s.endswith("?") or s.endswith(":") or s.startswith("#"):
        return False
    if _CLINICAL_TERMS.search(s):
        return True
    if drug_terms is not None and drug_terms.search(s):
        return True
    return any(unit and not unit.startswith("year") for _, _, unit, _ in _numbers(s))


def guard_output(
    answer: str,
    citations: Iterable[SourceRef] = (),
    context_texts: Iterable[str] = (),
    *,
    audience: Audience = "clinician",
    drug_names: Iterable[str] = (),
    require_citations: bool = True,
) -> GuardResult:
    citations = list(citations)
    drug_list = [d.split()[0] for d in drug_names if d and len(d.split()[0]) >= 4]
    drug_terms = re.compile(r"\b(?:" + "|".join(re.escape(d) for d in drug_list) + r")\b", re.I) if drug_list else None
    sources = _source_numbers([*context_texts, *[c.label or "" for c in citations], *[c.id for c in citations]])
    issues: list[GuardIssue] = []
    claims = cited = 0
    markers_seen: list[str] = []

    for kind, ident in extract_markers(answer):
        markers_seen.append(f"{kind}:{ident}")
        if not _resolves(kind, ident, citations):
            issues.append(GuardIssue(kind="unknown_citation", detail=f"[{kind}:{ident}] is not among the returned sources"))

    for line in (ln for ln in answer.splitlines() if ln.strip()):
        line_body = _LIST_MARKER.sub("", line)
        for sentence in (s for s in _SENTENCES.split(line_body) if s.strip()):
            if not _is_claim(sentence, drug_terms):
                continue
            claims += 1
            if extract_markers(sentence):
                cited += 1
            elif require_citations:
                issues.append(GuardIssue(kind="uncited_claim", detail="clinical claim without a citation", sentence=sentence.strip()))
            for value, decimals, unit, raw in _numbers(sentence):
                if _YEAR.match(raw) or (unit is None and value <= 12 and decimals == 0):
                    continue  # years, counts and small ordinals are not clinical values
                if not _supported(value, decimals, sources):
                    issues.append(GuardIssue(kind="unsupported_number", detail=f"'{raw.strip()}' not found in sources", sentence=sentence.strip()))

    if audience == "patient":
        for v in check_scope(answer, "patient", drug_names).violations:
            issues.append(GuardIssue(kind="scope", detail=f"{v.kind}: '{v.matched}'", sentence=v.sentence))

    return GuardResult(ok=not issues, issues=issues, claims=claims, cited_claims=cited, markers=markers_seen)
