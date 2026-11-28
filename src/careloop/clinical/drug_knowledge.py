"""Curated, cited drug-safety knowledge used by the medication-safety agent.

Three YAML tables in ``data/knowledge/`` (built and source-verified by ``scripts/build_knowledge.py``):

* ``interactions.yaml``  ~40 high-severity pairs at ingredient or class level. Every pair cites at least
  one openFDA label (set_id + section + verbatim quote that mentions the other drug/class) and, for some,
  a PubMed PMID.
* ``renal_dosing.yaml``  eGFR/CrCl thresholds for common renally cleared drugs, each citing the label
  sentence that states the threshold.
* ``beers_2023.yaml``    a subset of the 2023 AGS Beers Criteria for adults >= 65, citing the guideline PMID.

The loader validates the files with Pydantic (a row without a citation is a load error). Matching works
on plain medication strings (word-boundary match on ingredient names, so FHIR display strings such as
"24 HR metoprolol succinate 100 MG Extended Release Oral Tablet" work offline) and, when available, on
RxNorm-normalised concepts (ingredients + ATC codes), which also resolves brand names.
"""
from __future__ import annotations

import os
import re
from collections.abc import Iterable, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

from careloop.models import Finding, MedItem, SourceRef

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_KNOWLEDGE_DIR = PROJECT_ROOT / "data" / "knowledge"
Severity = Literal["info", "warn", "high", "critical"]
SEVERITY_RANK = {"info": 0, "warn": 1, "high": 2, "critical": 3}


# ----------------------------------------------------------------------------------------------------
# schema
# ----------------------------------------------------------------------------------------------------
class Citation(BaseModel):
    kind: Literal["openfda", "pubmed"]
    id: str
    url: str
    retrieved: str
    drug: str | None = None
    section: str | None = None
    quote: str | None = None
    label_title: str | None = None
    effective_time: str | None = None
    title: str | None = None
    journal: str | None = None
    year: int | None = None

    @model_validator(mode="after")
    def _evidence_present(self) -> Citation:
        if self.kind == "openfda" and not (self.quote and self.section):
            raise ValueError(f"openFDA citation {self.id} needs section + verbatim quote")
        if self.kind == "pubmed" and not (self.id.isdigit() and self.title):
            raise ValueError(f"PubMed citation {self.id} needs a numeric PMID and title")
        return self

    def source_ref(self) -> SourceRef:
        label = self.label_title or self.title
        if self.kind == "openfda" and self.section:
            label = f"{label} — {self.section.replace('_', ' ')}"
        return SourceRef(kind=self.kind, id=self.id, url=self.url, label=label)


class DrugGroup(BaseModel):
    label: str
    ingredients: list[str] = Field(min_length=1)
    atc: list[str] = Field(default_factory=list)

    @field_validator("ingredients")
    @classmethod
    def _lower(cls, v: list[str]) -> list[str]:
        return [x.lower().strip() for x in v]


class InteractionPair(BaseModel):
    id: str
    severity: Severity
    a: DrugGroup
    b: DrugGroup
    mechanism: str
    management: str
    citations: list[Citation] = Field(min_length=1)


class RenalRule(BaseModel):
    below: float
    at_or_above: float | None = None
    action: str
    severity: Severity

    def applies(self, value: float) -> bool:
        return value < self.below and (self.at_or_above is None or value >= self.at_or_above)


class RenalEntry(BaseModel):
    drug: str
    ingredients: list[str] = Field(min_length=1)
    metric: str
    note: str | None = None
    rules: list[RenalRule] = Field(min_length=1)
    citations: list[Citation] = Field(min_length=1)


class BeersEntry(BaseModel):
    id: str
    label: str
    ingredients: list[str] = Field(min_length=1)
    atc: list[str] = Field(default_factory=list)
    recommendation: str
    rationale: str
    condition: str | None = None
    severity: Severity
    min_age: int = 65
    citations: list[Citation] = Field(min_length=1)


class InteractionFile(BaseModel):
    version: int
    generated: str
    pairs: list[InteractionPair]


class RenalFile(BaseModel):
    version: int
    generated: str
    note: str | None = None
    drugs: list[RenalEntry]


class BeersFile(BaseModel):
    version: int
    generated: str
    source: Citation
    min_age: int = 65
    entries: list[BeersEntry]


# ----------------------------------------------------------------------------------------------------
# medication representation used for matching
# ----------------------------------------------------------------------------------------------------
class MedRef(BaseModel):
    """A medication as seen by the matcher: display name + optional normalised ingredients/ATC codes."""

    name: str
    ingredients: list[str] = Field(default_factory=list)
    atc: list[str] = Field(default_factory=list)
    rxcui: str | None = None
    source: SourceRef | None = None
    dose: str | None = None

    @classmethod
    def coerce(cls, med: Any) -> MedRef:
        if isinstance(med, MedRef):
            return med
        if isinstance(med, str):
            return cls(name=med)
        if isinstance(med, MedItem):
            return cls(name=med.name, rxcui=med.rxcui, source=med.source, dose=med.dose)
        if hasattr(med, "ingredient_names") and hasattr(med, "atc_codes"):  # rxnorm.DrugConcept
            return cls(name=med.name or med.query, ingredients=med.ingredient_names, atc=med.atc_codes,
                       rxcui=med.rxcui, source=med.source)
        if isinstance(med, dict):
            return cls(**{k: v for k, v in med.items() if k in cls.model_fields})
        raise TypeError(f"cannot interpret medication {med!r}")


@lru_cache(maxsize=4096)
def _word_re(term: str) -> re.Pattern[str]:
    return re.compile(rf"(?<![a-z]){re.escape(term)}(?![a-z])", re.I)


def _matches(med: MedRef, ingredients: Sequence[str], atc: Sequence[str]) -> str | None:
    """Return the matched ingredient/ATC code, or None."""
    for ing in ingredients:
        if ing in med.ingredients or _word_re(ing).search(med.name):
            return ing
    for code in atc:
        if any(c.startswith(code) for c in med.atc):
            return code
    return None


# ----------------------------------------------------------------------------------------------------
# hits
# ----------------------------------------------------------------------------------------------------
class InteractionHit(BaseModel):
    pair_id: str
    severity: Severity
    med_a: str
    med_b: str
    matched_a: str
    matched_b: str
    group_a: str
    group_b: str
    mechanism: str
    management: str
    citations: list[Citation]
    med_sources: list[SourceRef] = Field(default_factory=list)

    def to_finding(self) -> Finding:
        return Finding(
            severity=self.severity,
            title=f"Interaction: {self.med_a} + {self.med_b}",
            detail=f"{self.group_a} + {self.group_b}. {self.mechanism}",
            evidence=[c.source_ref() for c in self.citations] + self.med_sources,
            recommendation=self.management,
            category="interaction",
        )


class RenalHit(BaseModel):
    drug: str
    med: str
    egfr: float
    metric: str
    severity: Severity
    action: str
    threshold: str
    note: str | None = None
    citations: list[Citation]
    med_sources: list[SourceRef] = Field(default_factory=list)

    def to_finding(self, egfr_source: SourceRef | None = None) -> Finding:
        approx = "" if self.metric == "eGFR" else (
            f" Label threshold is expressed as {self.metric}; eGFR used as an approximation.")
        evidence = [c.source_ref() for c in self.citations] + self.med_sources + ([egfr_source] if egfr_source else [])
        return Finding(severity=self.severity, title=f"Renal dosing: {self.med} at eGFR {self.egfr:g}",
                       detail=f"{self.drug}: {self.threshold}.{approx}" + (f" {self.note}" if self.note else ""),
                       evidence=evidence, recommendation=self.action, category="renal")


class BeersHit(BaseModel):
    entry_id: str
    label: str
    med: str
    severity: Severity
    recommendation: str
    rationale: str
    condition: str | None = None
    citations: list[Citation]
    med_sources: list[SourceRef] = Field(default_factory=list)

    def to_finding(self) -> Finding:
        cond = f" Applies {self.condition}." if self.condition else ""
        return Finding(severity=self.severity, title=f"Beers 2023 (age >= 65): {self.med}",
                       detail=f"{self.label}: {self.rationale}{cond}",
                       evidence=[c.source_ref() for c in self.citations] + self.med_sources,
                       recommendation=self.recommendation, category="beers")


# ----------------------------------------------------------------------------------------------------
# knowledge base
# ----------------------------------------------------------------------------------------------------
class KnowledgeBase:
    def __init__(self, interactions: InteractionFile, renal: RenalFile, beers: BeersFile):
        self.interactions = interactions
        self.renal = renal
        self.beers = beers

    @classmethod
    def load(cls, directory: str | Path | None = None) -> KnowledgeBase:
        d = Path(directory or os.getenv("CARELOOP_KNOWLEDGE_DIR") or DEFAULT_KNOWLEDGE_DIR)

        def read(name: str) -> dict:
            with open(d / name, encoding="utf-8") as fh:
                return yaml.safe_load(fh)

        kb = cls(InteractionFile.model_validate(read("interactions.yaml")),
                 RenalFile.model_validate(read("renal_dosing.yaml")),
                 BeersFile.model_validate(read("beers_2023.yaml")))
        ids = [p.id for p in kb.interactions.pairs]
        dup = {i for i in ids if ids.count(i) > 1}
        if dup:
            raise ValueError(f"duplicate interaction ids: {sorted(dup)}")
        return kb

    @property
    def pairs(self) -> list[InteractionPair]:
        return self.interactions.pairs

    def find_interactions(self, meds: Iterable[Any]) -> list[InteractionHit]:
        refs = [MedRef.coerce(m) for m in meds]
        hits: list[InteractionHit] = []
        seen: set[tuple[str, int, int]] = set()
        for pair in self.pairs:
            for i, ma in enumerate(refs):
                xa = _matches(ma, pair.a.ingredients, pair.a.atc)
                if not xa:
                    continue
                for j, mb in enumerate(refs):
                    if i == j:
                        continue
                    xb = _matches(mb, pair.b.ingredients, pair.b.atc)
                    if not xb:
                        continue
                    key = (pair.id, min(i, j), max(i, j))
                    if key in seen:
                        continue
                    seen.add(key)
                    hits.append(InteractionHit(
                        pair_id=pair.id, severity=pair.severity, med_a=ma.name, med_b=mb.name, matched_a=xa,
                        matched_b=xb, group_a=pair.a.label, group_b=pair.b.label, mechanism=pair.mechanism,
                        management=pair.management, citations=pair.citations,
                        med_sources=[s for s in (ma.source, mb.source) if s]))
        hits.sort(key=lambda h: (-SEVERITY_RANK[h.severity], h.pair_id))
        return hits

    def renal_flags(self, egfr: float | None, meds: Iterable[Any]) -> list[RenalHit]:
        if egfr is None:
            return []
        out: list[RenalHit] = []
        for med in (MedRef.coerce(m) for m in meds):
            for entry in self.renal.drugs:
                if not _matches(med, entry.ingredients, []):
                    continue
                for rule in entry.rules:
                    if rule.applies(float(egfr)):
                        rng = f"{entry.metric} < {rule.below:g}" + (
                            f" and >= {rule.at_or_above:g}" if rule.at_or_above is not None else "")
                        out.append(RenalHit(drug=entry.drug, med=med.name, egfr=float(egfr), metric=entry.metric,
                                            severity=rule.severity, action=rule.action, threshold=rng,
                                            note=entry.note, citations=entry.citations,
                                            med_sources=[med.source] if med.source else []))
                        break  # most specific applicable rule per drug (rules are ordered)
        out.sort(key=lambda h: -SEVERITY_RANK[h.severity])
        return out

    def beers_flags(self, age: int | None, meds: Iterable[Any]) -> list[BeersHit]:
        if age is None or age < self.beers.min_age:
            return []
        out: list[BeersHit] = []
        refs = [MedRef.coerce(m) for m in meds]
        names = [r for r in refs]
        for entry in self.beers.entries:
            for med in refs:
                if not _matches(med, entry.ingredients, entry.atc):
                    continue
                if entry.id == "opioid-benzo-combo":
                    benzo = next((e for e in self.beers.entries if e.id == "benzodiazepines"), None)
                    if benzo is None or not any(_matches(o, benzo.ingredients, benzo.atc) for o in names if o is not med):
                        continue
                out.append(BeersHit(entry_id=entry.id, label=entry.label, med=med.name, severity=entry.severity,
                                    recommendation=entry.recommendation, rationale=entry.rationale,
                                    condition=entry.condition, citations=entry.citations,
                                    med_sources=[med.source] if med.source else []))
        out.sort(key=lambda h: -SEVERITY_RANK[h.severity])
        return out

    def stats(self) -> dict:
        def kinds(rows: Iterable[Any]) -> dict[str, int]:
            c: dict[str, int] = {}
            for r in rows:
                for cit in r.citations:
                    c[cit.kind] = c.get(cit.kind, 0) + 1
            return c

        return {"interaction_pairs": len(self.pairs), "renal_drugs": len(self.renal.drugs),
                "beers_entries": len(self.beers.entries), "interaction_citations": kinds(self.pairs),
                "renal_citations": kinds(self.renal.drugs), "beers_citations": kinds(self.beers.entries)}


@lru_cache(maxsize=4)
def _load_cached(directory: str) -> KnowledgeBase:
    return KnowledgeBase.load(directory)


def knowledge_base(directory: str | Path | None = None) -> KnowledgeBase:
    d = str(directory or os.getenv("CARELOOP_KNOWLEDGE_DIR") or DEFAULT_KNOWLEDGE_DIR)
    return _load_cached(d)
