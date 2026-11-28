"""RxNorm normalisation via the NLM RxNav REST API (https://lhncbc.nlm.nih.gov/RxNav/APIs/).

``normalize("Lipitor 20mg")`` / ``normalize("metfromin")`` → :class:`DrugConcept` with the RxCUI,
its ingredient(s) (TTY=IN) and drug classes (ATC level 1-4 and FDA Established Pharmacologic Class).

Matching strategy (first hit wins):

1. ``rxcui.json?name=…&search=2`` (exact or normalised string match),
2. ``spellingsuggestions.json`` — only for close spellings (difflib ratio >= 0.75), then exact lookup,
3. ``approximateTerm.json`` (rank-1 candidate, active concepts).

Why spelling before approximate for single words: approximateTerm ranks *merbromin* above *metformin*
for the typo "metfromin"; the spelling service returns both and edit similarity disambiguates.

Note: the RxNav drug-interaction API was retired in January 2024; interaction knowledge lives in
:mod:`careloop.clinical.drug_knowledge` and openFDA labels instead.
"""
from __future__ import annotations

import difflib
import re
from functools import lru_cache
from typing import Literal

from pydantic import BaseModel, Field

from careloop.clinical.http import HttpClient, default_client
from careloop.models import SourceRef

BASE = "https://rxnav.nlm.nih.gov/REST"
RXNAV_UI = "https://mor.nlm.nih.gov/RxNav/search?searchBy=RXCUI&searchTerm={rxcui}"

MatchKind = Literal["rxcui", "exact", "spelling", "approximate", "none"]


class Ingredient(BaseModel):
    rxcui: str
    name: str


class DrugClass(BaseModel):
    class_id: str
    name: str
    class_type: str  # "ATC1-4" | "EPC"
    source: str  # "ATC" | "DAILYMED"


class DrugConcept(BaseModel):
    query: str
    rxcui: str | None = None
    name: str | None = None
    tty: str | None = None
    ingredients: list[Ingredient] = Field(default_factory=list)
    classes: list[DrugClass] = Field(default_factory=list)
    matched_by: MatchKind = "none"
    source: SourceRef | None = None

    @property
    def found(self) -> bool:
        return self.rxcui is not None

    @property
    def ingredient_names(self) -> list[str]:
        return [i.name.lower() for i in self.ingredients]

    @property
    def atc_codes(self) -> list[str]:
        return [c.class_id for c in self.classes if c.source == "ATC"]

    @property
    def epc_names(self) -> list[str]:
        return [c.name for c in self.classes if c.class_type == "EPC"]




def clean_drug_string(name: str) -> str:
    """Trim whitespace/punctuation; keep dose tokens (RxNav normalisation handles them)."""
    return re.sub(r"\s+", " ", name.replace(" ", " ")).strip(" ,;.")


def _similar(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a.lower(), b.lower()).ratio()


class RxNormClient:
    def __init__(self, http: HttpClient | None = None):
        self._http = http

    @property
    def http(self) -> HttpClient:
        return self._http or default_client()

    def _get(self, path: str, params: dict | None = None) -> dict:
        return self.http.get_json(f"{BASE}/{path}", params) or {}

    # -- primitive lookups -------------------------------------------------------------------------
    def find_rxcui(self, name: str) -> list[str]:
        data = self._get("rxcui.json", {"name": name, "search": 2})
        return list(data.get("idGroup", {}).get("rxnormId", []) or [])

    def spelling_suggestions(self, name: str) -> list[str]:
        data = self._get("spellingsuggestions.json", {"name": name})
        return list((data.get("suggestionGroup", {}).get("suggestionList") or {}).get("suggestion", []) or [])

    def approximate(self, term: str, max_entries: int = 5) -> list[dict]:
        data = self._get("approximateTerm.json", {"term": term, "maxEntries": max_entries, "option": 1})
        return list(data.get("approximateGroup", {}).get("candidate", []) or [])

    def properties(self, rxcui: str) -> dict:
        return self._get(f"rxcui/{rxcui}/properties.json").get("properties") or {}

    def ingredients(self, rxcui: str, tty: str | None = None) -> list[Ingredient]:
        if tty == "IN":
            props = self.properties(rxcui)
            return [Ingredient(rxcui=rxcui, name=props.get("name", ""))]
        data = self._get(f"rxcui/{rxcui}/related.json", {"tty": "IN"})
        out: list[Ingredient] = []
        for group in data.get("relatedGroup", {}).get("conceptGroup", []) or []:
            for c in group.get("conceptProperties", []) or []:
                out.append(Ingredient(rxcui=c["rxcui"], name=c["name"]))
        return sorted({i.rxcui: i for i in out}.values(), key=lambda i: i.name)

    def classes(self, ingredient_rxcui: str) -> list[DrugClass]:
        """ATC (levels 1-4) and FDA EPC classes for a single ingredient (combination rows filtered out)."""
        found: dict[tuple[str, str], DrugClass] = {}
        for params in ({"rxcui": ingredient_rxcui, "relaSource": "ATC"},
                       {"rxcui": ingredient_rxcui, "relaSource": "DAILYMED", "relas": "has_epc"}):
            data = self._get("rxclass/class/byRxcui.json", params)
            for row in (data.get("rxclassDrugInfoList") or {}).get("rxclassDrugInfo", []) or []:
                if row.get("minConcept", {}).get("rxcui") != ingredient_rxcui:
                    continue  # skip combination products that merely contain this ingredient
                item = row["rxclassMinConceptItem"]
                dc = DrugClass(class_id=item["classId"], name=item["className"], class_type=item["classType"],
                               source=row.get("relaSource", params["relaSource"]))
                found[(dc.source, dc.class_id)] = dc
        return sorted(found.values(), key=lambda c: (c.source, c.class_id))

    # -- high level --------------------------------------------------------------------------------
    def _resolve(self, query: str) -> tuple[str | None, MatchKind]:
        ids = self.find_rxcui(query)
        if ids:
            return ids[0], "exact"
        single_word = len(query.split()) == 1
        if single_word:
            sugg = self.spelling_suggestions(query)
            best = max(sugg, key=lambda s: _similar(query, s), default=None)
            if best and _similar(query, best) >= 0.75:
                ids = self.find_rxcui(best)
                if ids:
                    return ids[0], "spelling"
        cands = self.approximate(query)
        if cands:
            top_rank = min(int(c.get("rank", 99)) for c in cands)
            top = [c for c in cands if int(c.get("rank", 99)) == top_rank]
            rx = top[0]["rxcui"]
            if rx:
                return rx, "approximate"
        if not single_word:  # last resort for multi-word typos: spell-check the first token
            first = query.split()[0]
            sugg = self.spelling_suggestions(first)
            best = max(sugg, key=lambda s: _similar(first, s), default=None)
            if best and _similar(first, best) >= 0.75:
                ids = self.find_rxcui(best)
                if ids:
                    return ids[0], "spelling"
        return None, "none"

    def normalize(self, name: str, rxcui: str | None = None, with_classes: bool = True) -> DrugConcept:
        query = clean_drug_string(name or "")
        kind: MatchKind
        if rxcui:
            kind = "rxcui"
        else:
            if not query:
                return DrugConcept(query=name or "")
            rxcui, kind = self._resolve(query)
        if not rxcui:
            return DrugConcept(query=query, matched_by="none")
        props = self.properties(rxcui)
        tty = props.get("tty")
        ings = self.ingredients(rxcui, tty)
        classes: list[DrugClass] = []
        if with_classes:
            for ing in ings:
                classes.extend(self.classes(ing.rxcui))
        return DrugConcept(
            query=query,
            rxcui=rxcui,
            name=props.get("name"),
            tty=tty,
            ingredients=ings,
            classes=classes,
            matched_by=kind,
            source=SourceRef(kind="rxnorm", id=rxcui, url=RXNAV_UI.format(rxcui=rxcui), label=props.get("name")),
        )


@lru_cache(maxsize=4096)
def _cached_normalize(name: str, rxcui: str | None, with_classes: bool, mode: str) -> DrugConcept:
    return RxNormClient().normalize(name, rxcui=rxcui, with_classes=with_classes)


def normalize(name: str, rxcui: str | None = None, with_classes: bool = True) -> DrugConcept:
    """Module-level memoised normalisation using the shared HTTP client."""
    return _cached_normalize(name, rxcui, with_classes, default_client().mode).model_copy(deep=True)
