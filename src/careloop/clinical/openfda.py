"""openFDA drug label (SPL) lookup: https://open.fda.gov/apis/drug/label/.

``label("warfarin")`` returns the most complete recent prescription label for the single-ingredient
product, with the safety-relevant sections (boxed warning, contraindications, warnings and
precautions, drug interactions, specific populations) plus a derived ``renal`` section made of the
sentences that talk about renal function / creatinine clearance / eGFR.

Label selection is a two-step query so a single ingredient does not resolve to a combination product:

1. ``count=openfda.generic_name.exact`` to list the exact generic names containing the ingredient,
   keep the single-ingredient ones (no " AND ", "/" or ","), take the most common one;
2. fetch the 3 most recently updated prescription labels for that exact name and keep the one with
   the most safety sections.

Every label carries a :class:`~careloop.models.SourceRef` (``kind="openfda"``, ``id=set_id``) whose URL
opens the human-readable DailyMed page for that SPL set id.
"""
from __future__ import annotations

import re
from functools import lru_cache

from pydantic import BaseModel, Field

from careloop.clinical.http import HttpClient, default_client
from careloop.models import SourceRef

BASE = "https://api.fda.gov/drug/label.json"
DAILYMED = "https://dailymed.nlm.nih.gov/dailymed/lookup.cfm?setid={set_id}"

SAFETY_SECTIONS = (
    "boxed_warning",
    "contraindications",
    "warnings_and_cautions",
    "warnings",  # older (non-PLR) labels and OTC monographs
    "precautions",
    "drug_interactions",
    "use_in_specific_populations",
    "geriatric_use",
    "dosage_and_administration",
    "do_not_use",  # OTC
    "ask_doctor_or_pharmacist",  # OTC
)
DEFAULT_SECTIONS = ("boxed_warning", "contraindications", "warnings_and_cautions", "warnings", "drug_interactions",
                    "use_in_specific_populations", "renal")
RENAL_RE = re.compile(r"\b(renal|kidney|creatinine clearance|CrCl|CLcr|eGFR|glomerular filtration|dialysis)\b", re.I)
_SENT_SPLIT = re.compile(r"(?<=[.;])\s+(?=[A-Z(•])")


class LabelSnippet(BaseModel):
    section: str
    text: str
    term: str


class DrugLabel(BaseModel):
    set_id: str
    spl_id: str | None = None
    effective_time: str | None = None
    version: str | None = None
    brand_names: list[str] = Field(default_factory=list)
    generic_names: list[str] = Field(default_factory=list)
    substances: list[str] = Field(default_factory=list)
    rxcuis: list[str] = Field(default_factory=list)
    manufacturer: str | None = None
    product_type: str | None = None
    sections: dict[str, str] = Field(default_factory=dict)
    url: str
    api_url: str
    source: SourceRef

    def section(self, name: str) -> str:
        return self.sections.get(name, "")

    def mentions(self, terms: list[str] | str, sections: tuple[str, ...] | None = None,
                 window: int = 320) -> list[LabelSnippet]:
        return find_mentions(self, terms, sections=sections, window=window)


def _section_text(raw: dict, name: str) -> str:
    val = raw.get(name)
    if not val:
        return ""
    text = "\n".join(val) if isinstance(val, list) else str(val)
    return re.sub(r"[ \t]+", " ", text).strip()


def renal_text(raw_or_label: dict | DrugLabel, max_chars: int = 4000) -> str:
    """Sentences mentioning renal function from dosing, warnings and specific-population sections."""
    if isinstance(raw_or_label, DrugLabel):
        texts = [raw_or_label.sections.get(s, "") for s in SAFETY_SECTIONS]
    else:
        texts = [_section_text(raw_or_label, s) for s in SAFETY_SECTIONS]
    seen: list[str] = []
    for text in texts:
        for sent in _SENT_SPLIT.split(text):
            sent = sent.strip()
            if RENAL_RE.search(sent) and sent not in seen and len(sent) < 900:
                seen.append(sent)
    out = " ".join(seen)
    return out[:max_chars]


def parse_label(raw: dict, api_url: str = BASE) -> DrugLabel:
    of = raw.get("openfda", {}) or {}
    sections = {s: _section_text(raw, s) for s in SAFETY_SECTIONS if raw.get(s)}
    renal = renal_text(raw)
    if renal:
        sections["renal"] = renal
    set_id = raw.get("set_id", "")
    generic = of.get("generic_name", []) or []
    url = DAILYMED.format(set_id=set_id)
    return DrugLabel(
        set_id=set_id,
        spl_id=raw.get("id"),
        effective_time=raw.get("effective_time"),
        version=raw.get("version"),
        brand_names=of.get("brand_name", []) or [],
        generic_names=generic,
        substances=of.get("substance_name", []) or [],
        rxcuis=of.get("rxcui", []) or [],
        manufacturer=(of.get("manufacturer_name") or [None])[0],
        product_type=(of.get("product_type") or [None])[0],
        sections=sections,
        url=url,
        api_url=f"{BASE}?search=set_id:{set_id}",
        source=SourceRef(kind="openfda", id=set_id, url=url,
                         label=f"FDA label: {(generic or ['?'])[0].title()} ({raw.get('effective_time', '')})"),
    )


def _term_pattern(term: str) -> re.Pattern[str]:
    t = re.escape(term.strip()).replace(r"\ ", r"[\s-]+")
    return re.compile(rf"(?<![A-Za-z]){t}(?:s|es)?(?![A-Za-z])", re.I)


def find_mentions(label: DrugLabel, terms: list[str] | str, sections: tuple[str, ...] | None = None,
                  window: int = 320) -> list[LabelSnippet]:
    """Snippets (about ``window`` chars, centred on the match) where any term appears in the given sections."""
    if isinstance(terms, str):
        terms = [terms]
    sections = sections or ("boxed_warning", "contraindications", "drug_interactions", "warnings_and_cautions",
                            "warnings", "precautions")
    out: list[LabelSnippet] = []
    for sec in sections:
        text = label.sections.get(sec, "")
        if not text:
            continue
        for term in terms:
            m = _term_pattern(term).search(text)
            if not m:
                continue
            start = max(0, m.start() - window // 2)
            end = min(len(text), m.end() + window // 2)
            snippet = text[start:end].strip()
            out.append(LabelSnippet(section=sec, text=("…" if start else "") + snippet + ("…" if end < len(text) else ""),
                                    term=term))
            break  # one snippet per section is enough
    return out


def _is_single_ingredient(name: str) -> bool:
    n = f" {name.upper()} "
    return not any(sep in n for sep in (" AND ", "/", ",", " WITH ", "; ")) and "-" not in name.strip("-")


class OpenFdaClient:
    def __init__(self, http: HttpClient | None = None, api_key: str | None = None):
        self._http = http
        self.api_key = api_key

    @property
    def http(self) -> HttpClient:
        return self._http or default_client()

    def _get(self, params: dict) -> dict:
        if self.api_key:
            params = {**params, "api_key": self.api_key}
        return self.http.get_json(BASE, params, ok=(200, 404)) or {}

    def generic_names(self, ingredient: str, prescription_only: bool = True) -> list[tuple[str, int]]:
        q = f'openfda.generic_name:"{ingredient}"'
        if prescription_only:
            q += ' AND openfda.product_type:"HUMAN PRESCRIPTION DRUG"'
        data = self._get({"search": q, "count": "openfda.generic_name.exact", "limit": 25})
        return [(r["term"], r["count"]) for r in data.get("results", [])]

    def _pick_generic(self, ingredient: str) -> tuple[str | None, bool]:
        ing = ingredient.lower()
        for rx_only in (True, False):
            names = self.generic_names(ingredient, rx_only)
            single = [(n, c) for n, c in names if _is_single_ingredient(n) and ing in n.lower()]
            if single:
                # prefer the most common exact name; ties broken by shorter (salt-free) name
                single.sort(key=lambda nc: (-nc[1], len(nc[0])))
                return single[0][0], rx_only
        return None, False

    def search(self, query: str, limit: int = 3) -> list[DrugLabel]:
        data = self._get({"search": query, "limit": limit, "sort": "effective_time:desc"})
        return [parse_label(r) for r in data.get("results", [])]

    def label(self, ingredient: str | None = None, rxcui: str | None = None,
              generic: str | None = None) -> DrugLabel | None:
        """Best label for an ingredient name (preferred), an exact openFDA generic name (e.g. the combination
        "SACUBITRIL AND VALSARTAN") or an RxNorm product RxCUI (SCD/SBD)."""
        labels: list[DrugLabel] = []
        if generic:
            labels = self.search(f'openfda.generic_name.exact:"{generic.upper()}"')
        elif rxcui and not ingredient:
            labels = self.search(f'openfda.rxcui:"{rxcui}"')
        elif ingredient:
            generic, rx_only = self._pick_generic(ingredient.strip())
            if generic:
                q = f'openfda.generic_name.exact:"{generic}"'
                if rx_only:
                    q += ' AND openfda.product_type:"HUMAN PRESCRIPTION DRUG"'
                labels = self.search(q)
        if not labels:
            return None
        key_secs = ("boxed_warning", "contraindications", "drug_interactions", "warnings_and_cautions",
                    "use_in_specific_populations")
        return max(labels, key=lambda lab: (sum(1 for s in key_secs if s in lab.sections),
                                            sum(len(v) for v in lab.sections.values()) > 0))

    def by_set_id(self, set_id: str) -> DrugLabel | None:
        data = self._get({"search": f'set_id:"{set_id}"', "limit": 1})
        res = data.get("results", [])
        return parse_label(res[0]) if res else None


def select_sections(label: DrugLabel, sections: tuple[str, ...] | list[str] = DEFAULT_SECTIONS,
                    max_chars: int | None = 6000) -> dict[str, str]:
    out = {}
    for s in sections:
        text = label.sections.get(s)
        if text:
            out[s] = text if max_chars is None or len(text) <= max_chars else text[:max_chars] + " …[truncated]"
    return out


@lru_cache(maxsize=512)
def _cached_label(ingredient: str | None, rxcui: str | None, generic: str | None, mode: str) -> DrugLabel | None:
    return OpenFdaClient().label(ingredient=ingredient, rxcui=rxcui, generic=generic)


def label(ingredient: str | None = None, rxcui: str | None = None, generic: str | None = None) -> DrugLabel | None:
    lab = _cached_label(ingredient.lower().strip() if ingredient else None, rxcui,
                        generic.upper().strip() if generic else None, default_client().mode)
    return lab.model_copy(deep=True) if lab else None
