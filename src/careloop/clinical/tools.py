"""Tool service layer: one JSON-in / JSON-out function per clinical tool.

This is the single source of truth for tool semantics. :mod:`careloop.mcp_server` registers these
functions as MCP tools; :class:`careloop.mcp_client.ClinicalTools` calls them either in-process or over
MCP. Because both transports run the exact same function and exchange the same JSON, results are
identical by construction (and a test checks it).
"""
from __future__ import annotations

import logging
from typing import Any

from careloop.clinical import drug_knowledge, openfda, pubmed, rxnorm
from careloop.clinical.drug_knowledge import MedRef
from careloop.clinical.fhir import KEY_LOINC, FhirClient, default_fhir
from careloop.clinical.http import FixtureMissingError, HttpError
from careloop.clinical.trials import TrialsClient

log = logging.getLogger(__name__)

_fhir: FhirClient | None = None


def set_fhir_client(client: FhirClient | None) -> None:
    """Override the FHIR client used by the tools (tests, alternative backends)."""
    global _fhir
    _fhir = client


def fhir() -> FhirClient:
    return _fhir or default_fhir()


def _dump(obj: Any) -> Any:
    if hasattr(obj, "model_dump"):
        return obj.model_dump(mode="json")
    if isinstance(obj, list):
        return [_dump(x) for x in obj]
    return obj


# -- FHIR ----------------------------------------------------------------------------------------------
def fhir_list_patients() -> dict:
    return {"patients": fhir().list_patients()}


def fhir_patient_summary(patient_id: str, obs_per_code: int | None = 5, key_labs_only: bool = False,
                         include_inactive_meds: bool = False, encounter_limit: int = 15) -> dict:
    s = fhir().patient_summary(patient_id, obs_per_code=obs_per_code,
                               obs_codes=list(KEY_LOINC) if key_labs_only else None,
                               include_inactive_meds=include_inactive_meds, encounter_limit=encounter_limit)
    return _dump(s)


def fhir_new_observations(patient_id: str, since_iso: str | None = None) -> dict:
    return {"patient_id": patient_id, "since": since_iso,
            "observations": _dump(fhir().new_observations(patient_id, since_iso))}


# -- RxNorm / openFDA ----------------------------------------------------------------------------------
def rxnorm_normalize(name: str, rxcui: str | None = None) -> dict:
    return _dump(rxnorm.normalize(name, rxcui=rxcui))


def openfda_label(ingredient: str | None = None, rxcui: str | None = None, sections: list[str] | None = None,
                  max_chars: int | None = 6000, full: bool = False) -> dict:
    if not ingredient and not rxcui:
        raise ValueError("provide an ingredient name or a product RxCUI")
    lab = openfda.label(ingredient=ingredient, rxcui=rxcui)
    if lab is None:
        return {"found": False, "query": ingredient or rxcui}
    data = _dump(lab)
    if not full:
        data["sections"] = openfda.select_sections(lab, tuple(sections) if sections else openfda.DEFAULT_SECTIONS,
                                                   max_chars=max_chars)
    return {"found": True, **data}


# -- PubMed / trials -----------------------------------------------------------------------------------
def pubmed_search(query: str, n: int = 5, mindate: str | None = None) -> dict:
    client = pubmed.PubMedClient()
    res = client.esearch(query, n=n, mindate=mindate)
    return {"query": query, "count": res.count, "articles": _dump(client.efetch(res.pmids))}


def pubmed_fetch(pmids: list[str]) -> dict:
    return {"articles": _dump(pubmed.fetch([str(p) for p in pmids]))}


def trials_search(condition: str, location: str | None = None, age: float | None = None, sex: str | None = None,
                  recruiting: bool = True, term: str | None = None, n: int = 10) -> dict:
    trials = TrialsClient().search(condition, location=location, age=age, sex=sex, recruiting=recruiting, term=term,
                                   n=n)
    return {"condition": condition, "trials": _dump(trials)}


# -- curated knowledge ---------------------------------------------------------------------------------
def _med_refs(meds: list[Any], normalize: bool) -> list[MedRef]:
    refs: list[MedRef] = []
    for m in meds:
        ref = MedRef.coerce(m)
        if normalize:
            try:
                concept = rxnorm.normalize(ref.name, rxcui=ref.rxcui)
                if concept.found:
                    ref = ref.model_copy(update={"ingredients": concept.ingredient_names, "atc": concept.atc_codes,
                                                 "rxcui": ref.rxcui or concept.rxcui})
            except FixtureMissingError:
                raise  # replay mode must fail loudly, never silently degrade
            except HttpError as exc:  # offline / API down: lexical matching still works on display names
                log.warning("RxNorm normalisation failed for %r (%s); using lexical matching", ref.name, exc)
        refs.append(ref)
    return refs


def knowledge_interactions(meds: list[Any], normalize: bool = True) -> dict:
    hits = drug_knowledge.knowledge_base().find_interactions(_med_refs(meds, normalize))
    return {"hits": _dump(hits)}


def knowledge_renal(egfr: float, meds: list[Any], normalize: bool = True) -> dict:
    hits = drug_knowledge.knowledge_base().renal_flags(egfr, _med_refs(meds, normalize))
    return {"egfr": egfr, "hits": _dump(hits)}


def knowledge_beers(age: int, meds: list[Any], normalize: bool = True) -> dict:
    hits = drug_knowledge.knowledge_base().beers_flags(age, _med_refs(meds, normalize))
    return {"age": age, "hits": _dump(hits)}


TOOLS = {
    f.__name__: f
    for f in (fhir_list_patients, fhir_patient_summary, fhir_new_observations, rxnorm_normalize, openfda_label,
              pubmed_search, pubmed_fetch, trials_search, knowledge_interactions, knowledge_renal, knowledge_beers)
}
