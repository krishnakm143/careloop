"""CareLoop clinical tools as an MCP server (official ``mcp`` Python SDK).

Run over stdio (default; what Claude Desktop / Claude Code and :class:`careloop.mcp_client.ClinicalTools`
spawn) or streamable HTTP::

    python -m careloop.mcp_server            # stdio
    python -m careloop.mcp_server --http     # http://127.0.0.1:8765/mcp

Tool descriptions are written for LLM callers: what the tool is for, what it returns, and how to cite it.
All tools are read-only (``simulate`` helpers are intentionally not exposed).
"""
from __future__ import annotations

import argparse
import logging
import sys
from typing import Annotated, Any

from pydantic import Field

from careloop.clinical import tools as T
from careloop.clinical.http import HttpError

try:  # mcp >= 2
    from mcp.server.mcpserver import MCPServer as _Server
except ImportError:  # pragma: no cover - mcp 1.x
    from mcp.server.fastmcp import FastMCP as _Server  # type: ignore[no-redef]

try:
    from mcp.server.mcpserver.exceptions import ToolError
except ImportError:  # pragma: no cover
    from mcp.server.fastmcp.exceptions import ToolError  # type: ignore[no-redef]

try:
    from mcp.types import ToolAnnotations
except ImportError:  # pragma: no cover
    from mcp_types import ToolAnnotations  # type: ignore[no-redef]

SERVER_NAME = "careloop-clinical"
INSTRUCTIONS = (
    "Clinical data and drug-knowledge tools for CareLoop (clinical decision support for clinicians; not a "
    "medical device). Patient data comes from FHIR R4 (Synthea synthetic patients by default). Every item "
    "returned carries a `source` {kind, id, url}; cite it (FHIR resource id, openFDA set_id, PubMed PMID, "
    "NCT id) whenever you make a clinical claim. Never present these results to a patient without clinician "
    "approval."
)
READ_ONLY = ToolAnnotations(readOnlyHint=True, openWorldHint=True)
LOCAL_READ_ONLY = ToolAnnotations(readOnlyHint=True, openWorldHint=False)

MedList = Annotated[
    list[dict[str, Any] | str],
    Field(description="Medications as display strings (e.g. 'lisinopril 10 MG Oral Tablet', 'Eliquis') or objects "
                      "{name, rxcui?, source?} such as the `medications` items of fhir_patient_summary."),
]


def _call(fn: Any, *args: Any, **kwargs: Any) -> dict[str, Any]:
    """Run a tool function, turning expected failures into MCP tool errors the model can read and act on."""
    try:
        return fn(*args, **kwargs)
    except KeyError as exc:
        raise ToolError(f"not found: {exc.args[0] if exc.args else exc}") from exc
    except (ValueError, HttpError) as exc:
        raise ToolError(str(exc)) from exc


def build_server() -> Any:
    mcp = _Server(SERVER_NAME, instructions=INSTRUCTIONS)

    @mcp.tool(annotations=LOCAL_READ_ONLY)
    def fhir_list_patients() -> dict[str, Any]:
        """List the patients available in the FHIR backend.

        Returns {"patients": [...]} with patient_id, redacted name (initials), age, sex, state/city, active
        chronic conditions and active medication count. Use the patient_id with the other fhir_* tools."""
        return _call(T.fhir_list_patients)

    @mcp.tool(annotations=LOCAL_READ_ONLY)
    def fhir_patient_summary(
        patient_id: Annotated[str, Field(description="FHIR Patient id from fhir_list_patients")],
        obs_per_code: Annotated[int | None, Field(description="Most recent results kept per LOINC code (null = all)")] = 5,
        key_labs_only: Annotated[bool, Field(description="Only key labs/vitals (HbA1c, eGFR, BP, BMI, lipids, "
                                                         "potassium, INR, ...). Recommended to save context.")] = False,
        include_inactive_meds: Annotated[bool, Field(description="Also return stopped/completed MedicationRequests")] = False,
        encounter_limit: Annotated[int, Field(description="Most recent encounters to include")] = 15,
    ) -> dict[str, Any]:
        """Get a structured clinical summary of one patient from FHIR R4.

        Returns: age, sex, conditions (active first; status active/resolved, onset), active medications
        (name, RxCUI, dose, frequency), observations (LOINC code, value, unit, date; e.g. 4548-4 HbA1c,
        33914-3 eGFR, 8480-6/8462-4 systolic/diastolic BP, 39156-5 BMI), allergies, recent encounters
        (status = encounter class: AMB, EMER, IMP...) and care plans. Each item has source.id like
        "Observation/<id>" — cite it when you use the fact."""
        return _call(T.fhir_patient_summary, patient_id, obs_per_code=obs_per_code, key_labs_only=key_labs_only,
                                      include_inactive_meds=include_inactive_meds, encounter_limit=encounter_limit)

    @mcp.tool(annotations=LOCAL_READ_ONLY)
    def fhir_new_observations(
        patient_id: Annotated[str, Field(description="FHIR Patient id")],
        since_iso: Annotated[str | None, Field(description="ISO-8601 date or timestamp; only results effective after it "
                                                         "are returned (null = all)")] = None,
    ) -> dict[str, Any]:
        """Observations (labs, vitals, scores) for a patient that became effective after `since_iso`, oldest
        first. Used by the heartbeat to detect new data such as a new HbA1c or eGFR result."""
        return _call(T.fhir_new_observations, patient_id, since_iso)

    @mcp.tool(annotations=READ_ONLY)
    def rxnorm_normalize(
        name: Annotated[str, Field(description="Drug string: brand, generic, misspelling or full clinical drug name")],
        rxcui: Annotated[str | None, Field(description="Known RxCUI (skips the name lookup)")] = None,
    ) -> dict[str, Any]:
        """Normalise a drug name with NLM RxNorm (RxNav): returns the RxCUI, term type, ingredient(s) and drug
        classes (ATC level 1-4 and FDA Established Pharmacologic Class). Handles brands ('Lipitor'),
        misspellings ('metfromin') and strings with doses ('Eliquis 5 mg'). `matched_by` says how it matched;
        'none' means no confident match — do not guess."""
        return _call(T.rxnorm_normalize, name, rxcui=rxcui)

    @mcp.tool(annotations=READ_ONLY)
    def openfda_label(
        ingredient: Annotated[str | None, Field(description="Generic ingredient name, e.g. 'warfarin'")] = None,
        rxcui: Annotated[str | None, Field(description="RxNorm product RxCUI (SCD/SBD) instead of an ingredient")] = None,
        sections: Annotated[list[str] | None, Field(description="Sections to return; default boxed_warning, "
                            "contraindications, warnings_and_cautions, warnings, drug_interactions, "
                            "use_in_specific_populations, renal")] = None,
        max_chars: Annotated[int | None, Field(description="Truncate each section to this many characters")] = 6000,
        full: Annotated[bool, Field(description="Return every parsed section untruncated")] = False,
    ) -> dict[str, Any]:
        """Fetch the FDA drug label (structured product labeling via openFDA) for an ingredient. Returns the
        label set_id, DailyMed URL and the safety sections as text, plus a derived 'renal' section with every
        sentence about renal function / CrCl / eGFR. Cite as openFDA set_id + section."""
        return _call(T.openfda_label, ingredient=ingredient, rxcui=rxcui, sections=sections, max_chars=max_chars, full=full)

    @mcp.tool(annotations=READ_ONLY)
    def pubmed_search(
        query: Annotated[str, Field(description="PubMed query; field tags and boolean operators allowed")],
        n: Annotated[int, Field(description="Number of articles (1-50)", ge=1, le=50)] = 5,
        mindate: Annotated[str | None, Field(description="Earliest publication year, e.g. '2018'")] = None,
    ) -> dict[str, Any]:
        """Search PubMed (NCBI E-utilities) and return the top `n` articles with PMID, title, abstract, journal,
        year and authors, ranked by relevance. Cite claims by PMID; only cite what the abstract supports."""
        return _call(T.pubmed_search, query, n=n, mindate=mindate)

    @mcp.tool(annotations=READ_ONLY)
    def pubmed_fetch(
        pmids: Annotated[list[str], Field(description="PubMed ids, e.g. ['37139824']")],
    ) -> dict[str, Any]:
        """Fetch full PubMed records (title, abstract, journal, year, authors, MeSH, DOI) for known PMIDs,
        e.g. to verify that a cited abstract supports a claim."""
        return _call(T.pubmed_fetch, pmids)

    @mcp.tool(annotations=READ_ONLY)
    def trials_search(
        condition: Annotated[str, Field(description="Condition or disease, e.g. 'type 2 diabetes'")],
        location: Annotated[str | None, Field(description="City, state or country, e.g. 'Massachusetts'")] = None,
        age: Annotated[float | None, Field(description="Patient age in years; trials whose age range excludes it are dropped")] = None,
        sex: Annotated[str | None, Field(description="'male' or 'female'; sex-restricted trials of the other sex are dropped")] = None,
        recruiting: Annotated[bool, Field(description="Only trials with overall status RECRUITING")] = True,
        term: Annotated[str | None, Field(description="Extra free-text terms (intervention, keyword)")] = None,
        n: Annotated[int, Field(description="Maximum trials to return", ge=1, le=50)] = 10,
    ) -> dict[str, Any]:
        """Search ClinicalTrials.gov (API v2). Each trial has NCT id, title, phase, status, min/max age, sex,
        locations and the eligibility criteria split into `inclusion` and `exclusion` lists — use them to
        pre-screen a patient criterion by criterion. Cite trials by NCT id. Eligibility is never final: a
        study team decides."""
        return _call(T.trials_search, condition, location=location, age=age, sex=sex, recruiting=recruiting, term=term, n=n)

    @mcp.tool(annotations=LOCAL_READ_ONLY)
    def knowledge_interactions(
        meds: MedList,
        normalize: Annotated[bool, Field(description="Resolve names via RxNorm first (brand names, classes)")] = True,
    ) -> dict[str, Any]:
        """Screen a medication list against CareLoop's curated table of ~40 high-severity drug-drug
        interactions (ingredient- and class-level, e.g. warfarin + NSAIDs, ACE inhibitor + sacubitril,
        SSRI + MAOI, simvastatin + clarithromycin). Each hit gives severity, mechanism, management and
        citations (openFDA label set_id + section + verbatim quote, or PMID). Not exhaustive: also check the
        drug_interactions section of each label with openfda_label."""
        return _call(T.knowledge_interactions, meds, normalize=normalize)

    @mcp.tool(annotations=LOCAL_READ_ONLY)
    def knowledge_renal(
        egfr: Annotated[float, Field(description="Latest eGFR in mL/min/1.73 m2 (e.g. LOINC 33914-3 / 98979-8)")],
        meds: MedList,
        normalize: Annotated[bool, Field(description="Resolve names via RxNorm first")] = True,
    ) -> dict[str, Any]:
        """Check medications against label-derived renal dosing thresholds (metformin, DOACs, gabapentin,
        nitrofurantoin, spironolactone, NSAIDs, SGLT2 inhibitors, ...). Many labels use CrCl rather than eGFR;
        the hit says which metric the label uses so you can flag the approximation."""
        return _call(T.knowledge_renal, egfr, meds, normalize=normalize)

    @mcp.tool(annotations=LOCAL_READ_ONLY)
    def knowledge_beers(
        age: Annotated[int, Field(description="Patient age in years (rules apply at >= 65)")],
        meds: MedList,
        normalize: Annotated[bool, Field(description="Resolve names via RxNorm first")] = True,
    ) -> dict[str, Any]:
        """Flag potentially inappropriate medications for older adults using a curated subset of the 2023 AGS
        Beers Criteria (PMID 37139824): benzodiazepines, Z-drugs, first-generation antihistamines,
        sulfonylureas, chronic NSAIDs, long-term PPIs, aspirin for primary prevention, warfarin initiation...
        Some entries have a `condition` (e.g. duration > 8 weeks) that you must verify before raising them."""
        return _call(T.knowledge_beers, age, meds, normalize=normalize)

    return mcp


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="careloop-mcp", description=__doc__.splitlines()[0])
    ap.add_argument("--http", action="store_true", help="serve streamable HTTP instead of stdio")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, stream=sys.stderr)  # stdout is the protocol channel on stdio
    server = build_server()
    if args.http:
        try:
            server.run("streamable-http", host=args.host, port=args.port)
        except TypeError:  # pragma: no cover - mcp 1.x configures host/port on settings
            server.settings.host, server.settings.port = args.host, args.port
            server.run("streamable-http")
    else:
        server.run("stdio")


if __name__ == "__main__":
    main()
