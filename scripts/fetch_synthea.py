"""Reproducibly build data/synthea/ from the official Synthea sample-data release.

Source: https://github.com/synthetichealth/synthea-sample-data (downloads/latest/
synthea_sample_data_fhir_latest.zip, FHIR R4 transaction bundles, Apache-2.0).

Steps: download the zip (or use --zip), pick the patients in SELECTED, trim each bundle to the
clinically useful resource types and recent history (with a reference closure so every
``urn:uuid`` reference still resolves), copy the referenced Organization/Practitioner/Location
entries from the hospital/practitioner bundles, and write manifest.json.

    python scripts/fetch_synthea.py [--zip path/to/synthea_sample_data_fhir_latest.zip]
"""
from __future__ import annotations

import argparse
import io
import json
import zipfile
from datetime import date
from pathlib import Path

import httpx

ZIP_URL = (
    "https://raw.githubusercontent.com/synthetichealth/synthea-sample-data/main/"
    "downloads/latest/synthea_sample_data_fhir_latest.zip"
)
OUT = Path(__file__).resolve().parents[1] / "data" / "synthea"

# Living patients aged 50+ with chronic disease and polypharmacy, chosen by scanning the release.
SELECTED = [
    "5023649c-df68-3e03-8b3a-a6836cc42c39",
    "97983629-5546-c21b-9e5a-3b72e7ea4ce3",
    "023d1fdc-faa0-dd49-bb75-95de866a3c67",
    "843db947-4ffd-6f60-2ed0-8c1bbb286070",
    "9bcae05d-d7d3-9414-01d5-2f83c6d45e82",
    "2163d940-1786-5e9d-0b7b-7ceaa8dec213",
    "2561f862-3e2e-bbce-98ea-ec0f70a39ed3",
    "d7505dab-cdcb-921e-2531-ecc435dfe435",
    "468b138f-2c3e-9f27-b3b3-f1d2c35dbee8",
    "4f85a662-02cf-46e4-7f84-3c6838f2b51b",
    "a46f1644-55f9-9e9e-440d-9246e698386c",
    "383d3d0a-ae73-0904-9305-7faed49d61fc",
]

KEEP_ALWAYS = {"Patient", "Condition", "AllergyIntolerance", "CarePlan", "CareTeam", "Goal"}
KEEP_RECENT = {"Observation", "Encounter", "Procedure", "Immunization", "MedicationRequest"}
RECENT_FROM = "2023-01-01"
# Always keep the most recent N results of these LOINC codes so every patient has a lab trend.
TREND_CODES = {"4548-4", "33914-3", "62238-1", "98979-8", "2339-0", "39156-5", "85354-9", "2160-0", "2093-3",
               "18262-6", "29463-7", "2571-8", "2085-9", "6299-2", "2823-3"}
TREND_KEEP = 6
KEY_CONDITIONS = ["diabetes", "hypertension", "chronic kidney disease", "heart failure", "coronary", "ischemic heart",
                  "hyperlipidemia", "obesity", "osteoarthritis", "anemia", "copd", "chronic obstructive", "depress",
                  "atrial fibrillation", "metabolic syndrome", "prediabetes", "neuropathy", "retinopathy"]


def _date_of(r: dict) -> str:
    for k in ("effectiveDateTime", "issued", "performedDateTime", "occurrenceDateTime", "authoredOn",
              "recordedDate"):
        if r.get(k):
            return r[k]
    for k in ("period", "performedPeriod", "effectivePeriod"):
        if isinstance(r.get(k), dict) and r[k].get("start"):
            return r[k]["start"]
    return ""


def _refs(obj) -> set[str]:
    out: set[str] = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "reference" and isinstance(v, str):
                out.add(v)
            else:
                out |= _refs(v)
    elif isinstance(obj, list):
        for v in obj:
            out |= _refs(v)
    return out


SCRUB_IDENTIFIER_TYPES = {"SS", "DL", "PPN"}  # synthetic SSN / driver's licence / passport numbers


def scrub(obj):
    """Drop contact details (synthetic phone numbers / e-mails) and SSN-like identifiers: the repo ships no
    phone numbers or e-mail addresses, even generated ones."""
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if k == "telecom":
                continue
            if k == "identifier" and isinstance(v, list):
                v = [i for i in v if not ({c.get("code") for c in (i.get("type") or {}).get("coding", [])}
                                          & SCRUB_IDENTIFIER_TYPES)]
            out[k] = scrub(v)
        return out
    if isinstance(obj, list):
        return [scrub(x) for x in obj]
    return obj


def trim(bundle: dict) -> dict:
    by_url = {e["fullUrl"]: e for e in bundle["entry"]}
    keep: set[str] = set()
    trend: dict[str, list[tuple[str, str]]] = {}
    for e in bundle["entry"]:
        r = e["resource"]
        t = r["resourceType"]
        recent = _date_of(r)[:10] >= RECENT_FROM
        active_med = t == "MedicationRequest" and r.get("status") == "active"
        if t in KEEP_ALWAYS or (t in KEEP_RECENT and recent) or active_med:
            keep.add(e["fullUrl"])
        if t == "Observation":
            for c in r.get("code", {}).get("coding", []):
                if c.get("code") in TREND_CODES:
                    trend.setdefault(c["code"], []).append((_date_of(r), e["fullUrl"]))
    for rows in trend.values():
        keep |= {url for _, url in sorted(rows)[-TREND_KEEP:]}
    frontier = set(keep)
    while frontier:  # reference closure
        nxt: set[str] = set()
        for url in frontier:
            for ref in _refs(by_url[url]["resource"]):
                if ref in by_url and ref not in keep:
                    keep.add(ref)
                    nxt.add(ref)
        frontier = nxt
    entries = [scrub(e) for e in bundle["entry"] if e["fullUrl"] in keep]
    return {"resourceType": "Bundle", "type": bundle.get("type", "transaction"), "entry": entries}


def summarize(bundle: dict) -> dict:
    pat = next(e["resource"] for e in bundle["entry"] if e["resource"]["resourceType"] == "Patient")
    bd = date.fromisoformat(pat["birthDate"])
    today = date.today()
    age = today.year - bd.year - ((today.month, today.day) < (bd.month, bd.day))
    conds, meds = set(), set()
    for e in bundle["entry"]:
        r = e["resource"]
        if r["resourceType"] == "Condition" and r.get("clinicalStatus", {}).get("coding", [{}])[0].get("code") == "active":
            disp = r["code"]["coding"][0].get("display", "")
            if any(k in disp.lower() for k in KEY_CONDITIONS):
                conds.add(disp)
        if r["resourceType"] == "MedicationRequest" and r.get("status") == "active":
            cc = r.get("medicationCodeableConcept") or {}
            meds.add(cc.get("text") or r.get("medicationReference", {}).get("reference", ""))
    return {"patient_id": pat["id"], "file": f"{pat['id']}.json", "birth_date": pat["birthDate"],
            "age_at_build": age, "sex": pat.get("gender"), "key_conditions": sorted(conds),
            "active_med_count": len(meds), "resource_count": len(bundle["entry"])}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", type=Path, help="local copy of synthea_sample_data_fhir_latest.zip")
    args = ap.parse_args()
    raw = args.zip.read_bytes() if args.zip else httpx.get(ZIP_URL, timeout=300, follow_redirects=True).content
    zf = zipfile.ZipFile(io.BytesIO(raw))
    OUT.mkdir(parents=True, exist_ok=True)
    manifest, cond_refs = [], set()
    names = zf.namelist()
    for pid in SELECTED:
        name = next(n for n in names if n.endswith(f"_{pid}.json"))
        trimmed = trim(json.loads(zf.read(name)))
        cond_refs |= {r for e in trimmed["entry"] for r in _refs(e["resource"]) if "?identifier=" in r}
        (OUT / f"{pid}.json").write_text(json.dumps(trimmed, separators=(",", ":")))
        manifest.append(summarize(trimmed))
    # Shared Organization / Practitioner / Location entries, limited to those the patients reference,
    # so the bundles can be POSTed to a FHIR server (conditional references resolve).
    shared = []
    for n in names:
        if "Information" not in n:
            continue
        for e in json.loads(zf.read(n))["entry"]:
            r = e["resource"]
            ids = [f"{r['resourceType']}?identifier={i.get('system')}|{i.get('value')}" for i in r.get("identifier", [])]
            if any(i in cond_refs for i in ids):
                shared.append(scrub(e))
    (OUT / "shared_organizations_practitioners.json").write_text(
        json.dumps({"resourceType": "Bundle", "type": "batch", "entry": shared}, separators=(",", ":")))
    (OUT / "manifest.json").write_text(json.dumps({
        "source": ZIP_URL, "fhir_version": "R4", "generator": "Synthea (synthetichealth/synthea)",
        "license": "Apache-2.0", "recent_history_from": RECENT_FROM, "patients": manifest}, indent=2))
    print(f"wrote {len(manifest)} patients + {len(shared)} shared resources to {OUT}")


if __name__ == "__main__":
    main()
