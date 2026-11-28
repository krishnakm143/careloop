"""FHIR R4 access with two interchangeable backends and a single summary builder.

* :class:`LocalBundleStore` (default) reads the Synthea transaction bundles in ``data/synthea``.
* :class:`RemoteFhirServer` talks to any FHIR R4 server (``FHIR_BASE_URL``; e.g. the public
  ``https://hapi.fhir.org/baseR4`` or the HAPI container from docker-compose) through the shared HTTP
  client, so remote calls are cached, rate limited and recordable as fixtures.

:class:`FhirClient` turns a patient's resources into the shared :class:`~careloop.models.PatientSummary`
contract. Every item carries ``SourceRef(kind="fhir", id="<ResourceType>/<id>")``.

For heartbeat demos, :meth:`FhirClient.simulate_new_lab` ("advance the clock") deterministically adds
a new Observation after the patient's latest data, which :meth:`FhirClient.new_observations` then
reports. Simulated resources are tagged ``meta.tag = careloop/simulated`` and live in an overlay (in
memory, or under ``CARELOOP_FHIR_OVERLAY_DIR``) so the source bundles are never modified.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import threading
import uuid
from collections import defaultdict
from collections.abc import Iterable
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Protocol

from careloop.clinical.http import HttpClient, default_client
from careloop.models import CodedItem, MedItem, ObsItem, PatientSummary, SourceRef

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "synthea"
RXNORM_SYSTEM = "http://www.nlm.nih.gov/research/umls/rxnorm"
LOINC_SYSTEM = "http://loinc.org"
SIMULATED_TAG = {"system": "https://github.com/krishnakm143/careloop/simulated", "code": "simulated",
                 "display": "Simulated by CareLoop (demo clock advance)"}

#: LOINC codes the agents care about (friendly names used in prompts and the console)
KEY_LOINC: dict[str, str] = {
    "4548-4": "HbA1c",
    "33914-3": "eGFR (MDRD)",
    "62238-1": "eGFR (CKD-EPI)",
    "98979-8": "eGFR (CKD-EPI 2021)",
    "8480-6": "Systolic BP",
    "8462-4": "Diastolic BP",
    "39156-5": "BMI",
    "29463-7": "Body weight",
    "2339-0": "Glucose (blood)",
    "2345-7": "Glucose (serum)",
    "2160-0": "Creatinine (serum)",
    "38483-4": "Creatinine (blood)",
    "2823-3": "Potassium (serum)",
    "6298-4": "Potassium (blood)",
    "2093-3": "Total cholesterol",
    "18262-6": "LDL cholesterol",
    "2085-9": "HDL cholesterol",
    "2571-8": "Triglycerides",
    "6301-6": "INR",
    "14959-1": "Urine microalbumin/creatinine",
    "718-7": "Hemoglobin",
    "8867-4": "Heart rate",
    "72166-2": "Tobacco smoking status",
    "55758-7": "PHQ-2 score",
    "44261-6": "PHQ-9 score",
}
EGFR_CODES = ("98979-8", "62238-1", "33914-3")
BP_PANEL = "85354-9"

#: SNOMED "(finding)/(situation)" conditions that are social/administrative rather than clinical problems
_SOCIAL_RE = re.compile(
    r"employment|labor force|unemployed|education|stress|social (isolation|contact)|violence|criminal record|"
    r"medication review due|housing|transport|refugee|misuses drugs|risk activity|not in labor|"
    r"part-time|full-time|lack of access|reports of|received certificate|has a criminal|limited social|"
    r"intimate partner|victim of|only received primary|served in armed forces", re.I)
_STRENGTH_RE = re.compile(r"(\d+(?:\.\d+)?\s*(?:MG|MCG|G|UNT|MEQ|ML|%)(?:/(?:ML|ACTUAT|HR|MG))?"
                          r"(?:\s*/\s*\d+(?:\.\d+)?\s*(?:MG|MCG|UNT)(?:/ML)?)*)", re.I)


# ----------------------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------------------
def _coding(cc: dict | None, system: str | None = None) -> dict:
    codings = (cc or {}).get("coding", []) or []
    if system:
        for c in codings:
            if c.get("system") == system:
                return c
    return codings[0] if codings else {}


def _display(cc: dict | None) -> str:
    cc = cc or {}
    return cc.get("text") or _coding(cc).get("display") or _coding(cc).get("code") or "unknown"


def _status(cc: dict | None) -> str | None:
    return _coding(cc).get("code") if cc else None


def _ref_id(ref: str | None) -> str | None:
    if not ref:
        return None
    if ref.startswith("urn:uuid:"):
        return ref[len("urn:uuid:"):]
    return ref.rsplit("/", 1)[-1]


def _when(r: dict) -> str | None:
    for k in ("effectiveDateTime", "issued", "onsetDateTime", "recordedDate", "authoredOn", "performedDateTime",
              "occurrenceDateTime"):
        if r.get(k):
            return r[k]
    for k in ("period", "effectivePeriod", "performedPeriod"):
        if isinstance(r.get(k), dict) and r[k].get("start"):
            return r[k]["start"]
    return None


def compute_age(birth_date: str | None, as_of: date | None = None, deceased: str | None = None) -> int | None:
    """Age in whole years. Tolerates FHIR partial dates ('1970', '1970-05'); invalid dates (seen on public
    servers, e.g. '0000-12-24') give None rather than an exception."""
    def parse(value: str) -> date | None:
        parts = (value[:10].split("-") + ["01", "01"])[:3]
        try:
            return date(int(parts[0]), int(parts[1]), int(parts[2]))
        except ValueError:
            return None

    bd = parse(birth_date) if birth_date else None
    if bd is None:
        return None
    ref = as_of or date.today()
    if deceased and (dd := parse(deceased)):
        ref = min(ref, dd)
    return ref.year - bd.year - ((ref.month, ref.day) < (bd.month, bd.day))


def redact_name(patient: dict) -> str:
    """Initials only (Synthea appends digits to names, e.g. 'Treva754 Schmidt332' -> 'T. S.')."""
    names = patient.get("name") or [{}]
    official = next((n for n in names if n.get("use") == "official"), names[0])
    given = [re.sub(r"\d+", "", g) for g in official.get("given", [])]
    family = re.sub(r"\d+", "", official.get("family", ""))
    initials = "".join(f"{g[0]}." for g in given if g)
    return f"{initials} {family[:1]}.".strip() if (initials or family) else "Patient"


def _freq_text(timing: dict | None, as_needed: bool) -> str | None:
    rep = (timing or {}).get("repeat") or {}
    if not rep:
        return "as needed" if as_needed else None
    f, p, u = rep.get("frequency", 1), rep.get("period", 1), rep.get("periodUnit", "d")
    p = int(p) if float(p).is_integer() else p
    unit = {"h": "hour", "d": "day", "wk": "week", "mo": "month", "min": "minute"}.get(u, u)
    if p == 1 and unit == "day":
        text = {1: "once daily", 2: "twice daily", 3: "three times daily", 4: "four times daily"}.get(f, f"{f}x daily")
    elif f == 1:
        text = f"every {p} {unit}{'s' if p != 1 else ''}"
    else:
        text = f"{f} times every {p} {unit}{'s' if p != 1 else ''}"
    return text + (" as needed" if as_needed else "")


def _dose_text(mr: dict, med_name: str) -> str | None:
    di = (mr.get("dosageInstruction") or [{}])[0]
    for dr in di.get("doseAndRate", []) or []:
        q = dr.get("doseQuantity")
        if q and q.get("value") is not None:
            v = q["value"]
            v = int(v) if float(v).is_integer() else v
            unit = q.get("unit") or ""
            strength = _STRENGTH_RE.search(med_name)
            if unit:
                return f"{v} {unit}" + (f" ({strength.group(1)})" if strength else "")
            return f"{v} x {strength.group(1)}" if strength else str(v)
    m = _STRENGTH_RE.search(med_name)
    return m.group(1) if m else None


def _iso(dt: str) -> datetime:
    s = dt.replace("Z", "+00:00")
    if len(s) == 10:
        s += "T00:00:00+00:00"
    d = datetime.fromisoformat(s)
    return d if d.tzinfo else d.replace(tzinfo=UTC)


# ----------------------------------------------------------------------------------------------------
# backends
# ----------------------------------------------------------------------------------------------------
class FhirBackend(Protocol):
    name: str

    def patient_ids(self) -> list[str]: ...

    def resources(self, patient_id: str) -> dict[str, list[dict]]: ...

    def add_resource(self, patient_id: str, resource: dict) -> None: ...

    def source_url(self, rtype: str, rid: str) -> str | None: ...


class _Overlay:
    """Simulated resources (demo clock). In memory, optionally persisted as JSON per patient."""

    def __init__(self, directory: str | Path | None = None):
        d = directory or os.getenv("CARELOOP_FHIR_OVERLAY_DIR")
        self.dir = Path(d) if d else None
        self._mem: dict[str, list[dict]] = defaultdict(list)
        self._lock = threading.Lock()

    def _path(self, pid: str) -> Path | None:
        return self.dir / f"{pid}.json" if self.dir else None

    def get(self, pid: str) -> list[dict]:
        path = self._path(pid)
        if path is not None and path.exists():
            return json.loads(path.read_text())
        return list(self._mem.get(pid, []))

    def add(self, pid: str, resource: dict) -> None:
        with self._lock:
            items = [r for r in self.get(pid) if r.get("id") != resource.get("id")] + [resource]
            path = self._path(pid)
            if path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(items))
            else:
                self._mem[pid] = items

    def clear(self, pid: str | None = None) -> None:
        with self._lock:
            pids = [pid] if pid else list(self._mem) + ([p.stem for p in self.dir.glob("*.json")] if self.dir else [])
            for p in pids:
                self._mem.pop(p, None)
                path = self._path(p)
                if path is not None:
                    path.unlink(missing_ok=True)


class LocalBundleStore:
    """Synthea transaction bundles on disk (``<patient-id>.json`` or ``.json.gz``)."""

    name = "local"

    def __init__(self, data_dir: str | Path | None = None, overlay_dir: str | Path | None = None):
        self.data_dir = Path(data_dir or os.getenv("CARELOOP_SYNTHEA_DIR") or DEFAULT_DATA_DIR)
        self.overlay = _Overlay(overlay_dir)
        self._files: dict[str, Path] | None = None
        self._cache: dict[str, dict[str, list[dict]]] = {}
        self._lock = threading.Lock()

    def _index(self) -> dict[str, Path]:
        if self._files is None:
            files: dict[str, Path] = {}
            for p in sorted(self.data_dir.glob("*.json*")):
                stem = p.name.split(".json")[0]
                if stem in ("manifest",) or stem.startswith("shared_"):
                    continue
                files[stem] = p
            self._files = files
        return self._files

    def patient_ids(self) -> list[str]:
        return list(self._index())

    def _load(self, patient_id: str) -> dict[str, list[dict]]:
        with self._lock:
            if patient_id in self._cache:
                return self._cache[patient_id]
            path = self._index().get(patient_id)
            if path is None:
                raise KeyError(f"unknown patient {patient_id!r} (local store {self.data_dir})")
            raw = gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes()
            bundle = json.loads(raw)
            by_type: dict[str, list[dict]] = defaultdict(list)
            for e in bundle.get("entry", []):
                r = e.get("resource") or {}
                by_type[r.get("resourceType", "?")].append(r)
            self._cache[patient_id] = dict(by_type)
            return self._cache[patient_id]

    def resources(self, patient_id: str) -> dict[str, list[dict]]:
        base = self._load(patient_id)
        extra = self.overlay.get(patient_id)
        if not extra:
            return base
        merged = {k: list(v) for k, v in base.items()}
        for r in extra:
            merged.setdefault(r["resourceType"], []).append(r)
        return merged

    def add_resource(self, patient_id: str, resource: dict) -> None:
        self._load(patient_id)  # validates the id
        self.overlay.add(patient_id, resource)

    def source_url(self, rtype: str, rid: str) -> str | None:
        return None


class RemoteFhirServer:
    """Any FHIR R4 REST server. Uses ``Patient/{id}/$everything`` (paged) to gather a record."""

    name = "remote"

    def __init__(self, base_url: str, http: HttpClient | None = None, page_size: int = 200, max_pages: int = 30,
                 patient_query: dict | None = None):
        self.base_url = base_url.rstrip("/")
        self._http = http
        self.page_size = page_size
        self.max_pages = max_pages
        self.patient_query = patient_query or {"_count": 50, "_sort": "-_lastUpdated"}
        self.overlay = _Overlay()

    @property
    def http(self) -> HttpClient:
        return self._http or default_client()

    def _headers(self) -> dict:
        return {"Accept": "application/fhir+json"}

    def _paged(self, url: str, params: dict | None) -> Iterable[dict]:
        pages = 0
        next_url: str | None = url
        while next_url and pages < self.max_pages:
            bundle = self.http.get_json(next_url, params if pages == 0 else None, headers=self._headers())
            pages += 1
            for e in bundle.get("entry", []) or []:
                if e.get("resource"):
                    yield e["resource"]
            next_url = next((link["url"] for link in bundle.get("link", []) if link.get("relation") == "next"), None)

    def patient_ids(self) -> list[str]:
        return [r["id"] for r in self._paged(f"{self.base_url}/Patient", self.patient_query)
                if r.get("resourceType") == "Patient"][: int(self.patient_query.get("_count", 50))]

    def resources(self, patient_id: str) -> dict[str, list[dict]]:
        by_type: dict[str, list[dict]] = defaultdict(list)
        for r in self._paged(f"{self.base_url}/Patient/{patient_id}/$everything", {"_count": self.page_size}):
            by_type[r.get("resourceType", "?")].append(r)
        for r in self.overlay.get(patient_id):
            by_type[r["resourceType"]].append(r)
        if not by_type.get("Patient"):
            raise KeyError(f"unknown patient {patient_id!r} on {self.base_url}")
        return dict(by_type)

    def add_resource(self, patient_id: str, resource: dict) -> None:
        # Never write simulated data to a shared server: keep it in a client-side overlay.
        self.overlay.add(patient_id, resource)

    def source_url(self, rtype: str, rid: str) -> str | None:
        return f"{self.base_url}/{rtype}/{rid}"


def backend_from_env() -> FhirBackend:
    base = os.getenv("FHIR_BASE_URL", "").strip()
    if base and base.lower() not in {"local", "bundles"}:
        return RemoteFhirServer(base)
    return LocalBundleStore()


# ----------------------------------------------------------------------------------------------------
# summary builder
# ----------------------------------------------------------------------------------------------------
class FhirClient:
    def __init__(self, backend: FhirBackend | None = None, as_of: date | None = None):
        self.backend = backend or backend_from_env()
        self.as_of = as_of

    # -- sources -----------------------------------------------------------------------------------
    def _src(self, rtype: str, rid: str, label: str | None = None) -> SourceRef:
        return SourceRef(kind="fhir", id=f"{rtype}/{rid}", url=self.backend.source_url(rtype, rid), label=label)

    def get_resource(self, patient_id: str, reference: str) -> dict | None:
        """Resolve 'Observation/<id>' (as found in a SourceRef) within the patient's record."""
        rtype, _, rid = reference.partition("/")
        for r in self.backend.resources(patient_id).get(rtype, []):
            if r.get("id") == rid:
                return r
        return None

    # -- patients ----------------------------------------------------------------------------------
    def list_patients(self) -> list[dict]:
        rows = []
        for pid in self.backend.patient_ids():
            res = self.backend.resources(pid)
            pat = res["Patient"][0]
            active_conditions = sorted({_display(c.get("code")) for c in res.get("Condition", [])
                                        if _status(c.get("clinicalStatus")) == "active"
                                        and "(disorder)" in _display(c.get("code"))})
            addr = (pat.get("address") or [{}])[0]
            rows.append({
                "patient_id": pid,
                "name_redacted": redact_name(pat),
                "age": compute_age(pat.get("birthDate"), self.as_of, pat.get("deceasedDateTime")),
                "sex": pat.get("gender"),
                "deceased": bool(pat.get("deceasedDateTime") or pat.get("deceasedBoolean")),
                "state": addr.get("state"),
                "city": addr.get("city"),
                "active_conditions": active_conditions,
                "active_med_count": len({_display(m.get("medicationCodeableConcept")) if m.get("medicationCodeableConcept")
                                         else (m.get("medicationReference") or {}).get("reference")
                                         for m in res.get("MedicationRequest", []) if m.get("status") == "active"}),
                "source": self._src("Patient", pid).model_dump(),
            })
        return rows

    # -- items -------------------------------------------------------------------------------------
    def _conditions(self, res: dict[str, list[dict]], include_social: bool) -> list[CodedItem]:
        latest: dict[tuple[str, str], dict] = {}
        for c in res.get("Condition", []):
            disp = _display(c.get("code"))
            if not include_social and _SOCIAL_RE.search(disp) and "(disorder)" not in disp:
                continue
            status = _status(c.get("clinicalStatus")) or "unknown"
            code = _coding(c.get("code")).get("code") or disp
            key = (code, status)
            if key not in latest or (_when(c) or "") > (_when(latest[key]) or ""):
                latest[key] = c
        active_codes = {k[0] for k in latest if k[1] == "active"}
        items = []
        for (code, status), c in latest.items():
            if status != "active" and code in active_codes:
                continue  # resolved earlier episode of a currently active problem
            cd = _coding(c.get("code"))
            items.append(CodedItem(code=cd.get("code"), system=cd.get("system"), display=_display(c.get("code")),
                                   status=status, onset=(c.get("onsetDateTime") or c.get("recordedDate") or "")[:10] or None,
                                   source=self._src("Condition", c["id"], _display(c.get("code")))))
        items.sort(key=lambda i: (i.status != "active", -(int((i.onset or "0000").replace("-", "")[:8] or 0))))
        return items

    def _medications(self, res: dict[str, list[dict]], include_inactive: bool) -> list[MedItem]:
        meds_by_id = {m["id"]: m for m in res.get("Medication", [])}
        latest: dict[str, tuple[dict, MedItem]] = {}
        for mr in res.get("MedicationRequest", []):
            status = mr.get("status", "unknown")
            if not include_inactive and status != "active":
                continue
            cc = mr.get("medicationCodeableConcept")
            if cc is None and mr.get("medicationReference"):
                med = meds_by_id.get(_ref_id(mr["medicationReference"].get("reference")) or "", {})
                cc = med.get("code")
            name = _display(cc)
            rx = _coding(cc, RXNORM_SYSTEM).get("code")
            di = (mr.get("dosageInstruction") or [{}])[0]
            as_needed = bool(di.get("asNeededBoolean"))
            freq = _freq_text(di.get("timing"), as_needed) or (di.get("text") if di.get("text") else None)
            item = MedItem(name=name, rxcui=rx, dose=_dose_text(mr, name), frequency=freq, status=status,
                           authored=(mr.get("authoredOn") or "")[:10] or None,
                           source=self._src("MedicationRequest", mr["id"], name))
            key = f"{rx or name}|{status}"
            if key not in latest or (item.authored or "") > (latest[key][1].authored or ""):
                latest[key] = (mr, item)
        items = [i for _, i in latest.values()]
        items.sort(key=lambda m: (m.status != "active", m.name.lower()))
        return items

    def _obs_items(self, o: dict) -> list[ObsItem]:
        """One ObsItem per value; panels (e.g. blood pressure) expand into their components."""
        out: list[ObsItem] = []
        when = _when(o)
        src = self._src("Observation", o["id"], _display(o.get("code")))

        def item(code_cc: dict, holder: dict) -> ObsItem | None:
            cd = _coding(code_cc, LOINC_SYSTEM) or _coding(code_cc)
            code = cd.get("code")
            if not code:
                return None
            disp = KEY_LOINC.get(code) or cd.get("display") or _display(code_cc)
            if "valueQuantity" in holder:
                q = holder["valueQuantity"]
                return ObsItem(code=code, display=disp, value=q.get("value"), unit=q.get("unit") or q.get("code"),
                               date=when, source=src)
            if "valueCodeableConcept" in holder:
                return ObsItem(code=code, display=disp, value=_display(holder["valueCodeableConcept"]), date=when,
                               source=src)
            for k in ("valueString", "valueInteger", "valueBoolean"):
                if k in holder:
                    return ObsItem(code=code, display=disp, value=holder[k], date=when, source=src)
            return None

        top = item(o.get("code", {}), o)
        if top:
            out.append(top)
        for comp in o.get("component", []) or []:
            ci = item(comp.get("code", {}), comp)
            if ci:
                out.append(ci)
        return out

    def _observations(self, res: dict[str, list[dict]], per_code: int | None, codes: Iterable[str] | None) -> list[ObsItem]:
        wanted = set(codes) if codes else None
        by_code: dict[str, list[ObsItem]] = defaultdict(list)
        for o in res.get("Observation", []):
            if o.get("status") in ("entered-in-error", "cancelled"):
                continue
            for it in self._obs_items(o):
                if wanted is None or it.code in wanted:
                    by_code[it.code].append(it)
        out: list[ObsItem] = []
        for items in by_code.values():
            items.sort(key=lambda i: i.date or "", reverse=True)
            out.extend(items[:per_code] if per_code else items)
        out.sort(key=lambda i: (i.date or "", i.code), reverse=True)
        return out

    def _allergies(self, res: dict[str, list[dict]]) -> list[CodedItem]:
        out = []
        for a in res.get("AllergyIntolerance", []):
            cd = _coding(a.get("code"))
            crit = a.get("criticality")
            disp = _display(a.get("code")) + (f" (criticality: {crit})" if crit else "")
            out.append(CodedItem(code=cd.get("code"), system=cd.get("system"), display=disp,
                                 status=_status(a.get("clinicalStatus")) or "active",
                                 onset=(a.get("recordedDate") or a.get("onsetDateTime") or "")[:10] or None,
                                 source=self._src("AllergyIntolerance", a["id"], _display(a.get("code")))))
        return out

    def _encounters(self, res: dict[str, list[dict]], limit: int) -> list[CodedItem]:
        encs = sorted(res.get("Encounter", []), key=lambda e: _when(e) or "", reverse=True)[:limit]
        out = []
        for e in encs:
            t = (e.get("type") or [{}])[0]
            cd = _coding(t)
            cls = (e.get("class") or {}).get("code")
            reason = (e.get("reasonCode") or [None])[0]
            disp = _display(t) + (f"; reason: {_display(reason)}" if reason else "")
            # CodedItem.status carries the encounter class (AMB/EMER/IMP/...), the useful signal for
            # post-discharge playbooks; Synthea encounters are always status=finished.
            out.append(CodedItem(code=cd.get("code"), system=cd.get("system"), display=disp,
                                 status=cls or e.get("status"), onset=_when(e),
                                 source=self._src("Encounter", e["id"], _display(t))))
        return out

    def _careplans(self, res: dict[str, list[dict]]) -> list[CodedItem]:
        out = []
        for cp in res.get("CarePlan", []):
            cats = [c for c in cp.get("category", []) if _coding(c).get("system") != "http://hl7.org/fhir/us/core/CodeSystem/careplan-category"]
            cat = cats[0] if cats else (cp.get("category") or [{}])[0]
            cd = _coding(cat)
            acts = [_display((a.get("detail") or {}).get("code")) for a in cp.get("activity", []) or []]
            acts = list(dict.fromkeys(a for a in acts if a and a != "unknown"))
            disp = _display(cat) + (f" — activities: {'; '.join(acts[:6])}" if acts else "")
            out.append(CodedItem(code=cd.get("code"), system=cd.get("system"), display=disp, status=cp.get("status"),
                                 onset=((cp.get("period") or {}).get("start") or "")[:10] or None,
                                 source=self._src("CarePlan", cp["id"], _display(cat))))
        out.sort(key=lambda i: (i.status != "active", i.onset or ""), reverse=False)
        return out

    # -- public ------------------------------------------------------------------------------------
    def patient_summary(self, patient_id: str, *, obs_per_code: int | None = 5, obs_codes: Iterable[str] | None = None,
                        include_inactive_meds: bool = False, include_social: bool = False,
                        encounter_limit: int = 15) -> PatientSummary:
        res = self.backend.resources(patient_id)
        pat = res["Patient"][0]
        return PatientSummary(
            patient_id=patient_id,
            name_redacted=redact_name(pat),
            age=compute_age(pat.get("birthDate"), self.as_of, pat.get("deceasedDateTime")),
            sex=pat.get("gender"),
            conditions=self._conditions(res, include_social),
            medications=self._medications(res, include_inactive_meds),
            observations=self._observations(res, obs_per_code, obs_codes),
            allergies=self._allergies(res),
            encounters=self._encounters(res, encounter_limit),
            careplans=self._careplans(res),
        )

    def observations(self, patient_id: str, codes: Iterable[str] | None = None) -> list[ObsItem]:
        """Full observation history (optionally filtered by LOINC), newest first."""
        return self._observations(self.backend.resources(patient_id), None, codes)

    def latest_egfr(self, patient_id: str) -> ObsItem | None:
        obs = [o for o in self.observations(patient_id, EGFR_CODES) if isinstance(o.value, (int, float))]
        return max(obs, key=lambda o: o.date or "", default=None)

    def new_observations(self, patient_id: str, since_iso: str | None) -> list[ObsItem]:
        """Observations effective strictly after ``since_iso`` (oldest first) — what the heartbeat polls.

        ``since_iso`` may be a date or datetime (naive values are read as UTC); ``None`` returns everything.
        """
        since = _iso(since_iso) if since_iso else None
        items = [o for o in self.observations(patient_id) if o.date and (since is None or _iso(o.date) > since)]
        items.sort(key=lambda o: (o.date or "", o.code))
        return items

    def latest_data_time(self, patient_id: str) -> str | None:
        res = self.backend.resources(patient_id)
        times = [_when(r) for t in ("Observation", "Encounter") for r in res.get(t, [])]
        return max((t for t in times if t), default=None)

    def simulate_new_lab(self, patient_id: str, code: str = "4548-4", *, value: float | None = None,
                         days_after_latest: int = 30, when: str | None = None) -> ObsItem:
        """Advance the demo clock: add a new result for ``code`` after the patient's latest data.

        Deterministic: the id is a UUIDv5 of (patient, code, sequence) and, when ``value`` is omitted, the
        new value is the previous value plus a hash-derived drift (about ±5%). Returns the new ObsItem.
        """
        res = self.backend.resources(patient_id)
        prior = [o for o in res.get("Observation", []) if _coding(o.get("code"), LOINC_SYSTEM).get("code") == code
                 and "valueQuantity" in o]
        if not prior:
            raise ValueError(f"patient {patient_id} has no prior Observation with LOINC {code} to extend")
        last = max(prior, key=lambda o: _when(o) or "")
        seq = sum(1 for o in prior if any(t.get("code") == "simulated" for t in (o.get("meta") or {}).get("tag", [])))
        if when is None:
            latest = self.latest_data_time(patient_id) or _when(last)
            when = (_iso(latest) + timedelta(days=days_after_latest)).replace(microsecond=0).isoformat()
        prev = float(last["valueQuantity"]["value"])
        if value is None:
            h = int(hashlib.sha256(f"{patient_id}:{code}:{seq}".encode()).hexdigest()[:8], 16)
            drift = ((h % 1001) / 1000.0 - 0.5) * 0.10  # -5% .. +5%
            value = round(prev * (1 + drift), 1)
        new_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"careloop:sim:{patient_id}:{code}:{seq}"))
        obs = json.loads(json.dumps(last))
        obs.update({
            "id": new_id,
            "meta": {**(obs.get("meta") or {}), "tag": [SIMULATED_TAG]},
            "effectiveDateTime": when,
            "issued": when,
            "valueQuantity": {**last["valueQuantity"], "value": value},
        })
        obs.pop("encounter", None)
        self.backend.add_resource(patient_id, obs)
        return self._obs_items(obs)[0]

    def reset_simulation(self, patient_id: str | None = None) -> None:
        overlay = getattr(self.backend, "overlay", None)
        if overlay is not None:
            overlay.clear(patient_id)


_default_fhir: FhirClient | None = None
_default_lock = threading.Lock()


def default_fhir() -> FhirClient:
    global _default_fhir
    with _default_lock:
        if _default_fhir is None:
            _default_fhir = FhirClient()
        return _default_fhir
