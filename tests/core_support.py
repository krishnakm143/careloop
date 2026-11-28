"""Shared fakes for core-runtime tests (no network, no MCP)."""
from __future__ import annotations

from careloop.approvals import ApprovalService, InMemoryApprovalRepository
from careloop.audit import InMemoryAuditLog
from careloop.memory.store import create_store
from careloop.models import CodedItem, MedItem, ObsItem, PatientSummary, SourceRef


def obs(pid: str, oid: str, code: str, display: str, value, unit: str, date: str) -> ObsItem:
    return ObsItem(code=code, display=display, value=value, unit=unit, date=date,
                   source=SourceRef(kind="fhir", id=f"Observation/{oid}", label=f"{display} {value} {unit} {date}"))


def summary_a(pid: str = "pat-a") -> PatientSummary:
    return PatientSummary(
        patient_id=pid, name_redacted="[NAME]", age=67, sex="female",
        conditions=[
            CodedItem(code="44054006", display="Diabetes mellitus type 2", status="active",
                      source=SourceRef(kind="fhir", id="Condition/c-dm")),
            CodedItem(code="59621000", display="Essential hypertension", status="active",
                      source=SourceRef(kind="fhir", id="Condition/c-htn")),
        ],
        medications=[
            MedItem(name="Lisinopril 10 MG Oral Tablet", rxcui="314076", dose="10 mg", frequency="daily",
                    source=SourceRef(kind="fhir", id="MedicationRequest/m-lis")),
            MedItem(name="Metformin 500 MG Oral Tablet", rxcui="861007", dose="500 mg", frequency="twice daily",
                    source=SourceRef(kind="fhir", id="MedicationRequest/m-met")),
        ],
        observations=[
            obs(pid, "o-a1c-1", "4548-4", "Hemoglobin A1c", 7.8, "%", "2026-05-02"),
            obs(pid, "o-a1c-2", "4548-4", "Hemoglobin A1c", 7.2, "%", "2026-08-02"),
            obs(pid, "o-sbp-1", "8480-6", "Systolic blood pressure", 138, "mm[Hg]", "2026-10-01"),
        ],
    )


def summary_b(pid: str = "pat-b") -> PatientSummary:
    return PatientSummary(
        patient_id=pid, name_redacted="[NAME]", age=34, sex="male",
        conditions=[CodedItem(code="195967001", display="Asthma", status="active", source=SourceRef(kind="fhir", id="Condition/c-asthma"))],
        medications=[MedItem(name="Albuterol 0.09 MG/ACTUAT Inhaler", source=SourceRef(kind="fhir", id="MedicationRequest/m-alb"))],
    )


class FakeClinicalTools:
    """Implements careloop.interfaces.ClinicalTools over in-memory summaries and an observation feed."""

    def __init__(self, summaries: dict[str, PatientSummary] | None = None):
        self.summaries = {"pat-a": summary_a(), "pat-b": summary_b()} if summaries is None else summaries
        self.feed: dict[str, list[ObsItem]] = {pid: [] for pid in self.summaries}
        self.calls: list[tuple] = []

    def patient_summary(self, patient_id: str) -> PatientSummary:
        self.calls.append(("patient_summary", patient_id))
        if patient_id not in self.summaries:
            raise KeyError(patient_id)
        return self.summaries[patient_id]

    def list_patients(self) -> list[dict]:
        return [{"patient_id": pid, "name": f"Test Patient {i}", "age": s.age} for i, (pid, s) in enumerate(self.summaries.items())]

    def new_observations(self, patient_id: str, since_iso: str | None) -> list[ObsItem]:
        self.calls.append(("new_observations", patient_id, since_iso))
        items = self.feed.get(patient_id, [])
        return [o for o in items if since_iso is None or (o.date or "") >= since_iso[:10]]

    def push(self, patient_id: str, *items: ObsItem) -> None:
        self.feed.setdefault(patient_id, []).extend(items)


def memory_components():
    handle = create_store()
    audit = InMemoryAuditLog()
    approvals = ApprovalService(InMemoryApprovalRepository(), audit, store=handle.store)
    return handle, audit, approvals
