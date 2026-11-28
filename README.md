# CareLoop

A self-hostable, persistent healthcare agent platform on LangGraph, Postgres + pgvector and MCP.

> **Status: work in progress.** The core runtime and clinical data layer exist; the domain agents, UI, combined evals,
> Docker and CI do not yet. Decision support for clinicians only, **not a medical device**. All patients are synthetic
> (Synthea).

## Built
- Supervisor graph: safety gate, context loader, router, agent registry, approval interrupt, output guard, memory write-back
- Deterministic red-flag emergency detection, PHI redaction, scope and citation guards
- Per-patient memory with nightly consolidation, goals with a heartbeat, markdown playbooks with a scheduler
- Resumable approvals and a hash-chained audit log
- Clinical data layer (FHIR, RxNorm, openFDA, PubMed, ClinicalTrials.gov) with record/replay fixtures and an MCP server
- FastAPI app and CLI

## Not built yet
- Five domain agents (medication safety, evidence, trial scout, care coordinator, documentation)
- Clinician console and patient chat pages, combined evals, docker-compose, CI

## Run
```bash
pip install -e ".[dev]"
LLM_OFFLINE=1 pytest -q    # 241 pass; 33 skip without Postgres (DATABASE_URL) or live API access (CARELOOP_LIVE=1)
```
Set `GROQ_API_KEY` or `ANTHROPIC_API_KEY` for the LLM steps. Design: [docs/design.md](docs/design.md). Notes: [NOTES.md](NOTES.md).
