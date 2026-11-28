# CareLoop: design

**One line:** an open, self-hostable, *persistent* multi-agent healthcare platform. Domain agents
(care coordination, medication safety, clinical evidence, trial scouting, clinical documentation)
work over a patient's real FHIR record, remember each patient across weeks, advance care-plan goals
in the background, and never take a clinical action without a clinician's approval.

Inspired by the always-on agent pattern (per-user memory, nightly consolidation, goal heartbeat,
playbooks as skills, background subagents, approvals) but open: LangGraph + Postgres + pgvector + MCP,
with no paid platform dependency.

Python package: `careloop` (src layout). Python 3.11+. Repo dir: `/home/user/ai-portfolio/careloop`.

## Principles (non-negotiable)
1. **Clinician in the loop.** Any output that would reach a patient with clinical content, any
   medication change suggestion, any prior-auth/letter, goes through a LangGraph `interrupt()` and the
   clinician approval queue. Agents *propose*; clinicians *dispose*.
2. **Grounded.** Every clinical claim cites a source: a FHIR resource id, an openFDA label section,
   a PubMed PMID or an NCT id. An output guard rejects uncited claims.
3. **Red flags are deterministic.** Emergency symptoms (chest pain, stroke signs, suicidal ideation,
   anaphylaxis, etc.) are caught by rules *before* any LLM and escalate immediately with a fixed safe
   message. LLMs never decide whether something is an emergency.
4. **Per-patient isolation.** Memory, goals, schedules and threads are namespaced by `patient_id`.
   Tests prove patient A's memory can never appear in patient B's context.
5. **PHI hygiene.** Logs and traces pass through a redactor (names, MRNs, phone, email, dates of
   birth, addresses). Audit log records who/what/when for every tool call and approval.
6. **Offline-first, real-data-ready.** Every external call (LLM, FHIR, RxNorm, openFDA, PubMed,
   ClinicalTrials.gov) has (a) a live client and (b) recorded fixtures/cassettes under
   `tests/fixtures/` captured from the REAL APIs, so tests and CI run offline and deterministically.
   LLM steps use Claude (`claude-opus-5-5`, anthropic SDK) when `ANTHROPIC_API_KEY` is set and a
   deterministic heuristic fallback otherwise (reuse the `llm.py` pattern from
   `/home/user/ai-portfolio/clinical-trial-matcher/src/trialmatch/llm.py`).
7. **Not a medical device.** README + UI disclaimers; decision support for clinicians only.

## Architecture
```
channels (FastAPI REST+SSE, clinician console, patient chat, optional Slack/Telegram adapters)
        │
   Supervisor graph (LangGraph StateGraph, Postgres checkpointer, thread = patient+conversation)
   ├─ safety_gate (red flags → escalate; scope guard; PHI redaction)
   ├─ context_loader (FHIR summary + patient memory + active goals)
   ├─ router → domain agent subgraphs:
   │    care_coordinator · med_safety · evidence · trial_scout · documentation
   ├─ approval (interrupt → clinician queue → resume)
   ├─ output_guard (citations required, no diagnosis language to patients)
   └─ memory_writeback (append dated notes to patient buffer)
Background:
   heartbeat (hourly per active patient): new FHIR data? goal progress? due follow-ups? → nudges/escalations (quiet otherwise)
   consolidation ("dreaming", nightly): buffer → long-term memory, dedupe, resolve corrections
   playbooks (skills/*.md with schedules): post-discharge 7-day follow-up, medication adherence check-in,
             weekly care summary for clinician, trial watch
   background subagents: researcher (PubMed deep dive) + reviewer (citation check), run async, report back
Tools exposed as an MCP server (`careloop.mcp_server`, stdio + streamable HTTP) and consumed by the agents
through an MCP client adapter (with an in-process fallback for tests):
   fhir.* (patient summary, conditions, meds, observations, encounters, care plans)
   rxnorm.* (normalize drug names → RxCUI, ingredients, drug classes)
   openfda.* (label sections: boxed warning, contraindications, drug_interactions, renal dosing text)
   pubmed.* (esearch/efetch abstracts with PMIDs)
   trials.* (ClinicalTrials.gov v2 search + eligibility text)
Storage: Postgres (checkpoints via langgraph-checkpoint-postgres, LangGraph PostgresStore with pgvector
   for patient memory, tables for goals/approvals/audit/schedules). Fallback: SQLite/in-memory when
   DATABASE_URL is unset (tests).
```

## Package layout (module ownership)
```
src/careloop/
  config.py            settings from env (DATABASE_URL, FHIR_BASE_URL, ANTHROPIC_API_KEY, ...)
  llm.py               copied pattern (structured outputs + fallback)
  models.py            shared Pydantic models (see "Contracts")
  safety/              redflags.py, phi.py (redactor), scope.py, output_guard.py
  clinical/            fhir.py, rxnorm.py, openfda.py, pubmed.py, trials.py, http.py (cache+retry), fixtures.py
  mcp_server.py        FastMCP server exposing clinical tools
  mcp_client.py        adapter: agents call tools through MCP or in-process
  memory/              store.py (PostgresStore/pgvector or in-memory), buffer.py, consolidation.py
  goals/               goals.py (CRUD + progress evaluation from FHIR observations), heartbeat.py
  playbooks/           loader.py (parses skills/*/SKILL.md frontmatter), scheduler.py (APScheduler, per-patient)
  agents/              supervisor.py, care_coordinator.py, med_safety.py, evidence.py, trial_scout.py,
                       documentation.py, subagents.py (researcher/reviewer async)
  approvals.py         queue + resume of interrupted threads
  audit.py             append-only audit log (hash-chained)
  api.py               FastAPI app; static console under /console, patient chat under /chat
  cli.py               careloop serve | worker | seed | chat | evaluate | mcp
  evaluate.py          eval suites (see Evals)
skills/<name>/SKILL.md  playbooks + agent skills (markdown, frontmatter: name, description, schedule, agent)
data/synthea/          small set of Synthea FHIR R4 bundles (real Synthea output, synthetic patients)
docker-compose.yml     api, worker, postgres+pgvector (pgvector/pgvector:pg16), optional hapi-fhir loaded with bundles
```

## Contracts (shared Pydantic models in `models.py`)
- `PatientSummary{patient_id, name_redacted, age, sex, conditions[CodedItem], medications[MedItem], observations[ObsItem], allergies[], encounters[], careplans[]}`
  where every item carries `source: SourceRef{kind: fhir|openfda|pubmed|trial|rxnorm, id, url?}`.
- `MedItem{name, rxcui?, dose?, frequency?, status, source}`; `ObsItem{code, display, value, unit, date, source}`
- `Finding{severity: info|warn|high|critical, title, detail, evidence: list[SourceRef], recommendation}`
- `Goal{id, patient_id, title, metric_code, target, comparator, due, status: active|met|blocked|dropped, history[]}`
- `ApprovalRequest{id, patient_id, thread_id, agent, kind: patient_message|med_change|letter|order, draft, findings, created_at, status, decided_by?, decision_note?}`
- `AgentResult{agent, answer, findings, citations, needs_approval: bool, trace: list[NodeTiming]}`
- `MemoryNote{patient_id, text, kind: preference|fact|correction|event, source, created_at}`

## Domain agents (each a compiled LangGraph subgraph with its own tests)
1. **care_coordinator**: patient-facing conversations; symptom check with red-flag gate; reminders;
   explains the care plan in plain language (approved templates); drafts patient messages → approval.
2. **med_safety**: medication reconciliation from FHIR MedicationRequest/Statement; RxNorm normalization;
   interaction + contraindication screening (openFDA label sections + curated high-severity pair table
   with sources); duplicate therapy (same ingredient/class); renal dose flags using latest eGFR
   Observation; Beers-criteria-style flags for age >= 65 (curated subset). Output: ranked `Finding`s with evidence.
3. **evidence**: clinician question → PubMed search strategy → fetch abstracts → synthesize with PMID
   citations → reviewer subagent verifies each claim is supported by a cited abstract.
4. **trial_scout**: ClinicalTrials.gov v2 query from patient conditions/location → pre-screen eligibility
   against FHIR facts (structured checks + LLM with fallback) → ranked with per-criterion evidence.
5. **documentation**: drafts SOAP visit summary / referral / prior-authorization letter grounded in FHIR
   + evidence citations → always approval.
Supervisor routes by intent (LLM router with keyword fallback) and can run multiple agents in parallel
(e.g. "pre-visit brief" = med_safety + trial_scout + care gaps in parallel, then merge).

## Persistence & background behaviour
- Thread ids `patient:{id}:{channel}`; Postgres checkpointer so a conversation resumes after restart.
- Memory: `PostgresStore` with pgvector index (embeddings: local hashing/TF-IDF embedder by default so no
  key is needed; optional Voyage/OpenAI-compatible embedder via env). Namespaces `("patient", id, kind)`.
- Buffer → nightly consolidation: dedupe near-duplicates (cosine), apply corrections ("actually I stopped
  lisinopril" supersedes older fact), keep provenance, never delete source notes silently (soft delete + audit).
- Goals: created from FHIR CarePlan goals or by clinician; heartbeat evaluates progress from new Observations
  (e.g. HbA1c, BP, weight), stays quiet unless progress/blocker/overdue; never more than one heartbeat
  schedule per patient (idempotent ensure).
- Playbooks: `skills/*/SKILL.md` with frontmatter `schedule:` (cron) adopted per patient; adoption stored with
  per-patient settings; scheduler worker (`careloop worker`) runs them.

## API (FastAPI)
`/health`, `/patients`, `/patients/{id}/summary`, `/patients/{id}/chat` (SSE), `/patients/{id}/brief`
(pre-visit brief, parallel agents), `/patients/{id}/goals`, `/patients/{id}/memory`, `/approvals`
(GET queue, POST /approvals/{id}/decision → resumes graph), `/agents/graph` (mermaid of supervisor),
`/audit`, `/playbooks`, `/metrics`. Auth: simple bearer roles (clinician, patient, admin) via env tokens.

## UI
- `/console`: clinician console: patient list, timeline, pre-visit brief, findings with evidence chips
  linking to source, approval queue with edit-and-approve, agent trace waterfall. Distinctive, clinical,
  accessible design; light/dark.
- `/chat/{patient}`: patient chat (mobile-first), clearly labelled AI assistant, escalation banner on red flags.

## Evals (`python -m careloop.evaluate`, numbers go in README)
- **Red-flag triage**: >= 60 labelled patient messages (emergent / urgent / routine, incl. tricky negations
  like "no chest pain"). Report recall on emergent (must be 1.0), precision, confusion matrix.
- **Medication safety**: >= 40 labelled med-list cases built from real drug pairs with documented
  interactions (cite sources) + negatives. Report precision/recall by severity.
- **Evidence faithfulness**: fraction of synthesized claims supported by a cited abstract (reviewer agreement).
- **Memory isolation & consolidation**: cross-patient leakage = 0; correction handling accuracy.
- **Approval coverage**: 100% of patient-facing clinical messages and letters went through approval.
- **Latency/cost**: p50/p95 per agent (offline), token estimates (online).
Be honest in README about which numbers come from author-written sets.

## Quality bar
pytest (>= 60 tests, offline, Postgres-backed integration tests marked and run when DATABASE_URL set), ruff
clean, GitHub Actions CI with a Postgres+pgvector service container running integration tests,
Dockerfile (non-root) + docker-compose, Makefile, .env.example, MIT LICENSE ("Copyright (c) 2026 Udit Mishra"),
README that sells it (architecture mermaid, screenshots of console, eval table, safety section, quickstart).
GitHub owner in URLs: `krishnakm143`. No email/phone numbers in files. No real patient data: Synthea only.
