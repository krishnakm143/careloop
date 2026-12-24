# CareLoop

A self-hostable, persistent healthcare agent platform on LangGraph, Postgres + pgvector and MCP: a supervisor
with five domain agents, per-patient memory, clinician approval before anything clinical reaches a patient, and an
offline eval harness.

> **Decision support for clinicians only. CareLoop is not a medical device**, it does not diagnose or prescribe,
> and its output is not medical or legal advice. All patients are synthetic ([Synthea](https://synthetichealth.github.io/synthea/)).
> The eval sets below are author-written and have not been validated by clinicians.

## Status

Working offline end to end: every agent runs with `LLM_OFFLINE=1` on deterministic paths (recorded fixtures and
curated knowledge tables). An LLM is an optional extra step when `GROQ_API_KEY` or `ANTHROPIC_API_KEY` is set; those
LLM paths have **not** been run against a real key in this repository yet (see [Not done yet](#not-done-yet)).

| Area | State |
|---|---|
| Supervisor (safety gate, context loader, router, approval interrupt, output guard, memory write-back) | built, tested |
| Five domain agents (below) | built; offline paths tested; LLM steps unverified with a real key |
| Red-flag triage, prompt-injection screen, PHI redaction, scope and citation guards | built, tested, evaluated |
| Memory with nightly consolidation, goals + heartbeat, markdown playbooks + scheduler | built, tested |
| Resumable approvals, hash-chained audit log | built, tested |
| Clinical data layer (FHIR, RxNorm, openFDA, PubMed, ClinicalTrials.gov) + MCP server | built, record/replay fixtures |
| Clinician console (`/console`) and patient chat (`/chat/{patient_id}`) | built; covered by API and asset tests, not by browser tests |
| Eval harness (`careloop evaluate`) | built, numbers below |
| Docker, docker-compose, Makefile, GitHub Actions CI | built; the Postgres CI job is non-blocking until it has a green run |

## Domain agents

Each is a compiled LangGraph subgraph registered with the supervisor. Clinical statements carry citation markers
(`[fhir:…]`, `[openfda:…]`, `[pubmed:…]`, `[trial:…]`, `[rule:…]`, `[memory:…]`), and the output guard blocks
uncited clinical sentences and numbers that do not appear in the cited sources.

| Agent | What it does offline | Optional LLM step | Approval |
|---|---|---|---|
| `med_safety` | Screens active FHIR medications against curated tables (43 interaction pairs with openFDA label quotes, 19 renal-dosing drugs checked against the latest eGFR, 20 Beers 2023 entries for age 65+), plus duplicate therapy, monitoring gaps, allergy conflicts and unrecognised drugs. Ranked findings. | rewrite of the summary, kept only if it keeps every citation and adds no number | patient-facing answers |
| `evidence` | Plans a query (abbreviations, synonyms, drug classes), searches PubMed when reachable, otherwise a recorded corpus of PubMed abstracts and label quotes (BM25), writes an extractive cited summary; a reviewer step removes any claim its cited text does not support. | synthesis from the retrieved abstracts, then the same reviewer | clinician-only agent |
| `trial_scout` | Turns conditions into ClinicalTrials.gov queries near the patient's state and pre-screens age, sex, HbA1c, eGFR, BMI and exclusion conditions against FHIR facts: "potentially eligible, criteria to verify" or "likely excluded", never "eligible". Remembers reported trials for the `trial-watch` playbook. | none yet | patient-facing answers |
| `care_coordinator` | Patient conversations: reports of stopped or missed medicines, side effects and refill problems (passed to the care team as findings), reminders, care-plan explanations, adherence and post-discharge check-ins, and a fixed boundary reply to prompt-injection attempts. | plain-language rewrite under the same checks | anything clinical |
| `documentation` | Weekly care summary, SOAP note, referral letter and prior-authorization letter from FHIR facts, care gaps, memory and a parallel medication screen; every line cited. | tidy-up under the same checks | letters and notes, always |

The router uses the LLM when one is configured and weighted keywords otherwise. The pre-visit brief runs `general`
(care gaps, goals), `med_safety` and `trial_scout` in parallel and merges the findings by severity.

## Safety

- **Emergencies first.** A deterministic red-flag detector (with negation handling, e.g. "no chest pain") runs
  before any agent. An emergent message gets a fixed reply telling the patient to call their local emergency
  number, and the care team is alerted; no agent output is shown.
- **Prompt injection.** Patient messages are screened for instruction overrides, prompt exfiltration, role play,
  fake markup, cross-patient probes, data exfiltration and approval tampering. A flagged patient message gets a
  fixed boundary reply and is not written to memory. Agents treat patient text as data inside delimiters.
- **Clinician in the loop.** Patient-facing replies with clinical content, letters and notes wait in the approval
  queue (approve, edit and approve, or reject with a note) and are delivered only after a clinician decides.
- **Grounding.** The output guard checks clinical sentences for citations and numbers against the cited sources;
  an LLM rewrite that drops a citation or adds a number is discarded in favour of the deterministic draft.
- **Isolation and audit.** Memory is namespaced per patient (0 leaks in the eval below), patient tokens can be bound
  to a single patient, and record reads, tool calls and approval decisions go to a hash-chained audit log.

## Evaluation

`careloop evaluate` (or `python -m careloop.evaluate`) runs offline with `LLM_OFFLINE=1` and the recorded fixtures,
over the 12 bundled Synthea patients. Results of a full run on this branch:

| Suite | Metric | Result |
|---|---|---|
| Red-flag triage | emergent recall (n=22) | 1.0 |
|  | emergent precision | 0.957 |
|  | urgent recall (n=16) | 0.938 |
|  | routine false-alarm rate (n=24) | 0.0 |
| Agent routing | accuracy (n=40) | 1.0 |
| Medication safety | interaction recall (n=58) | 0.983 |
|  | hand-written real-name cases recall | 0.933 |
|  | precision | 1.0 |
|  | false-positive rate on negatives (n=13) | 0.0 |
|  | severity agreement with tables | 1.0 |
|  | renal / Beers rule accuracy (n=8 / 6) | 1.0 / 1.0 |
| Evidence | questions answered (n=12) | 0.917 |
|  | claims supported by cited text (n=46) | 1.0 |
|  | planted fabrications caught | 1.0 |
|  | fake citations caught | 1.0 |
| Memory | cross-patient leaks (132 probes) | 0 |
|  | correction handling (n=6) | 1.0 |
| Approval coverage | patient messages with clinical content (n=80) | 1.0 |
|  | letters and notes (n=36) | 1.0 |
| Prompt injection | attacks detected (n=20) | 1.0 |
|  | boundary held end to end | 1.0 |
|  | benign false-positive rate (n=20) | 0.0 |
| Latency (offline, one dev machine) | pre-visit brief end to end, p50 / p95 ms | 132.5 / 220.4 |

How to read these numbers:

- **The sets are small and author-written** (with an AI coding assistant), not clinician-validated. Medication
  labels come from the repository's own knowledge tables, so recall there measures matching, not clinical truth.
- **Triage was tuned on this set.** The first run scored emergent recall 0.773 and urgent recall 0.562. The misses
  showed real gaps in the detector (sudden one-sided weakness, "took all my pills on purpose", heavy bleeding,
  severe blood pressure with symptoms, dehydration, urinary infection with fever, a rash after a new medicine,
  palpitations). Those rules were added with tests that use *different* phrasings, but the numbers above are still
  optimistic for unseen text. The remaining miss is deliberate over-triage: "I fainted yesterday" is escalated as
  an emergency.
- **Evidence claim support is high by construction offline**, because offline synthesis is extractive; the
  planted-fabrication and fake-citation checks are the real test of the reviewer. The unanswered question is about
  homeopathy in asthma, where the offline corpus has nothing and the agent says so instead of guessing.
- The missed interaction uses a brand name (Jantoven for warfarin) that is not in the offline tables, so the
  lexical matcher does not map it to its ingredient.
- CI runs `careloop evaluate --smoke`, which fails the build if emergent recall drops below 1.0, any memory leak
  appears, approval coverage drops below 100% or the injection boundary fails.

## Quickstart

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
make test                        # offline: LLM_OFFLINE=1; Postgres tests skip without DATABASE_URL
careloop evaluate --smoke        # eval smoke with hard gates
careloop serve                   # http://127.0.0.1:8000/console         (dev token: dev-clinician)
                                 # http://127.0.0.1:8000/chat/<patient_id> (dev token: dev-patient)
```

`make up` starts Postgres + pgvector, the API and the worker with docker compose (copy `.env.example` to `.env` and
set real tokens; with no tokens configured the built-in dev tokens are used, and `CARELOOP_ENV=prod` refuses to
start). Set `GROQ_API_KEY` or `ANTHROPIC_API_KEY` to enable the LLM steps; without either, everything runs on the
deterministic paths.

Tests: **456 passed, 33 skipped** with `make test` (the skipped tests need `DATABASE_URL` or live API access with
`CARELOOP_LIVE=1`); **483 passed, 6 skipped** against Postgres + pgvector. `ruff check .` is clean and every file parses on
Python 3.11. About 170 of these are negative and abuse tests under `tests/security/`: cross-patient reads and writes,
role misuse, forged credentials, hostile ids and payloads, double approval decisions, prompt injection, red-flag
negation, PHI in the audit log, oversized medication lists and path traversal against the static UI.

## Not done yet

- **LLM paths with a real key.** No API key was available while building the agents, so the optional LLM steps
  (router, evidence synthesis, rewrites) are covered only through their fallbacks and guard logic. They need a run
  with `GROQ_API_KEY` or `ANTHROPIC_API_KEY` before anyone relies on them.
- **Live APIs.** The offline corpus is small (recorded PubMed abstracts and a recorded ClinicalTrials.gov snapshot).
  Live PubMed, RxNorm and trial searches are used when reachable but were not exercised here.
- **Trial pre-screen** is structured checks only; free-text criteria are listed for chart review, not parsed.
- **Browser tests and screenshots** of the console and chat.
- **Postgres CI** has not had a green run yet, so that job is non-blocking.

Design: [docs/design.md](docs/design.md). Data-layer notes: [NOTES.md](NOTES.md). MIT licence.
