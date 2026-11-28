---
name: memory-consolidation
description: Nightly "dreaming" pass that turns each patient's short-term memory buffer into deduplicated, provenance-tracked long-term facts.
agent: null
schedule: "0 2 * * *"
approval_required: false
audience: clinician
scope: global
---
# Memory consolidation rules

Runs nightly at 02:00 in the worker timezone (`CARELOOP_CONSOLIDATION_CRON`, `CARELOOP_TZ`,
default Asia/Kolkata) for every patient that has a memory buffer. Implemented in
`careloop.memory.consolidation`.

## What gets remembered
Only what the patient said about themselves (preferences, facts, corrections, events) and safety
events. Model output is never written to memory, so the assistant cannot reinforce its own mistakes.

## Rules, applied to buffer notes in chronological order
1. **Corrections supersede.** "Actually I stopped lisinopril" marks every active fact about the same
   subject as `superseded` (pointing at the new fact) instead of deleting it.
2. **Updates supersede.** The same statement with different numbers ("10 mg" then "20 mg") keeps the
   newest value; the older fact is superseded.
3. **Duplicates merge.** Near-identical statements with the same numbers are merged into one fact
   with a mention count and the list of source notes.
4. **Otherwise** a new long-term fact is created.

## Guarantees
- Provenance: every fact lists the buffer notes it came from and a history of what happened to it.
- Nothing is hard-deleted. "Forget this" is a soft delete with an audit entry and a reason.
- Idempotent: fact ids derive from note ids and processed notes are flagged, so a re-run or a crash
  mid-run never duplicates or loses facts.
- Isolation: every read and write is scoped to `("patient", <id>, ...)`; tests prove zero leakage.
