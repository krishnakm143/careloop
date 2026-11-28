---
name: goals
description: How care-plan goals are created, evaluated by the hourly heartbeat, and when the heartbeat speaks up.
agent: null
approval_required: true
audience: clinician
scope: global
---
# Goals and heartbeat rules

Implemented in `careloop.goals.goals` and `careloop.goals.heartbeat`.

## Goals
- A goal is either measurable (LOINC `metric_code`, comparator `lt|le|gt|ge|eq`, `target`) or
  qualitative (title and optional due date only).
- Goals come from the clinician, or are proposed from active conditions / CarePlans with conservative
  defaults (HbA1c < 7.0%, systolic BP < 130 mmHg, LDL < 100 mg/dL, BMI < 30) that a clinician confirms.
- Status machine: `active -> met` when the latest value satisfies the target; `met -> active` on
  regression; `active -> blocked` when the due date passes unmet; `dropped` goals are never evaluated.
- Each Observation is folded into a goal's history once (keyed by FHIR id), so evaluation is idempotent.

## Heartbeat (hourly, exactly one schedule per patient)
1. Fetch observations since the last run; ignore ones already seen.
2. **Escalate** if any new value crosses a deterministic critical-value threshold (e.g. potassium
   >= 6.0, SpO2 < 88%, glucose < 54 mg/dL). The clinician is alerted; nothing goes to the patient.
3. **Nudge** if a goal changed status or a new reading shows progress. The patient message is a
   fixed template with citations and still goes to the approval queue.
4. **Quiet** otherwise. Silence is the default: no message when nothing changed.
5. Heartbeats are phase-shifted per patient (deterministic offset within the hour) so a large panel
   does not hit the FHIR server at the same minute.
