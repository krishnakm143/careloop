---
name: medication-adherence-checkin
description: Twice-weekly adherence check-in on active medications; surfaces missed doses, side effects and refill problems to the care team.
agent: care_coordinator
schedule: "0 19 * * 1,4"
approval_required: true
audience: patient
scope: patient
settings:
  focus_medications: []
  include_side_effect_question: true
---
# Medication adherence check-in

Runs Monday and Thursday at 19:00 (patient timezone configured on the worker).

## Each run
1. List the patient's active medications from FHIR (or only `focus_medications` when set), each with
   its citation, and ask whether any doses were missed since the last check-in.
2. Ask about refills (running out, cost, pharmacy problems).
3. If `include_side_effect_question` is true, ask about new side effects in an open question.
4. Record what the patient says in memory (preferences such as "I take it with dinner", corrections
   such as "I stopped the statin"). Corrections supersede older facts at the nightly consolidation.

## Rules
- Never tell the patient to start, stop, skip or change a dose; the scope guard blocks it and the
  question is handed to the care team instead.
- A patient saying they stopped a medication is a finding for the clinician (`warn`), with the
  original MedicationRequest cited.
- Draft only; clinician approval is required before anything is sent.
