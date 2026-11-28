---
name: post-discharge-followup
description: Daily check-in for the first 7 days after a hospital discharge, with red-flag screening and medication reconciliation prompts.
agent: care_coordinator
schedule: "0 10 * * *"
approval_required: true
audience: patient
scope: patient
active_for_days: 7
settings:
  discharge_reason: "your recent hospital stay"
  checkin_hour: 10
  weigh_daily: false
---
# Post-discharge follow-up (7 days)

Readmissions cluster in the first week after discharge. This playbook checks in with the patient once
a day for 7 days after adoption (the adoption expires automatically on day 8).

## Each run
1. Greet the patient and ask how they are feeling since {discharge_reason}.
2. Ask the fixed red-flag screen in plain language: new or worse shortness of breath, chest pain,
   fever, confusion, bleeding, swelling of one leg, wound redness or discharge. Any answer is routed
   through the supervisor's deterministic safety gate first; an emergent answer escalates with the
   fixed message and alerts the care team. The agent never judges urgency itself.
3. Confirm the patient has picked up every medication on the discharge list and knows how to take it,
   quoting the list from the FHIR MedicationRequests with citations. Do not suggest dose changes.
4. If `weigh_daily` is true (heart failure), ask for today's weight; a gain of about 1.5 kg (3 lb)
   since yesterday is an urgent red flag handled by the safety gate.
5. Remind the patient of the follow-up appointment if one is on record.

## Rules
- Draft only. Every message goes to the clinician approval queue (`approval_required: true`).
- Cite FHIR resources for every medication, appointment or result mentioned.
- Stay quiet after day 7; a clinician can re-adopt the playbook to extend it.
