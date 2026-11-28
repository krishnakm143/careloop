---
name: trial-watch
description: Weekly ClinicalTrials.gov scan for newly recruiting trials matching the patient's active conditions, pre-screened against FHIR facts.
agent: trial_scout
schedule: "0 6 * * 0"
approval_required: false
audience: clinician
scope: patient
settings:
  max_distance_km: 100
  location: null
  only_new: true
---
# Trial watch

Every Sunday at 06:00, look for recruiting interventional trials that match the patient's active
conditions (and `location` within `max_distance_km` when set).

## Each run
1. Build ClinicalTrials.gov v2 queries from active FHIR Conditions.
2. Pre-screen eligibility criteria against FHIR facts (age, sex, labs, medications, conditions);
   every criterion verdict cites the FHIR resource or the trial's NCT id.
3. When `only_new` is true, report only trials not reported in earlier runs (kept in memory).
4. Stay quiet when nothing new matches.

## Rules
- Clinician-facing digest; the clinician decides whether to discuss a trial with the patient (any
  patient message about a trial goes through approval).
- Never state that a patient is eligible: only "potentially eligible, criteria to verify".
