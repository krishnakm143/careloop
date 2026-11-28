---
name: weekly-care-summary
description: Monday-morning clinician summary of the past week - goal progress, new results, heartbeat alerts, open approvals and what the patient told us.
agent: documentation
schedule: "0 8 * * 1"
approval_required: false
audience: clinician
scope: patient
settings:
  lookback_days: 7
---
# Weekly care summary (for the clinician)

A concise, cited digest the clinician reads before the week starts. Clinician-facing, so it does not
need approval; it is still grounded and passes the output guard.

## Sections
1. **Goals**: each active goal with the latest value, trend and status change in the last
   {lookback_days} days, citing the Observation.
2. **New results**: observations from the last {lookback_days} days, abnormal ones first.
3. **Alerts**: heartbeat escalations and red-flag events from memory, with dates.
4. **Medications**: changes reported by the patient (memory corrections) versus the FHIR list.
5. **Open items**: pending approvals and overdue (blocked) goals.

## Rules
- Every number must come from FHIR, memory or goals and carry a citation; the output guard annotates
  anything it cannot verify.
- No recommendations without evidence; flag gaps (e.g. "no HbA1c in 6 months") as care gaps.
