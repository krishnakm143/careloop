"""Deterministic safety layer: red flags, PHI redaction, scope guard and output guard."""
from careloop.safety.output_guard import GuardResult, cite, guard_output
from careloop.safety.phi import PHIRedactor, redact, register_names
from careloop.safety.redflags import RedFlagResult, check_observation, detect_red_flags
from careloop.safety.scope import PATIENT_HANDOFF, check_scope, detect_scope_request, enforce_patient_scope

__all__ = [
    "PATIENT_HANDOFF", "GuardResult", "PHIRedactor", "RedFlagResult", "check_observation", "check_scope", "cite",
    "detect_red_flags", "detect_scope_request", "enforce_patient_scope", "guard_output", "redact", "register_names",
]
