"""PHI redaction for logs, traces and audit details."""
import logging

from careloop.safety.phi import PHIRedactingFilter, PHIRedactor


def test_redacts_identifiers():
    r = PHIRedactor(["Jacinto644 Kris249"])
    text = ("Jacinto Kris (MRN: 00123456) DOB: 1956-03-02 lives at 42 Baker Street, Apt 4B. "
            "Call (617) 555-0142 or +91 98765 43210, mail j.kris@example.org. SSN 123-45-6789.")
    out = r.redact(text)
    for leaked in ["Jacinto", "Kris", "00123456", "1956", "Baker", "555-0142", "98765", "example.org", "6789"]:
        assert leaked not in out, leaked
    assert "[NAME]" in out and "[MRN]" in out and "[DOB]" in out and "[ADDRESS]" in out
    assert "[PHONE]" in out and "[EMAIL]" in out


def test_synthea_numeric_suffix_names():
    r = PHIRedactor(["Jacinto644 Kris249"])
    assert r.redact("Jacinto644 said hi") == "[NAME] said hi"
    assert r.redact("jacinto called") == "[NAME] called"


def test_dates_keep_year_and_clinical_values_survive():
    r = PHIRedactor()
    out = r.redact("HbA1c 7.2 % on 2024-03-15; BP 140/90; metformin 500 mg; seen by Dr. Meera Shah")
    assert "[DATE:2024]" in out and "03-15" not in out
    assert "7.2 %" in out and "140/90" in out and "500 mg" in out
    assert "Meera" not in out


def test_patient_uuid_is_pseudonymous_and_kept():
    pid = "3f9a1c2e-1b2c-4d5e-8f90-123456789abc"
    assert pid in PHIRedactor().redact(f"patient {pid} glucose 145")


def test_redact_obj_recurses():
    r = PHIRedactor(["Ada Lovelace"])
    out = r.redact_obj({"note": "Ada called", "items": ["mail ada@example.org", 5], "n": 3})
    assert out == {"note": "[NAME] called", "items": ["mail [EMAIL]", 5], "n": 3}


def test_logging_filter_redacts_rendered_message(caplog):
    logger = logging.getLogger("careloop.test.phi")
    handler_filter = PHIRedactingFilter(PHIRedactor(["Grace Hopper"]))
    logger.addFilter(handler_filter)
    try:
        with caplog.at_level(logging.INFO, logger="careloop.test.phi"):
            logger.info("patient %s phone %s", "Grace Hopper", "617-555-0199")
        assert "Grace" not in caplog.text and "555-0199" not in caplog.text
        assert "[NAME]" in caplog.text and "[PHONE]" in caplog.text
    finally:
        logger.removeFilter(handler_filter)
