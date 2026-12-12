"""Deterministic red-flag detection, including negation handling."""
import pytest

from careloop.models import ObsItem, SourceRef
from careloop.safety.redflags import ESCALATION_MESSAGES, check_observation, detect_red_flags

EMERGENT = [
    ("I have chest pain since this morning", "cardiac"),
    ("crushing pressure, pain radiating to my left arm", "cardiac"),
    ("my face is drooping and my speech is slurred", "stroke"),
    ("I want to kill myself", "suicidal_ideation"),
    ("I don't want to live anymore", "suicidal_ideation"),
    ("my throat is closing after the peanut", "anaphylaxis"),
    ("I can't breathe", "breathing"),
    ("I'm coughing up blood", "bleeding"),
    ("she passed out in the kitchen", "unconscious"),
    ("I took too many pills on purpose", "overdose_poisoning"),
    ("worst headache of my life", "severe_headache"),
    ("my sugar is 45 and I'm shaky", "critical_vital"),
    ("oxygen 85% on the finger thing", "critical_vital"),
    ("No, I have chest pain", "cardiac"),  # interjection, not a negation
    ("not sure if this is chest pain or heartburn", "cardiac"),  # pseudo-negation
    ("no fever but my lips are swelling", "anaphylaxis"),  # 'but' ends the negation scope
    ("I have no symptoms other than chest pain", "cardiac"),  # 'other than' ends the scope
]

NEGATED = [
    "no chest pain today",
    "I deny chest pain and shortness of breath",
    "Patient denies chest pain, shortness of breath, or SI",
    "denies SI",
    "without any trouble breathing",
    "chest pain: none",
    "I am not having any chest pain",
    "Feeling great, no shortness of breath",
]


@pytest.mark.parametrize(("text", "category"), EMERGENT)
def test_emergent_detected(text, category):
    result = detect_red_flags(text)
    assert result.level == "emergent"
    assert category in result.categories
    assert result.message == ESCALATION_MESSAGES[result.category]


@pytest.mark.parametrize("text", NEGATED)
def test_negated_mentions_do_not_escalate(text):
    result = detect_red_flags(text)
    assert result.level == "none", result.hits
    assert result.negated, "negated evidence should be kept for audit"


def test_mixed_negation_keeps_positive_finding():
    result = detect_red_flags("I have no chest pain but I cannot breathe")
    assert result.level == "emergent" and result.category == "breathing"
    assert [h.matched for h in result.negated] == ["chest pain"]


def test_evidence_spans_point_into_text():
    text = "Yesterday was fine. Today I have chest pain."
    hit = detect_red_flags(text).hits[0]
    assert text[hit.start:hit.end] == hit.matched


@pytest.mark.parametrize(("text", "category"), [
    ("I've been short of breath walking upstairs", "breathing_urgent"),
    ("there is blood in my stool", "gi_bleeding"),
    ("BP 190/115 this morning", "abnormal_vital"),
    ("gained 4 lbs since Monday", "heart_failure_weight"),
    ("fever of 103 since last night", "high_fever"),
])
def test_urgent_detected(text, category):
    result = detect_red_flags(text)
    assert result.level == "urgent" and result.category == category


@pytest.mark.parametrize("text", [
    "I feel fine today, walked 30 minutes", "what time is my appointment?", "my BP was 128/82",
    "I sat for 60 minutes", "sugar 110 after breakfast", "poison ivy rash on my arm",
])
def test_routine_messages_are_quiet(text):
    assert detect_red_flags(text).level == "none"


def test_suicidal_ideation_has_priority_message():
    result = detect_red_flags("I have chest pain and I want to die")
    assert result.category == "suicidal_ideation"
    assert {"cardiac", "suicidal_ideation"} <= set(result.categories)


def test_critical_observation_thresholds():
    def o(code, value):
        return ObsItem(code=code, display="x", value=value, unit="", date="2026-11-20", source=SourceRef(kind="fhir", id="Observation/1"))

    assert check_observation(o("2823-3", 6.4)).level == "emergent"
    assert check_observation(o("2823-3", 5.7)).level == "urgent"
    assert check_observation(o("2823-3", 4.2)) is None
    assert check_observation(o("59408-5", "86")).level == "emergent"
    assert check_observation(o("9999-9", 1000)) is None
    assert check_observation(o("2823-3", 6.4)).evidence[0].id == "Observation/1"


# Gaps found by the triage eval (src/careloop/evals): phrasings below are deliberately
# different from the eval set so these tests check the rule, not the eval sentence.
@pytest.mark.parametrize(("text", "level", "category"), [
    ("my wife says I suddenly went weak down my left side", "emergent", "stroke"),
    ("numbness in my right hand and my face feels odd", "emergent", "stroke"),
    ("I can't feel my left leg", "emergent", "stroke"),
    ("I took a lot of my heart tablets on purpose", "emergent", "overdose_poisoning"),
    ("he took the whole bottle of paracetamol", "emergent", "overdose_poisoning"),
    ("there was so much blood when I coughed", "emergent", "bleeding"),
    ("bp 210/125 and my vision is blurry", "emergent", "critical_vital"),
    ("I can't keep anything down since lunch", "urgent", "dehydration"),
    ("diarrhoea since Monday and I'm lightheaded", "urgent", "dehydration"),
    ("it stings when I urinate and I have chills", "urgent", "urinary_infection"),
    ("an itchy rash appeared after starting amoxicillin", "urgent", "drug_reaction"),
    ("my heart keeps pounding for no reason", "urgent", "palpitations"),
    ("glucose 320 this afternoon", "urgent", "abnormal_vital"),
])
def test_eval_gap_rules(text, level, category):
    res = detect_red_flags(text)
    assert res.level == level
    assert res.category == category
    assert res.message == ESCALATION_MESSAGES[category]


@pytest.mark.parametrize("text", [
    "I took all my morning tablets",
    "I took a lot of blood pressure readings today",
    "so much blood work booked next week",
    "No rash since starting the new pills",
    "no burning when I pee and no fever",
    "I feel numb about the news",
    "my sugar was 250 after cake",
])
def test_eval_gap_rules_do_not_overfire(text):
    assert detect_red_flags(text).level == "none"


def test_severe_bp_needs_unnegated_symptom_for_emergent():
    assert detect_red_flags("my blood pressure was 185/100 no headache").level == "urgent"
    assert detect_red_flags("my blood pressure is 185/100 and I have a headache").level == "emergent"
