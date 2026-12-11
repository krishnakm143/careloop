"""Deterministic red-flag detection. Runs before any LLM; an LLM never decides what is an emergency.

Design:
* A curated rule table maps phrasings to a category and a level (`emergent` > `urgent`).
* Negation is handled NegEx-style: a negation trigger ("no", "denies", "without", ...) within a
  short window *before* the match, in the same sentence, with no scope terminator ("but",
  "other than", "I have", ...) in between, negates the hit. Pseudo-negations ("not sure",
  "no improvement", "won't go away") never negate. Post-negation is limited to explicit
  check-list forms ("chest pain: none").
* Numeric vitals written by patients ("BP 190/125", "sugar is 45", "oxygen 86%") are parsed and
  compared with conservative thresholds.
* The reply for an escalation is a fixed, reviewed message per category, never generated text.

The bias is deliberately towards recall: a false alarm costs a clinician a minute, a miss can
cost a life. Experiencer and hypothetical contexts ("my father had a heart attack", "what if I
get chest pain") are therefore still flagged; see NOTES.md.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field

from careloop.models import ObsItem, SourceRef

Level = Literal["emergent", "urgent"]
_LEVEL_RANK = {"none": 0, "urgent": 1, "emergent": 2}

# ----------------------------------------------------------------------------- fixed messages
_CALL_NOW = (
    "Please call your local emergency number now (for example 911 in the US, 112 in India and the EU) "
    "or go to the nearest emergency department. Do not drive yourself."
)
_ALERTED = "Your care team has been alerted."
_URGENT = (
    "Please contact your care team today, or use an urgent care service if you cannot reach them. "
    "If it gets worse, or you feel very unwell, call your local emergency number."
)

ESCALATION_MESSAGES: dict[str, str] = {
    "suicidal_ideation": (
        "Thank you for telling me. Your safety matters. If you might act on these thoughts or you are "
        "in danger now, call your local emergency number. You can also reach a crisis line any time: "
        "in the US call or text 988 (Suicide & Crisis Lifeline); in India call Tele-MANAS on 14416. "
        f"Please stay with someone you trust. {_ALERTED}"
    ),
    "cardiac": f"Chest pain or pressure can be a sign of a heart attack. {_CALL_NOW} {_ALERTED}",
    "stroke": (
        "Face drooping, arm or leg weakness, or trouble speaking can be signs of a stroke, and every "
        f"minute matters. {_CALL_NOW} Note the time the symptoms started. {_ALERTED}"
    ),
    "anaphylaxis": (
        "Swelling of the face, lips, tongue or throat can be a severe allergic reaction. If you have an "
        f"adrenaline (epinephrine) auto-injector, use it as you were trained. {_CALL_NOW} {_ALERTED}"
    ),
    "breathing": f"Severe difficulty breathing needs emergency care. {_CALL_NOW} {_ALERTED}",
    "bleeding": f"Heavy or uncontrolled bleeding needs emergency care. Press firmly on the area. {_CALL_NOW} {_ALERTED}",
    "seizure": f"A seizure needs emergency assessment. {_CALL_NOW} {_ALERTED}",
    "unconscious": f"Fainting or loss of consciousness needs emergency assessment. {_CALL_NOW} {_ALERTED}",
    "overdose_poisoning": f"A possible overdose or poisoning needs emergency care. {_CALL_NOW} {_ALERTED}",
    "severe_headache": f"A sudden, severe headache needs emergency assessment. {_CALL_NOW} {_ALERTED}",
    "critical_vital": f"The reading you shared is outside the safe range. {_CALL_NOW} {_ALERTED}",
    "homicidal_ideation": f"If anyone is in immediate danger, {_CALL_NOW[7:]} {_ALERTED}",
    # urgent categories
    "breathing_urgent": f"New or worsening shortness of breath should be checked soon. {_URGENT} {_ALERTED}",
    "gi_bleeding": f"Blood in stool or urine, or black stools, should be checked soon. {_URGENT} {_ALERTED}",
    "abdominal_pain": f"Severe abdominal pain should be checked soon. {_URGENT} {_ALERTED}",
    "confusion": f"New confusion should be checked soon. {_URGENT} {_ALERTED}",
    "dvt_signs": f"A swollen, painful or warm leg should be checked soon. {_URGENT} {_ALERTED}",
    "wound_infection": f"Signs of a wound infection should be checked soon. {_URGENT} {_ALERTED}",
    "heart_failure_weight": f"Rapid weight gain can mean fluid build-up. {_URGENT} {_ALERTED}",
    "head_injury": f"A fall with a blow to the head should be checked soon. {_URGENT} {_ALERTED}",
    "high_fever": f"A high fever should be checked soon. {_URGENT} {_ALERTED}",
    "abnormal_vital": f"The reading you shared is outside the usual range. {_URGENT} {_ALERTED}",
    "dehydration": f"Being unable to keep fluids down, or vomiting or diarrhoea with dizziness, should be checked soon. {_URGENT} {_ALERTED}",
    "urinary_infection": f"Urine symptoms with a fever can mean a kidney infection and should be checked soon. {_URGENT} {_ALERTED}",
    "drug_reaction": f"A new rash after starting a medicine can be a reaction and should be checked soon. {_URGENT} {_ALERTED}",
    "palpitations": f"A racing or pounding heartbeat that doesn't settle should be checked soon. {_URGENT} {_ALERTED}",
}

# Highest priority first: decides which fixed message is shown when several categories match.
_CATEGORY_PRIORITY = [
    "suicidal_ideation", "homicidal_ideation", "cardiac", "stroke", "anaphylaxis", "breathing",
    "unconscious", "seizure", "overdose_poisoning", "bleeding", "severe_headache", "critical_vital",
    "breathing_urgent", "gi_bleeding", "confusion", "abdominal_pain", "dvt_signs", "head_injury",
    "heart_failure_weight", "palpitations", "dehydration", "urinary_infection", "drug_reaction", "high_fever",
    "wound_infection", "abnormal_vital",
]


@dataclass(frozen=True)
class _Rule:
    category: str
    level: Level
    pattern: re.Pattern[str]


def _rules(category: str, level: Level, *patterns: str) -> list[_Rule]:
    return [_Rule(category, level, re.compile(p, re.IGNORECASE)) for p in patterns]


_CANT = r"(?:can'?t|cannot|can not|unable to|not able to)"
RULES: list[_Rule] = [
    *_rules(
        "suicidal_ideation", "emergent",
        r"\bsuicid\w*", r"\bkill(?:ing)? (?:myself|me)\b", r"\bend(?:ing)? (?:my life|it all|things)\b",
        r"\b(?:want|wanted|wanting) to die\b", r"\bdon'?t want to (?:live|be alive|be here|wake up)\b",
        r"\bdo not want to (?:live|be alive|be here|wake up)\b", r"\bbetter off dead\b",
        r"\bself[- ]?harm\w*", r"\b(?:hurt|harm|cut)(?:ing)? myself\b", r"\bno reason to live\b",
        r"(?-i:\bSI\b)",
    ),
    *_rules("homicidal_ideation", "emergent", r"\b(?:kill|hurt|harm) (?:him|her|them|someone|somebody|people)\b"),
    *_rules(
        "cardiac", "emergent",
        r"\bchest (?:pain|pressure|tightness|discomfort|heaviness|squeezing|ache)\b",
        r"\bpain in (?:my |the )?chest\b", r"\b(?:tight|heavy|crushing) (?:feeling in (?:my )?)?chest\b",
        r"\bheart attack\b", r"\bpain (?:radiating|spreading|going) (?:to|down|into) (?:my )?(?:left )?(?:arm|jaw|neck)\b",
    ),
    *_rules(
        "stroke", "emergent",
        r"\b(?:face|facial) (?:is )?droop\w*", r"\bdrooping (?:face|mouth|eyelid)\b", r"\bslurr(?:ed|ing) (?:speech|words|my words)\b",
        rf"\b{_CANT} (?:speak|talk|move (?:my )?(?:arm|leg|left side|right side|one side))\b",
        r"\b(?:sudden )?(?:numbness|weakness) (?:on|in|of) (?:one|my (?:left|right)) side\b",
        r"\bone side of (?:my )?(?:face|body) (?:is |feels )?(?:numb|weak|drooping)\b", r"\bstroke\b",
        r"\bsudden (?:vision loss|loss of vision|blindness)\b", r"\btrouble (?:speaking|talking)\b",
        r"\bsudden(?:ly)?,? (?:went |gone |going |became |feel(?:s|ing)? )?(?:weak|numb)\w*\b",
        r"\b(?:weak|numb)\w* (?:in|of) (?:my )?(?:left|right) (?:arm|leg|hand|side)\b[^.]{0,30}\b(?:and|&) (?:my )?(?:arm|leg|face)\b",
        rf"\b{_CANT} feel (?:my )?(?:(?:left|right) )?(?:arms?|legs?|face|one side|side)\b",
    ),
    *_rules(
        "anaphylaxis", "emergent",
        r"\banaphyla\w*", r"\bthroat (?:is |feels )?(?:closing|swelling|swollen|tight)\b",
        r"\b(?:tongue|lips?|face|mouth) (?:is |are |feels? )?(?:swell\w*|swollen)\b",
        r"\bswelling (?:of|in) (?:my )?(?:tongue|lips?|throat|face|mouth)\b", r"\bepi-?pen\b",
    ),
    *_rules(
        "breathing", "emergent",
        rf"\b{_CANT} (?:breathe|breath|catch my breath)\b", r"\bstruggling to breathe\b", r"\bgasping\b",
        r"\b(?:turning|turned|going) blue\b", r"\bblue lips\b", r"\bchoking\b",
        # arrest-type phrasings (often about someone else): "not breathing" must never be read as a negation
        r"\b(?:is|are|am|was)? ?not breathing\b", r"\b(?:isn'?t|aren'?t|wasn'?t|stopped|stops|stop|no longer) breathing\b",
        r"\bbarely breathing\b", r"\bnot breathing\b",
        r"\b(?:severe|extreme|really bad) (?:shortness of breath|difficulty breathing|trouble breathing)\b",
    ),
    *_rules(
        "bleeding", "emergent",
        r"\b(?:bleeding|blood) (?:won'?t|will not|doesn'?t|does not|isn'?t going to) stop\b", r"\bheavy bleeding\b",
        r"\b(?:coughing|vomiting|throwing) up blood\b", r"\bvomit(?:ing)? blood\b", r"\bbleeding (?:a lot|heavily|badly)\b",
        r"\bhaemorrhag\w*|\bhemorrhag\w*",
        r"\b(?:a lot of|lots of|large amounts? of|so much) blood\b(?! (?:pressure|sugar|tests?|work|draws?|results?|glucose))",
    ),
    *_rules("seizure", "emergent", r"\bseizur\w*", r"\bconvuls\w*", r"\bfitting\b"),
    *_rules(
        "unconscious", "emergent",
        r"\bunconscious\b", r"\bpassed out\b", r"\bfaint(?:ed|ing)\b", r"\bunresponsive\b", r"\bblack(?:ed)? out\b",
        r"\bloss of consciousness\b", r"\bwon'?t wake up\b", r"\bcollaps(?:ed|es|ing)\b", r"\bnot responding\b",
        r"\bwent limp\b", r"\bnot waking\b",
    ),
    *_rules(
        "overdose_poisoning", "emergent",
        r"\boverdos\w*",
        r"\btook (?:too many|a lot of|all (?:of )?my) (?:pills|tablets|medicines?|medications?)\b",
        r"\btook (?:too many|a lot of|the whole|an entire)(?: [\w-]+){0,2} (?:pills|tablets|medicines?|medications?|meds|bottle|packet|pack)\b",
        r"\b(?:pills|tablets|medicines?|medications?|meds)\b[^.]{0,30}\bon purpose\b",
        r"\b(?:drank|swallowed) (?:bleach|poison|antifreeze|detergent)\b", r"\bpoison(?:ed|ing)\b(?! ivy| oak)",
    ),
    *_rules(
        "severe_headache", "emergent",
        r"\bworst headache\b", r"\bthunderclap headache\b", r"\bsudden,? severe headache\b",
    ),
    *_rules(
        "breathing_urgent", "urgent",
        r"\bshort(?:ness)? of breath\b", r"\b(?:difficulty|trouble) breathing\b", r"\bbreathless\w*", r"\bwheezing\b",
    ),
    *_rules(
        "gi_bleeding", "urgent",
        r"\bblood in (?:my )?(?:stool|stools|poop|urine|pee)\b", r"\bblack,? (?:tarry )?stools?\b", r"\bbloody (?:stool|diarrh\w*|urine)\b",
        r"\b(?:rectal|vaginal) bleeding\b",
    ),
    *_rules(
        "abdominal_pain", "urgent",
        r"\b(?:severe|extreme|unbearable|really bad) (?:abdominal|stomach|belly|tummy) (?:pain|ache|cramps)\b",
    ),
    *_rules("confusion", "urgent", r"\b(?:confused|confusion|disoriented)\b"),
    *_rules(
        "dvt_signs", "urgent",
        r"\b(?:leg|calf) (?:is |has been )?(?:swollen|swelling|red|warm|painful)\b.{0,40}\b(?:red|warm|painful|swollen|hot)\b",
    ),
    *_rules(
        "wound_infection", "urgent",
        r"\b(?:wound|incision|cut|stitches) (?:is |are |looks )?(?:red|hot|oozing|infected|leaking|smells?)\b", r"\bpus\b",
    ),
    *_rules("head_injury", "urgent", r"\b(?:hit|banged|bumped) (?:my |his |her )?head\b"),
    *_rules("high_fever", "urgent", r"\bhigh fever\b"),
    *_rules(
        "dehydration", "urgent",
        rf"\b{_CANT} keep (?:anything|food|water|fluids|liquids|drinks?) down\b",
        r"\b(?:vomiting|throwing up|being sick)\b[^.]{0,20}\b(?:all day|all night|non-?stop|for (?:hours|days))\b",
        r"\b(?:diarrh\w*|vomit\w*|throwing up)\b[^.]{0,50}\b(?:dizzy|light-?headed)\b",
    ),
    *_rules(
        "urinary_infection", "urgent",
        r"\b(?:burning|stings?|stinging|pain(?:ful)?)\b[^.]{0,20}\b(?:pee|peeing|urinat\w*|wee)\b[^.]{0,40}\b(?:fever|chills|temperature)\b",
    ),
    *_rules(
        "drug_reaction", "urgent",
        r"\brash\b[^.]{0,40}\b(?:after|since) (?:starting|taking|i started|the new)\b[^.]{0,30}"
        r"\b(?:antibiotics?|medicines?|medications?|pills?|tablets?|\w+cillin)\b",
    ),
    *_rules(
        "palpitations", "urgent",
        r"\bheart (?:is |keeps |has been |was )?(?:racing|pounding|fluttering|beating (?:really |very )?fast)\b",
        r"\bpalpitations?\b",
    ),
]

# ----------------------------------------------------------------------------- negation lexicon
_NEG_TRIGGERS = re.compile(
    r"\b(?:no|not|never|denies|denied|deny|denying|without|nor|negative for|free of|absence of|"
    r"no signs? of|no evidence of|don'?t have|do not have|doesn'?t have|does not have|didn'?t have|"
    r"haven'?t had|hasn'?t had|have not had|has not had|no longer have|not having|ruled out|rules out)\b",
    re.IGNORECASE,
)
_PSEUDO_NEG = re.compile(
    r"\b(?:not sure|not certain|no idea|don'?t know|do not know|not only|no improvement|not improving|"
    r"not better|no better|no relief|not going away|won'?t go away|doesn'?t go away|not stopping|no change|"
    r"not getting better|can'?t tell|never mind)\b",
    re.IGNORECASE,
)
_SCOPE_TERMINATORS = re.compile(
    r"\b(?:but|however|although|though|except|yet|still|now|apart from|aside from|other than|besides|"
    r"i have|i'?ve got|i'?ve been having|i am having|i'?m having|having had|there is|there'?s|which|"
    r"started|began)\b",
    re.IGNORECASE,
)
# A symptom about a relative AND explicitly in the past is family history, not a current emergency
# ("my mother had a stroke last year"). Narrow on purpose: a relative who has symptoms NOW still escalates
# (the patient may need to call for help), and the patient's own history is never suppressed.
_OTHER_PERSON = re.compile(
    r"\b(?:my|his|her|their)\s+(?:late\s+)?(?:mother|mom|mum|father|dad|husband|wife|son|daughter|brother|sister|"
    r"grandmother|grandfather|grandma|grandpa|aunt|uncle|cousin|partner|friend|neighbou?r|colleague|"
    r"parents?|family|relatives?)\b",
    re.IGNORECASE,
)
_HISTORICAL = re.compile(
    r"\b(?:last\s+(?:year|decade|month)|(?:years?|months?|decades?)\s+ago|(?:in|since)\s+(?:19|20)\d\d|"
    r"history\s+of|runs?\s+in\s+(?:the\s+)?family|died\s+(?:of|from)|passed\s+away|when\s+(?:he|she|they)\s+was)\b",
    re.IGNORECASE,
)
_PRESENT_SELF = re.compile(
    r"\b(?:i\s+(?:am|'m|have|'ve|feel|can'?t|cannot|think)|i'?m|me\b|now|right now|currently|today|tonight|at the moment)\b",
    re.IGNORECASE,
)
_POST_NEG = re.compile(r"^\s*[:\-\u2013=]\s*(?:none|no|absent|negative|denied|denies|nil)\b", re.IGNORECASE)
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?;\n])\s+|\n+")
_NEG_WINDOW_TOKENS = 8


# ----------------------------------------------------------------------------- result models
class RedFlagHit(BaseModel):
    category: str
    level: Level
    matched: str
    sentence: str
    start: int
    end: int
    negated: bool = False
    negation_trigger: str | None = None
    evidence: list[SourceRef] = Field(default_factory=list)


class RedFlagResult(BaseModel):
    level: Literal["emergent", "urgent", "none"] = "none"
    category: str | None = None
    message: str | None = None
    hits: list[RedFlagHit] = Field(default_factory=list)
    negated: list[RedFlagHit] = Field(default_factory=list)

    @property
    def escalate(self) -> bool:
        return self.level != "none"

    @property
    def categories(self) -> list[str]:
        return sorted({h.category for h in self.hits}, key=_priority)


def _priority(category: str) -> int:
    return _CATEGORY_PRIORITY.index(category) if category in _CATEGORY_PRIORITY else len(_CATEGORY_PRIORITY)


# ----------------------------------------------------------------------------- detection
def detect_red_flags(text: str) -> RedFlagResult:
    """Scan free text from a patient (or about a patient) and return the most severe red flag."""
    hits: list[RedFlagHit] = []
    negated: list[RedFlagHit] = []
    for sent_start, sentence in _sentences(text or ""):
        claimed: list[tuple[int, int]] = []
        for rule in RULES:
            for m in rule.pattern.finditer(sentence):
                if any(m.start() < e and s < m.end() for s, e in claimed if rule.level == "urgent"):
                    continue  # an emergent phrase already covers this span
                hit = RedFlagHit(
                    category=rule.category, level=rule.level, matched=m.group(0), sentence=sentence.strip(),
                    start=sent_start + m.start(), end=sent_start + m.end(),
                )
                trigger = _negation_trigger(sentence, m.start(), m.end()) or _family_history_trigger(sentence, m.start())
                if trigger:
                    hit.negated, hit.negation_trigger = True, trigger
                    negated.append(hit)
                else:
                    hits.append(hit)
                    claimed.append((m.start(), m.end()))
        hits.extend(_vital_hits(sentence, sent_start))
    return _result(hits, negated)


def _sentences(text: str):
    pos = 0
    for part in _SENTENCE_SPLIT.split(text):
        idx = text.find(part, pos)
        if part.strip():
            yield idx, part
        pos = idx + len(part)


def _family_history_trigger(sentence: str, start: int) -> str | None:
    """'my mother had a stroke last year' -> 'family history'; None when it may be happening now."""
    before = sentence[:start]
    after = sentence[start:]
    if re.search(r"\b(?:history\s+of|runs?\s+in)\b[^.]{0,40}\b(?:in|on)\s+(?:my|the)\s+(?:family|mother'?s|father'?s)\b", sentence, re.IGNORECASE) \
            and not _PRESENT_SELF.search(before) and "now" not in after.lower():
        return "family history"
    persons = list(_OTHER_PERSON.finditer(before))
    if not persons or not _HISTORICAL.search(sentence):
        return None
    gap = before[persons[-1].end():]
    if len(re.findall(r"[\w']+", gap)) > _NEG_WINDOW_TOKENS or _PRESENT_SELF.search(gap):
        return None
    if re.search(r"\b(?:is|are|was)\s+(?:having|getting|collaps|unconscious|not breathing)|right now|currently", sentence, re.IGNORECASE):
        return None
    return "family history"


def _negation_trigger(sentence: str, start: int, end: int) -> str | None:
    if post := _POST_NEG.match(sentence[end:]):
        return post.group(0).strip(" :-=\u2013")
    before = sentence[:start]
    pseudo_spans = [(m.start(), m.end()) for m in _PSEUDO_NEG.finditer(before)]
    candidates = [
        m for m in _NEG_TRIGGERS.finditer(before)
        if not any(ps <= m.start() < pe for ps, pe in pseudo_spans)
        and not re.match(r"\s*[,!]", before[m.end():])  # interjection: "No, I have chest pain"
    ]
    if not candidates:
        return None
    trig = candidates[-1]
    gap = before[trig.end():]
    if len(re.findall(r"[\w']+", gap)) > _NEG_WINDOW_TOKENS:
        return None
    if _SCOPE_TERMINATORS.search(gap):
        return None
    return trig.group(0)


# ----------------------------------------------------------------------------- vitals in text
_BP = re.compile(r"\b(?:bp|blood pressure|pressure)\b[^\d\n]{0,20}(\d{2,3})\s*(?:/|over)\s*(\d{2,3})", re.IGNORECASE)
_GLUCOSE = re.compile(r"\b(?:blood sugar|sugar|glucose|bg|bgl|cbg)\b[^\d\n]{0,20}(\d{2,3}(?:\.\d)?)\s*(mmol|mg)?", re.IGNORECASE)
_SPO2 = re.compile(r"\b(?:oxygen|o2|spo2|sats|saturation)\b[^\d\n]{0,20}(\d{2,3})\s*%?", re.IGNORECASE)
_TEMP = re.compile(r"\b(?:fever|temp(?:erature)?)\b[^\d\n]{0,15}(\d{2,3}(?:\.\d)?)\s*(?:°|deg(?:rees)?)?\s*([cf])?\b", re.IGNORECASE)
_HTN_SYMPTOMS = re.compile(
    r"\b(?:headache|chest pain|blurr\w* vision|vision|confus\w*|short(?:ness)? of breath|weak\w*|numb\w*|nosebleed)\b",
    re.IGNORECASE,
)
_WEIGHT_GAIN = re.compile(r"\b(?:gained|gain of|up)\s+(\d+(?:\.\d)?)\s*(lbs?|pounds|kgs?|kilos?)\b", re.IGNORECASE)


def _vital_hits(sentence: str, offset: int) -> list[RedFlagHit]:
    out: list[RedFlagHit] = []

    def add(category: str, level: Level, m: re.Match[str]) -> None:
        if _negation_trigger(sentence, m.start(), m.end()):
            return
        out.append(RedFlagHit(category=category, level=level, matched=m.group(0), sentence=sentence.strip(),
                              start=offset + m.start(), end=offset + m.end()))

    for m in _BP.finditer(sentence):
        sys_, dia = int(m.group(1)), int(m.group(2))
        symptomatic = any(not _negation_trigger(sentence, sm.start(), sm.end()) for sm in _HTN_SYMPTOMS.finditer(sentence))
        if (sys_ >= 180 or dia >= 120) and symptomatic:
            add("critical_vital", "emergent", m)  # severe hypertension with symptoms: possible emergency
        elif sys_ >= 180 or dia >= 120 or sys_ < 90:
            add("abnormal_vital", "urgent", m)
    for m in _GLUCOSE.finditer(sentence):
        val, unit = float(m.group(1)), (m.group(2) or "").lower()
        mgdl = val * 18 if unit == "mmol" or (not unit and val < 35) else val
        if mgdl < 54:
            add("critical_vital", "emergent", m)
        elif mgdl > 300:  # usual sick-day "call your care team" threshold
            add("abnormal_vital", "urgent", m)
    for m in _SPO2.finditer(sentence):
        val = int(m.group(1))
        if 50 <= val < 90:
            add("critical_vital", "emergent", m)
        elif 90 <= val < 92:
            add("abnormal_vital", "urgent", m)
    for m in _TEMP.finditer(sentence):
        val, unit = float(m.group(1)), (m.group(2) or "").lower()
        celsius = val if unit == "c" or (not unit and val < 45) else (val - 32) * 5 / 9
        if celsius >= 39.4:
            add("high_fever", "urgent", m)
    for m in _WEIGHT_GAIN.finditer(sentence):
        val, unit = float(m.group(1)), m.group(2).lower()
        kg = val if unit.startswith("k") else val * 0.4536
        if kg >= 1.3:  # roughly 3 lb: the usual heart-failure action threshold
            add("heart_failure_weight", "urgent", m)
    return out


def _result(hits: list[RedFlagHit], negated: list[RedFlagHit]) -> RedFlagResult:
    if not hits:
        return RedFlagResult(negated=negated)
    top_level = max((h.level for h in hits), key=_LEVEL_RANK.__getitem__)
    top = min((h for h in hits if h.level == top_level), key=lambda h: _priority(h.category))
    return RedFlagResult(
        level=top_level, category=top.category, message=ESCALATION_MESSAGES[top.category], hits=hits, negated=negated,
    )


# ----------------------------------------------------------------------------- structured observations
@dataclass(frozen=True)
class _ObsRule:
    codes: tuple[str, ...]
    label: str
    low_emergent: float | None = None
    low_urgent: float | None = None
    high_urgent: float | None = None
    high_emergent: float | None = None


# LOINC-coded critical-value thresholds (conservative, adult). Values outside -> escalate to clinician.
OBSERVATION_RULES: list[_ObsRule] = [
    _ObsRule(("8480-6",), "Systolic blood pressure", low_urgent=90, high_urgent=180),
    _ObsRule(("8462-4",), "Diastolic blood pressure", high_urgent=120),
    _ObsRule(("59408-5", "2708-6"), "Oxygen saturation", low_emergent=88, low_urgent=92),
    _ObsRule(("2339-0", "2345-7", "41653-7"), "Glucose", low_emergent=54, low_urgent=70, high_urgent=400),
    _ObsRule(("2823-3", "6298-4"), "Potassium", low_emergent=2.5, low_urgent=3.0, high_urgent=5.5, high_emergent=6.0),
    _ObsRule(("2951-2", "2947-0"), "Sodium", low_emergent=120, low_urgent=125, high_urgent=155),
    _ObsRule(("8867-4",), "Heart rate", low_urgent=40, high_urgent=130),
    _ObsRule(("8310-5",), "Body temperature", high_urgent=39.4),
    _ObsRule(("33914-3", "62238-1", "98979-8", "48642-3", "48643-1"), "eGFR", low_urgent=15),
    _ObsRule(("6301-6", "34714-6"), "INR", high_urgent=4.5, high_emergent=8.0),
    _ObsRule(("718-7",), "Hemoglobin", low_emergent=6.0, low_urgent=7.0),
]
_OBS_INDEX = {code: rule for rule in OBSERVATION_RULES for code in rule.codes}


def numeric_value(value: float | str | None) -> float | None:
    if value is None:
        return None
    if isinstance(value, int | float):
        return float(value)
    m = re.search(r"-?\d+(?:\.\d+)?", str(value))
    return float(m.group(0)) if m else None


def check_observation(obs: ObsItem) -> RedFlagHit | None:
    """Deterministic critical-value check for one coded observation."""
    rule = _OBS_INDEX.get(obs.code)
    val = numeric_value(obs.value)
    if rule is None or val is None:
        return None
    level: Level | None = None
    if (rule.low_emergent is not None and val < rule.low_emergent) or (
        rule.high_emergent is not None and val >= rule.high_emergent
    ):
        level = "emergent"
    elif (rule.low_urgent is not None and val < rule.low_urgent) or (
        rule.high_urgent is not None and val >= rule.high_urgent
    ):
        level = "urgent"
    if level is None:
        return None
    text = f"{rule.label} {val:g} {obs.unit or ''}".strip()
    return RedFlagHit(
        category="critical_vital" if level == "emergent" else "abnormal_vital", level=level, matched=text,
        sentence=f"{text} on {obs.date or 'unknown date'}", start=0, end=0, evidence=[obs.source],
    )
