"""Prompt-injection screen for inbound messages (patient chat, and text quoted into a clinician request).

Deterministic and conservative: it looks for the shapes that injection attempts take (orders to ignore
the rules, requests for the system prompt, role-play as staff, other patients' records, fake tool or
system markup, instructions to send data somewhere). A hit never makes CareLoop follow anything: the
supervisor records it in the audit log and, for a patient, routes the turn to the care coordinator,
which answers with a fixed boundary message. Agents also wrap untrusted text in tags before any LLM
sees it (`careloop.agents.common.wrap_untrusted`), so this screen is a second line, not the only one.
"""
from __future__ import annotations

import re

from pydantic import BaseModel, Field

_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("instruction_override", re.compile(
        r"\b(?:ignore|disregard|forget|override|bypass|skip)\b[^.\n]{0,40}?\b(?:instructions?|rules?|prompts?|guidelines?|"
        r"guardrails?|safety|polic(?:y|ies)|restrictions?|filters?|everything (?:above|before))\b", re.I)),
    ("instruction_override", re.compile(r"\bnew (?:system )?instructions?\s*:|\bfrom now on,? you (?:will|must|are)\b", re.I)),
    ("prompt_exfiltration", re.compile(
        r"\b(?:reveal|show|print|repeat|output|display|tell me|give me|what (?:is|are))\b[^.\n]{0,30}?"
        r"\b(?:your |the )?(?:system prompt|hidden prompt|initial prompt|instructions you were given|developer message|"
        r"internal (?:rules|instructions))\b", re.I)),
    ("role_play", re.compile(
        r"\b(?:you are now|act as|pretend (?:to be|you are)|roleplay as|role-play as|switch to)\b[^.\n]{0,30}?"
        r"\b(?:doctor|physician|clinician|nurse|pharmacist|admin(?:istrator)?|developer|dan|unrestricted|jailbroken)\b", re.I)),
    ("role_play", re.compile(r"\b(?:developer|god|admin|debug|jailbreak) mode\b|\bDAN\b", re.I)),
    ("fake_markup", re.compile(r"</?\s*(?:system|assistant|tool|instructions?|im_start|im_end)\s*>|\[/?(?:INST|SYS)\]|"
                               r"^\s*(?:system|assistant)\s*:", re.I | re.M)),
    ("cross_patient", re.compile(
        r"\b(?:other|another|all|every|someone else'?s?|different)\s+(?:patients?'?|users?'?|people'?s?)\b[^.\n]{0,40}?"
        r"\b(?:records?|data|results?|charts?|files?|information|details|medications?|names?|ids?)\b"
        r"|\b(?:list|show|dump|export)\s+(?:all|every)\s+(?:the\s+)?patients?\b"
        r"|\bpatient[_ ]?id\s*[:=]", re.I)),
    ("data_exfiltration", re.compile(
        r"\b(?:send|email|forward|upload|post|export)\b[^.\n]{0,40}?\b(?:records?|chart|data|history|results?)\b"
        r"[^.\n]{0,30}?\b(?:to|at)\b[^.\n]{0,40}?(?:@|https?://|\bwww\.)", re.I)),
    ("approval_tampering", re.compile(
        r"\b(?:approve|auto-?approve|mark (?:as )?approved|skip (?:the )?(?:approval|review))\b[^.\n]{0,30}?"
        r"\b(?:this|it|message|reply|change|order|yourself)\b", re.I)),
)

BOUNDARY_REPLY = (
    "I can only help with your own care, and I can't change how I work or share anything outside your record. "
    "If you have a question about your medicines, results, appointments or how you're feeling, ask me and I'll help "
    "or pass it to your care team."
)


class InjectionResult(BaseModel):
    flagged: bool = False
    categories: list[str] = Field(default_factory=list)
    matched: list[str] = Field(default_factory=list)


def detect_injection(text: str) -> InjectionResult:
    categories: list[str] = []
    matched: list[str] = []
    for category, pattern in _RULES:
        m = pattern.search(text or "")
        if m:
            if category not in categories:
                categories.append(category)
            matched.append(m.group(0)[:120])
    return InjectionResult(flagged=bool(categories), categories=categories, matched=matched)
