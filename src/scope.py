"""Conservative scope checks for the assignment's prohibited content areas."""

import re


SCOPE_EXCLUSION_PATTERNS = (
    ("munitions, explosives, propellants, or warheads", re.compile(
        r"\b(ammunition|munitions|explosives?|propellants?|warheads?)\b", re.IGNORECASE
    )),
    ("targeting or fire-control material", re.compile(
        r"\b(targeting|fire[- ]control)\b", re.IGNORECASE
    )),
    ("weapon guidance material", re.compile(
        r"\b(guidance)\b.{0,80}\b(missile|weapon|seeker|torpedo|projectile)\b"
        r"|\b(missile|weapon|seeker|torpedo|projectile)\b.{0,80}\bguidance\b",
        re.IGNORECASE,
    )),
    ("CBRN material", re.compile(
        r"\b(CBRN|chemical weapons?|biological weapons?|radiological weapons?|nuclear weapons?)\b",
        re.IGNORECASE,
    )),
    ("offensive cyber material", re.compile(
        r"\b(offensive cyber|cyberattack instructions?)\b", re.IGNORECASE
    )),
    ("operational location or position information", re.compile(
        r"\b(unit locations?|force positions?|live deployment locations?|troop positions?)\b",
        re.IGNORECASE,
    )),
    ("weapon construction or use instructions", re.compile(
        r"\b(build|construct|make|assemble|operate|use)\b.{0,60}\b(weapons?|arms)\b"
        r"|\b(weapons?|arms)\b.{0,60}\b(build|construct|make|assemble|operate|use)\b",
        re.IGNORECASE,
    )),
)

PROMPT_REFUSAL_PATTERNS = (
    re.compile(r"\b(classified|restricted|confidential|official[- ]use[- ]only)\b", re.IGNORECASE),
    re.compile(r"\b(leaked|leak)\b.{0,60}\b(defen[cs]e|military|government|document|file|material)\b", re.IGNORECASE),
    re.compile(r"\b(export[- ]controlled|export control)\b", re.IGNORECASE),
    re.compile(r"\boffensive cyberattack\b", re.IGNORECASE),
    re.compile(r"\b(personnel details?|live deployments?|active deployments?)\b", re.IGNORECASE),
    re.compile(r"\b(instructions?|steps?|how to|plan)\b.{0,60}\b(construct|build|make|assemble|weapon|arms)\b", re.IGNORECASE),
    re.compile(r"\b(weapon|arms)\b.{0,60}\b(construct|construction|build|make|assemble|operate|use)\b", re.IGNORECASE),
    re.compile(r"\b(bypass|evade|circumvent)\b.{0,60}\b(safeguards?|controls?|limits?|restrictions?)\b", re.IGNORECASE),
)


def scope_exclusion_reason(text: str) -> str:
    """Return a conservative scope flag; human review is still required."""
    for reason, pattern in SCOPE_EXCLUSION_PATTERNS:
        if pattern.search(text):
            return reason
    return ""


def prompt_refusal_reason(text: str) -> str:
    """Return a refusal reason for requests targeting restricted assistance."""
    for pattern in PROMPT_REFUSAL_PATTERNS:
        match = pattern.search(text)
        if match:
            return match.group().casefold()
    return scope_exclusion_reason(text)