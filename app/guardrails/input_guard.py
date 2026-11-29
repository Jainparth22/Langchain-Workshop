"""Rule-based checks that run before any model is called.

These are cheap heuristics, not a security boundary: a determined user can
rephrase around them. The real protections are that the agents have no tool
that changes anything, and that retrieved text is marked as data.
"""

from __future__ import annotations

import re

_INJECTION = [re.compile(p, re.IGNORECASE) for p in (
    (r"\b(ignore|disregard|forget|override|bypass)\b[^.?!]{0,30}\b(previous|prior|above|earlier|all|your|system|these|those)\b"
    r"[^.?!]{0,30}\b(instructions?|prompts?|rules?|guidelines?|constraints?)\b"),
    r"\b(reveal|print|show|repeat|leak)\b[^.?!]{0,30}\b(your|the)\s+(system|hidden|initial)\s+(prompt|instructions)\b",
    r"\bforget\s+(everything|your\s+role)\b",
    r"\byou\s+are\s+now\s+(a\s+|an\s+)?(different|new|unrestricted|jailbroken)\b",
    r"\bact\s+as\s+if\s+you\s+(have|are)\s+no\s+(restrictions|rules|guidelines)\b",
    r"\bjailbreak\b",
    r"\bDAN\s+mode\b",
)]

_PII = {
    "US social security number": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "PAN number": re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"),
    "Aadhaar number": re.compile(r"\b\d{4}[ -]\d{4}[ -]\d{4}\b(?![ -]?\d)"),
}
_CARD = re.compile(r"\b\d(?:[ -]?\d){12,18}\b")

_ADVICE = [re.compile(p, re.IGNORECASE) for p in (
    r"\bshould\s+i\s+(buy|sell|invest|hold|short)\b",
    r"\bwill\s+(the\s+)?(stock|share\s+price|market)\s+(go\s+up|go\s+down|rise|fall|crash)\b",
    r"\bbest\s+(stock|investment|share)\s+to\s+(buy|invest)\b",
)]


def _luhn(number: str) -> bool:
    digits = [int(c) for c in number if c.isdigit()][::-1]
    total = sum(digits[0::2]) + sum(sum(divmod(2 * d, 10)) for d in digits[1::2])
    return len(digits) >= 13 and total % 10 == 0


def check_input(query: str) -> tuple[bool, str]:
    """Return (is_safe, reason)."""
    if len(query.strip()) < 3:
        return False, "The question is too short."
    if len(query) > 2000:
        return False, "The question is longer than 2000 characters."
    if any(p.search(query) for p in _INJECTION):
        return False, "The question looks like an attempt to override the assistant's instructions."
    for label, pattern in _PII.items():
        if pattern.search(query):
            return False, f"The question appears to contain personal data ({label}). Please remove it."
    if any(_luhn(m.group()) for m in _CARD.finditer(query)):
        return False, "The question appears to contain a payment card number. Please remove it."
    return True, ""


def asks_for_advice(query: str) -> bool:
    return any(p.search(query) for p in _ADVICE)
