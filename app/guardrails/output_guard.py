"""Decide how much an answer can be trusted before it is returned.

Two independent signals: the Critic's judgement (a model), and a plain code
check that every figure in the answer appears in the evidence.
"""

from __future__ import annotations

import re

DISCLAIMER = ("This information comes from the indexed documents and is for information only. "
              "It is not investment advice.")

REJECTED_TEXT = ("I could not produce a reliable answer from the indexed documents, so the draft was withheld. "
                 "Try rephrasing the question or adding the relevant document.")

_NUMBER = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")
_CITATION = re.compile(r"\[\d+(?:\s*,\s*\d+)*\]")
# the "26" in "FY2025-26" is part of a year range, not a figure
_YEAR_RANGE = re.compile(r"((?:19|20)\d{2})\s*[-\u2010-\u2015/]\s*\d{2}(?!\d|[,.]\d)")


def _numbers(text: str) -> list[tuple[str, float, int]]:
    found = []
    for raw in _NUMBER.findall(_YEAR_RANGE.sub(r"\1", _CITATION.sub(" ", text))):
        clean = raw.replace(",", "").rstrip(".")
        found.append((raw.rstrip(",."), float(clean), len(clean.partition(".")[2])))
    return found


def ungrounded_numbers(answer: str, evidence: str) -> list[str]:
    """Figures in the answer that appear nowhere in the evidence.

    Allows rounding and a thousand-fold unit change (4,820 million = 4.82 billion).
    Small counts and years are ignored.
    """
    known = {value for _, value, _ in _numbers(evidence)}
    # figures glued to letters in the sources, such as FY2024, still count as seen
    known |= {float(m) for m in re.findall(r"\d+(?:\.\d+)?", evidence.replace(",", ""))}
    missing = []
    for raw, value, decimals in _numbers(answer):
        if decimals == 0 and (value <= 12 or 1900 <= value <= 2100):
            continue
        tolerance = 0.5 * 10 ** -decimals + 1e-9
        if not any(abs(k * scale - value) <= tolerance for k in known for scale in (1, 0.001, 1000)):
            missing.append(raw)
    return list(dict.fromkeys(missing))


def assess(draft: str, critique: dict, evidence: str, threshold: float) -> dict:
    """Return {status, answer, warnings}. status: verified | needs_review | unverified | rejected."""
    verdict = critique.get("verdict", "UNVERIFIED")
    warnings: list[str] = []

    if verdict == "FAIL":
        return {"status": "rejected", "answer": REJECTED_TEXT, "warnings": ["The Critic rejected the draft."]}

    status = "verified"
    if verdict == "UNVERIFIED":
        status = "unverified"
        warnings.append("The Critic could not check this answer. Verify it against the sources.")
    else:
        score = critique.get("faithfulness_score")
        if verdict != "PASS":
            status = "needs_review"
            warnings.append("The Critic still had concerns after the allowed revisions.")
        if score is None or score < threshold:
            status = "needs_review"
            warnings.append("The Critic's faithfulness score is low or missing.")
        if critique.get("unsupported_claims"):
            status = "needs_review"
            warnings += [f"Not supported by the sources: {c}" for c in critique["unsupported_claims"][:5]]

    missing = ungrounded_numbers(draft, evidence)
    if missing:
        status = "needs_review" if status == "verified" else status
        warnings.append("Figures not found in the sources or calculations: " + ", ".join(missing[:8]))

    return {"status": status, "answer": draft, "warnings": warnings}
