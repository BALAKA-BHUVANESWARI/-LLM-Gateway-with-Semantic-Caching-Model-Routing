"""Rule-based query complexity classifier (Phase 3, Step A).

A transparent additive score: each signal adds or subtracts points and is recorded as a reason,
so every routing decision can be explained. label = "hard" when score >= HARD_THRESHOLD.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

HARD_THRESHOLD = 2

_CODE_BLOCK = re.compile(r"```|\bdef \w+\(|\bclass \w+|\bSELECT\b.+\bFROM\b|Traceback|\w+\(.*\)\s*[:{]", re.S)
_CODING_TASK = re.compile(
    r"\b(write|implement|create|build|refactor|debug|optimi[sz]e|review|fix)\b.{0,40}"
    r"\b(function|program|script|class|algorithm|query|code|parser|test suite|unit tests?|dockerfile|regex|regular expression)\b"
    r"|\b(debug|refactor|optimi[sz]e)\b",
    re.I,
)
_REASONING = re.compile(
    r"\b(prove|proof|derive|derivation|step[- ]by[- ]step|walk me through|justify|critique|critically|"
    r"analy[sz]e|evaluate|assess|compare|contrast|trade-?offs?|pros and cons|strengths and weaknesses|"
    r"design|architecture|architect|propose|recommend|plan|strategy|reason through|why does|why do|"
    r"complexity|scalab|consistency|concurrency|distributed|in detail|comprehensive)\b",
    re.I,
)
_MULTI_STEP = re.compile(r"\b(first|then|after that|finally|and then|followed by|including|step \d)\b|^\s*\d+[.)]\s", re.I | re.M)
_EASY_STARTS = re.compile(
    r"^\s*(what is|what's|what are|who is|who was|who wrote|who painted|who discovered|define|translate|spell|"
    r"how many|when was|which|name|list|convert|is it|is a|hi\b|hello|thanks|say )",
    re.I,
)


@dataclass
class Classification:
    label: str                      # "easy" | "hard"
    classifier: str                 # "rules" | "ml"
    score: float                    # rules: additive score; ml: P(hard)
    reasons: list[str] = field(default_factory=list)
    confidence: float | None = None  # ml only: max class probability


def classify_rules(text: str) -> Classification:
    words = len(text.split())
    score, reasons = 0, []

    def add(points: int, reason: str) -> None:
        nonlocal score
        score += points
        reasons.append(f"{reason}({points:+d})")

    if words > 60:
        add(2, "very_long")
    elif words > 25:
        add(1, "long")
    elif words <= 8:
        add(-1, "very_short")

    if _CODE_BLOCK.search(text):
        add(2, "code_present")
    if _CODING_TASK.search(text):
        add(2, "coding_task")
    hits = len(set(m.group(0).lower() for m in _REASONING.finditer(text)))
    if hits:
        add(min(hits, 2) * 2, f"reasoning_keywords[{hits}]")
    if text.count("?") >= 2 or len(_MULTI_STEP.findall(text)) >= 2:
        add(1, "multi_step")
    if _EASY_STARTS.search(text) and hits == 0:
        add(-2, "simple_question_form")

    return Classification("hard" if score >= HARD_THRESHOLD else "easy", "rules", float(score), reasons)
