"""Real-time customer tone analyzer for the CARS24 AI Voice Agent.

Classifies each spoken turn into a customer tone label (neutral, frustrated,
confused, rushed, skeptical, or positive) with zero extra LLM latency, tracks
multi-turn frustration, and generates concise style guidance for the LLM.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

ToneLabel = Literal[
    "neutral",
    "frustrated",
    "confused",
    "rushed",
    "skeptical",
    "positive",
]

_FRUSTRATED_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "repeated_answer",
        re.compile(
            r"\b(?:already\s+(?:told|said|gave|answered)|i\s+just\s+(?:said|told)|"
            r"told\s+you\s+(?:twice|thrice|already|before)|"
            r"stop\s+asking|why\s+are\s+you\s+asking\s+again|"
            r"how\s+many\s+times|kitni\s+baar|bata\s+(?:toh\s+)?diya)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "strong_dissatisfaction",
        re.compile(
            r"\b(?:frustrat(?:ed|ing)|annoy(?:ed|ing)|irritat(?:ed|ing)|"
            r"useless|waste\s+of\s+time|ridiculous|terrible|worst|horrible|"
            r"nonsense|pathetic|fed\s+up|sick\s+of|not\s+listening|"
            r"listen\s+to\s+me|bekar|bakwas|dimag\s+kharab|pareshan)\b",
            re.IGNORECASE,
        ),
    ),
)

_CONFUSED_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "confusion_phrase",
        re.compile(
            r"\b(?:don'?t\s+understand|didn'?t\s+understand|not\s+clear|"
            r"confus(?:ed|ing)|what\s+do\s+you\s+mean|makes\s+no\s+sense|"
            r"too\s+complicated|lost\s+me|didn'?t\s+get\s+(?:that|it)|"
            r"samajh\s+nahi\s+aaya|kya\s+matlab|explain\s+simply)\b",
            re.IGNORECASE,
        ),
    ),
)

_RUSHED_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "urgency_phrase",
        re.compile(
            r"\b(?:in\s+a\s+(?:hurry|rush)|hurry\s+up|make\s+it\s+quick|"
            r"be\s+quick|quickly|short\s+version|just\s+tell\s+me|"
            r"straight\s+to\s+the\s+point|no\s+time|don'?t\s+have\s+(?:much\s+)?time|"
            r"keep\s+it\s+(?:short|brief)|jaldi|short\s+mein)\b",
            re.IGNORECASE,
        ),
    ),
)

_SKEPTICAL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "skepticism_phrase",
        re.compile(
            r"\b(?:is\s+(?:this|it)\s+(?:safe|legit|genuine|real)|"
            r"hidden\s+(?:fees?|charges?|costs?)|"
            r"why\s+should\s+i\s+(?:trust|share|give)|"
            r"sounds\s+(?:fishy|too\s+high|expensive)|"
            r"are\s+you\s+sure|pakka\s+na|koi\s+hidden)\b",
            re.IGNORECASE,
        ),
    ),
)

_POSITIVE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "positive_phrase",
        re.compile(
            r"\b(?:great|awesome|perfect|wonderful|super\s+helpful|very\s+helpful|"
            r"sounds\s+good|makes\s+sense|got\s+it\s+thanks|thank\s+you\s+so\s+much|"
            r"appreciate\s+it|bahut\s+badhiya|shukriya|sahi\s+hai)\b",
            re.IGNORECASE,
        ),
    ),
)

_TONE_GUIDANCE: dict[ToneLabel, str] = {
    "neutral": "Keep a warm, clear, and concise tone.",
    "frustrated": (
        "The customer sounds frustrated. Acknowledge briefly and calmly without being defensive, "
        "do not repeat previously answered questions, and give a direct helpful answer."
    ),
    "confused": (
        "The customer sounds confused. Slow down and explain in very simple, everyday words "
        "using one clear point at a time."
    ),
    "rushed": (
        "The customer is in a hurry. Give the shortest, most direct answer possible in one sentence."
    ),
    "skeptical": (
        "The customer sounds cautious or skeptical. Be transparent, reassuring, and factual "
        "without sounding pushy."
    ),
    "positive": "The customer sounds pleased. Match their warm, upbeat energy and move smoothly forward.",
}


@dataclass(frozen=True)
class ToneAnalysis:
    """Result of analyzing a single customer utterance."""

    tone: ToneLabel
    confidence: float
    signals: tuple[str, ...]
    response_guidance: str
    should_offer_human: bool = False


def _has_shouting(text: str) -> bool:
    """Detect emphatic ALL-CAPS shouting on multi-word utterances (ignoring acronyms)."""
    words = [w for w in re.findall(r"[A-Za-z]+", text) if len(w) >= 4]
    if len(words) < 3:
        return False
    upper_words = [w for w in words if w.isupper()]
    return len(upper_words) >= 3 and (len(upper_words) / len(words)) >= 0.7


def analyze_tone(
    user_text: str,
    *,
    prior_frustrated_turns: int = 0,
    clarification_attempts: int = 0,
) -> ToneAnalysis:
    """Analyze the customer's conversational tone from their latest utterance.

    Priority order: frustrated > skeptical > confused > rushed > positive > neutral.
    """
    text = (user_text or "").strip()
    if not text:
        return ToneAnalysis(
            tone="neutral",
            confidence=0.5,
            signals=(),
            response_guidance=_TONE_GUIDANCE["neutral"],
            should_offer_human=False,
        )

    signals: list[str] = []

    # 1. Frustration signals (highest priority)
    for label, pattern in _FRUSTRATED_PATTERNS:
        if pattern.search(text):
            signals.append(label)
    if _has_shouting(text) or text.count("!") >= 3:
        signals.append("emphatic_punctuation_or_caps")

    if signals:
        total_frustrated = prior_frustrated_turns + 1
        should_offer_human = total_frustrated >= 2
        guidance = _TONE_GUIDANCE["frustrated"]
        if should_offer_human:
            guidance += " Briefly offer to connect them with a Cars Twenty Four human specialist if they prefer."
        return ToneAnalysis(
            tone="frustrated",
            confidence=min(0.95, 0.75 + 0.1 * (len(signals) - 1)),
            signals=tuple(signals),
            response_guidance=guidance,
            should_offer_human=should_offer_human,
        )

    # 2. Skeptical / cautious signals
    for label, pattern in _SKEPTICAL_PATTERNS:
        if pattern.search(text):
            signals.append(label)
    if signals:
        return ToneAnalysis(
            tone="skeptical",
            confidence=0.8,
            signals=tuple(signals),
            response_guidance=_TONE_GUIDANCE["skeptical"],
        )

    # 3. Confused signals (or repeated clarification attempts)
    for label, pattern in _CONFUSED_PATTERNS:
        if pattern.search(text):
            signals.append(label)
    if signals or clarification_attempts >= 2:
        if clarification_attempts >= 2 and "repeated_clarification" not in signals:
            signals.append("repeated_clarification")
        return ToneAnalysis(
            tone="confused",
            confidence=0.8 if len(signals) > 0 else 0.65,
            signals=tuple(signals),
            response_guidance=_TONE_GUIDANCE["confused"],
        )

    # 4. Rushed / impatient signals
    for label, pattern in _RUSHED_PATTERNS:
        if pattern.search(text):
            signals.append(label)
    if signals:
        return ToneAnalysis(
            tone="rushed",
            confidence=0.8,
            signals=tuple(signals),
            response_guidance=_TONE_GUIDANCE["rushed"],
        )

    # 5. Positive signals
    for label, pattern in _POSITIVE_PATTERNS:
        if pattern.search(text):
            signals.append(label)
    if signals:
        return ToneAnalysis(
            tone="positive",
            confidence=0.8,
            signals=tuple(signals),
            response_guidance=_TONE_GUIDANCE["positive"],
        )

    return ToneAnalysis(
        tone="neutral",
        confidence=0.6,
        signals=(),
        response_guidance=_TONE_GUIDANCE["neutral"],
    )
