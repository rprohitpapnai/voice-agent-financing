"""Language preference detection (English, Hindi, Hinglish) for voice turns."""

from __future__ import annotations

import re
from typing import Literal

LanguagePreference = Literal["en", "hinglish", "hi"]

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")

_EXPLICIT_ENGLISH_RE = re.compile(
    r"\b(?:english|in\s+english|english\s+please|english\s+mein|speak\s+english|"
    r"continue\s+in\s+english|angrezi)\b",
    re.IGNORECASE,
)

_EXPLICIT_HINGLISH_RE = re.compile(
    r"\b(?:hinglish|mix\s+of\s+hindi\s+and\s+english|both\s+hindi\s+and\s+english)\b",
    re.IGNORECASE,
)

_EXPLICIT_HINDI_RE = re.compile(
    r"(?:\b(?:hindi|in\s+hindi|hindi\s+please|hindi\s+mein|hindi\s+me|hindi\s+hi|"
    r"hindi\s+baat|baat\s+karein|baat\s+kijiye)\b|हिंदी|हिन्दी)",
    re.IGNORECASE,
)

_LANGUAGE_ONLY_RE = re.compile(
    r"^\s*(?:please\s+)?(?:in\s+)?(?:english|hindi|hinglish|हिंदी|हिन्दी)"
    r"(?:\s+(?:please|mein|me|hi|only|works?|is\s+fine|chalega|theek\s+hai|baat\s+karein))*"
    r"[\s!.,?]*$",
    re.IGNORECASE,
)

_ROMAN_HINDI_WORDS = frozenset(
    {
        "aap",
        "aapka",
        "aapki",
        "aaya",
        "baat",
        "bahut",
        "bata",
        "bataiye",
        "batao",
        "chalega",
        "chahiye",
        "dekh",
        "dedh",
        "dhai",
        "diya",
        "gaadi",
        "gadi",
        "haan",
        "hai",
        "hain",
        "hoga",
        "hogi",
        "hum",
        "jaldi",
        "kaise",
        "karna",
        "karein",
        "kaunsi",
        "ke",
        "kijiye",
        "kitna",
        "kitni",
        "kya",
        "liye",
        "mahine",
        "mein",
        "mera",
        "meri",
        "mujhe",
        "nahi",
        "namaste",
        "paanch",
        "pakka",
        "raha",
        "rahe",
        "rupaye",
        "saal",
        "sahi",
        "samajh",
        "shukriya",
        "theek",
        "toh",
        "yaar",
    }
)

_WORD_RE = re.compile(r"[a-zA-Z]+")


def is_language_selection_only(user_text: str) -> bool:
    """Return True when the customer is just answering the opening language prompt."""
    return bool(_LANGUAGE_ONLY_RE.match(user_text or ""))


def detect_language_preference(
    user_text: str,
    current_preference: LanguagePreference | None = None,
) -> tuple[LanguagePreference, bool]:
    """Detect whether the customer wants English, Hinglish, or Hindi.

    Returns ``(language_preference, explicitly_switched)``.
    """
    text = (user_text or "").strip()
    fallback: LanguagePreference = current_preference or "en"
    if not text:
        return fallback, False

    if _EXPLICIT_HINGLISH_RE.search(text):
        return "hinglish", True
    if _EXPLICIT_HINDI_RE.search(text):
        return "hi", True
    if _EXPLICIT_ENGLISH_RE.search(text):
        return "en", True

    # Automatic detection from Devanagari script
    if _DEVANAGARI_RE.search(text):
        return "hi", False

    # Automatic detection from Romanized Hindi words (2+ matches avoids false positives)
    words = [w.lower() for w in _WORD_RE.findall(text)]
    hindi_hits = sum(1 for w in words if w in _ROMAN_HINDI_WORDS)
    if hindi_hits >= 2:
        return ("hi" if fallback == "hi" else "hinglish"), False

    return fallback, False


def build_language_instruction(preference: str | None) -> str:
    """Return a clear LLM directive so every reply matches the customer's language."""
    if preference == "hi":
        return (
            "LANGUAGE: Reply in warm, natural conversational Hindi written in clean Roman script "
            "(Hinglish-friendly for clear voice pronunciation, e.g., 'Bilkul, aap kaunsi car dekh rahe hain aur budget kitna hai?'). "
            "Keep standard finance words like EMI, down payment, PAN, Aadhaar, and Cars Twenty Four as-is. "
            "Do NOT reply in pure English."
        )
    if preference == "hinglish":
        return (
            "LANGUAGE: Reply in natural conversational Hinglish (friendly everyday Hindi mixed with "
            "simple English finance terms like EMI, down payment, Cars Twenty Four) written in Roman script "
            "for smooth voice playback."
        )
    return "LANGUAGE: Reply in clear, natural English."
