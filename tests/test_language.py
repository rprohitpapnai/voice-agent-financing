"""Tests for bilingual greeting and English/Hindi/Hinglish language matching."""

from __future__ import annotations

import unittest

from app.config import Settings
from graph.workflow import VoiceWorkflow
from services.language import (
    build_language_instruction,
    detect_language_preference,
    is_language_selection_only,
)


class _CapturingGenerator:
    """Captures the last state and directive passed by graph nodes."""

    def __init__(self) -> None:
        self.last_directive: str = ""
        self.last_language: str = ""

    async def agenerate(self, *, system_instruction: str, state, node_instruction: str) -> str:
        self.last_directive = node_instruction
        self.last_language = (state.get("call") or {}).get("preferred_language") or "en"
        return "Bilkul, aap kaunsi car dekh rahe hain?" if self.last_language != "en" else "Sure, which car are you looking at?"


class TestLanguageMatching(unittest.TestCase):
    def test_default_greeting_is_bilingual(self) -> None:
        s = Settings(deepgram_api_key="a", google_api_key="b", cartesia_api_key="c")
        self.assertIn("English", s.greeting_text)
        self.assertIn("Hindi", s.greeting_text)

    def test_detects_explicit_and_automatic_language_preferences(self) -> None:
        self.assertEqual(detect_language_preference("Hindi mein baat karein"), ("hi", True))
        self.assertEqual(detect_language_preference("English please", "hi"), ("en", True))
        self.assertEqual(detect_language_preference("Hinglish chalega"), ("hinglish", True))
        self.assertEqual(detect_language_preference("मुझे 8 लाख की गाड़ी चाहिए"), ("hi", False))
        self.assertEqual(
            detect_language_preference("Mujhe 8 lakh ki gaadi chahiye, EMI kitna hoga?"),
            ("hinglish", False),
        )
        # Persists chosen language on neutral/numeric follow-ups
        self.assertEqual(detect_language_preference("8 lakh", "hi"), ("hi", False))
        self.assertTrue(is_language_selection_only("Hindi please"))
        self.assertTrue(is_language_selection_only("English"))
        self.assertFalse(is_language_selection_only("Hindi mein batao 8 lakh car ka EMI"))

    def test_language_instruction_matches_preference(self) -> None:
        self.assertIn("Hindi", build_language_instruction("hi"))
        self.assertIn("Hinglish", build_language_instruction("hinglish"))
        self.assertIn("English", build_language_instruction("en"))


class TestLanguageWorkflowIntegration(unittest.IsolatedAsyncioTestCase):
    async def test_opening_language_choice_persists_across_turns(self) -> None:
        gen = _CapturingGenerator()
        wf = VoiceWorkflow(
            system_prompt="You are a Cars Twenty Four financing assistant.",
            generator=gen,
        )

        s1 = await wf.ainvoke_turn("lang-sess-1", "Hindi mein")
        self.assertEqual(s1["call"]["preferred_language"], "hi")
        self.assertEqual(s1["call"]["intent"], "language_selected")
        self.assertEqual(gen.last_language, "hi")

        # Next turn with just numbers keeps Hindi preference active
        s2 = await wf.ainvoke_turn("lang-sess-1", "8 lakh")
        self.assertEqual(s2["call"]["preferred_language"], "hi")
        self.assertEqual(gen.last_language, "hi")

        # Explicit switch back to English updates immediately
        s3 = await wf.ainvoke_turn("lang-sess-1", "Actually let's switch to English")
        self.assertEqual(s3["call"]["preferred_language"], "en")
        self.assertEqual(gen.last_language, "en")


if __name__ == "__main__":
    unittest.main()
