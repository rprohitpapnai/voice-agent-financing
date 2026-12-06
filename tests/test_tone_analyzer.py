"""Tests for the customer tone analyzer and workflow integration."""

from __future__ import annotations

import unittest

from graph.nodes.llm_helper import build_state_context_block
from graph.workflow import VoiceWorkflow
from services.observability import ObservabilityService
from services.tone_analyzer import analyze_tone


class _EchoGenerator:
    """Minimal deterministic test generator that captures the state context block."""

    def __init__(self) -> None:
        self.last_state_block: str = ""

    async def agenerate(self, *, system_instruction: str, state, node_instruction: str) -> str:
        self.last_state_block = build_state_context_block(state)
        return "Sure, I can help with that."


class TestToneAnalyzer(unittest.TestCase):
    def test_detects_all_tone_categories(self) -> None:
        self.assertEqual(analyze_tone("I already told you my down payment twice!").tone, "frustrated")
        self.assertEqual(analyze_tone("Kitni baar bata diya, stop asking!").tone, "frustrated")
        self.assertEqual(analyze_tone("I am confused, samajh nahi aaya").tone, "confused")
        self.assertEqual(analyze_tone("I am in a hurry, just tell me the short version").tone, "rushed")
        self.assertEqual(analyze_tone("Are there any hidden charges? Is this safe?").tone, "skeptical")
        self.assertEqual(analyze_tone("Awesome, that sounds good, thank you so much!").tone, "positive")
        self.assertEqual(analyze_tone("I am looking at an 8 lakh car").tone, "neutral")

    def test_repeated_frustration_recommends_human_offer(self) -> None:
        first = analyze_tone("This is frustrating, you are not listening", prior_frustrated_turns=0)
        self.assertEqual(first.tone, "frustrated")
        self.assertFalse(first.should_offer_human)

        second = analyze_tone("Already told you twice, waste of time", prior_frustrated_turns=1)
        self.assertEqual(second.tone, "frustrated")
        self.assertTrue(second.should_offer_human)
        self.assertIn("human specialist", second.response_guidance)


class TestToneWorkflowIntegration(unittest.IsolatedAsyncioTestCase):
    async def test_workflow_tracks_tone_in_state_prompt_and_traces(self) -> None:
        gen = _EchoGenerator()
        obs = ObservabilityService()
        wf = VoiceWorkflow(
            system_prompt="You are a Cars Twenty Four financing assistant.",
            generator=gen,
            observability_service=obs,
        )

        state1 = await wf.ainvoke_turn("tone-sess-1", "I am confused about how EMI works")
        self.assertEqual(state1["call"]["customer_tone"], "confused")
        self.assertIn("Detected customer tone: confused", gen.last_state_block)

        state2 = await wf.ainvoke_turn("tone-sess-1", "I already told you, this is frustrating")
        self.assertEqual(state2["call"]["customer_tone"], "frustrated")
        self.assertEqual(state2["call"]["frustrated_turns"], 1)
        self.assertFalse(state2["call"]["offer_human_from_tone"])

        state3 = await wf.ainvoke_turn("tone-sess-1", "Stop asking, waste of time")
        self.assertEqual(state3["call"]["customer_tone"], "frustrated")
        self.assertEqual(state3["call"]["frustrated_turns"], 2)
        self.assertTrue(state3["call"]["offer_human_from_tone"])

        traces = obs.get_traces(session_id="tone-sess-1")
        self.assertEqual([t.customer_tone for t in traces], ["confused", "frustrated", "frustrated"])


if __name__ == "__main__":
    unittest.main()
