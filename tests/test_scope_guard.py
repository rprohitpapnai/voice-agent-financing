"""Tests for strict financing-only scope guard and off-topic redirects."""

from __future__ import annotations

import unittest

from graph.workflow import VoiceWorkflow
from services.observability import ObservabilityService
from services.scope_guard import is_out_of_scope


class _StubGenerator:
    """Minimal stub that records whether the LLM was called."""

    def __init__(self) -> None:
        self.calls: int = 0

    async def agenerate(self, *, system_instruction: str, state, node_instruction: str) -> str:
        self.calls += 1
        return "EMI is your fixed monthly instalment for repaying your car loan."


class TestScopeGuardClassifier(unittest.TestCase):
    def test_flags_off_topic_queries(self) -> None:
        self.assertTrue(is_out_of_scope("Tell me a joke"))
        self.assertTrue(is_out_of_scope("Who won the cricket match yesterday?"))
        self.assertTrue(is_out_of_scope("What is the weather in Delhi today?"))
        self.assertTrue(is_out_of_scope("Write Python code to sort a list"))
        self.assertTrue(is_out_of_scope("Give me a biryani recipe"))
        self.assertTrue(is_out_of_scope("Can you help me with a home loan?"))

    def test_allows_financing_and_call_control_queries(self) -> None:
        self.assertFalse(is_out_of_scope("What is EMI?"))
        self.assertFalse(is_out_of_scope("EMI kya hota hai aur byaj kitna lagega?"))
        self.assertFalse(is_out_of_scope("What documents do you need for salaried?"))
        self.assertFalse(is_out_of_scope("I am looking at a Swift for 6 lakh"))
        self.assertFalse(is_out_of_scope("Hindi mein baat karein"))
        self.assertFalse(is_out_of_scope("Hold on a minute"))
        self.assertFalse(
            is_out_of_scope("20 percent", has_active_pending_task=True)
        )


class TestScopeGuardWorkflow(unittest.IsolatedAsyncioTestCase):
    async def test_answers_loan_query_and_redirects_off_topic_without_calling_llm(self) -> None:
        gen = _StubGenerator()
        obs = ObservabilityService()
        wf = VoiceWorkflow(
            system_prompt="You are a Cars Twenty Four financing assistant.",
            generator=gen,
            observability_service=obs,
        )

        # 1. Financing question ("what is EMI?") goes to finance node and answers
        s_emi = await wf.ainvoke_turn("scope-sess-1", "What is EMI?")
        self.assertEqual(s_emi["route"], "finance")
        self.assertEqual(gen.calls, 1)

        # 2. Off-topic question in English is deterministically redirected (no LLM call)
        s_off = await wf.ainvoke_turn("scope-sess-1", "Tell me a joke about cricket")
        self.assertEqual(s_off["route"], "conversation")
        self.assertEqual(s_off["call"]["intent"], "out_of_scope_redirect")
        self.assertEqual(gen.calls, 1)
        self.assertIn("Cars Twenty Four used-car financing", s_off["assistant_response"])

        # 3. Switch to Hindi and ask an off-topic question -> Hindi/Hinglish redirect
        await wf.ainvoke_turn("scope-sess-1", "Hindi mein")
        calls_before = gen.calls
        s_off_hi = await wf.ainvoke_turn("scope-sess-1", "Aaj ka mausam kaisa hai?")
        self.assertEqual(s_off_hi["call"]["intent"], "out_of_scope_redirect")
        self.assertEqual(gen.calls, calls_before)
        self.assertIn("Main sirf Cars Twenty Four", s_off_hi["assistant_response"])

        traces = obs.get_traces(session_id="scope-sess-1")
        intents = [t.intent for t in traces]
        self.assertEqual(intents.count("out_of_scope_redirect"), 2)


if __name__ == "__main__":
    unittest.main()
