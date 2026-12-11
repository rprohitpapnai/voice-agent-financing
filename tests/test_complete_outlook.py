"""Tests for the 2-stage Brief -> Complete Financing Outlook flow."""

from __future__ import annotations

import unittest

from graph.workflow import VoiceWorkflow


class _CapGen:
    def __init__(self) -> None:
        self.directives: list[str] = []

    async def agenerate(self, *, system_instruction: str, state, node_instruction: str) -> str:
        self.directives.append(node_instruction)
        return "Got it, let's continue."


class TestCompleteFinancingOutlook(unittest.IsolatedAsyncioTestCase):
    async def test_brief_then_complete_outlook_collects_all_details_and_computes_foir(self) -> None:
        gen = _CapGen()
        wf = VoiceWorkflow(system_prompt="Cars Twenty Four assistant.", generator=gen)
        sid = "outlook-sess-1"

        # Stage 1: Brief core details
        s1 = await wf.ainvoke_turn(
            sid,
            "I am salaried, my bank is HDFC, and I am looking at a Swift for 8 lakh with 2 lakh down payment",
        )
        self.assertTrue(s1["call"].get("complete_outlook_offered"))
        self.assertIn("complete financing outlook", gen.directives[-1].lower())

        # Opt into Stage 2: Complete Financing Outlook
        s2 = await wf.ainvoke_turn(sid, "Yes, sure")
        self.assertEqual(s2["call"]["intent"], "start_complete_outlook")
        self.assertTrue(s2["call"]["complete_outlook_mode"])

        # Answer each complete-outlook question as prompted by QuestionEngine
        answers = {
            "collect_monthly_income": "80 thousand per month",
            "collect_car_year": "2018 model",
            "collect_city": "Pune",
            "collect_exchange_car": "Yes, I have an old car to exchange",
            "collect_existing_emis": "10 thousand per month",
            "collect_co_applicant": "Solo",
        }
        state = s2
        for _ in range(len(answers)):
            pending = state["call"].get("pending_task")
            self.assertIn(pending, answers)
            state = await wf.ainvoke_turn(sid, answers[pending])

        self.assertIsNone(state["call"].get("pending_task"))
        self.assertFalse(state["call"].get("complete_outlook_mode"))
        summary = state["call"].get("complete_outlook_summary")
        self.assertIsNotNone(summary)
        assert summary is not None
        self.assertEqual(summary["car_year"], 2018)
        self.assertEqual(summary["city"], "Pune")
        self.assertTrue(summary["has_exchange_car"])
        self.assertEqual(summary["co_applicant"], "solo")
        # 2018 model in 2026 is 8 yrs old -> indicative max tenure 4 yrs (48 months)
        self.assertEqual(summary["illustrative_tenure_months"], 48)
        self.assertGreater(summary["emi_to_income_pct"], 25.0)
        self.assertIn("COMPLETE FINANCING OUTLOOK", gen.directives[-1])
        self.assertIn("Exchange advantage", gen.directives[-1])


if __name__ == "__main__":
    unittest.main()
