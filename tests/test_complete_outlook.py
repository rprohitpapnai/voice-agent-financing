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

        # Stage 1: Brief core details (bank_name is NO LONGER asked in Stage 1!)
        s1 = await wf.ainvoke_turn(
            sid,
            "I am salaried and looking at a Swift for 8 lakh with 2 lakh down payment",
        )
        self.assertTrue(s1["call"].get("complete_outlook_offered"))
        self.assertIn("complete financing outlook", gen.directives[-1].lower())

        # Opt into Stage 2: Complete Financing Outlook (Trust Ladder: Easy -> Value -> Sensitive)
        s2 = await wf.ainvoke_turn(sid, "Yes, sure")
        self.assertEqual(s2["call"]["intent"], "start_complete_outlook")
        self.assertTrue(s2["call"]["complete_outlook_mode"])
        # Trust Ladder check: first Stage 2 question is car_year (easy), NOT income!
        self.assertEqual(s2["call"]["pending_task"], "collect_car_year")

        # Answer each of the 6 complete-outlook questions as prompted by QuestionEngine
        answers = {
            "collect_car_year": "2018 model",
            "collect_city": "Pune",
            "collect_exchange_car": "Yes, I have an old car to exchange",
            "collect_monthly_income": "80 thousand per month",
            "collect_existing_emis": "10 thousand per month",
            "collect_co_applicant": "With my son",
        }
        state = s2
        asked_order: list[str] = []
        for _ in range(len(answers)):
            pending = state["call"].get("pending_task")
            self.assertIn(pending, answers)
            asked_order.append(pending)
            state = await wf.ainvoke_turn(sid, answers[pending])

        # Verify Trust Ladder order: easy/value questions asked before sensitive income/EMIs
        self.assertLess(asked_order.index("collect_car_year"), asked_order.index("collect_monthly_income"))
        self.assertLess(asked_order.index("collect_exchange_car"), asked_order.index("collect_monthly_income"))

        # Regression check: "10 thousand per month" for existing EMIs must NOT overwrite 80,000 monthly_income_inr!
        self.assertEqual(state["customer"]["monthly_income_inr"]["value"], 80_000)
        self.assertEqual(state["customer"]["existing_emis_inr"]["value"], 10_000)

        self.assertIsNone(state["call"].get("pending_task"))
        self.assertFalse(state["call"].get("complete_outlook_mode"))
        summary = state["call"].get("complete_outlook_summary")
        self.assertIsNotNone(summary)
        assert summary is not None
        self.assertEqual(summary["car_year"], 2018)
        self.assertEqual(summary["city"], "Pune")
        self.assertTrue(summary["has_exchange_car"])
        self.assertEqual(summary["co_applicant"], "co_applicant")
        # 2018 model in 2026 is 8 yrs old -> indicative max tenure 4 yrs (48 months)
        self.assertEqual(summary["illustrative_tenure_months"], 48)
        self.assertGreater(summary["emi_to_income_pct"], 25.0)
        self.assertLess(summary["emi_to_income_pct"], 50.0)
        self.assertIn("COMPLETE FINANCING OUTLOOK", gen.directives[-1])
        self.assertIn("Exchange advantage", gen.directives[-1])

    async def test_stale_complete_outlook_offer_clears_and_stage2_resume_hints_exist(self) -> None:
        from graph.extractor import pending_task_resume_hint

        self.assertIsNotNone(pending_task_resume_hint("collect_city"))
        self.assertIsNotNone(pending_task_resume_hint("collect_existing_emis"))
        self.assertIsNotNone(pending_task_resume_hint("collect_co_applicant"))

        gen = _CapGen()
        wf = VoiceWorkflow(system_prompt="Cars Twenty Four assistant.", generator=gen)
        sid = "outlook-stale-1"

        s1 = await wf.ainvoke_turn(
            sid, "I am salaried and looking at a Swift for 8 lakh with 2 lakh down payment"
        )
        self.assertTrue(s1["call"].get("complete_outlook_offered"))

        # User asks a finance question instead of accepting -> offer clears
        s2 = await wf.ainvoke_turn(sid, "What is EMI?")
        self.assertFalse(s2["call"].get("complete_outlook_offered"))

        # Saying "okay" later must NOT hijack them into Stage 2
        s3 = await wf.ainvoke_turn(sid, "Okay")
        self.assertNotEqual(s3["call"].get("intent"), "start_complete_outlook")

    async def test_retired_pensioner_workflow_extra_care_docs_and_priority_human_handoff(self) -> None:
        from graph.nodes.llm_helper import build_state_context_block
        from services.handoff import HandoffService

        gen = _CapGen()
        handoff_svc = HandoffService()
        wf = VoiceWorkflow(
            system_prompt="Cars Twenty Four assistant.",
            generator=gen,
            handoff_service=handoff_svc,
        )
        sid = "retired-sess-1"

        # 1. Retired caller shares basics -> Stage 1 offers dedicated human specialist & extra care
        s1 = await wf.ainvoke_turn(
            sid, "I am retired and looking at a WagonR for 5 lakh with 1.5 lakh down payment"
        )
        self.assertEqual(s1["customer"]["employment_type"]["value"], "retired")
        self.assertIn("human specialist", gen.directives[-1].lower())
        self.assertIn("SENIOR / RETIRED EXTRA-CARE MODE", build_state_context_block(s1))

        # 2. Retired caller asks about documents -> gets PPO + 6-month pension statement + branch/human option
        s2 = await wf.ainvoke_turn(sid, "What documents do I need?")
        self.assertEqual(s2["route"], "documents")
        self.assertIn("PPO", gen.directives[-1])
        self.assertIn("passbook", gen.directives[-1].lower())
        self.assertIn("human specialist", gen.directives[-1].lower())

        # 3. Retired caller asks for a human -> handoff package flagged with priority_care=True
        s3 = await wf.ainvoke_turn(sid, "Please connect me to a human representative")
        self.assertEqual(s3["route"], "escalation")
        pkg = handoff_svc.get_latest_for_session(sid)
        self.assertIsNotNone(pkg)
        assert pkg is not None
        self.assertTrue(pkg.priority_care)
        self.assertIn("Senior / Retired", pkg.care_note or "")


if __name__ == "__main__":
    unittest.main()
