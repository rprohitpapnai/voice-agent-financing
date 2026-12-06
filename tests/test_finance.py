"""Independent tests for Phase 3: EMI calculator, approved FAQ retrieval, and bank guides."""

from __future__ import annotations

import unittest
from datetime import date

from knowledge.ingestion import load_bank_guides, load_finance_faqs
from knowledge.metadata import BankPortalGuide, BankRetrievalMethod, KnowledgeItem
from knowledge.retrieval import FinanceKnowledgeRetriever
from services.finance_calculator import (
    DEFAULT_DEMO_ANNUAL_RATE_PCT,
    DEFAULT_DEMO_TENURE_MONTHS,
    calculate_emi,
    calculate_emi_from_vehicle,
)
from services.portal_guidance import BankPortalGuidanceService


class TestEMICalculator(unittest.TestCase):
    def test_standard_reducing_balance_at_10_percent_demo_rate(self) -> None:
        result = calculate_emi_from_vehicle(
            vehicle_price_inr=800_000,
            down_payment_inr=150_000,
            annual_interest_rate_pct=DEFAULT_DEMO_ANNUAL_RATE_PCT,
            tenure_months=DEFAULT_DEMO_TENURE_MONTHS,
        )
        self.assertEqual(result.principal_inr, 650_000)
        self.assertEqual(result.annual_interest_rate_pct, 10.0)
        self.assertEqual(result.tenure_months, 60)
        self.assertEqual(result.monthly_emi_inr, 13_811)
        self.assertEqual(result.total_payable_inr, 828_635)
        self.assertEqual(result.total_interest_inr, 178_635)
        self.assertTrue(result.is_illustrative)
        self.assertIn("illustrative", result.to_spoken_summary().lower())

    def test_known_benchmark_10_lakh_at_12_percent_for_12_months(self) -> None:
        result = calculate_emi(
            principal_inr=1_000_000,
            annual_interest_rate_pct=12.0,
            tenure_months=12,
        )
        self.assertEqual(result.monthly_emi_inr, 88_849)
        self.assertEqual(result.total_payable_inr, 1_066_185)
        self.assertEqual(result.total_interest_inr, 66_185)

    def test_zero_interest_rate_handled_separately(self) -> None:
        result = calculate_emi(
            principal_inr=600_000,
            annual_interest_rate_pct=0.0,
            tenure_months=60,
        )
        self.assertEqual(result.monthly_emi_inr, 10_000)
        self.assertEqual(result.total_payable_inr, 600_000)
        self.assertEqual(result.total_interest_inr, 0)

    def test_rejects_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            calculate_emi(principal_inr=0, annual_interest_rate_pct=10.0, tenure_months=60)
        with self.assertRaises(ValueError):
            calculate_emi(principal_inr=500_000, annual_interest_rate_pct=-1.0, tenure_months=60)
        with self.assertRaises(ValueError):
            calculate_emi(principal_inr=500_000, annual_interest_rate_pct=45.0, tenure_months=60)
        with self.assertRaises(ValueError):
            calculate_emi(principal_inr=500_000, annual_interest_rate_pct=10.0, tenure_months=3)
        with self.assertRaises(ValueError):
            calculate_emi(principal_inr=500_000, annual_interest_rate_pct=10.0, tenure_months=200)
        with self.assertRaises(ValueError):
            calculate_emi_from_vehicle(vehicle_price_inr=500_000, down_payment_inr=500_000)
        with self.assertRaises(ValueError):
            calculate_emi_from_vehicle(vehicle_price_inr=500_000, down_payment_inr=-10_000)


class TestKnowledgeRetrieval(unittest.TestCase):
    def test_demo_faqs_load_with_complete_governance_metadata(self) -> None:
        items = load_finance_faqs()
        self.assertGreaterEqual(len(items), 20)
        for item in items:
            self.assertEqual(item.approval_status, "approved")
            self.assertTrue(item.source)
            self.assertTrue(item.owner)
            self.assertTrue(item.version)
            self.assertIn("SAMPLE", item.sample_notice)

    def test_retrieves_grounded_faqs_for_key_topics(self) -> None:
        retriever = FinanceKnowledgeRetriever()

        fee_hits = retriever.retrieve("What is a processing fee?")
        self.assertTrue(fee_hits)
        self.assertEqual(fee_hits[0].item.id, "faq-processing-fee")

        prepay_hits = retriever.retrieve("Are there foreclosure or prepayment charges?")
        self.assertTrue(prepay_hits)
        self.assertEqual(prepay_hits[0].item.id, "faq-prepayment-foreclosure")

        cibil_hits = retriever.retrieve("Does my CIBIL credit score matter?")
        self.assertTrue(cibil_hits)
        self.assertEqual(cibil_hits[0].item.id, "faq-credit-score")

        approve_hits = retriever.retrieve("Can you approve my loan right now?")
        self.assertTrue(approve_hits)
        self.assertEqual(approve_hits[0].item.id, "faq-cannot-approve")

    def test_filters_out_unapproved_future_and_expired_items(self) -> None:
        items = [
            KnowledgeItem(
                id="approved-active",
                topic="charges_and_fees",
                question="What is a processing fee?",
                answer="Approved active answer.",
                keywords=("processing fee",),
                source="Test",
                owner="Finance",
                institution="CARS24",
                customer_category="all",
                effective_date=date(2026, 1, 1),
                expiry_date=date(2026, 12, 31),
                version="1.0",
                approval_status="approved",
                last_reviewed_date=date(2026, 1, 1),
            ),
            KnowledgeItem(
                id="draft-item",
                topic="charges_and_fees",
                question="What is a processing fee?",
                answer="Draft unapproved answer.",
                keywords=("processing fee",),
                source="Test",
                owner="Finance",
                institution="CARS24",
                customer_category="all",
                effective_date=date(2026, 1, 1),
                expiry_date=None,
                version="1.1-draft",
                approval_status="draft",
                last_reviewed_date=date(2026, 1, 1),
            ),
            KnowledgeItem(
                id="expired-item",
                topic="charges_and_fees",
                question="What is a processing fee?",
                answer="Expired old policy.",
                keywords=("processing fee",),
                source="Test",
                owner="Finance",
                institution="CARS24",
                customer_category="all",
                effective_date=date(2024, 1, 1),
                expiry_date=date(2025, 12, 31),
                version="0.9",
                approval_status="approved",
                last_reviewed_date=date(2024, 1, 1),
            ),
            KnowledgeItem(
                id="future-item",
                topic="charges_and_fees",
                question="What is a processing fee?",
                answer="Not effective yet.",
                keywords=("processing fee",),
                source="Test",
                owner="Finance",
                institution="CARS24",
                customer_category="all",
                effective_date=date(2027, 6, 1),
                expiry_date=None,
                version="2.0",
                approval_status="approved",
                last_reviewed_date=date(2026, 12, 1),
            ),
        ]
        retriever = FinanceKnowledgeRetriever(items=items)
        hits = retriever.retrieve("What is a processing fee?", as_of=date(2026, 12, 5))
        self.assertEqual([h.item.id for h in hits], ["approved-active"])


class TestBankPortalGuidance(unittest.TestCase):
    def test_loads_major_indian_banks_and_matches_aliases(self) -> None:
        service = BankPortalGuidanceService()
        banks = service.supported_banks()
        self.assertIn("HDFC Bank", banks)
        self.assertIn("State Bank of India", banks)
        self.assertIn("ICICI Bank", banks)

        sbi = service.get_bank_guide("sbi")
        self.assertIsNotNone(sbi)
        assert sbi is not None
        self.assertEqual(sbi.bank_name, "State Bank of India")
        self.assertTrue(any("passbook" in m.document_type for m in sbi.methods))

    def test_passbook_preference_prioritizes_passbook_methods(self) -> None:
        service = BankPortalGuidanceService()
        prompt_text = service.format_guidance_for_prompt("HDFC Bank", prefer_passbook=True)
        first_method_line = [
            line for line in prompt_text.splitlines() if line.startswith("1.")
        ][0]
        self.assertIn("passbook", first_method_line.lower())

    def test_unknown_bank_returns_safe_non_hallucinating_fallback(self) -> None:
        service = BankPortalGuidanceService()
        self.assertIsNone(service.get_bank_guide("Unknown Local Co-op Bank"))
        fallback = service.format_guidance_for_prompt("Unknown Local Co-op Bank")
        self.assertIn("Do NOT invent app menu paths", fallback)

    def test_unapproved_bank_guide_is_excluded(self) -> None:
        draft_guide = BankPortalGuide(
            id="draft-bank",
            bank_name="Draft Bank",
            aliases=("draft",),
            official_domain="draft.example",
            methods=(
                BankRetrievalMethod(
                    channel="mobile_app",
                    label="Draft App",
                    document_type="bank_statement_pdf",
                    official_url=None,
                    steps=("Open app",),
                ),
            ),
            safety_note="Never share OTP.",
            source="Test",
            owner="Ops",
            effective_date=date(2026, 1, 1),
            expiry_date=None,
            version="0.1",
            approval_status="draft",
            last_reviewed_date=date(2026, 1, 1),
        )
        service = BankPortalGuidanceService(guides=[draft_guide])
        self.assertIsNone(service.get_bank_guide("Draft Bank"))


class TestReverseEMIAndNeutralComparison(unittest.IsolatedAsyncioTestCase):
    def test_reverse_emi_is_exact_inverse_of_forward_emi(self) -> None:
        from services.finance_calculator import (
            calculate_affordable_budget,
            calculate_emi,
            compare_emi_by_tenures,
        )

        # Forward EMI for ₹6,00,000 @ 10% for 60 months is ₹12,748
        fwd = calculate_emi(principal_inr=600_000, annual_interest_rate_pct=10.0, tenure_months=60)
        rev = calculate_affordable_budget(
            target_monthly_emi_inr=fwd.monthly_emi_inr,
            down_payment_inr=150_000,
            annual_interest_rate_pct=10.0,
            tenure_months=60,
        )
        self.assertAlmostEqual(rev.max_loan_amount_inr, 600_000, delta=200)
        self.assertAlmostEqual(rev.indicative_car_budget_inr, 750_000, delta=200)

        # Neutral 3-year vs 5-year comparison
        comp = compare_emi_by_tenures(
            vehicle_price_inr=800_000,
            down_payment_inr=200_000,
            tenures_months=(36, 60),
            annual_interest_rate_pct=10.0,
        )
        self.assertEqual(len(comp.options), 2)
        self.assertGreater(comp.options[0].monthly_emi_inr, comp.options[1].monthly_emi_inr)
        self.assertLess(comp.options[0].total_interest_inr, comp.options[1].total_interest_inr)
        summary = comp.to_neutral_spoken_summary()
        self.assertIn("3 years", summary)
        self.assertIn("5 years", summary)
        self.assertNotIn("you should choose", summary.lower())

    async def test_workflow_handles_reverse_emi_and_neutral_comparison(self) -> None:
        from graph.workflow import VoiceWorkflow

        captured: list[str] = []

        class _CapGen:
            async def agenerate(self, *, system_instruction: str, state, node_instruction: str) -> str:
                captured.append(node_instruction)
                return "Here is the neutral illustrative estimate."

        wf = VoiceWorkflow(
            system_prompt="You are a Cars Twenty Four financing assistant.",
            generator=_CapGen(),
        )

        # 1. Reverse-EMI query
        s_rev = await wf.ainvoke_turn(
            "rev-sess-1", "I can pay 15,000 per month, what car budget fits?"
        )
        self.assertEqual(s_rev["route"], "finance")
        self.assertIsNotNone(s_rev["call"]["last_reverse_emi"])
        self.assertIn("REVERSE-EMI", captured[-1])
        self.assertIn("NEUTRAL", captured[-1])

        # 2. Forward EMI + neutral tenure comparison
        s_cmp = await wf.ainvoke_turn(
            "cmp-sess-1", "Compare EMI for 8 lakh car with 2 lakh down payment for 3 vs 5 years"
        )
        self.assertEqual(s_cmp["route"], "finance")
        comp_state = s_cmp["call"]["last_emi_comparison"]
        self.assertIsNotNone(comp_state)
        self.assertEqual([o["tenure_months"] for o in comp_state["options"]], [36, 60])
        self.assertIn("NEUTRAL", captured[-1])

        # 3. Follow-up tenure ("for 6 years") immediately recalculates at 10% illustrative rate
        s_6yr = await wf.ainvoke_turn("cmp-sess-1", "Tell me for 6 years")
        self.assertEqual(s_6yr["route"], "finance")
        self.assertIsNotNone(s_6yr["call"]["last_emi_calculation"])
        self.assertEqual(s_6yr["call"]["last_emi_calculation"]["tenure_months"], 72)
        self.assertEqual(s_6yr["call"]["last_emi_calculation"]["annual_interest_rate_pct"], 10.0)
        self.assertIn("10% per year", captured[-1])

        # 4. Eligibility question triggers optional existing-EMI & income check
        s_elig = await wf.ainvoke_turn("cmp-sess-1", "Am I eligible for this loan?")
        self.assertEqual(s_elig["route"], "finance")
        self.assertEqual(s_elig["call"]["intent"], "eligibility_check")
        self.assertIn("ELIGIBILITY CHECK GUIDANCE", captured[-1])
        self.assertIn("running monthly EMIs", captured[-1])


if __name__ == "__main__":
    unittest.main()
