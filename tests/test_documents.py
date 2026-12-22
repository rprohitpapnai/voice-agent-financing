"""Tests for Phase 4: configurable QuestionEngine and dynamic DocumentChecklistEngine."""

from __future__ import annotations

import unittest
from datetime import date

from graph.state import make_field
from knowledge.metadata import DocumentSpec, LenderChecklistPolicy
from services.document_checklist import DocumentChecklistEngine
from services.question_engine import QuestionEngine


class TestDocumentChecklistEngine(unittest.TestCase):
    def test_produces_different_checklists_by_lender_and_employment_type(self) -> None:
        engine = DocumentChecklistEngine()

        bank_a_sal = engine.generate_checklist(
            lender_name="Partner Bank A", customer_category="salaried"
        )
        nbfc_b_sal = engine.generate_checklist(
            lender_name="Partner NBFC B", customer_category="salaried"
        )
        bank_a_se = engine.generate_checklist(
            lender_name="Partner Bank A", customer_category="self_employed"
        )
        nbfc_b_se = engine.generate_checklist(
            lender_name="Partner NBFC B", customer_category="self_employed"
        )

        self.assertIsNotNone(bank_a_sal)
        self.assertIsNotNone(nbfc_b_sal)
        self.assertIsNotNone(bank_a_se)
        self.assertIsNotNone(nbfc_b_se)
        assert bank_a_sal and nbfc_b_sal and bank_a_se and nbfc_b_se

        # Proves NO universal hardcoded statement period or document list
        self.assertEqual(engine.get_statement_period_note(bank_a_sal), "last 3 months")
        self.assertEqual(engine.get_statement_period_note(nbfc_b_sal), "last 6 months")
        self.assertEqual(engine.get_statement_period_note(bank_a_se), "last 6 months")
        self.assertEqual(engine.get_statement_period_note(nbfc_b_se), "last 12 months")

        sal_doc_ids = {i["doc_id"] for i in bank_a_sal["items"]}
        se_doc_ids = {i["doc_id"] for i in bank_a_se["items"]}
        self.assertIn("salary_slips_3m", sal_doc_ids)
        self.assertNotIn("itr_2y", sal_doc_ids)
        self.assertIn("itr_2y", se_doc_ids)
        self.assertIn("business_proof", se_doc_ids)

    def test_status_updates_and_preservation_across_regeneration(self) -> None:
        engine = DocumentChecklistEngine()
        checklist = engine.generate_checklist(
            lender_name="Partner Bank A", customer_category="salaried"
        )
        assert checklist is not None

        updated = engine.update_item_status(checklist, "bank_statement_3m", "customer_downloading")
        statuses = {i["doc_id"]: i["status"] for i in updated["items"]}
        self.assertEqual(statuses["bank_statement_3m"], "customer_downloading")
        self.assertEqual(statuses["pan_card"], "requested")

        # Regenerating preserves already-progressed status
        regenerated = engine.generate_checklist(
            lender_name="Partner Bank A",
            customer_category="salaried",
            existing_checklist=updated,
        )
        assert regenerated is not None
        regen_statuses = {i["doc_id"]: i["status"] for i in regenerated["items"]}
        self.assertEqual(regen_statuses["bank_statement_3m"], "customer_downloading")

        # Invalid status is rejected
        with self.assertRaises(ValueError):
            engine.update_item_status(updated, "pan_card", "not_a_real_status")  # type: ignore[arg-type]

    def test_filters_out_unapproved_or_expired_lender_policies(self) -> None:
        draft_policy = LenderChecklistPolicy(
            id="policy-draft",
            lender_name="Draft Lender",
            aliases=("draft lender",),
            product_name="Draft Loan",
            customer_category="salaried",
            documents=(
                DocumentSpec(
                    doc_id="pan_card",
                    name="PAN Card",
                    category="identity",
                    purpose="Identity check.",
                    required=True,
                ),
            ),
            policy_notes="",
            source="Test",
            owner="Ops",
            effective_date=date(2026, 1, 1),
            expiry_date=None,
            version="0.1",
            approval_status="draft",
            last_reviewed_date=date(2026, 1, 1),
        )
        expired_policy = LenderChecklistPolicy(
            id="policy-expired",
            lender_name="Expired Lender",
            aliases=("expired lender",),
            product_name="Old Loan",
            customer_category="salaried",
            documents=draft_policy.documents,
            policy_notes="",
            source="Test",
            owner="Ops",
            effective_date=date(2024, 1, 1),
            expiry_date=date(2025, 12, 31),
            version="0.9",
            approval_status="approved",
            last_reviewed_date=date(2024, 1, 1),
        )
        engine = DocumentChecklistEngine(policies=[draft_policy, expired_policy])
        self.assertIsNone(
            engine.generate_checklist(
                lender_name="Draft Lender",
                customer_category="salaried",
                as_of=date(2026, 12, 5),
            )
        )
        self.assertIsNone(
            engine.generate_checklist(
                lender_name="Expired Lender",
                customer_category="salaried",
                as_of=date(2026, 12, 5),
            )
        )


class TestQuestionEngine(unittest.TestCase):
    def test_respects_stage_dependencies_declines_and_uncertainty(self) -> None:
        qe = QuestionEngine()

        # Qualification starts with vehicle_price_inr (down_payment depends on it)
        r1 = qe.select_next_rule({}, {}, stage="qualification")
        self.assertIsNotNone(r1)
        assert r1 is not None
        self.assertEqual(r1.field_name, "vehicle_price_inr")

        # After price is captured, selects down_payment_inr
        customer = {"vehicle_price_inr": make_field(800_000)}
        r2 = qe.select_next_rule(customer, {}, stage="qualification")  # type: ignore[arg-type]
        assert r2 is not None
        self.assertEqual(r2.field_name, "down_payment_inr")

        # If down_payment is declined, skips to employment_type
        r3 = qe.select_next_rule(
            customer,  # type: ignore[arg-type]
            {"declined_fields": ["down_payment_inr"]},
            stage="qualification",
        )
        assert r3 is not None
        self.assertEqual(r3.field_name, "employment_type")

        # In documents stage, after employment_type is known, we ask bank_name (not dummy Partner A/B lenders)
        d1 = qe.select_next_rule({}, {}, stage="documents")
        assert d1 is not None
        self.assertEqual(d1.field_name, "employment_type")

        d2 = qe.select_next_rule(
            {"employment_type": make_field("salaried")},  # type: ignore[arg-type]
            {},
            stage="documents",
        )
        assert d2 is not None
        self.assertEqual(d2.field_name, "bank_name")

    def test_builds_repair_directives(self) -> None:
        qe = QuestionEngine()
        dp_rule = qe.get_rule_by_task("collect_down_payment")

        why = qe.build_repair_directive(repair_event="ask_why", rule=dp_rule)
        self.assertIsNotNone(why)
        assert why is not None
        self.assertIn("loan amount", why.lower())

        decline = qe.build_repair_directive(repair_event="decline", rule=dp_rule)
        assert decline is not None
        self.assertIn("respect their choice", decline.lower())

        limit = qe.build_repair_directive(
            repair_event="clarification_limit_reached", rule=dp_rule
        )
        assert limit is not None
        self.assertIn("human representative", limit.lower())


if __name__ == "__main__":
    unittest.main()
