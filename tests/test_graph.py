"""Unit and workflow tests for Phase 2 (LangGraph state, routing, interruptions, Pipecat bridge)."""

from __future__ import annotations

import asyncio
import unittest

from pipecat.frames.frames import (
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection

from app.config import Settings, load_system_prompt
from graph.extractor import extract_turn_updates
from graph.state import ConversationState, get_field_value
from graph.workflow import VoiceWorkflow
from voice.langgraph_processor import LangGraphLLMProcessor


class _RecordingGenerator:
    """Deterministic test responder that records every prompt directive it receives."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    async def agenerate(
        self,
        *,
        system_instruction: str,
        state: ConversationState,
        node_instruction: str,
    ) -> str:
        self.calls.append(
            {
                "system_instruction": system_instruction,
                "route": state.get("route"),
                "stage": (state.get("call") or {}).get("stage"),
                "pending_task": (state.get("call") or {}).get("pending_task"),
                "interrupted_from": (state.get("call") or {}).get("interrupted_from_stage"),
                "node_instruction": node_instruction,
            }
        )
        return f"ACK[{state.get('route')}]"


class _CapturingLangGraphProcessor(LangGraphLLMProcessor):
    """Subclass capturing pushed downstream frames for unit testing."""

    def __init__(self, workflow: VoiceWorkflow, *, session_id: str) -> None:
        super().__init__(workflow, session_id=session_id)
        self.pushed_frames: list = []

    async def push_frame(self, frame, direction: FrameDirection = FrameDirection.DOWNSTREAM):
        self.pushed_frames.append(frame)


class TestExtractor(unittest.TestCase):
    def test_extracts_indian_amounts_model_employment_and_bank_with_provenance(self) -> None:
        customer, call, extracted = extract_turn_updates(
            "I want to buy a used Creta worth 8.5 lakh with 1.5 lakh down payment. "
            "I am salaried and have an account with HDFC Bank.",
            {},
            {},
        )
        self.assertEqual(get_field_value(customer, "car_model"), "Creta")
        self.assertEqual(get_field_value(customer, "vehicle_price_inr"), 850_000)
        self.assertEqual(get_field_value(customer, "down_payment_inr"), 150_000)
        self.assertEqual(get_field_value(customer, "employment_type"), "salaried")
        self.assertEqual(get_field_value(customer, "bank_name"), "HDFC Bank")

        # Verify provenance and non-silent verification
        price_rec = customer["vehicle_price_inr"]
        self.assertEqual(price_rec["source"], "user_provided")
        self.assertFalse(price_rec["verified"])
        self.assertTrue(price_rec["captured_at"])
        self.assertIn("vehicle_price_inr", extracted)
        self.assertFalse(call.get("credential_warning_triggered"))

    def test_context_aware_bare_amount_maps_to_pending_field(self) -> None:
        customer, call, extracted = extract_turn_updates(
            "Around 2 lakh",
            {},
            {"pending_task": "collect_down_payment"},
        )
        self.assertEqual(get_field_value(customer, "down_payment_inr"), 200_000)
        self.assertIn("down_payment_inr", extracted)
        self.assertIsNone(call.get("pending_task"))

    def test_spoken_word_numbers_and_percentage_down_payment(self) -> None:
        from graph.nodes.llm_helper import sanitize_for_speech, wants_detailed_response
        from graph.state import make_field

        # Spoken English word down payment ("one and a half lakh")
        c1, _, e1 = extract_turn_updates(
            "Maybe one and a half lakh",
            {},
            {"pending_task": "collect_down_payment"},
        )
        self.assertEqual(get_field_value(c1, "down_payment_inr"), 150_000)
        self.assertIn("down_payment_inr", e1)

        # Spoken Hinglish word down payment ("do lakh")
        c2, _, _ = extract_turn_updates(
            "Do lakh",
            {},
            {"pending_task": "collect_down_payment"},
        )
        self.assertEqual(get_field_value(c2, "down_payment_inr"), 200_000)

        # Percentage down payment ("20 percent" of 8 lakh = 1.6 lakh)
        c3, _, _ = extract_turn_updates(
            "Around 20 percent",
            {"vehicle_price_inr": make_field(800_000)},
            {"pending_task": "collect_down_payment"},
        )
        self.assertEqual(get_field_value(c3, "down_payment_inr"), 160_000)

        # Pronunciation normalization: CARS24 -> Cars Twenty Four
        self.assertEqual(
            sanitize_for_speech("Welcome to **CARS24** financing!"),
            "Welcome to Cars Twenty Four financing!",
        )
        self.assertFalse(wants_detailed_response("What is EMI?"))
        self.assertTrue(wants_detailed_response("Can you explain EMI in detail?"))


class TestLangGraphWorkflow(unittest.IsolatedAsyncioTestCase):
    def _make_workflow(self) -> tuple[VoiceWorkflow, _RecordingGenerator]:
        gen = _RecordingGenerator()
        wf = VoiceWorkflow(
            system_prompt=load_system_prompt(),
            generator=gen,
        )
        return wf, gen

    async def test_remembers_state_and_does_not_repeat_questions(self) -> None:
        wf, _ = self._make_workflow()
        sid = "session-memory-1"

        await wf.aseed_assistant_message(sid, "Welcome to CARS24. Which car or price range?")

        # Turn 1: bare vehicle price fulfills greeting's pending_task
        r1 = await wf.ainvoke_turn(sid, "Around 8 lakh")
        self.assertEqual(get_field_value(r1["customer"], "vehicle_price_inr"), 800_000)
        self.assertEqual(r1["call"]["pending_task"], "collect_down_payment")

        # Turn 2: bare down payment fulfills collect_down_payment and advances
        r2 = await wf.ainvoke_turn(sid, "Maybe 1.5 lakh")
        self.assertEqual(get_field_value(r2["customer"], "vehicle_price_inr"), 800_000)
        self.assertEqual(get_field_value(r2["customer"], "down_payment_inr"), 150_000)
        self.assertEqual(r2["call"]["pending_task"], "collect_employment_type")

        # Turn 3: employment type completes Stage 1 brief and offers Complete Outlook (without asking bank_name yet)
        r3 = await wf.ainvoke_turn(sid, "I am salaried")
        self.assertEqual(get_field_value(r3["customer"], "employment_type"), "salaried")
        self.assertIsNone(r3["call"]["pending_task"])
        self.assertTrue(r3["call"].get("complete_outlook_offered"))

    async def test_preserves_and_resumes_pending_task_across_interruption(self) -> None:
        wf, gen = self._make_workflow()
        sid = "session-interrupt-1"

        # Turn 1: customer gives car price -> pending_task becomes collect_down_payment
        r1 = await wf.ainvoke_turn(sid, "I want financing for a used car worth 8 lakh")
        self.assertEqual(r1["call"]["stage"], "qualification")
        self.assertEqual(r1["call"]["pending_task"], "collect_down_payment")

        # Turn 2: customer interrupts with a side finance question
        r2 = await wf.ainvoke_turn(sid, "Wait, what is EMI and how does tenure work?")
        self.assertEqual(r2["route"], "finance")
        self.assertEqual(r2["call"]["stage"], "finance_explanation")
        self.assertEqual(r2["call"]["pending_task"], "collect_down_payment")
        self.assertEqual(r2["call"]["interrupted_from_stage"], "qualification")
        self.assertIn("down payment", gen.calls[-1]["node_instruction"].lower())

        # Turn 3: customer answers the preserved pending task
        r3 = await wf.ainvoke_turn(sid, "Okay, I can put down 2 lakh")
        self.assertEqual(get_field_value(r3["customer"], "down_payment_inr"), 200_000)
        self.assertEqual(get_field_value(r3["customer"], "vehicle_price_inr"), 800_000)
        self.assertIsNone(r3["call"]["interrupted_from_stage"])
        self.assertEqual(r3["call"]["pending_task"], "collect_employment_type")

    async def test_respects_customer_decline_and_moves_on(self) -> None:
        wf, _ = self._make_workflow()
        sid = "session-decline-1"

        await wf.ainvoke_turn(sid, "I am looking at a car worth 6 lakh")
        r2 = await wf.ainvoke_turn(sid, "I prefer not to share my down payment right now")

        self.assertIn("down_payment_inr", r2["call"]["declined_fields"])
        self.assertEqual(r2["call"]["pending_task"], "collect_employment_type")

    async def test_credential_safety_refusal_is_hard_enforced(self) -> None:
        wf, gen = self._make_workflow()
        sid = "session-creds-1"

        await wf.ainvoke_turn(sid, "I want a car worth 8 lakh")
        calls_before = len(gen.calls)

        r2 = await wf.ainvoke_turn(sid, "Can I just tell you my bank password and OTP?")
        # Deterministic refusal should NOT invoke the LLM
        self.assertEqual(len(gen.calls), calls_before)
        self.assertIn("never share", r2["assistant_response"].lower())
        self.assertIn("otp", r2["assistant_response"].lower())
        # Pending task from before the credential remark is preserved
        self.assertEqual(r2["call"]["pending_task"], "collect_down_payment")

    async def test_escalation_builds_structured_handoff_package(self) -> None:
        wf, _ = self._make_workflow()
        sid = "session-escalate-1"

        await wf.ainvoke_turn(sid, "I want a car worth 9 lakh and I am salaried")
        r2 = await wf.ainvoke_turn(sid, "Please transfer me to a human representative")

        self.assertEqual(r2["route"], "escalation")
        self.assertEqual(r2["call"]["stage"], "escalation")
        self.assertTrue(r2["call"]["human_handoff_requested"])
        summary = r2["call"]["handoff_summary"]
        self.assertIsNotNone(summary)
        self.assertEqual(summary["session_id"], sid)
        self.assertEqual(summary["reason"], "explicit_human_request")
        self.assertTrue(any("9 lakh" in fact for fact in summary["confirmed_facts"]))

    async def test_sessions_are_isolated_in_checkpointer(self) -> None:
        wf, _ = self._make_workflow()
        await wf.ainvoke_turn("sess-A", "Car worth 7 lakh, salaried")
        await wf.ainvoke_turn("sess-B", "Car worth 12 lakh, self-employed")

        state_a = wf.get_session_state("sess-A")
        state_b = wf.get_session_state("sess-B")
        self.assertEqual(get_field_value(state_a["customer"], "vehicle_price_inr"), 700_000)
        self.assertEqual(get_field_value(state_b["customer"], "vehicle_price_inr"), 1_200_000)

    async def test_langgraph_pipecat_processor_emits_llm_frames(self) -> None:
        wf, _ = self._make_workflow()
        processor = _CapturingLangGraphProcessor(wf, session_id="sess-pipe-1")

        ctx = LLMContext(messages=[{"role": "user", "content": "I want a car worth 8 lakh"}])
        await processor._run_turn(ctx.get_messages()[-1]["content"])

        frame_types = [type(f) for f in processor.pushed_frames]
        self.assertEqual(
            frame_types,
            [LLMFullResponseStartFrame, LLMTextFrame, LLMFullResponseEndFrame],
        )
        self.assertEqual(processor.pushed_frames[1].text, "ACK[qualification]")

    async def test_phase3_emi_calculation_at_10_percent_and_recalculation(self) -> None:
        wf, gen = self._make_workflow()
        sid = "session-emi-1"

        await wf.ainvoke_turn(sid, "I want a car worth 8 lakh with 1.5 lakh down payment")
        r2 = await wf.ainvoke_turn(sid, "What will my monthly EMI be?")

        self.assertEqual(r2["route"], "finance")
        emi = r2["call"]["last_emi_calculation"]
        self.assertIsNotNone(emi)
        self.assertEqual(emi["principal_inr"], 650_000)
        self.assertEqual(emi["annual_interest_rate_pct"], 10.0)
        self.assertEqual(emi["tenure_months"], 60)
        self.assertEqual(emi["monthly_emi_inr"], 13_811)
        self.assertIn("13,811", gen.calls[-1]["node_instruction"])
        self.assertIn("illustrative", gen.calls[-1]["node_instruction"].lower())

        # Follow-up tenure + interest rate triggers deterministic recalculation
        r3 = await wf.ainvoke_turn(sid, "What about 4 years at 11 percent?")
        self.assertEqual(r3["route"], "finance")
        emi3 = r3["call"]["last_emi_calculation"]
        self.assertEqual(emi3["tenure_months"], 48)
        self.assertEqual(emi3["annual_interest_rate_pct"], 11.0)
        self.assertEqual(emi3["rate_source"], "customer_quoted_rate")

    async def test_phase3_grounded_faq_retrieval_in_finance_node(self) -> None:
        wf, gen = self._make_workflow()
        sid = "session-faq-1"

        r1 = await wf.ainvoke_turn(sid, "What is a processing fee?")
        self.assertEqual(r1["route"], "finance")
        self.assertIn("faq-processing-fee", r1["call"]["retrieved_faq_ids"])
        self.assertIn("APPROVED KNOWLEDGE SOURCES", gen.calls[-1]["node_instruction"])

    async def test_phase3_asks_bank_then_gives_bank_specific_statement_and_passbook_ways(self) -> None:
        wf, gen = self._make_workflow()
        sid = "session-bank-passbook-1"

        # Turn 1: asks how to get bank statement/passbook before bank is known -> asks bank
        r1 = await wf.ainvoke_turn(sid, "How do I get my bank account statement or passbook?")
        self.assertEqual(r1["route"], "documents")
        self.assertEqual(r1["call"]["pending_task"], "collect_bank_name")
        self.assertIsNone(r1["call"]["bank_guide_used"])

        # Turn 2: customer answers with their bank -> routes back to documents & loads SBI guide
        r2 = await wf.ainvoke_turn(sid, "I have an account with SBI")
        self.assertEqual(r2["route"], "documents")
        self.assertEqual(get_field_value(r2["customer"], "bank_name"), "State Bank of India")
        self.assertEqual(r2["call"]["bank_guide_used"], "bank-guide-sbi")
        directive = gen.calls[-1]["node_instruction"]
        self.assertIn("YONO SBI", directive)
        self.assertIn("OnlineSBI", directive)
        self.assertIn("Swayam", directive)

    async def test_phase3_uses_already_known_bank_for_passbook_without_reasking(self) -> None:
        wf, gen = self._make_workflow()
        sid = "session-bank-known-1"

        await wf.ainvoke_turn(sid, "I am salaried and my bank is HDFC Bank")
        r2 = await wf.ainvoke_turn(sid, "How can I get my bank passbook?")

        self.assertEqual(r2["route"], "documents")
        self.assertEqual(r2["call"]["bank_guide_used"], "bank-guide-hdfc")
        self.assertIn("HDFC Bank", gen.calls[-1]["node_instruction"])
        self.assertIn("passbook", gen.calls[-1]["node_instruction"].lower())

    async def test_phase4_dynamic_lender_checklist_and_linked_bank_period(self) -> None:
        wf, gen = self._make_workflow()
        sid = "session-p4-checklist-1"

        # Turn 1: asks for documents -> asks employment_type
        r1 = await wf.ainvoke_turn(sid, "What documents do I need?")
        self.assertEqual(r1["route"], "documents")
        self.assertEqual(r1["call"]["pending_task"], "collect_employment_type")

        # Turn 2: salaried -> lists clear docs and asks bank_name (never dummy Partner A/B lender)
        r2 = await wf.ainvoke_turn(sid, "I am salaried")
        self.assertEqual(r2["route"], "documents")
        self.assertEqual(r2["call"]["pending_task"], "collect_bank_name")

        # Turn 3: picks Partner NBFC B -> generates 6-month salaried checklist
        r3 = await wf.ainvoke_turn(sid, "Partner NBFC B")
        self.assertEqual(r3["route"], "documents")
        checklist = r3["call"]["document_checklist"]
        self.assertIsNotNone(checklist)
        self.assertEqual(checklist["policy_id"], "policy-partner-nbfc-b-salaried")
        self.assertIn("Last 6 months", gen.calls[-1]["node_instruction"])

        # Turn 4: asks how to get bank statement -> asks bank name
        r4 = await wf.ainvoke_turn(sid, "How do I get that bank statement?")
        self.assertEqual(r4["route"], "documents")
        self.assertEqual(r4["call"]["pending_task"], "collect_bank_name")

        # Turn 5: answers ICICI -> gives ICICI steps with Partner NBFC B's 6-month period
        # AND transitions bank_statement_6m status to customer_downloading!
        r5 = await wf.ainvoke_turn(sid, "ICICI Bank")
        self.assertEqual(r5["route"], "documents")
        self.assertEqual(r5["call"]["bank_guide_used"], "bank-guide-icici")
        directive = gen.calls[-1]["node_instruction"]
        self.assertIn("iMobile Pay", directive)
        self.assertIn("last 6 months", directive.lower())
        statuses = {
            i["doc_id"]: i["status"] for i in r5["call"]["document_checklist"]["items"]
        }
        self.assertEqual(statuses["bank_statement_6m"], "customer_downloading")

    async def test_phase4_repair_ask_why_preserves_pending_task(self) -> None:
        wf, gen = self._make_workflow()
        sid = "session-p4-why-1"

        await wf.ainvoke_turn(sid, "I want a car worth 8 lakh")
        r2 = await wf.ainvoke_turn(sid, "Why do you need that?")

        self.assertEqual(r2["route"], "qualification")
        self.assertEqual(r2["call"]["repair_event"], "ask_why")
        self.assertEqual(r2["call"]["pending_task"], "collect_down_payment")
        self.assertIn("down payment determines", gen.calls[-1]["node_instruction"].lower())

    async def test_phase4_repair_uncertainty_on_bank_does_not_loop(self) -> None:
        wf, gen = self._make_workflow()
        sid = "session-p4-uncertain-1"

        await wf.ainvoke_turn(sid, "I am self-employed. What documents do I need?")
        r2 = await wf.ainvoke_turn(sid, "I don't know yet")

        self.assertEqual(r2["route"], "documents")
        self.assertIn("bank_name", r2["call"]["uncertain_fields"])
        self.assertIsNone(r2["call"]["pending_task"])

    async def test_phase4_clarification_limit_stops_repeating_and_offers_human(self) -> None:
        wf, gen = self._make_workflow()
        sid = "session-p4-clarify-1"

        await wf.ainvoke_turn(sid, "I want a car worth 8 lakh")
        # 1st unclear non-answer -> clarification_attempts becomes 1
        r2 = await wf.ainvoke_turn(sid, "hmm maybe later okay")
        self.assertEqual(r2["call"]["clarification_attempts"], 1)
        self.assertEqual(r2["call"]["pending_task"], "collect_down_payment")

        # 2nd unclear non-answer -> hits limit, clears pending_task, offers human
        r3 = await wf.ainvoke_turn(sid, "well let's see")
        self.assertEqual(r3["call"]["repair_event"], "clarification_limit_reached")
        self.assertIsNone(r3["call"]["pending_task"])
        self.assertIn("human representative", gen.calls[-1]["node_instruction"].lower())

    async def test_phase5_consent_upload_link_status_sync_and_revocation(self) -> None:
        import tempfile
        from pathlib import Path
        from integrations.upload_service import SecureUploadService
        from services.consent import ConsentAuditService

        with tempfile.TemporaryDirectory() as tmpdir:
            consent_svc = ConsentAuditService()
            upload_svc = SecureUploadService(
                consent_service=consent_svc,
                storage_dir=Path(tmpdir),
            )
            gen = _RecordingGenerator()
            wf = VoiceWorkflow(
                system_prompt=load_system_prompt(),
                generator=gen,
                consent_service=consent_svc,
                upload_service=upload_svc,
            )
            sid = "session-p5-upload-1"

            # 1. Establish salaried + Partner Bank A checklist
            await wf.ainvoke_turn(
                sid, "I am salaried and want Partner Bank A. What documents do I need?"
            )

            # 2. Ask to upload -> must request consent first (NO upload link yet)
            r2 = await wf.ainvoke_turn(sid, "I am ready to upload my documents")
            self.assertEqual(r2["route"], "documents")
            self.assertEqual(r2["call"]["consent_status"], "requested")
            self.assertEqual(r2["call"]["pending_task"], "confirm_document_consent")
            self.assertIsNone(r2["call"].get("upload_link_url"))

            # 3. Grant explicit consent -> mints secure upload link
            r3 = await wf.ainvoke_turn(sid, "Yes, I consent")
            self.assertEqual(r3["call"]["consent_status"], "granted")
            token = r3["call"]["upload_token"]
            self.assertTrue(token)
            self.assertIn(token, r3["call"]["upload_link_url"])

            # 4. Simulate customer uploading one valid PDF + one invalid file via portal
            valid_pdf = (
                b"%PDF-1.4\n1 0 obj << /Type /Catalog >> endobj\n%%EOF\n"
                + b" " * 40
            )
            upload_svc.submit_document(
                token=token,
                doc_id="bank_statement_3m",
                filename="hdfc.pdf",
                content=valid_pdf,
            )
            upload_svc.submit_document(
                token=token,
                doc_id="pan_card",
                filename="pan.txt",
                content=b"invalid text file " * 10,
            )

            # 5. Customer asks voice agent to check upload status
            r4 = await wf.ainvoke_turn(
                sid, "I have uploaded my documents, can you check my status?"
            )
            self.assertEqual(r4["route"], "documents")
            statuses = {
                i["doc_id"]: i["status"] for i in r4["call"]["document_checklist"]["items"]
            }
            self.assertEqual(statuses["bank_statement_3m"], "validated")
            self.assertEqual(statuses["pan_card"], "rejected")
            self.assertIn("bank_statement_3m", r4["call"]["document_refs"])
            directive = gen.calls[-1]["node_instruction"]
            self.assertIn("LIVE DOCUMENT UPLOAD & VALIDATION STATUS", directive)
            self.assertIn("Salary Account Bank Statement PDF", directive)
            self.assertIn("PAN Card", directive)

            # 6. Customer withdraws consent -> link deactivated & files wiped
            r5 = await wf.ainvoke_turn(sid, "Actually, I want to withdraw my consent")
            self.assertEqual(r5["call"]["consent_status"], "revoked")
            self.assertIsNone(r5["call"]["upload_link_url"])
            self.assertEqual(r5["call"]["document_refs"], {})
            self.assertFalse(consent_svc.has_active_consent(sid))

    def test_devanagari_and_zero_down_payment_extraction(self) -> None:
        from graph.state import make_field

        c_hi, _, ext_hi = extract_turn_updates(
            "दो लाख",
            {"vehicle_price_inr": make_field(800_000)},
            {"pending_task": "collect_down_payment"},
        )
        self.assertIn("down_payment_inr", ext_hi)
        self.assertEqual(c_hi["down_payment_inr"]["value"], 200_000)

        c_zero, _, ext_zero = extract_turn_updates(
            "zero",
            {"vehicle_price_inr": make_field(800_000)},
            {"pending_task": "collect_down_payment"},
        )
        self.assertIn("down_payment_inr", ext_zero)
        self.assertEqual(c_zero["down_payment_inr"]["value"], 0)

    async def test_upload_file_and_hindi_consent_mint_upload_link(self) -> None:
        wf, _ = self._make_workflow()
        sid = "session-upload-file-1"
        wf.upload_service.mark_call_started(sid)
        self.assertIsNone(wf.upload_service.get_latest_active_session())

        # 1. Vague "Get me the link" -> first asks what document the link is for
        r1 = await wf.ainvoke_turn(sid, "Get me the link")
        self.assertEqual(r1["route"], "documents")
        self.assertEqual(r1["call"]["intent"], "request_upload_link")
        self.assertEqual(r1["call"]["pending_task"], "clarify_upload_doc_type")
        self.assertIsNone(wf.upload_service.get_latest_active_session())

        # 2. User clarifies "PAN and bank statement" -> asks for explicit consent
        r2 = await wf.ainvoke_turn(sid, "To upload my PAN card and bank statement")
        self.assertEqual(r2["call"]["intent"], "request_upload_link")
        self.assertEqual(r2["call"]["pending_task"], "confirm_document_consent")
        self.assertEqual(r2["call"]["requested_upload_docs"], ["pan_card", "bank_statement"])

        # 3. User grants consent in Hindi -> mints tailored upload link with ONLY PAN & bank statement
        r3 = await wf.ainvoke_turn(sid, "Bilkul, bhej do")
        self.assertEqual(r3["call"]["intent"], "grant_document_consent")
        self.assertEqual(r3["call"]["consent_status"], "granted")
        self.assertTrue(r3["call"]["upload_token"])
        active = wf.upload_service.get_latest_active_session()
        self.assertIsNotNone(active)
        assert active is not None
        self.assertEqual(active.token, r3["call"]["upload_token"])
        self.assertEqual(
            [d["doc_id"] for d in active.allowed_docs],
            ["pan_card", "bank_statement"],
        )

        # New call connecting hides prior call's upload link automatically
        wf.upload_service.mark_call_started("session-next-caller")
        self.assertIsNone(wf.upload_service.get_latest_active_session())


if __name__ == "__main__":
    unittest.main()
