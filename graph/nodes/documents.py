"""Documents node: dynamic lender checklists, repair handling & bank statement/passbook guidance."""

from __future__ import annotations

import re

from graph.extractor import pending_task_resume_hint
from graph.nodes.llm_helper import ResponseGenerator
from graph.state import ConversationState, get_field_value
from knowledge.retrieval import FinanceKnowledgeRetriever
from services.document_checklist import DocumentChecklistEngine
from services.portal_guidance import BankPortalGuidanceService
from services.question_engine import QuestionEngine, RepairEvent

_STATEMENT_OR_PASSBOOK_RE = re.compile(
    r"\b(?:bank\s+statement|account\s+statement|statement|passbook|"
    r"e[\s-]*passbook|mpassbook|download|how\s+(?:do\s+i|to|can\s+i)\s+get|"
    r"bank\s+app|net\s*banking|portal|pdf)\b",
    re.IGNORECASE,
)

_PASSBOOK_FOCUS_RE = re.compile(
    r"\b(?:passbook|e[\s-]*passbook|mpassbook)\b",
    re.IGNORECASE,
)


def make_documents_node(
    system_prompt: str,
    generator: ResponseGenerator,
    *,
    faq_retriever: FinanceKnowledgeRetriever,
    portal_guidance: BankPortalGuidanceService,
    checklist_engine: DocumentChecklistEngine,
    question_engine: QuestionEngine,
):
    """Build the Phase 4 dynamic document-checklist & bank-retrieval guidance node."""

    async def documents_node(state: ConversationState) -> ConversationState:
        call = dict(state.get("call") or {})
        customer = state.get("customer") or {}
        user_text = (state.get("latest_user_message") or "").strip()
        intent = call.get("intent", "document_guidance")

        employment = get_field_value(customer, "employment_type")
        preferred_lender = get_field_value(customer, "preferred_lender")
        bank = get_field_value(customer, "bank_name")
        declined = set(call.get("declined_fields") or [])
        uncertain = set(call.get("uncertain_fields") or [])

        pending_task = call.get("pending_task")
        interrupted_from = call.get("interrupted_from_stage")
        repair_event: RepairEvent = call.get("repair_event") or "none"  # type: ignore[assignment]
        repair_target_task = call.get("repair_target_task")
        target_rule = question_engine.get_rule_by_task(repair_target_task)

        # 1. Retrieve approved document FAQs
        faq_matches = faq_retriever.retrieve(
            user_text,
            top_k=2,
            customer_category=employment,
        )
        call["retrieved_faq_ids"] = [m.item.id for m in faq_matches]
        call["bank_guide_used"] = None

        notes: list[str] = [
            "Answer in short, clear spoken sentences suitable for a phone call (no markdown or bullets).",
            "Make clear that exact document requirements and statement periods depend on the lender "
            "and employment profile and may change — never claim a universal statement period.",
            "Never ask for bank passwords, PINs, CVV, or OTPs.",
        ]

        # 2. Handle conversation repair (ask_why / repeat_request / clarification limit)
        if repair_event in ("ask_why", "repeat_request"):
            repair_note = question_engine.build_repair_directive(
                repair_event=repair_event,
                rule=target_rule,
                last_question=call.get("last_question_asked"),
            )
            if repair_note:
                notes.append(repair_note)
            response = await generator.agenerate(
                system_instruction=system_prompt,
                state=state,
                node_instruction="\n".join(notes),
            )
            call["last_question_asked"] = response
            return {
                "call": call,
                "assistant_response": response,
                "messages": [{"role": "assistant", "content": response}],
            }

        if repair_event == "clarification_limit_reached":
            repair_note = question_engine.build_repair_directive(
                repair_event=repair_event,
                rule=target_rule,
            )
            if repair_note:
                notes.append(repair_note)
            call["pending_task"] = None
            response = await generator.agenerate(
                system_instruction=system_prompt,
                state=state,
                node_instruction="\n".join(notes),
            )
            call["last_question_asked"] = response
            return {
                "call": call,
                "assistant_response": response,
                "messages": [{"role": "assistant", "content": response}],
            }

        if repair_event in ("decline", "uncertain"):
            repair_note = question_engine.build_repair_directive(
                repair_event=repair_event,
                rule=target_rule,
            )
            if repair_note:
                notes.append(repair_note)

        if faq_matches:
            faq_lines = ["=== APPROVED DOCUMENT KNOWLEDGE ==="]
            for match in faq_matches:
                item = match.item
                faq_lines.append(f"[{item.id}]: Q: {item.question} A: {item.answer}")
            notes.append("\n".join(faq_lines))

        # 3. Refresh dynamic checklist whenever both employment_type and preferred_lender are known
        active_checklist = call.get("document_checklist")
        if employment and preferred_lender:
            generated = checklist_engine.generate_checklist(
                lender_name=preferred_lender,
                customer_category=employment,
                existing_checklist=active_checklist,  # type: ignore[arg-type]
            )
            if generated is not None:
                active_checklist = generated
                call["document_checklist"] = generated

        # 4. Check if customer wants bank statement / passbook retrieval guidance
        wants_bank_retrieval = (
            intent == "bank_statement_guidance"
            or bool(_STATEMENT_OR_PASSBOOK_RE.search(user_text))
        )
        prefer_passbook = bool(_PASSBOOK_FOCUS_RE.search(user_text))

        if wants_bank_retrieval:
            if not bank and "bank_name" not in declined and "bank_name" not in uncertain:
                call["pending_task"] = "collect_bank_name"
                call["interrupted_from_stage"] = None
                notes.append(
                    "The customer wants to get their bank statement or passbook, but you do not "
                    "know their bank yet. Briefly reassure them you can share the official ways "
                    "to get their statement PDF or passbook, and ask ONE clear question: "
                    "which bank do they hold their main account with?"
                )
            elif bank:
                guide = portal_guidance.get_bank_guide(bank)
                call["bank_guide_used"] = guide.id if guide else "generic_fallback"
                bank_block = portal_guidance.format_guidance_for_prompt(
                    bank,
                    prefer_passbook=prefer_passbook,
                )
                notes.append(f"=== BANK-SPECIFIC STATEMENT & PASSBOOK GUIDANCE ===\n{bank_block}")

                # Link lender checklist's required statement period directly into bank guidance
                period_note = checklist_engine.get_statement_period_note(active_checklist)  # type: ignore[arg-type]
                if period_note and active_checklist:
                    notes.append(
                        f"Based on their active {active_checklist['lender_name']} checklist, "
                        f"tell them to select the {period_note} date range when downloading."
                    )
                    # Advance banking document status to customer_downloading
                    for item in active_checklist.get("items") or []:
                        if item.get("category") == "banking" and item.get("status") == "requested":
                            active_checklist = checklist_engine.update_item_status(
                                active_checklist,  # type: ignore[arg-type]
                                item["doc_id"],
                                "customer_downloading",
                            )
                            call["document_checklist"] = active_checklist
                            break

                notes.append(
                    f"Clearly explain the main official ways for {bank} to get their bank statement "
                    "PDF or passbook (mobile app / e-passbook, net banking, or branch passbook) "
                    "in concise voice-friendly phrasing, and ask which method they would like "
                    "step-by-step help with."
                )
                if not (pending_task and interrupted_from):
                    call["pending_task"] = None
            else:
                notes.append(
                    "The customer declined or is unsure about their bank name. Share safe general "
                    "guidance: they can download a PDF statement from their bank's official mobile "
                    "app or net-banking site, or update their passbook at the branch, and upload "
                    "only through the approved secure link."
                )
        else:
            # 5. Dynamic lender/product document checklist flow
            if active_checklist is not None:
                notes.append(
                    "=== DYNAMIC LENDER DOCUMENT CHECKLIST ===\n"
                    + checklist_engine.format_checklist_for_prompt(active_checklist)  # type: ignore[arg-type]
                )
                notes.append(
                    "Present the required documents and briefly explain why each is needed. "
                    "Mention optional items briefly if relevant."
                )
            elif employment and ("preferred_lender" in uncertain or "preferred_lender" in declined):
                # Customer hasn't picked a lender yet — highlight that requirements vary by lender
                # and offer a clearly labelled sample checklist so they can start preparing.
                sample_lenders = ", ".join(checklist_engine.supported_lenders())
                notes.append(
                    f"The customer is {employment.replace('_', '-')} and hasn't chosen a specific "
                    f"lender yet (available sample lenders: {sample_lenders}). Explain that exact "
                    "documents and bank statement periods differ by lender (for example, 3 months "
                    "versus 6 or 12 months depending on the lender), summarize the main categories "
                    "for their profile, and ask if they'd like to preview a sample checklist for "
                    "Partner Bank A or Partner NBFC B."
                )
            elif employment:
                lenders_list = ", ".join(checklist_engine.supported_lenders())
                notes.append(
                    f"Tailor a brief overview for a {employment.replace('_', '-')} customer "
                    "(identity/address proof, relevant income proof, and bank statements) and "
                    f"note that exact rules vary across lenders ({lenders_list})."
                )

            if bank and active_checklist is not None:
                notes.append(
                    f"Mention that since they bank with {bank}, you can also walk them through "
                    f"getting their {bank} statement PDF or passbook next."
                )

            # Preserve pending task if customer interrupted from another workflow stage
            if pending_task and interrupted_from:
                resume_hint = pending_task_resume_hint(pending_task)
                if resume_hint:
                    notes.append(
                        f"After answering their document question, smoothly return to the pending step "
                        f"and {resume_hint}."
                    )
            else:
                next_rule = question_engine.select_next_rule(
                    customer,  # type: ignore[arg-type]
                    call,  # type: ignore[arg-type]
                    stage="documents",
                )
                if next_rule is not None:
                    call["pending_task"] = next_rule.task_id
                    notes.append(f"End with ONE clear question: {next_rule.question_hint}")
                else:
                    call["pending_task"] = None
                    notes.append(
                        "Ask if they would like step-by-step guidance to obtain their bank "
                        "statement or passbook, or have questions about any document."
                    )

        response = await generator.agenerate(
            system_instruction=system_prompt,
            state=state,
            node_instruction="\n".join(notes),
        )
        call["last_question_asked"] = response
        return {
            "call": call,
            "assistant_response": response,
            "messages": [{"role": "assistant", "content": response}],
        }

    return documents_node
