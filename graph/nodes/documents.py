"""Documents node: grounded document FAQs + bank-specific statement/passbook guidance."""

from __future__ import annotations

import re

from graph.extractor import pending_task_resume_hint
from graph.nodes.llm_helper import ResponseGenerator
from graph.state import ConversationState, get_field_value
from knowledge.retrieval import FinanceKnowledgeRetriever
from services.portal_guidance import BankPortalGuidanceService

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
):
    """Build the document-requirements & bank-specific retrieval guidance node."""

    async def documents_node(state: ConversationState) -> ConversationState:
        call = dict(state.get("call") or {})
        customer = state.get("customer") or {}
        user_text = (state.get("latest_user_message") or "").strip()
        intent = call.get("intent", "document_guidance")

        employment = get_field_value(customer, "employment_type")
        bank = get_field_value(customer, "bank_name")
        declined = set(call.get("declined_fields") or [])

        pending_task = call.get("pending_task")
        interrupted_from = call.get("interrupted_from_stage")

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

        if faq_matches:
            faq_lines = ["=== APPROVED DOCUMENT KNOWLEDGE ==="]
            for match in faq_matches:
                item = match.item
                faq_lines.append(f"[{item.id}]: Q: {item.question} A: {item.answer}")
            notes.append("\n".join(faq_lines))

        # 2. Check if customer needs bank statement / passbook retrieval guidance
        wants_bank_retrieval = (
            intent == "bank_statement_guidance"
            or bool(_STATEMENT_OR_PASSBOOK_RE.search(user_text))
        )
        prefer_passbook = bool(_PASSBOOK_FOCUS_RE.search(user_text))

        if wants_bank_retrieval:
            if not bank and "bank_name" not in declined:
                # Ask which bank they use FIRST so we can give bank-specific ways!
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
                    "The customer previously declined to share their bank name. Share safe general "
                    "guidance: they can download a PDF statement from their bank's official mobile "
                    "app or net-banking site, or get their passbook updated at the branch, and "
                    "upload it through the approved secure link."
                )
        else:
            # General document-requirements question
            if employment == "salaried":
                notes.append(
                    "Tailor the explanation for a salaried customer (identity and address proof, "
                    "income proof such as salary slips, and bank statements as required by the lender)."
                )
            elif employment == "self_employed":
                notes.append(
                    "Tailor the explanation for a self-employed customer (identity and address proof, "
                    "business/ITR income proof, and bank statements as required by the lender)."
                )

            if bank:
                notes.append(
                    f"Mention that since they bank with {bank}, you can also share the official ways "
                    f"to get their {bank} statement PDF or passbook whenever they're ready."
                )

            # Preserve pending task if interrupted from another workflow stage
            if pending_task and interrupted_from:
                resume_hint = pending_task_resume_hint(pending_task)
                if resume_hint:
                    notes.append(
                        f"After answering their document question, smoothly return to the pending step "
                        f"and {resume_hint}."
                    )
            else:
                if not employment and "employment_type" not in declined:
                    call["pending_task"] = "collect_employment_type"
                    notes.append(
                        "Ask ONE question: whether they are salaried or self-employed so you can "
                        "narrow down the relevant documents."
                    )
                elif not bank and "bank_name" not in declined:
                    call["pending_task"] = "collect_bank_name"
                    notes.append(
                        "Ask ONE question: which bank they use so you can explain the best ways "
                        "to get their bank statement or passbook."
                    )
                else:
                    call["pending_task"] = None
                    notes.append(
                        "Ask if they would like step-by-step guidance to get their bank statement "
                        "or passbook."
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
