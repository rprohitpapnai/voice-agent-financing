"""Finance explanation & deterministic EMI calculation node (Phase 3)."""

from __future__ import annotations

import re
from dataclasses import asdict

from graph.extractor import next_missing_qualification_field, pending_task_resume_hint
from graph.nodes.llm_helper import ResponseGenerator
from graph.state import ConversationState, format_inr, get_field_value
from knowledge.retrieval import FinanceKnowledgeRetriever
from services.finance_calculator import (
    DEFAULT_DEMO_ANNUAL_RATE_PCT,
    DEFAULT_DEMO_TENURE_MONTHS,
    calculate_emi_from_vehicle,
)

_EMI_CALC_REQUEST_RE = re.compile(
    r"\b(?:calculate|estimate|how\s+much\s+(?:will\s+(?:my\s+)?)?(?:emi|monthly)|"
    r"what\s+(?:will|would)\s+(?:my\s+|the\s+)?(?:emi|monthly\s+payment)\s+be|"
    r"emi\s+for|emi\s+on|monthly\s+emi\s+for|tell\s+me\s+(?:my\s+|the\s+)?emi|"
    r"check\s+(?:my\s+)?emi)\b",
    re.IGNORECASE,
)


def make_finance_node(
    system_prompt: str,
    generator: ResponseGenerator,
    *,
    faq_retriever: FinanceKnowledgeRetriever,
    default_interest_rate_pct: float = DEFAULT_DEMO_ANNUAL_RATE_PCT,
    default_tenure_months: int = DEFAULT_DEMO_TENURE_MONTHS,
):
    """Build the grounded finance-explanation and deterministic EMI node."""

    async def finance_node(state: ConversationState) -> ConversationState:
        call = dict(state.get("call") or {})
        customer = state.get("customer") or {}
        user_text = (state.get("latest_user_message") or "").strip()
        intent = call.get("intent", "finance_explanation")

        price = get_field_value(customer, "vehicle_price_inr")
        down_payment = get_field_value(customer, "down_payment_inr")
        tenure = get_field_value(customer, "tenure_months")
        quoted_rate = get_field_value(customer, "quoted_interest_rate_pct")
        employment = get_field_value(customer, "employment_type")

        # 1. Retrieve approved & currently effective FAQs from knowledge base
        faq_matches = faq_retriever.retrieve(
            user_text,
            top_k=2,
            customer_category=employment,
        )
        call["retrieved_faq_ids"] = [m.item.id for m in faq_matches]

        # 2. Run deterministic EMI calculator when appropriate
        wants_emi_calc = bool(_EMI_CALC_REQUEST_RE.search(user_text)) or (
            intent == "emi_recalculation"
        )
        # Also offer illustrative EMI when user asks about financing/EMI and we already
        # have both vehicle price and down payment.
        if (
            not wants_emi_calc
            and price is not None
            and down_payment is not None
            and re.search(r"\b(?:emi|monthly|loan|financ(?:e|ing))\b", user_text, re.IGNORECASE)
            and not re.search(r"\bwhat\s+is\s+emi\b", user_text, re.IGNORECASE)
        ):
            wants_emi_calc = True

        emi_error_note: str | None = None
        emi_spoken_block: str | None = None
        call["last_emi_calculation"] = None

        if wants_emi_calc:
            if price is None:
                emi_error_note = (
                    "The customer wants an EMI estimate, but you do not yet know the car price. "
                    f"Mention you can calculate an illustrative EMI using a {default_interest_rate_pct:g}% "
                    "sample rate once they share the approximate car price."
                )
            else:
                effective_dp = float(down_payment) if down_payment is not None else 0.0
                effective_rate = (
                    float(quoted_rate)
                    if quoted_rate is not None
                    else float(default_interest_rate_pct)
                )
                effective_tenure = (
                    int(tenure) if tenure is not None else int(default_tenure_months)
                )
                rate_source = (
                    "customer_quoted_rate"
                    if quoted_rate is not None
                    else "demo_illustrative_default"
                )
                try:
                    emi_result = calculate_emi_from_vehicle(
                        vehicle_price_inr=float(price),
                        down_payment_inr=effective_dp,
                        annual_interest_rate_pct=effective_rate,
                        tenure_months=effective_tenure,
                        is_illustrative=True,
                        rate_source=rate_source,
                    )
                    call["last_emi_calculation"] = asdict(emi_result)
                    dp_note = (
                        f"with a down payment of {format_inr(effective_dp)}"
                        if down_payment is not None
                        else "assuming zero down payment for now"
                    )
                    emi_spoken_block = (
                        "=== DETERMINISTIC EMI CALCULATION (USE THESE EXACT NUMBERS) ===\n"
                        f"Vehicle price: {format_inr(price)}, {dp_note}.\n"
                        f"{emi_result.to_spoken_summary()}\n"
                        "Do NOT recalculate or alter these figures. Always call this an illustrative estimate."
                    )
                except ValueError as exc:
                    emi_error_note = (
                        f"EMI calculation could not run because: {exc} "
                        "Explain this politely to the customer and clarify the numbers."
                    )

        # 3. Assemble grounded node directive
        context_notes: list[str] = [
            "Speak in first person as Cars Twenty Four ('we'). Do NOT say 'depending on the lender'.",
            "Be specific and concise (1-2 short spoken sentences unless the customer asked for detail).",
            "NEVER invent interest rates, processing fee percentages, or guarantee loan approval.",
        ]

        if emi_spoken_block:
            context_notes.append(emi_spoken_block)
        elif emi_error_note:
            context_notes.append(emi_error_note)
        elif price is not None and down_payment is not None and price > down_payment:
            indicative_loan = price - down_payment
            context_notes.append(
                f"With a vehicle price of {format_inr(price)} and down payment of "
                f"{format_inr(down_payment)}, the indicative loan amount before fees "
                f"would be around {format_inr(indicative_loan)}."
            )

        if faq_matches:
            faq_lines = ["=== APPROVED KNOWLEDGE SOURCES (GROUND YOUR ANSWER HERE) ==="]
            for match in faq_matches:
                item = match.item
                faq_lines.append(
                    f"[{item.id} | {item.source} v{item.version}]: Q: {item.question} A: {item.answer}"
                )
            context_notes.append("\n".join(faq_lines))
        elif not emi_spoken_block and not emi_error_note:
            context_notes.append(
                "No approved FAQ entry matched this exact question. Do NOT guess or invent "
                "lender rules, rates, or fees. Clearly say you do not have confirmed details "
                "on that specific point and offer to connect them with a human representative."
            )

        pending_task = call.get("pending_task")
        interrupted_from = call.get("interrupted_from_stage")

        if pending_task and interrupted_from:
            resume_hint = pending_task_resume_hint(pending_task)
            if resume_hint:
                context_notes.append(
                    f"After answering their question, smoothly return to where you left off "
                    f"and {resume_hint}."
                )
        elif not pending_task:
            if wants_emi_calc and price is None:
                call["pending_task"] = "collect_vehicle_price"
                context_notes.append(
                    "End with ONE question: ask which car or approximate price range they are considering."
                )
            else:
                next_missing = next_missing_qualification_field(customer, call)  # type: ignore[arg-type]
                if next_missing:
                    task_id, hint = next_missing
                    call["pending_task"] = task_id
                    context_notes.append(f"End with one helpful question: {hint}")

        response = await generator.agenerate(
            system_instruction=system_prompt,
            state=state,
            node_instruction="\n".join(context_notes),
        )
        call["last_question_asked"] = response
        return {
            "call": call,
            "assistant_response": response,
            "messages": [{"role": "assistant", "content": response}],
        }

    return finance_node
