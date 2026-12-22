"""Finance explanation & deterministic EMI calculation node (Phase 3)."""

from __future__ import annotations

import re
from dataclasses import asdict

from graph.extractor import (
    extract_comparison_tenures,
    next_missing_qualification_field,
    pending_task_resume_hint,
)
from graph.nodes.llm_helper import ResponseGenerator
from graph.state import ConversationState, format_inr, get_field_value
from knowledge.retrieval import FinanceKnowledgeRetriever
from services.car_comparison import (
    CATALOG_STATUS,
    compare_cars,
    extract_car_models,
    format_budget_suggestions_for_prompt,
    get_catalog_car,
    suggest_alternatives,
    suggest_cars_for_budget,
)
from services.finance_calculator import (
    DEFAULT_DEMO_ANNUAL_RATE_PCT,
    DEFAULT_DEMO_TENURE_MONTHS,
    calculate_affordable_budget,
    calculate_emi_from_vehicle,
    compare_emi_by_tenures,
)

_EMI_CALC_REQUEST_RE = re.compile(
    r"\b(?:calculate|estimate|how\s+much\s+(?:will\s+(?:my\s+)?)?(?:emi|monthly)|"
    r"what\s+(?:will|would)\s+(?:my\s+|the\s+)?(?:emi|monthly\s+payment)\s+be|"
    r"emi\s+for|emi\s+on|monthly\s+emi\s+for|tell\s+me\s+(?:my\s+|the\s+)?emi|"
    r"check\s+(?:my\s+)?emi|compare\s+(?:emi|tenure|options?)|what\s+if|farak)\b",
    re.IGNORECASE,
)

_COMPARE_REQUEST_RE = re.compile(
    r"\b(?:compare|comparison|vs\.?|versus|difference|farak|options?|other\s+tenure|what\s+if)\b",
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
        target_monthly_emi = get_field_value(customer, "target_monthly_emi_inr")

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
        # Also run illustrative EMI whenever we have vehicle price and user asks about
        # EMI, interest/byaj, tenure/years/saal, or monthly payments (except pure "what is EMI?").
        if (
            not wants_emi_calc
            and price is not None
            and re.search(
                r"\b(?:emi|kist|monthly|loan|financ(?:e|ing)|interest|byaj|tenure|years?|yrs?|saal|months?|mahine)\b",
                user_text,
                re.IGNORECASE,
            )
            and not re.search(r"\b(?:what\s+is\s+emi|emi\s+kya\s+hota)\b", user_text, re.IGNORECASE)
        ):
            wants_emi_calc = True

        emi_error_note: str | None = None
        emi_spoken_block: str | None = None
        call["last_emi_calculation"] = None
        call["last_reverse_emi"] = None
        call["last_emi_comparison"] = None
        call["last_car_comparison"] = None

        comparison_tenures = extract_comparison_tenures(user_text)
        wants_comparison = bool(_COMPARE_REQUEST_RE.search(user_text)) or len(comparison_tenures) >= 2
        wants_reverse_emi = (
            intent == "reverse_emi"
            or (
                target_monthly_emi is not None
                and (
                    price is None
                    or re.search(r"\b(?:afford|budget|what\s+car|reverse\s+emi|can\s+pay|har\s+mahine)\b", user_text, re.IGNORECASE)
                )
            )
        )

        car_model = get_field_value(customer, "car_model")
        preferred_body_type = get_field_value(customer, "preferred_body_type")
        if intent == "budget_car_suggestions":
            effective_rate = (
                float(quoted_rate) if quoted_rate is not None else float(default_interest_rate_pct)
            )
            effective_tenure = int(tenure) if tenure is not None else int(default_tenure_months)
            effective_dp = float(down_payment) if down_payment is not None else 0.0
            budget_to_search = (
                int(price)
                if price is not None
                else (
                    int(call["last_reverse_emi"]["indicative_car_budget_inr"])
                    if isinstance(call.get("last_reverse_emi"), dict)
                    else None
                )
            )
            if budget_to_search is None and target_monthly_emi is not None:
                rev_tmp = calculate_affordable_budget(
                    target_monthly_emi_inr=float(target_monthly_emi),
                    down_payment_inr=effective_dp,
                    annual_interest_rate_pct=effective_rate,
                    tenure_months=effective_tenure,
                    is_illustrative=True,
                )
                call["last_reverse_emi"] = asdict(rev_tmp)
                budget_to_search = rev_tmp.indicative_car_budget_inr

            if budget_to_search is not None:
                matches = suggest_cars_for_budget(
                    budget_inr=budget_to_search,
                    body_type=preferred_body_type,
                    limit=3,
                )
                call["suggested_cars"] = [c.to_dict() for c in matches]
                body_label = (
                    f"{preferred_body_type.upper() if preferred_body_type in ('suv', 'mpv') else preferred_body_type} "
                    if preferred_body_type
                    else ""
                )
                emi_spoken_block = (
                    f"Budget matched: around {format_inr(budget_to_search)} ({body_label or 'all body types'}).\n"
                    + format_budget_suggestions_for_prompt(
                        matches,
                        down_payment_inr=effective_dp,
                        annual_interest_rate_pct=effective_rate,
                        tenure_months=effective_tenure,
                    )
                )
            else:
                emi_error_note = (
                    "The customer wants car suggestions, but we don't know their budget or monthly EMI comfort yet. "
                    "Ask one short question about their approximate car budget (or comfortable monthly EMI) "
                    "and whether they prefer a hatchback, sedan, SUV, or 7-seater."
                )
        elif intent == "car_comparison":
            effective_rate = (
                float(quoted_rate) if quoted_rate is not None else float(default_interest_rate_pct)
            )
            effective_tenure = int(tenure) if tenure is not None else int(default_tenure_months)
            effective_dp = float(down_payment) if down_payment is not None else 0.0

            mentioned = list(call.get("compared_car_models") or []) or extract_car_models(user_text)
            prev_suggested = list(call.get("suggested_cars") or [])
            cars: list[tuple[str, int, str]] = []
            if len(mentioned) >= 2:
                for model in mentioned[:3]:
                    if model == car_model and price is not None:
                        cars.append((model, int(price), "customer_provided"))
                        continue
                    cat = get_catalog_car(model)
                    if cat:
                        cars.append((cat.model, cat.indicative_price_inr, "sample_catalog"))
            elif len(mentioned) == 0 and len(prev_suggested) >= 2:
                # Customer said "compare them" / "compare those two" right after budget suggestions
                pick_n = 2 if re.search(r"\b(?:two|dono|both)\b", user_text, re.IGNORECASE) else 3
                for item in prev_suggested[:pick_n]:
                    cars.append(
                        (item["model"], int(item["indicative_price_inr"]), "sample_catalog")
                    )
            elif car_model or price is not None:
                base_name = car_model or "Your chosen car"
                cat = get_catalog_car(car_model)
                if price is not None:
                    base_price, base_src = int(price), "customer_provided"
                elif cat:
                    base_price, base_src = cat.indicative_price_inr, "sample_catalog"
                else:
                    base_price, base_src = 0, ""
                if base_price > 0:
                    cars.append((base_name, base_price, base_src))
                    for alt in suggest_alternatives(
                        base_name,
                        base_price,
                        body_type=preferred_body_type,
                        count=2,
                    ):
                        cars.append((alt.model, alt.indicative_price_inr, "sample_catalog"))

            if len(cars) >= 2:
                try:
                    car_cmp = compare_cars(
                        cars,
                        down_payment_inr=effective_dp,
                        annual_interest_rate_pct=effective_rate,
                        tenure_months=effective_tenure,
                    )
                    call["last_car_comparison"] = {
                        "catalog_status": CATALOG_STATUS,
                        "options": [asdict(o) for o in car_cmp.options],
                    }
                    emi_spoken_block = (
                        "=== DETERMINISTIC CAR-TO-CAR EMI COMPARISON (USE THESE EXACT NUMBERS) ===\n"
                        f"{car_cmp.to_neutral_spoken_summary()}\n"
                        "Catalog prices are indicative only; the actual price depends on the "
                        "specific car's year, kilometres, and condition on Cars Twenty Four. "
                        "Stay strictly NEUTRAL: highlight the EMI and key spec tradeoffs (body type, mileage, features) "
                        "clearly, do NOT push any single car, and ask which option they would like to explore further."
                    )
                except ValueError as exc:
                    emi_error_note = (
                        f"Car comparison could not run because: {exc} Politely clarify the car price or down payment."
                    )
            else:
                emi_error_note = (
                    "The customer wants help comparing cars, but we don't know which car or budget they are "
                    "considering yet. Ask one short question about the car model or approximate budget they have in mind."
                )
        elif wants_reverse_emi and target_monthly_emi is not None:
            effective_dp = float(down_payment) if down_payment is not None else 0.0
            effective_rate = (
                float(quoted_rate)
                if quoted_rate is not None
                else float(default_interest_rate_pct)
            )
            effective_tenure = (
                int(tenure) if tenure is not None else int(default_tenure_months)
            )
            try:
                rev_result = calculate_affordable_budget(
                    target_monthly_emi_inr=float(target_monthly_emi),
                    down_payment_inr=effective_dp,
                    annual_interest_rate_pct=effective_rate,
                    tenure_months=effective_tenure,
                    is_illustrative=True,
                )
                call["last_reverse_emi"] = asdict(rev_result)
                # Also compute an alternate tenure neutrally so the customer can see the tradeoff
                alt_tenure = 36 if effective_tenure >= 48 else 60
                alt_rev = calculate_affordable_budget(
                    target_monthly_emi_inr=float(target_monthly_emi),
                    down_payment_inr=effective_dp,
                    annual_interest_rate_pct=effective_rate,
                    tenure_months=alt_tenure,
                    is_illustrative=True,
                )
                budget_matches = suggest_cars_for_budget(
                    budget_inr=rev_result.indicative_car_budget_inr,
                    body_type=preferred_body_type,
                    limit=3,
                )
                call["suggested_cars"] = [c.to_dict() for c in budget_matches]
                sample_cars_note = (
                    "\n"
                    + format_budget_suggestions_for_prompt(
                        budget_matches,
                        down_payment_inr=effective_dp,
                        annual_interest_rate_pct=effective_rate,
                        tenure_months=effective_tenure,
                    )
                    if budget_matches
                    else ""
                )
                emi_spoken_block = (
                    "=== DETERMINISTIC REVERSE-EMI BUDGET CALCULATION (USE THESE EXACT NUMBERS) ===\n"
                    f"Primary option: {rev_result.to_spoken_summary()}\n"
                    f"Neutral comparison option ({alt_tenure // 12} years): illustrative car budget around "
                    f"{alt_rev.indicative_car_budget_inr:,} rupees (loan around {alt_rev.max_loan_amount_inr:,} rupees)."
                    f"{sample_cars_note}\n"
                    "Do NOT recalculate or alter these figures. Always call this an illustrative estimate. "
                    "Stay strictly NEUTRAL — do NOT tell the customer which tenure or car to choose; let them decide."
                )
            except ValueError as exc:
                emi_error_note = (
                    f"Reverse-EMI calculation could not run because: {exc} "
                    "Explain this politely to the customer and clarify the numbers."
                )
        elif wants_emi_calc or wants_comparison:
            if price is None:
                emi_error_note = (
                    "The customer wants an EMI estimate or comparison, but you do not yet know the car price. "
                    f"Mention you can calculate an illustrative EMI using a {default_interest_rate_pct:g}% "
                    "sample rate once they share the approximate car price or their comfortable monthly EMI."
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

                    # Build a neutral 2-tenure comparison so the customer can compare EMIs freely
                    if len(comparison_tenures) >= 2:
                        tenures_to_compare = tuple(comparison_tenures[:2])
                    else:
                        alt_tenure = 36 if effective_tenure >= 48 else 60
                        tenures_to_compare = tuple(sorted({effective_tenure, alt_tenure}))

                    comparison = compare_emi_by_tenures(
                        vehicle_price_inr=float(price),
                        down_payment_inr=effective_dp,
                        tenures_months=tenures_to_compare,
                        annual_interest_rate_pct=effective_rate,
                        rate_source=rate_source,
                    )
                    call["last_emi_comparison"] = {
                        "dimension": comparison.comparison_dimension,
                        "options": [asdict(opt) for opt in comparison.options],
                    }

                    dp_note = (
                        f"with a down payment of {format_inr(effective_dp)}"
                        if down_payment is not None
                        else "assuming zero down payment for now"
                    )
                    emi_spoken_block = (
                        "=== DETERMINISTIC EMI & NEUTRAL COMPARISON (USE THESE EXACT NUMBERS) ===\n"
                        f"Illustrative interest rate used: {effective_rate:g}% per year. "
                        f"Vehicle price: {format_inr(price)}, {dp_note}.\n"
                        f"Requested option ({effective_tenure // 12 if effective_tenure % 12 == 0 else effective_tenure} "
                        f"{'years' if effective_tenure % 12 == 0 else 'months'}): "
                        f"illustrative EMI around {emi_result.monthly_emi_inr:,} rupees per month, "
                        f"total interest around {emi_result.total_interest_inr:,} rupees.\n"
                        f"Neutral comparison: {comparison.to_neutral_spoken_summary()}\n"
                        "ALWAYS share these exact illustrative 10% rate, EMI, and total interest numbers immediately — "
                        "do NOT refuse or delay by saying you need human verification first; just briefly note "
                        "these are illustrative estimates and final terms are confirmed after verification. "
                        "Stay strictly NEUTRAL — present the monthly EMI vs total interest tradeoff clearly, "
                        "and NEVER tell or advise the customer which option to pick; let them choose what feels comfortable."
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
            f"For demo calculations we always use an illustrative {default_interest_rate_pct:g}% per year interest rate; never guarantee final approval.",
        ]

        if intent == "eligibility_check":
            missing_elig: list[str] = []
            if not employment:
                missing_elig.append("whether they are salaried or self-employed")
            if get_field_value(customer, "monthly_income_inr") is None:
                missing_elig.append("their approximate monthly income")
            missing_elig.append("whether they have any other running monthly EMIs (completely optional)")
            context_notes.append(
                "=== ELIGIBILITY CHECK GUIDANCE ===\n"
                "The customer is asking about loan eligibility. Explain briefly that final eligibility "
                "is confirmed after our document and credit check, and politely ask about "
                + ", ".join(missing_elig)
                + " so you can give them a more realistic idea. Keep it warm and non-pushy."
            )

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
