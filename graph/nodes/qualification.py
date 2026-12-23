"""Qualification node powered by the Phase 4 configurable QuestionEngine."""

from __future__ import annotations

from datetime import date
from typing import Any

from graph.nodes.llm_helper import ResponseGenerator
from graph.state import ConversationState, format_inr, get_field_value
from services.finance_calculator import (
    DEFAULT_DEMO_ANNUAL_RATE_PCT,
    DEFAULT_DEMO_TENURE_MONTHS,
    calculate_emi_from_vehicle,
)
from services.question_engine import QuestionEngine, RepairEvent


def _build_complete_outlook_summary(customer: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """Compute a grounded, neutral Complete Financing Outlook from all collected details."""
    price = get_field_value(customer, "vehicle_price_inr")  # type: ignore[arg-type]
    down_payment = get_field_value(customer, "down_payment_inr")  # type: ignore[arg-type]
    tenure = get_field_value(customer, "tenure_months") or DEFAULT_DEMO_TENURE_MONTHS  # type: ignore[arg-type]
    car_model = get_field_value(customer, "car_model")  # type: ignore[arg-type]
    car_year = get_field_value(customer, "car_year")  # type: ignore[arg-type]
    city = get_field_value(customer, "city")  # type: ignore[arg-type]
    has_exchange = get_field_value(customer, "has_exchange_car")  # type: ignore[arg-type]
    monthly_income = get_field_value(customer, "monthly_income_inr")  # type: ignore[arg-type]
    existing_emis = get_field_value(customer, "existing_emis_inr")  # type: ignore[arg-type]
    co_applicant = get_field_value(customer, "co_applicant")  # type: ignore[arg-type]
    employment = get_field_value(customer, "employment_type")  # type: ignore[arg-type]
    timeline = get_field_value(customer, "purchase_timeline")  # type: ignore[arg-type]

    summary: dict[str, Any] = {
        "car_model": car_model,
        "car_year": car_year,
        "city": city,
        "has_exchange_car": has_exchange,
        "co_applicant": co_applicant,
        "employment_type": employment,
        "purchase_timeline": timeline,
        "priority_human_care": employment == "retired",
    }
    lines: list[str] = ["=== COMPLETE FINANCING OUTLOOK (PRESENT THIS CLEARLY & NEUTRALLY) ==="]

    # 1. Car age & illustrative max tenure guideline (car age + tenure <= 12 years)
    effective_tenure = int(tenure)
    if car_year is not None:
        car_age = max(0, date.today().year - int(car_year))
        max_tenure_years = max(1, min(7, 12 - car_age))
        summary["car_age_years"] = car_age
        summary["indicative_max_tenure_years"] = max_tenure_years
        if (effective_tenure / 12) > max_tenure_years:
            effective_tenure = max_tenure_years * 12
            lines.append(
                f"Car age note: A {car_year} model is about {car_age} years old, so used-car loan tenure "
                f"is typically capped around {max_tenure_years} years."
            )
        else:
            lines.append(
                f"Car model/year: {car_model or 'Used car'} ({car_year} model, ~{car_age} years old; fits up to ~{max_tenure_years} years tenure)."
            )

    # 2. Illustrative EMI calculation at 10% p.a.
    emi_inr: int | None = None
    if price is not None:
        dp = float(down_payment) if down_payment is not None and down_payment < price else 0.0
        emi_res = calculate_emi_from_vehicle(
            vehicle_price_inr=float(price),
            down_payment_inr=dp,
            annual_interest_rate_pct=DEFAULT_DEMO_ANNUAL_RATE_PCT,
            tenure_months=effective_tenure,
            is_illustrative=True,
        )
        emi_inr = emi_res.monthly_emi_inr
        summary["illustrative_emi_inr"] = emi_inr
        summary["illustrative_tenure_months"] = effective_tenure
        lines.append(
            f"Illustrative EMI (at 10% p.a. over {effective_tenure // 12} years): "
            f"around {emi_inr:,} rupees/month on a loan of {format_inr(emi_res.principal_inr)}."
        )

    # 3. Neutral EMI-to-income (FOIR) comfort check
    if monthly_income and emi_inr is not None:
        other_emi = int(existing_emis or 0)
        total_emi = emi_inr + other_emi
        foir_pct = round((total_emi / float(monthly_income)) * 100.0, 1)
        summary["combined_emi_inr"] = total_emi
        summary["emi_to_income_pct"] = foir_pct
        lines.append(
            f"Affordability outlook: Including {format_inr(other_emi)} in existing EMIs, your combined "
            f"monthly EMIs would be around {total_emi:,} rupees — about {foir_pct:g}% of your monthly income "
            "(many buyers aim to stay under 40% for comfort; final eligibility is confirmed after verification)."
        )

    # 4. Exchange car, city, co-applicant, documents
    if has_exchange is True:
        lines.append(
            "Exchange advantage: Selling or exchanging your old car with Cars Twenty Four can directly add to your down payment and lower your EMI."
        )
    if city:
        lines.append(f"Location: {city} (for local RTO RC transfer & specialist support).")
    if co_applicant == "co_applicant":
        lines.append("Co-applicant: Applying jointly can help strengthen overall loan eligibility.")

    if employment == "salaried":
        lines.append("Required documents (salaried): PAN, Aadhaar, last 3 months salary slips, and last 3 to 6 months bank statements.")
    elif employment == "retired":
        lines.append(
            "Retired / Pensioner special note: Lenders typically cap loan completion around age 65 to 70, "
            "so solo tenure is often 2 to 5 years — adding an earning family member as co-applicant can unlock longer tenure. "
            "Required documents (retired/pensioner): PAN, Aadhaar, Pension Proof (PPO or latest ITR if applicable), "
            "and last 6 months bank statement showing pension credits (branch passbook or family-assisted upload is completely fine)."
        )
    elif employment == "self_employed":
        lines.append("Required documents (self-employed): PAN, Aadhaar, last 2 years ITR, business proof, and last 6 months bank statements.")

    if timeline:
        lines.append(f"Purchase timeline noted: {timeline}.")

    if employment == "retired":
        lines.append(
            "Summarize this complete outlook warmly and clearly without jargon (always calling figures illustrative "
            "and never guaranteeing approval), and proactively offer to connect a dedicated Cars Twenty Four human "
            "financing specialist who can assist them personally over the phone."
        )
    else:
        lines.append(
            "Summarize this complete outlook warmly in 3 to 4 crisp spoken sentences (always calling figures illustrative "
            "and never guaranteeing approval), then ask if they would like our secure upload link or want to adjust any number."
        )
    return summary, "\n".join(lines)


def make_qualification_node(
    system_prompt: str,
    generator: ResponseGenerator,
    *,
    question_engine: QuestionEngine,
):
    """Build the dynamic customer-context & conversation-repair qualification node."""

    async def qualification_node(state: ConversationState) -> ConversationState:
        call = dict(state.get("call") or {})
        customer = state.get("customer") or {}
        extracted = state.get("just_extracted_fields") or []
        intent = call.get("intent") or ""

        if intent == "start_complete_outlook":
            call["complete_outlook_mode"] = True
            call["complete_outlook_offered"] = False

        repair_event: RepairEvent = call.get("repair_event") or "none"  # type: ignore[assignment]
        repair_target_task = call.get("repair_target_task")
        target_rule = question_engine.get_rule_by_task(repair_target_task)

        notes: list[str] = [
            "Speak in short, friendly phone-call sentences with no markdown or bullet points.",
            "Do not ask for any detail already listed in known customer facts.",
        ]

        if extracted:
            notes.append(
                "Briefly acknowledge the details the customer just shared "
                f"({', '.join(extracted)}) so they know you noted them."
            )

        # 1. Handle ask-why / repeat / clarification-limit without overwriting pending task
        if repair_event in ("ask_why", "repeat_request"):
            repair_note = question_engine.build_repair_directive(
                repair_event=repair_event,
                rule=target_rule,
                last_question=call.get("last_question_asked"),
            )
            if repair_note:
                notes.append(repair_note)
        elif repair_event == "clarification_limit_reached":
            repair_note = question_engine.build_repair_directive(
                repair_event=repair_event,
                rule=target_rule,
            )
            if repair_note:
                notes.append(repair_note)
            call["pending_task"] = None
            call["interrupted_from_stage"] = None
        else:
            # 2. If user declined or was uncertain on previous field, acknowledge gracefully first
            if repair_event in ("decline", "uncertain"):
                repair_note = question_engine.build_repair_directive(
                    repair_event=repair_event,
                    rule=target_rule,
                )
                if repair_note:
                    notes.append(repair_note)

            # 3. Dynamically select the next eligible rule from QuestionEngine
            active_stage = (
                "complete_outlook"
                if call.get("complete_outlook_mode")
                else "qualification"
            )
            next_rule = question_engine.select_next_rule(
                customer,  # type: ignore[arg-type]
                call,  # type: ignore[arg-type]
                stage=active_stage,
            )
            if next_rule is not None:
                call["pending_task"] = next_rule.task_id
                call["interrupted_from_stage"] = None
                attempts = int(call.get("clarification_attempts") or 0)
                if attempts == 1 and next_rule.clarification_hint:
                    notes.append(
                        f"The customer's previous reply didn't include {next_rule.description}. "
                        f"Rephrase warmly without sounding frustrated: {next_rule.clarification_hint}"
                    )
                else:
                    notes.append(f"Ask ONE clear question now: {next_rule.question_hint}")
            elif call.get("complete_outlook_mode"):
                call["pending_task"] = None
                call["interrupted_from_stage"] = None
                call["complete_outlook_mode"] = False
                outlook_data, outlook_prompt = _build_complete_outlook_summary(customer)  # type: ignore[arg-type]
                call["complete_outlook_summary"] = outlook_data
                notes.append(outlook_prompt)
            else:
                call["pending_task"] = None
                call["interrupted_from_stage"] = None
                call["complete_outlook_offered"] = True
                if get_field_value(customer, "employment_type") == "retired":  # type: ignore[arg-type]
                    notes.append(
                        "You have the key initial details for a retired/pensioner customer. "
                        "Warmly reassure them that Cars Twenty Four welcomes retired applicants, briefly summarise "
                        "what you noted, and offer three easy choices: get an illustrative EMI & pensioner document list, "
                        "answer a few gentle extra details for a complete financing outlook, OR speak directly with a "
                        "dedicated Cars Twenty Four human specialist right away for personal step-by-step help."
                    )
                else:
                    notes.append(
                        "You have the key initial details. Briefly summarise what you have noted, "
                        "and ask whether they would like an illustrative EMI estimate, their document checklist, "
                        "or if they want to answer a few quick extra details (like car year, city, and any other running EMIs) "
                        "for a complete financing outlook."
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

    return qualification_node
