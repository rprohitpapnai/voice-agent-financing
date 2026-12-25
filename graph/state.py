"""Typed LangGraph state schema for the CARS24 AI Voice Agent (Phase 2).

Separates short-term call management context from structured customer context
with explicit provenance tracking, following Blueprint Section 8.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Annotated, Any, Literal, TypedDict

Provenance = Literal["user_provided", "system_retrieved", "inferred", "verified"]

WorkflowStage = Literal[
    "greeting",
    "finance_explanation",
    "qualification",
    "documents",
    "escalation",
    "closing",
]

RouteTarget = Literal[
    "conversation",
    "finance",
    "qualification",
    "documents",
    "escalation",
]

MAX_HISTORY_MESSAGES = 20


class FieldRecord(TypedDict):
    """A structured customer field value with provenance and verification status."""

    value: Any
    source: Provenance
    verified: bool
    captured_at: str


class TurnMessage(TypedDict):
    """A single spoken conversation turn stored in short-term rolling memory."""

    role: Literal["user", "assistant"]
    content: str


class CustomerContext(TypedDict, total=False):
    """Typed customer & vehicle financing context collected during the call."""

    car_model: FieldRecord
    preferred_body_type: FieldRecord
    vehicle_price_inr: FieldRecord
    down_payment_inr: FieldRecord
    tenure_months: FieldRecord
    employment_type: FieldRecord
    bank_name: FieldRecord
    preferred_lender: FieldRecord
    monthly_income_inr: FieldRecord
    quoted_interest_rate_pct: FieldRecord
    target_monthly_emi_inr: FieldRecord
    car_year: FieldRecord
    city: FieldRecord
    has_exchange_car: FieldRecord
    existing_emis_inr: FieldRecord
    co_applicant: FieldRecord
    purchase_timeline: FieldRecord


class CallContext(TypedDict, total=False):
    """Short-term conversation control state for the active call."""

    stage: WorkflowStage
    intent: str
    pending_task: str | None
    interrupted_from_stage: WorkflowStage | None
    last_question_asked: str | None
    clarification_attempts: int
    declined_fields: list[str]
    uncertain_fields: list[str]
    repair_event: str | None
    repair_target_task: str | None
    credential_warning_triggered: bool
    prompt_injection_detected: bool
    callback_requested: bool
    callback_preference: str | None
    session_paused: bool
    human_handoff_requested: bool
    escalation_reason: str | None
    handoff_summary: dict[str, Any] | None
    last_emi_calculation: dict[str, Any] | None
    last_reverse_emi: dict[str, Any] | None
    last_emi_comparison: dict[str, Any] | None
    last_car_comparison: dict[str, Any] | None
    compared_car_models: list[str]
    suggested_cars: list[dict[str, Any]]
    complete_outlook_offered: bool
    complete_outlook_mode: bool
    complete_outlook_summary: dict[str, Any] | None
    retrieved_faq_ids: list[str]
    bank_guide_used: str | None
    document_checklist: dict[str, Any] | None
    consent_status: str | None
    upload_link_url: str | None
    upload_token: str | None
    requested_upload_docs: list[str]
    document_refs: dict[str, str]
    customer_tone: str
    tone_confidence: float
    tone_signals: list[str]
    tone_guidance: str
    frustrated_turns: int
    offer_human_from_tone: bool
    preferred_language: str


def _append_capped_messages(
    existing: list[TurnMessage] | None,
    new: list[TurnMessage] | None,
) -> list[TurnMessage]:
    """Append new conversation turns and keep the rolling window bounded."""
    combined = list(existing or []) + list(new or [])
    if len(combined) > MAX_HISTORY_MESSAGES:
        return combined[-MAX_HISTORY_MESSAGES:]
    return combined


class ConversationState(TypedDict, total=False):
    """Top-level LangGraph state persisted per call/session via checkpointer."""

    session_id: str
    messages: Annotated[list[TurnMessage], _append_capped_messages]
    customer: CustomerContext
    call: CallContext
    latest_user_message: str
    assistant_response: str
    route: RouteTarget
    just_extracted_fields: list[str]


def make_field(
    value: Any,
    *,
    source: Provenance = "user_provided",
    verified: bool = False,
) -> FieldRecord:
    """Create a timestamped FieldRecord with explicit provenance.

    Inferred and user-provided values remain ``verified=False`` until confirmed
    by an authorised system.
    """
    return FieldRecord(
        value=value,
        source=source,
        verified=verified,
        captured_at=datetime.now(timezone.utc).isoformat(),
    )


def get_field_value(customer: CustomerContext, field_name: str, default: Any = None) -> Any:
    """Safely read the raw value of a FieldRecord from CustomerContext."""
    record = customer.get(field_name)  # type: ignore[arg-type]
    if isinstance(record, dict) and "value" in record:
        return record["value"]
    return default


def format_inr(amount: int | float) -> str:
    """Format an INR amount into concise spoken-friendly Indian phrasing."""
    amount_int = int(round(amount))
    if amount_int == 0:
        return "zero rupees"
    if amount_int >= 10_000_000:
        crore = amount_int / 10_000_000
        return f"{crore:g} crore rupees"
    if amount_int >= 100_000:
        lakh = amount_int / 100_000
        return f"{lakh:g} lakh rupees"
    if amount_int >= 1_000 and amount_int % 1_000 == 0:
        return f"{amount_int // 1_000} thousand rupees"
    return f"{amount_int:,} rupees"


def summarize_customer_facts(customer: CustomerContext) -> list[str]:
    """Return human-readable lines of known customer facts for prompts/handoff."""
    lines: list[str] = []
    car_model = get_field_value(customer, "car_model")
    if car_model:
        lines.append(f"Car model: {car_model}")

    body_type = get_field_value(customer, "preferred_body_type")
    if body_type:
        label = body_type.upper() if body_type in ("suv", "mpv") else body_type.capitalize()
        lines.append(f"Preferred body type: {label}")

    price = get_field_value(customer, "vehicle_price_inr")
    if price is not None:
        lines.append(f"Indicative vehicle price: {format_inr(price)}")

    down_payment = get_field_value(customer, "down_payment_inr")
    if down_payment is not None:
        lines.append(f"Planned down payment: {format_inr(down_payment)}")

    tenure = get_field_value(customer, "tenure_months")
    if tenure is not None:
        years = tenure / 12
        tenure_str = f"{int(years)} years ({tenure} months)" if tenure % 12 == 0 else f"{tenure} months"
        lines.append(f"Preferred tenure: {tenure_str}")

    employment = get_field_value(customer, "employment_type")
    if employment:
        label = (
            "Salaried"
            if employment == "salaried"
            else ("Retired / Pensioner" if employment == "retired" else "Self-employed")
        )
        lines.append(f"Employment type: {label}")

    bank = get_field_value(customer, "bank_name")
    if bank:
        lines.append(f"Bank: {bank}")

    lender = get_field_value(customer, "preferred_lender")
    if lender:
        lines.append(f"Preferred lender: {lender}")

    income = get_field_value(customer, "monthly_income_inr")
    if income is not None:
        lines.append(f"Approximate monthly income: {format_inr(income)}")

    target_emi = get_field_value(customer, "target_monthly_emi_inr")
    if target_emi is not None:
        lines.append(f"Target monthly EMI budget: {format_inr(target_emi)}/month")

    car_year = get_field_value(customer, "car_year")
    if car_year is not None:
        lines.append(f"Car manufacturing year: {car_year}")

    city = get_field_value(customer, "city")
    if city:
        lines.append(f"City: {city}")

    has_exchange = get_field_value(customer, "has_exchange_car")
    if has_exchange is not None:
        lines.append(f"Old car for exchange: {'Yes' if has_exchange else 'No'}")

    existing_emis = get_field_value(customer, "existing_emis_inr")
    if existing_emis is not None:
        lines.append(
            f"Other running monthly EMIs: {'None' if existing_emis == 0 else format_inr(existing_emis) + '/month'}"
        )

    co_app = get_field_value(customer, "co_applicant")
    if co_app:
        lines.append(
            f"Application type: {'With co-applicant' if co_app == 'co_applicant' else 'Solo applicant'}"
        )

    timeline = get_field_value(customer, "purchase_timeline")
    if timeline:
        lines.append(f"Purchase timeline: {timeline}")

    return lines
