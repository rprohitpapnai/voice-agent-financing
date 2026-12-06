"""Deterministic intent classification and workflow routing for Phase 2.

Preserves pending tasks and records interruption state when a customer asks a
side question mid-workflow, fulfilling the Phase 2 exit criterion.
"""

from __future__ import annotations

import re

from loguru import logger

from graph.extractor import PENDING_TASK_TO_FIELD, extract_turn_updates
from graph.state import CallContext, ConversationState, RouteTarget, WorkflowStage
from services.language import detect_language_preference, is_language_selection_only
from services.scope_guard import is_out_of_scope
from services.tone_analyzer import analyze_tone

_CONSENT_GRANT_PATTERN = re.compile(
    r"\b(?:yes|yeah|yep|sure|okay|ok|i\s+consent|i\s+agree|go\s+ahead|"
    r"please\s+proceed|proceed|agreed|haan|ji\s+haan)\b",
    re.IGNORECASE,
)

_CONSENT_DECLINE_PATTERN = re.compile(
    r"\b(?:no|nope|don'?t\s+consent|do\s+not\s+consent|not\s+now|"
    r"i\s+decline|decline|disagree|nahi)\b",
    re.IGNORECASE,
)

_CONSENT_REVOKE_PATTERN = re.compile(
    r"\b(?:withdraw\s+(?:my\s+)?consent|revoke\s+(?:my\s+)?consent|"
    r"cancel\s+(?:my\s+)?consent|remove\s+(?:my\s+)?consent|"
    r"delete\s+(?:my\s+)?(?:uploaded\s+)?documents?)\b",
    re.IGNORECASE,
)

_UPLOAD_LINK_REQUEST_PATTERN = re.compile(
    r"\b(?:upload\s+link|send\s+(?:the\s+|me\s+(?:the\s+|an?\s+)?)?upload\s+link|"
    r"ready\s+to\s+(?:upload|submit)|want\s+to\s+(?:upload|submit)|"
    r"how\s+(?:do\s+i|to|can\s+i)\s+(?:upload|submit)|submit\s+(?:my\s+)?documents?|"
    r"upload\s+(?:my\s+)?documents?)\b",
    re.IGNORECASE,
)

_UPLOAD_STATUS_CHECK_PATTERN = re.compile(
    r"\b(?:i\s+(?:have\s+)?uploaded|just\s+uploaded|uploaded\s+(?:my|the)|"
    r"did\s+you\s+(?:receive|get)|check\s+(?:my\s+)?(?:document|upload|validation)\s+status|"
    r"check\s+status|what(?:'s|\s+is)\s+(?:still\s+)?pending|"
    r"which\s+documents?\s+(?:are\s+)?(?:still\s+)?(?:pending|missing|left)|"
    r"document\s+status|validation\s+status|was\s+it\s+validated)\b",
    re.IGNORECASE,
)

_DOCUMENT_INTENT_PATTERN = re.compile(
    r"\b(?:documents?|docs?|checklist|bank\s+statement|account\s+statement|statement|"
    r"kyc|pan\s+card|aadhaar|aadhar|salary\s+slip|pay\s*slip|itr|income\s+tax|"
    r"address\s+proof|id\s+proof|identity\s+proof|download|upload|pdf|bank\s+app|"
    r"portal|passbook|e[\s-]*passbook|mpassbook)\b",
    re.IGNORECASE,
)

_FINANCE_CONCEPT_PATTERN = re.compile(
    r"\b(?:emi|kist|interest\s+rate|interest|byaj|tenure|processing\s+fee|fees?|charges?|"
    r"fixed\s+rate|floating\s+rate|variable\s+rate|prepayment|foreclosure|"
    r"close\s+loan\s+early|loan\s+band|cibil|credit\s+score|stamp\s+duty|hypothecation|"
    r"rc\s+transfer|co[\s-]*applicant|zero\s+down\s+payment|"
    r"final\s+offer|approve\s+my\s+loan|can\s+you\s+approve|approval\s+time|"
    r"how\s+does\s+(?:car\s+)?(?:loan|financing)\s+work|"
    r"what\s+is\s+(?:emi|down\s+payment|tenure|loan\s+amount|interest)|"
    r"explain\s+(?:emi|down\s+payment|tenure|financing|loan)|"
    r"calculate|monthly\s+(?:payment|instalment|installment)|loan\s+amount|"
    r"eligibility|eligible|financ(?:e|ing)\s+options?)\b",
    re.IGNORECASE,
)

_CLOSING_PATTERN = re.compile(
    r"\b(?:thank\s+you|thanks|bye|goodbye|that'?s\s+all|i'?m\s+done|nothing\s+else|"
    r"talk\s+later|call\s+me\s+later)\b",
    re.IGNORECASE,
)

_GREETING_ONLY_PATTERN = re.compile(
    r"^\s*(?:hi|hello|hey|namaste|good\s+(?:morning|afternoon|evening))[\s!.,?]*$",
    re.IGNORECASE,
)

_ROUTE_TO_STAGE: dict[RouteTarget, WorkflowStage] = {
    "conversation": "greeting",
    "finance": "finance_explanation",
    "qualification": "qualification",
    "documents": "documents",
    "escalation": "escalation",
}


def classify_route(
    text: str,
    extracted_fields: list[str],
    call: CallContext,
    *,
    just_declined: bool = False,
    prev_stage: WorkflowStage = "greeting",
    prev_pending_task: str | None = None,
) -> tuple[RouteTarget, str]:
    """Deterministically select the next graph node and intent label."""
    if call.get("credential_warning_triggered"):
        return "conversation", "credential_safety_refusal"

    if call.get("prompt_injection_detected"):
        return "conversation", "prompt_injection_refusal"

    if call.get("human_handoff_requested"):
        return "escalation", call.get("escalation_reason") or "human_escalation"

    if call.get("callback_requested"):
        return "escalation", "callback_scheduled"

    if call.get("session_paused"):
        return "conversation", "session_paused"

    # Phase 5: explicit consent revocation takes immediate precedence in documents flow
    if _CONSENT_REVOKE_PATTERN.search(text):
        return "documents", "revoke_document_consent"

    # Phase 5: answering an active consent prompt
    if prev_pending_task == "confirm_document_consent":
        if _CONSENT_DECLINE_PATTERN.search(text) and not _CONSENT_GRANT_PATTERN.search(text):
            return "documents", "decline_document_consent"
        if _CONSENT_GRANT_PATTERN.search(text):
            return "documents", "grant_document_consent"

    # Phase 5: upload receipt / validation status check
    if _UPLOAD_STATUS_CHECK_PATTERN.search(text):
        return "documents", "check_upload_status"

    # Phase 5: requesting secure upload link
    if _UPLOAD_LINK_REQUEST_PATTERN.search(text):
        return "documents", "request_upload_link"

    repair_event = call.get("repair_event") or "none"

    # Keep ask-why and repeat requests in the active owning stage so the node
    # explains why or repeats with full context.
    if repair_event in ("ask_why", "repeat_request"):
        if prev_stage == "documents":
            return "documents", f"repair_{repair_event}"
        if prev_stage == "finance_explanation":
            return "finance", f"repair_{repair_event}"
        if prev_stage == "qualification":
            return "qualification", f"repair_{repair_event}"
        return "conversation", f"repair_{repair_event}"

    # Handle decline or uncertainty cleanly inside the owning stage.
    if just_declined or repair_event in ("decline", "uncertain"):
        if prev_stage == "documents":
            return "documents", f"documents_{repair_event}"
        return "qualification", f"qualification_{repair_event}"

    # If the customer answered our lender or bank or employment question inside
    # the documents flow, return directly to documents to build/present guidance.
    if prev_stage == "documents" and (
        (prev_pending_task == "collect_bank_name" and "bank_name" in extracted_fields)
        or (
            prev_pending_task == "collect_preferred_lender"
            and "preferred_lender" in extracted_fields
        )
        or (
            prev_pending_task == "collect_employment_type"
            and "employment_type" in extracted_fields
        )
    ):
        intent_name = (
            "bank_statement_guidance"
            if prev_pending_task == "collect_bank_name"
            else "document_guidance"
        )
        return "documents", intent_name

    if _DOCUMENT_INTENT_PATTERN.search(text):
        return "documents", "document_guidance"

    if _FINANCE_CONCEPT_PATTERN.search(text):
        return "finance", "finance_explanation"

    # If customer named a preferred lender alongside a checklist/document context
    if "preferred_lender" in extracted_fields:
        return "documents", "document_guidance"

    # If the customer gave tenure or an interest rate right after a finance turn,
    # re-run the finance node so the EMI calculator updates immediately.
    if prev_stage == "finance_explanation" and any(
        f in extracted_fields for f in ("tenure_months", "quoted_interest_rate_pct", "down_payment_inr")
    ):
        return "finance", "emi_recalculation"

    if _CLOSING_PATTERN.search(text) and not extracted_fields:
        return "conversation", "closing"

    if _GREETING_ONLY_PATTERN.match(text):
        return "conversation", "greeting"

    if is_language_selection_only(text):
        return "conversation", "language_selected"

    # Strict financing-only guardrail: politely redirect off-topic queries before LLM/qualification
    if is_out_of_scope(
        text,
        has_extracted_fields=bool(extracted_fields),
        has_active_pending_task=bool(call.get("pending_task")),
    ):
        return "conversation", "out_of_scope_redirect"

    # If the customer provided structured profile details or was answering a
    # qualification prompt, route to qualification so we advance cleanly.
    if extracted_fields:
        return "qualification", "provide_customer_details"

    pending_task = call.get("pending_task")
    if pending_task in PENDING_TASK_TO_FIELD:
        # If we were waiting on a specific field (e.g. bank_name for documents
        # or down_payment for qualification), keep that stage active.
        if pending_task == "collect_bank_name" and call.get("stage") == "documents":
            return "documents", "document_followup"
        return "qualification", "qualification_followup"

    # General financing inquiry mentioning buying a car / loan
    if re.search(r"\b(?:buy|car|loan|financ(?:e|ing)|budget|used\s+car)\b", text, re.IGNORECASE):
        return "qualification", "start_financing_journey"

    return "conversation", "general_guidance"


def route_turn_node(state: ConversationState) -> ConversationState:
    """Entry node: extracts structured fields, classifies intent, preserves pending tasks."""
    user_text = (state.get("latest_user_message") or "").strip()
    customer = dict(state.get("customer") or {})
    call = dict(state.get("call") or {})

    prev_stage: WorkflowStage = call.get("stage") or "greeting"
    prev_pending_task = call.get("pending_task")
    prev_declined_count = len(call.get("declined_fields") or [])

    updated_customer, updated_call, extracted = extract_turn_updates(
        user_text, customer, call  # type: ignore[arg-type]
    )

    just_declined = len(updated_call.get("declined_fields") or []) > prev_declined_count
    route, intent = classify_route(
        user_text,
        extracted,
        updated_call,
        just_declined=just_declined,
        prev_stage=prev_stage,
        prev_pending_task=prev_pending_task,
    )

    # Track repeated clarification attempts when user stays in the same pending
    # task without providing the field or triggering an explicit repair/interruption.
    active_pending = updated_call.get("pending_task")
    target_stage: WorkflowStage = (
        "closing" if intent == "closing" else _ROUTE_TO_STAGE[route]
    )

    if (
        prev_pending_task
        and active_pending == prev_pending_task
        and target_stage == prev_stage
        and not extracted
        and updated_call.get("repair_event") == "none"
    ):
        attempts = int(updated_call.get("clarification_attempts") or 0) + 1
        updated_call["clarification_attempts"] = attempts
        if attempts >= 2:
            updated_call["repair_event"] = "clarification_limit_reached"
            updated_call["repair_target_task"] = prev_pending_task
            updated_call["pending_task"] = None
            updated_call["clarification_attempts"] = 0
            active_pending = None

    if (
        prev_pending_task
        and active_pending == prev_pending_task
        and route != "escalation"
        and target_stage != prev_stage
    ):
        updated_call["interrupted_from_stage"] = prev_stage
    elif active_pending is None:
        updated_call["interrupted_from_stage"] = None

    updated_call["intent"] = intent
    updated_call["stage"] = target_stage

    current_lang = updated_call.get("preferred_language") or "en"
    detected_lang, switched_lang = detect_language_preference(
        user_text,
        current_preference=current_lang,  # type: ignore[arg-type]
    )
    updated_call["preferred_language"] = detected_lang
    logger.info(
        f"[Language] preference={detected_lang} explicitly_switched={switched_lang}"
    )

    prior_frustrated = int(updated_call.get("frustrated_turns") or 0)
    tone_result = analyze_tone(
        user_text,
        prior_frustrated_turns=prior_frustrated,
        clarification_attempts=int(updated_call.get("clarification_attempts") or 0),
    )
    updated_call["customer_tone"] = tone_result.tone
    updated_call["tone_confidence"] = tone_result.confidence
    updated_call["tone_signals"] = list(tone_result.signals)
    updated_call["tone_guidance"] = tone_result.response_guidance
    updated_call["frustrated_turns"] = (
        prior_frustrated + 1 if tone_result.tone == "frustrated" else prior_frustrated
    )
    updated_call["offer_human_from_tone"] = tone_result.should_offer_human
    logger.info(
        f"[Tone] detected={tone_result.tone} confidence={tone_result.confidence:.2f} "
        f"signals={list(tone_result.signals)} frustrated_turns={updated_call['frustrated_turns']}"
    )

    return {
        "messages": [{"role": "user", "content": user_text}],
        "customer": updated_customer,
        "call": updated_call,
        "route": route,
        "just_extracted_fields": extracted,
    }


def select_next_node(state: ConversationState) -> RouteTarget:
    """LangGraph conditional edge selector driven by ``route_turn_node``."""
    return state.get("route", "conversation")
