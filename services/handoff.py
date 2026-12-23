"""Human handoff package builder, callback scheduling, and session resume service (Phase 6).

Implements Blueprint Section 14:
- Structured handoff packages containing call reference, redacted conversation
  summary, customer goal, confirmed facts with provenance, pending actions,
  document statuses/refs, escalation reason, and consent status.
- Supports live transfer simulation, callback scheduling, pause, and dropped-call
  resume without losing LangGraph checkpointed state.
"""

from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Literal

from graph.state import (
    ConversationState,
    get_field_value,
    summarize_customer_facts,
)
from services.observability import redact_trace_text

HandoffAction = Literal["transfer", "callback", "paused"]
HandoffStatus = Literal["open", "resumed", "completed"]


@dataclass
class HandoffPackage:
    """Structured, redacted handoff package delivered to a human specialist."""

    handoff_id: str
    session_id: str
    action: HandoffAction
    reason: str
    created_at: str
    customer_goal: str
    conversation_summary: str
    confirmed_facts: list[str]
    customer_provenance: dict[str, dict[str, Any]]
    pending_actions: list[str]
    document_statuses: dict[str, str]
    document_refs: dict[str, str]
    consent_status: str
    customer_tone: str = "neutral"
    priority_care: bool = False
    care_note: str | None = None
    callback_preference: str | None = None
    status: HandoffStatus = "open"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _infer_customer_goal(state: ConversationState) -> str:
    customer = state.get("customer") or {}
    call = state.get("call") or {}
    car = get_field_value(customer, "car_model")  # type: ignore[arg-type]
    lender = get_field_value(customer, "preferred_lender")  # type: ignore[arg-type]
    stage = call.get("stage") or "greeting"

    parts = ["Explore CARS24 used-car financing"]
    if car:
        parts.append(f"for a {car}")
    if lender:
        parts.append(f"with {lender}")
    if stage == "documents" or call.get("document_checklist"):
        parts.append("and prepare/submit lender documents")
    return " ".join(parts)


def _build_redacted_summary(state: ConversationState) -> str:
    messages = list(state.get("messages") or [])
    if not messages:
        return "Session started; no prior turns recorded."
    recent = messages[-6:]
    snippets = [
        f"{m['role']}: {redact_trace_text(m.get('content', ''), max_len=120)}"
        for m in recent
    ]
    return " | ".join(snippets)


def _build_pending_actions(state: ConversationState) -> list[str]:
    call = state.get("call") or {}
    actions: list[str] = []
    if call.get("pending_task"):
        actions.append(f"Pending workflow task: {call['pending_task']}")
    checklist = call.get("document_checklist")
    if isinstance(checklist, dict):
        for item in checklist.get("items") or []:
            if item.get("required") and item.get("status") not in ("validated", "uploaded"):
                actions.append(f"Document pending: {item['name']} ({item['status']})")
    return actions


class HandoffService:
    """Manages human escalations, callback tickets, and paused/dropped-call resume."""

    def __init__(self) -> None:
        self._handoffs: list[HandoffPackage] = []
        self._latest_by_session: dict[str, HandoffPackage] = {}

    def create_handoff(
        self,
        state: ConversationState,
        *,
        action: HandoffAction = "transfer",
        reason: str = "explicit_human_request",
        callback_preference: str | None = None,
    ) -> HandoffPackage:
        """Build and persist a redacted Section 14 handoff package."""
        session_id = state.get("session_id") or "unknown"
        customer = state.get("customer") or {}
        call = state.get("call") or {}
        checklist = call.get("document_checklist")
        doc_statuses = (
            {i["doc_id"]: i["status"] for i in checklist.get("items") or []}
            if isinstance(checklist, dict)
            else {}
        )

        provenance_copy: dict[str, dict[str, Any]] = {}
        for field_name, rec in customer.items():
            if isinstance(rec, dict):
                val = rec.get("value")
                provenance_copy[field_name] = {
                    "value": redact_trace_text(val) if isinstance(val, str) else val,
                    "source": rec.get("source", "user_provided"),
                    "verified": bool(rec.get("verified", False)),
                    "captured_at": rec.get("captured_at", ""),
                }

        emp_type = get_field_value(customer, "employment_type")  # type: ignore[arg-type]
        is_senior_priority = emp_type == "retired"
        care_note = (
            "Senior / Retired applicant — provide patient, jargon-free guidance, explain branch passbook or "
            "assisted document collection options, and review family co-applicant options if helpful."
            if is_senior_priority
            else None
        )

        pkg = HandoffPackage(
            handoff_id=f"hnd-{uuid.uuid4().hex[:10]}",
            session_id=session_id,
            action=action,
            reason=reason,
            created_at=datetime.now(timezone.utc).isoformat(),
            customer_goal=_infer_customer_goal(state),
            conversation_summary=_build_redacted_summary(state),
            confirmed_facts=summarize_customer_facts(customer),  # type: ignore[arg-type]
            customer_provenance=provenance_copy,
            pending_actions=_build_pending_actions(state),
            document_statuses=doc_statuses,
            document_refs=dict(call.get("document_refs") or {}),
            consent_status=call.get("consent_status") or "not_requested",
            customer_tone=call.get("customer_tone") or "neutral",
            priority_care=is_senior_priority,
            care_note=care_note,
            callback_preference=(
                redact_trace_text(callback_preference, max_len=100)
                if callback_preference
                else None
            ),
            status="open",
        )
        self._handoffs.append(pkg)
        self._latest_by_session[session_id] = pkg
        return pkg

    def mark_resumed(self, session_id: str) -> HandoffPackage | None:
        """Mark a paused or callback session as resumed upon reconnection."""
        latest = self._latest_by_session.get(session_id)
        if latest and latest.action in ("callback", "paused") and latest.status == "open":
            latest.status = "resumed"
            return latest
        return None

    def get_handoffs(self, session_id: str | None = None) -> list[HandoffPackage]:
        """List recorded handoff packages, optionally filtered to one session."""
        if session_id is None:
            return list(self._handoffs)
        return [h for h in self._handoffs if h.session_id == session_id]

    def get_latest_for_session(self, session_id: str) -> HandoffPackage | None:
        """Return the latest handoff/callback/pause record for a session."""
        return self._latest_by_session.get(session_id)
