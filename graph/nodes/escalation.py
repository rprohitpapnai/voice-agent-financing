"""Human-in-the-loop escalation node with structured handoff package (Blueprint Section 14)."""

from __future__ import annotations

from datetime import datetime, timezone

from loguru import logger

from graph.state import ConversationState, summarize_customer_facts


def make_escalation_node():
    """Build the deterministic human-escalation node."""

    async def escalation_node(state: ConversationState) -> ConversationState:
        call = dict(state.get("call") or {})
        customer = state.get("customer") or {}
        reason = call.get("escalation_reason") or "explicit_human_request"
        session_id = state.get("session_id") or "unknown"

        handoff_summary = {
            "session_id": session_id,
            "escalated_at": datetime.now(timezone.utc).isoformat(),
            "reason": reason,
            "confirmed_facts": summarize_customer_facts(customer),  # type: ignore[arg-type]
            "raw_customer_records": dict(customer),
            "pending_task": call.get("pending_task"),
            "previous_stage": call.get("interrupted_from_stage") or call.get("stage"),
            "recent_turn_count": len(state.get("messages") or []),
        }
        logger.info(
            f"[Handoff] Escalating session={session_id} reason={reason} "
            f"facts={handoff_summary['confirmed_facts']}"
        )

        if reason == "suspected_fraud_or_unauthorised_access":
            spoken = (
                "I take security and unauthorised access very seriously. "
                "I am escalating this to a CARS24 human specialist right away and sharing "
                "a summary of our conversation so you don't have to repeat everything."
            )
        elif reason == "customer_dispute_or_complaint":
            spoken = (
                "I understand your concern, and a human representative is the right person "
                "to review this with you. I've prepared a summary of what we discussed and "
                "will hand you over to a CARS24 finance specialist."
            )
        else:
            spoken = (
                "Of course, I'll connect you with a CARS24 human finance representative. "
                "I've noted the details you've already shared so you won't need to repeat them."
            )

        call["stage"] = "escalation"
        call["human_handoff_requested"] = True
        call["handoff_summary"] = handoff_summary
        call["pending_task"] = None
        call["interrupted_from_stage"] = None
        call["last_question_asked"] = None

        return {
            "call": call,
            "assistant_response": spoken,
            "messages": [{"role": "assistant", "content": spoken}],
        }

    return escalation_node
