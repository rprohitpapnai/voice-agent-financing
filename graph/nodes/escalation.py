"""Human-in-the-loop escalation, callback scheduling, and handoff node (Phase 6)."""

from __future__ import annotations

from loguru import logger

from graph.state import ConversationState
from services.handoff import HandoffAction, HandoffService


def make_escalation_node(*, handoff_service: HandoffService):
    """Build the deterministic human-escalation and callback-scheduling node."""

    async def escalation_node(state: ConversationState) -> ConversationState:
        call = dict(state.get("call") or {})
        session_id = state.get("session_id") or "unknown"
        intent = call.get("intent") or "human_escalation"
        is_callback = intent == "callback_scheduled" or bool(call.get("callback_requested"))

        action: HandoffAction = "callback" if is_callback else "transfer"
        reason = (
            "customer_requested_callback"
            if is_callback
            else (call.get("escalation_reason") or "explicit_human_request")
        )
        callback_pref = call.get("callback_preference") if is_callback else None

        pkg = handoff_service.create_handoff(
            state,
            action=action,
            reason=reason,
            callback_preference=callback_pref,
        )
        logger.info(
            f"[Handoff] id={pkg.handoff_id} action={pkg.action} session={session_id} "
            f"reason={reason} facts={pkg.confirmed_facts}"
        )

        if is_callback:
            when_note = f" around {callback_pref}" if callback_pref else " at a convenient time"
            spoken = (
                f"No problem at all. I've noted your request for a callback{when_note} "
                "and saved the details you've already shared so we can pick up right where "
                "we left off without repeating questions."
            )
            # Preserve pending_task so the checkpoint resumes seamlessly later!
            call["callback_requested"] = False
            call["stage"] = "escalation"
            call["handoff_summary"] = pkg.to_dict()
            return {
                "call": call,
                "assistant_response": spoken,
                "messages": [{"role": "assistant", "content": spoken}],
            }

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
        elif reason == "out_of_authority_action":
            spoken = (
                "I can only provide financing guidance and document assistance—I cannot "
                "approve loans, waive charges, or override lender decisions. Let me connect "
                "you with a CARS24 human finance specialist with your summary ready."
            )
        else:
            spoken = (
                "Of course, I'll connect you with a CARS24 human finance representative. "
                "I've noted the details you've already shared so you won't need to repeat them."
            )

        call["stage"] = "escalation"
        call["human_handoff_requested"] = True
        call["handoff_summary"] = pkg.to_dict()
        call["pending_task"] = None
        call["interrupted_from_stage"] = None
        call["last_question_asked"] = None

        return {
            "call": call,
            "assistant_response": spoken,
            "messages": [{"role": "assistant", "content": spoken}],
        }

    return escalation_node
