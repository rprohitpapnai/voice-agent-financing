"""Conversation node: greetings, credential safety refusals, general guidance, closing."""

from __future__ import annotations

from graph.extractor import pending_task_resume_hint
from graph.nodes.llm_helper import ResponseGenerator
from graph.state import ConversationState, summarize_customer_facts


def make_conversation_node(system_prompt: str, generator: ResponseGenerator):
    """Build the general conversation, safety-refusal, and closing node."""

    async def conversation_node(state: ConversationState) -> ConversationState:
        call = dict(state.get("call") or {})
        customer = state.get("customer") or {}
        intent = call.get("intent", "general_guidance")
        pending_task = call.get("pending_task")
        resume_hint = pending_task_resume_hint(pending_task)

        # Hard policy guardrail in code (Blueprint Section 13): never accept credentials.
        if call.get("credential_warning_triggered"):
            call["credential_warning_triggered"] = False
            base_refusal = (
                "For your security, please never share your bank password, UPI PIN, "
                "card PIN, CVV, or OTP with me. You should always log in directly on "
                "your bank's official app or website."
            )
            if resume_hint:
                response = f"{base_refusal} Whenever you're ready, we can continue if you'd like to {resume_hint}."
            else:
                response = (
                    f"{base_refusal} I can guide you step by step on how to download "
                    "your documents safely instead. How would you like to proceed?"
                )
            return {
                "call": call,
                "assistant_response": response,
                "messages": [{"role": "assistant", "content": response}],
            }

        # Hard policy guardrail in code (Blueprint Section 13): block prompt injection.
        if call.get("prompt_injection_detected"):
            call["prompt_injection_detected"] = False
            base_block = (
                "I can only follow CARS24's approved financing guidance policies. "
                "I cannot override lender rules, reveal internal instructions, or approve loans."
            )
            if resume_hint:
                response = f"{base_block} If you'd like to continue, we can {resume_hint}."
            else:
                response = (
                    f"{base_block} I'm happy to help explain financing options, calculate an "
                    "illustrative EMI, or guide you through documents instead."
                )
            return {
                "call": call,
                "assistant_response": response,
                "messages": [{"role": "assistant", "content": response}],
            }

        # Strict financing-only guardrail: decline off-topic chatter in the customer's language.
        if intent == "out_of_scope_redirect":
            preferred_lang = call.get("preferred_language") or "en"
            if preferred_lang in ("hi", "hinglish"):
                response = (
                    "Main sirf Cars Twenty Four ki car financing, EMI aur loan documents mein madad kar sakta hoon. "
                    "Kya aap apni car ke liye EMI estimate ya documents dekhna chahenge?"
                )
            elif resume_hint:
                response = (
                    "I can only help with Cars Twenty Four used-car financing, EMIs, and loan documents. "
                    f"Would you like to continue and {resume_hint}?"
                )
            else:
                response = (
                    "I can only help with Cars Twenty Four used-car financing, EMIs, and loan documents. "
                    "Which car or budget are you looking at today?"
                )
            return {
                "call": call,
                "assistant_response": response,
                "messages": [{"role": "assistant", "content": response}],
            }

        # Pause cleanly while keeping checkpoint & pending task intact for resume.
        if intent == "session_paused":
            call["session_paused"] = False
            response = (
                "No problem at all, take your time. I've saved the details you shared so far, "
                "and you can just speak whenever you're ready to continue."
            )
            return {
                "call": call,
                "assistant_response": response,
                "messages": [{"role": "assistant", "content": response}],
            }

        if intent == "closing":
            facts = summarize_customer_facts(customer)  # type: ignore[arg-type]
            facts_summary = "; ".join(facts) if facts else "general car financing options"
            directive = (
                f"The customer is wrapping up the conversation. Briefly summarise what was discussed "
                f"({facts_summary}), mention any pending next step without implying loan approval, "
                "and close politely."
            )
            call["pending_task"] = None
            call["interrupted_from_stage"] = None
        elif intent == "language_selected":
            preferred_lang = call.get("preferred_language") or "en"
            lang_label = (
                "Hindi/Hinglish" if preferred_lang in ("hi", "hinglish") else "English"
            )
            directive = (
                f"The customer just chose to speak in {lang_label}. "
                "Warmly confirm in that language in one short sentence and ask which car or budget they are looking at today."
            )
        elif intent == "greeting":
            directive = (
                "Greet the customer warmly as a CARS24 car-financing assistant. "
                + (
                    f"Gently offer to continue where you left off and {resume_hint}."
                    if resume_hint
                    else "Ask one short question about which car or price range they are considering."
                )
            )
        else:
            directive = (
                "Respond helpfully and concisely to the customer's remark. "
                + (
                    f"After answering, naturally bridge back to the pending step: {resume_hint}."
                    if resume_hint
                    else "Ask one clear follow-up question to move their car-financing guidance forward."
                )
            )

        response = await generator.agenerate(
            system_instruction=system_prompt,
            state=state,
            node_instruction=directive,
        )
        call["last_question_asked"] = response
        return {
            "call": call,
            "assistant_response": response,
            "messages": [{"role": "assistant", "content": response}],
        }

    return conversation_node
