"""Qualification node: dynamically selects ONE missing field without repeating known facts."""

from __future__ import annotations

from graph.extractor import next_missing_qualification_field
from graph.nodes.llm_helper import ResponseGenerator
from graph.state import ConversationState


def make_qualification_node(system_prompt: str, generator: ResponseGenerator):
    """Build the customer-context / qualification workflow node."""

    async def qualification_node(state: ConversationState) -> ConversationState:
        call = dict(state.get("call") or {})
        customer = state.get("customer") or {}
        extracted = state.get("just_extracted_fields") or []

        next_missing = next_missing_qualification_field(customer, call)  # type: ignore[arg-type]
        notes: list[str] = []

        if extracted:
            notes.append(
                "Briefly acknowledge the details the customer just shared "
                f"({', '.join(extracted)}) so they know you noted them."
            )

        if next_missing:
            task_id, question_hint = next_missing
            call["pending_task"] = task_id
            call["interrupted_from_stage"] = None
            notes.append(f"Ask ONE clear question now: {question_hint}")
            notes.append("Do not ask for any detail already listed in known customer facts.")
        else:
            call["pending_task"] = None
            call["interrupted_from_stage"] = None
            notes.append(
                "You have the key initial details. Briefly summarise what you have noted "
                "and ask whether they would like to explore financing concepts or go over "
                "the documents typically requested by lenders."
            )

        response = await generator.agenerate(
            system_instruction=system_prompt,
            state=state,
            node_instruction=" ".join(notes),
        )
        call["last_question_asked"] = response
        return {
            "call": call,
            "assistant_response": response,
            "messages": [{"role": "assistant", "content": response}],
        }

    return qualification_node
