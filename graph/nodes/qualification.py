"""Qualification node powered by the Phase 4 configurable QuestionEngine."""

from __future__ import annotations

from graph.nodes.llm_helper import ResponseGenerator
from graph.state import ConversationState
from services.question_engine import QuestionEngine, RepairEvent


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
            next_rule = question_engine.select_next_rule(
                customer,  # type: ignore[arg-type]
                call,  # type: ignore[arg-type]
                stage="qualification",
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
            else:
                call["pending_task"] = None
                call["interrupted_from_stage"] = None
                notes.append(
                    "You have the key initial details. Briefly summarise what you have noted "
                    "and ask whether they would like an illustrative EMI estimate or a "
                    "document checklist for their chosen lender."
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
