"""Compiled LangGraph conversation workflow with checkpointing, EMI calculator, RAG & checklists."""

from __future__ import annotations

from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from app.config import Settings
from graph.nodes.conversation import make_conversation_node
from graph.nodes.documents import make_documents_node
from graph.nodes.escalation import make_escalation_node
from graph.nodes.finance import make_finance_node
from graph.nodes.llm_helper import GeminiResponseGenerator, ResponseGenerator
from graph.nodes.qualification import make_qualification_node
from graph.routing import route_turn_node, select_next_node
from graph.state import ConversationState
from knowledge.retrieval import FinanceKnowledgeRetriever
from services.document_checklist import DocumentChecklistEngine
from services.finance_calculator import (
    DEFAULT_DEMO_ANNUAL_RATE_PCT,
    DEFAULT_DEMO_TENURE_MONTHS,
)
from services.portal_guidance import BankPortalGuidanceService
from services.question_engine import QuestionEngine


def compile_workflow(
    *,
    system_prompt: str,
    generator: ResponseGenerator,
    faq_retriever: FinanceKnowledgeRetriever | None = None,
    portal_guidance: BankPortalGuidanceService | None = None,
    checklist_engine: DocumentChecklistEngine | None = None,
    question_engine: QuestionEngine | None = None,
    default_interest_rate_pct: float = DEFAULT_DEMO_ANNUAL_RATE_PCT,
    default_tenure_months: int = DEFAULT_DEMO_TENURE_MONTHS,
    checkpointer: Any | None = None,
):
    """Build and compile the CARS24 LangGraph StateGraph with checkpointing."""
    resolved_faqs = faq_retriever or FinanceKnowledgeRetriever()
    resolved_portals = portal_guidance or BankPortalGuidanceService()
    resolved_checklists = checklist_engine or DocumentChecklistEngine()
    resolved_questions = question_engine or QuestionEngine()

    graph = StateGraph(ConversationState)

    graph.add_node("route_turn", route_turn_node)
    graph.add_node("conversation", make_conversation_node(system_prompt, generator))
    graph.add_node(
        "finance",
        make_finance_node(
            system_prompt,
            generator,
            faq_retriever=resolved_faqs,
            default_interest_rate_pct=default_interest_rate_pct,
            default_tenure_months=default_tenure_months,
        ),
    )
    graph.add_node(
        "qualification",
        make_qualification_node(
            system_prompt,
            generator,
            question_engine=resolved_questions,
        ),
    )
    graph.add_node(
        "documents",
        make_documents_node(
            system_prompt,
            generator,
            faq_retriever=resolved_faqs,
            portal_guidance=resolved_portals,
            checklist_engine=resolved_checklists,
            question_engine=resolved_questions,
        ),
    )
    graph.add_node("escalation", make_escalation_node())

    graph.add_edge(START, "route_turn")
    graph.add_conditional_edges(
        "route_turn",
        select_next_node,
        {
            "conversation": "conversation",
            "finance": "finance",
            "qualification": "qualification",
            "documents": "documents",
            "escalation": "escalation",
        },
    )

    for terminal_node in ("conversation", "finance", "qualification", "documents", "escalation"):
        graph.add_edge(terminal_node, END)

    return graph.compile(checkpointer=checkpointer or MemorySaver())


class VoiceWorkflow:
    """High-level wrapper around the compiled LangGraph workflow and checkpointer."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        system_prompt: str | None = None,
        generator: ResponseGenerator | None = None,
        faq_retriever: FinanceKnowledgeRetriever | None = None,
        portal_guidance: BankPortalGuidanceService | None = None,
        checklist_engine: DocumentChecklistEngine | None = None,
        question_engine: QuestionEngine | None = None,
        default_interest_rate_pct: float | None = None,
        default_tenure_months: int | None = None,
        checkpointer: Any | None = None,
    ):
        if generator is None:
            if settings is None:
                raise ValueError("Provide either `settings` or a custom `generator`.")
            generator = GeminiResponseGenerator(settings)

        resolved_prompt = (
            system_prompt
            if system_prompt is not None
            else (settings.system_prompt if settings else "")
        )
        resolved_rate = (
            default_interest_rate_pct
            if default_interest_rate_pct is not None
            else (
                settings.default_illustrative_interest_rate
                if settings
                else DEFAULT_DEMO_ANNUAL_RATE_PCT
            )
        )
        resolved_tenure = (
            default_tenure_months
            if default_tenure_months is not None
            else (
                settings.default_illustrative_tenure_months
                if settings
                else DEFAULT_DEMO_TENURE_MONTHS
            )
        )
        self._checkpointer = checkpointer or MemorySaver()
        self._app = compile_workflow(
            system_prompt=resolved_prompt,
            generator=generator,
            faq_retriever=faq_retriever,
            portal_guidance=portal_guidance,
            checklist_engine=checklist_engine,
            question_engine=question_engine,
            default_interest_rate_pct=resolved_rate,
            default_tenure_months=resolved_tenure,
            checkpointer=self._checkpointer,
        )

    @staticmethod
    def _thread_config(session_id: str) -> dict[str, Any]:
        return {"configurable": {"thread_id": session_id}}

    async def ainvoke_turn(self, session_id: str, user_text: str) -> ConversationState:
        """Process one customer utterance and return the updated checkpointed state."""
        result = await self._app.ainvoke(
            {
                "session_id": session_id,
                "latest_user_message": user_text,
            },
            config=self._thread_config(session_id),
        )
        return result

    async def aseed_assistant_message(self, session_id: str, assistant_text: str) -> None:
        """Record an initial spoken greeting into the session checkpoint."""
        config = self._thread_config(session_id)
        await self._app.aupdate_state(
            config,
            {
                "session_id": session_id,
                "messages": [{"role": "assistant", "content": assistant_text}],
                "call": {
                    "stage": "greeting",
                    "pending_task": "collect_vehicle_price",
                    "last_question_asked": assistant_text,
                },
            },
        )

    def get_session_state(self, session_id: str) -> dict[str, Any]:
        """Inspect the latest persisted checkpoint values for a session."""
        snapshot = self._app.get_state(self._thread_config(session_id))
        return dict(snapshot.values) if snapshot and snapshot.values else {}
