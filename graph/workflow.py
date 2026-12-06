"""Compiled LangGraph conversation workflow with checkpointing, tools, handoff & redacted tracing."""

from __future__ import annotations

import time
from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from app.config import Settings
from app.dependencies import (
    get_consent_service,
    get_handoff_service,
    get_observability_service,
    get_upload_service,
)
from graph.extractor import pending_task_resume_hint
from graph.nodes.conversation import make_conversation_node
from graph.nodes.documents import make_documents_node
from graph.nodes.escalation import make_escalation_node
from graph.nodes.finance import make_finance_node
from graph.nodes.llm_helper import GeminiResponseGenerator, ResponseGenerator
from graph.nodes.qualification import make_qualification_node
from graph.routing import route_turn_node, select_next_node
from graph.state import ConversationState, summarize_customer_facts
from integrations.upload_service import SecureUploadService
from knowledge.retrieval import FinanceKnowledgeRetriever
from services.consent import ConsentAuditService
from services.document_checklist import DocumentChecklistEngine
from services.finance_calculator import (
    DEFAULT_DEMO_ANNUAL_RATE_PCT,
    DEFAULT_DEMO_TENURE_MONTHS,
)
from services.handoff import HandoffService
from services.observability import ObservabilityService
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
    consent_service: ConsentAuditService | None = None,
    upload_service: SecureUploadService | None = None,
    handoff_service: HandoffService | None = None,
    default_interest_rate_pct: float = DEFAULT_DEMO_ANNUAL_RATE_PCT,
    default_tenure_months: int = DEFAULT_DEMO_TENURE_MONTHS,
    checkpointer: Any | None = None,
):
    """Build and compile the CARS24 LangGraph StateGraph with checkpointing."""
    resolved_faqs = faq_retriever or FinanceKnowledgeRetriever()
    resolved_portals = portal_guidance or BankPortalGuidanceService()
    resolved_checklists = checklist_engine or DocumentChecklistEngine()
    resolved_questions = question_engine or QuestionEngine()
    resolved_consent = consent_service or get_consent_service()
    resolved_upload = upload_service or (
        SecureUploadService(consent_service=resolved_consent)
        if consent_service is not None
        else get_upload_service()
    )
    resolved_handoff = handoff_service or get_handoff_service()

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
            consent_service=resolved_consent,
            upload_service=resolved_upload,
        ),
    )
    graph.add_node("escalation", make_escalation_node(handoff_service=resolved_handoff))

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
    """High-level wrapper around the compiled LangGraph workflow, handoff & observability."""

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
        consent_service: ConsentAuditService | None = None,
        upload_service: SecureUploadService | None = None,
        handoff_service: HandoffService | None = None,
        observability_service: ObservabilityService | None = None,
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
        self._consent_service = consent_service or get_consent_service()
        self._upload_service = upload_service or (
            SecureUploadService(consent_service=self._consent_service)
            if consent_service is not None
            else get_upload_service()
        )
        self._handoff_service = handoff_service or get_handoff_service()
        self._observability_service = observability_service or get_observability_service()
        self._checkpointer = checkpointer or MemorySaver()
        self._app = compile_workflow(
            system_prompt=resolved_prompt,
            generator=generator,
            faq_retriever=faq_retriever,
            portal_guidance=portal_guidance,
            checklist_engine=checklist_engine,
            question_engine=question_engine,
            consent_service=self._consent_service,
            upload_service=self._upload_service,
            handoff_service=self._handoff_service,
            default_interest_rate_pct=resolved_rate,
            default_tenure_months=resolved_tenure,
            checkpointer=self._checkpointer,
        )

    @property
    def consent_service(self) -> ConsentAuditService:
        return self._consent_service

    @property
    def upload_service(self) -> SecureUploadService:
        return self._upload_service

    @property
    def handoff_service(self) -> HandoffService:
        return self._handoff_service

    @property
    def observability_service(self) -> ObservabilityService:
        return self._observability_service

    @staticmethod
    def _thread_config(session_id: str) -> dict[str, Any]:
        return {"configurable": {"thread_id": session_id}}

    async def ainvoke_turn(self, session_id: str, user_text: str) -> ConversationState:
        """Process one customer utterance, persist checkpoint, and record a redacted trace."""
        started = time.monotonic()
        result = await self._app.ainvoke(
            {
                "session_id": session_id,
                "latest_user_message": user_text,
            },
            config=self._thread_config(session_id),
        )
        latency_ms = (time.monotonic() - started) * 1000.0

        call_ctx = result.get("call") or {}
        checklist = call_ctx.get("document_checklist")
        intent = call_ctx.get("intent") or ""
        self._observability_service.record_turn(
            session_id=session_id,
            user_text=user_text,
            assistant_text=result.get("assistant_response") or "",
            route=result.get("route") or "conversation",
            stage=call_ctx.get("stage") or "greeting",
            intent=intent,
            latency_ms=latency_ms,
            extracted_fields=result.get("just_extracted_fields") or (),
            retrieved_faq_ids=call_ctx.get("retrieved_faq_ids") or (),
            emi_calculated=isinstance(call_ctx.get("last_emi_calculation"), dict),
            bank_guide_used=call_ctx.get("bank_guide_used"),
            checklist_policy_id=(
                checklist.get("policy_id") if isinstance(checklist, dict) else None
            ),
            consent_status=call_ctx.get("consent_status"),
            repair_event=call_ctx.get("repair_event"),
            escalation_reason=call_ctx.get("escalation_reason"),
            credential_blocked=(intent == "credential_safety_refusal"),
            prompt_injection_blocked=(intent == "prompt_injection_refusal"),
            customer_tone=call_ctx.get("customer_tone") or "neutral",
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

    async def aresume_session(self, session_id: str) -> str:
        """Resume a dropped, paused, or callback session from its saved checkpoint."""
        state = self.get_session_state(session_id)
        self._handoff_service.mark_resumed(session_id)

        customer = state.get("customer") or {}
        call = state.get("call") or {}
        facts = summarize_customer_facts(customer)
        pending_hint = pending_task_resume_hint(call.get("pending_task"))

        if not facts and not pending_hint:
            return (
                "Welcome back to CARS24 car financing assistance. "
                "How can I help you today?"
            )

        summary_part = (
            f"Earlier we noted {', '.join(facts[:3])}. " if facts else ""
        )
        next_part = (
            f"Whenever you're ready, we can pick up right where we left off and {pending_hint}."
            if pending_hint
            else "Would you like to continue with your financing options or document checklist?"
        )
        resume_msg = f"Welcome back! {summary_part}{next_part}"

        await self._app.aupdate_state(
            self._thread_config(session_id),
            {"messages": [{"role": "assistant", "content": resume_msg}]},
        )
        return resume_msg

    def get_session_state(self, session_id: str) -> dict[str, Any]:
        """Inspect the latest persisted checkpoint values for a session."""
        snapshot = self._app.get_state(self._thread_config(session_id))
        return dict(snapshot.values) if snapshot and snapshot.values else {}
