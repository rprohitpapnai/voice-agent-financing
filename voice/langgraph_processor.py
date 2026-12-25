"""Pipecat FrameProcessor bridging real-time voice turns to the LangGraph workflow."""

from __future__ import annotations

import asyncio
import time
import uuid

from loguru import logger
from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    Frame,
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from graph.workflow import VoiceWorkflow


def _extract_latest_user_text(frame: LLMContextFrame) -> str | None:
    """Pull the latest plain-text user utterance from an LLMContextFrame."""
    messages = frame.context.get_messages()
    if not messages:
        return None

    last_message = messages[-1]
    if not isinstance(last_message, dict):
        return None
    if last_message.get("role") != "user":
        return None

    content = last_message.get("content")
    if isinstance(content, str):
        text = content.strip()
        return text or None

    if isinstance(content, list):
        parts = [
            item.get("text", "").strip()
            for item in content
            if isinstance(item, dict) and item.get("type") == "text"
        ]
        joined = " ".join(p for p in parts if p).strip()
        return joined or None

    return None


class LangGraphLLMProcessor(FrameProcessor):
    """FrameProcessor that runs each voice turn through the stateful LangGraph workflow.

    Sits in the LLM slot of the Pipecat pipeline:
    ``transport.input -> STT -> user_aggregator -> LangGraphLLMProcessor -> TTS -> transport.output -> assistant_aggregator``.

    Supports barge-in cancellations via ``InterruptionFrame`` and logs structured
    workflow state transitions (stage, route, extracted fields, pending task).
    """

    def __init__(
        self,
        workflow: VoiceWorkflow,
        *,
        session_id: str | None = None,
        name: str | None = None,
    ):
        super().__init__(name=name or "LangGraphLLMProcessor")
        self._workflow = workflow
        self._session_id = session_id or f"call-{uuid.uuid4().hex[:12]}"
        self._inflight_task: asyncio.Task | None = None

    @property
    def session_id(self) -> str:
        """Return the checkpoint thread/session identifier for this call."""
        return self._session_id

    @property
    def workflow(self) -> VoiceWorkflow:
        """Return the backing LangGraph VoiceWorkflow instance."""
        return self._workflow

    async def seed_greeting(self, greeting_text: str) -> None:
        """Record the initial greeting in the LangGraph session checkpoint."""
        await self._workflow.aseed_assistant_message(self._session_id, greeting_text)

    async def _cancel_inflight(self) -> None:
        task = self._inflight_task
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        self._inflight_task = None

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)

        if isinstance(frame, (InterruptionFrame, CancelFrame, EndFrame)):
            await self._cancel_inflight()
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, LLMContextFrame):
            user_text = _extract_latest_user_text(frame)
            if not user_text:
                logger.debug(f"{self}: Skipping LLMContextFrame with no trailing user text")
                return

            await self._cancel_inflight()
            self._inflight_task = self.create_task(
                self._run_turn(user_text),
                f"{self}::turn",
            )
            return

        await self.push_frame(frame, direction)

    async def _run_turn(self, user_text: str) -> None:
        started_at = time.monotonic()
        emitted_start = False
        try:
            result = await self._workflow.ainvoke_turn(self._session_id, user_text)
            response_text = (result.get("assistant_response") or "").strip()
            call_ctx = result.get("call") or {}
            extracted = result.get("just_extracted_fields") or []
            elapsed = time.monotonic() - started_at

            emi_calc = call_ctx.get("last_emi_calculation")
            emi_summary = (
                f"₹{emi_calc['monthly_emi_inr']}/mo@{emi_calc['annual_interest_rate_pct']}%"
                if isinstance(emi_calc, dict)
                else None
            )
            checklist = call_ctx.get("document_checklist")
            checklist_id = checklist.get("policy_id") if isinstance(checklist, dict) else None
            upload_url = call_ctx.get("upload_link_url")
            logger.info(
                f"[LangGraph] session={self._session_id} route={result.get('route')} "
                f"stage={call_ctx.get('stage')} pending={call_ctx.get('pending_task')} "
                f"repair={call_ctx.get('repair_event')} extracted={extracted} "
                f"emi={emi_summary} faqs={call_ctx.get('retrieved_faq_ids')} "
                f"checklist={checklist_id} bank_guide={call_ctx.get('bank_guide_used')} "
                f"consent={call_ctx.get('consent_status')} "
                f"refs={list((call_ctx.get('document_refs') or {}).keys())} "
                f"elapsed={elapsed:.3f}s"
            )
            if upload_url and call_ctx.get("consent_status") == "granted":
                logger.info(f"[SecureUploadLink] Open in browser: {upload_url}")

            if response_text:
                # Only open a TTS/LLM response context once we have non-empty text
                # so Cartesia never receives an empty flush ("No valid transcripts passed").
                await self.push_frame(LLMFullResponseStartFrame())
                emitted_start = True
                text_frame = LLMTextFrame(text=response_text)
                text_frame.includes_inter_frame_spaces = True
                await self.push_frame(text_frame)
        except asyncio.CancelledError:
            logger.debug(f"{self}: Turn cancelled due to barge-in/shutdown")
            raise
        except Exception as exc:
            logger.error(f"{self}: Error invoking LangGraph workflow: {exc}")
            await self.push_error(error_msg=f"LangGraph turn failed: {exc}", exception=exc)
        finally:
            if emitted_start:
                await self.push_frame(LLMFullResponseEndFrame())
            self._inflight_task = None
