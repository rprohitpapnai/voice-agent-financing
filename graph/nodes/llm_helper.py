"""Shared LLM generation helper and prompt grounding utilities for graph nodes."""

from __future__ import annotations

import re
from typing import Protocol

from google import genai
from google.genai import types
from loguru import logger

from app.config import Settings
from graph.state import ConversationState, summarize_customer_facts

_MARKDOWN_CLEANUP_RE = re.compile(r"[*_`#]+")


class ResponseGenerator(Protocol):
    """Protocol for generating spoken-friendly responses inside LangGraph nodes."""

    async def agenerate(
        self,
        *,
        system_instruction: str,
        state: ConversationState,
        node_instruction: str,
    ) -> str:
        """Generate a concise, voice-friendly assistant response."""
        ...


def sanitize_for_speech(text: str) -> str:
    """Strip accidental markdown formatting so TTS reads clean natural speech."""
    cleaned = _MARKDOWN_CLEANUP_RE.sub("", text)
    cleaned = re.sub(r"^\s*[-•]\s+", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def build_state_context_block(state: ConversationState) -> str:
    """Render structured customer and call state for LLM grounding."""
    customer = state.get("customer") or {}
    call = state.get("call") or {}

    facts = summarize_customer_facts(customer)  # type: ignore[arg-type]
    declined = call.get("declined_fields") or []
    stage = call.get("stage", "greeting")
    pending = call.get("pending_task")
    interrupted_from = call.get("interrupted_from_stage")

    lines = [
        "=== STRUCTURED CONVERSATION STATE ===",
        f"Current workflow stage: {stage}",
    ]
    if facts:
        lines.append("Known customer facts (DO NOT ask for these again):")
        lines.extend(f"- {fact}" for fact in facts)
    else:
        lines.append("Known customer facts: none collected yet.")

    if declined:
        lines.append(
            "Fields the customer declined or deferred (DO NOT ask again or pressure them): "
            + ", ".join(declined)
        )

    if pending:
        lines.append(f"Active pending task: {pending}")
    if interrupted_from:
        lines.append(
            f"Note: customer interrupted from '{interrupted_from}' with a side question. "
            "Answer their current question first, then briefly and naturally return to the pending task."
        )

    return "\n".join(lines)


class GeminiResponseGenerator:
    """Async Gemini response generator using the installed ``google-genai`` SDK."""

    def __init__(self, settings: Settings):
        self._settings = settings
        self._client = genai.Client(api_key=settings.google_api_key)

    async def agenerate(
        self,
        *,
        system_instruction: str,
        state: ConversationState,
        node_instruction: str,
    ) -> str:
        """Call Gemini asynchronously with structured state + node directives."""
        state_block = build_state_context_block(state)
        full_system = (
            f"{system_instruction}\n\n"
            f"{state_block}\n\n"
            f"=== CURRENT TURN DIRECTIVE ===\n{node_instruction}\n"
            "Keep your reply to 2-3 short, natural spoken sentences suitable for a phone call. "
            "Never use bullet points, numbering, or markdown symbols."
        )

        history = list(state.get("messages") or [])
        contents: list[types.Content] = []
        for turn in history[-12:]:
            role = "user" if turn["role"] == "user" else "model"
            text = (turn.get("content") or "").strip()
            if text:
                contents.append(
                    types.Content(role=role, parts=[types.Part.from_text(text=text)])
                )

        if not contents:
            latest = (state.get("latest_user_message") or "").strip()
            contents.append(
                types.Content(role="user", parts=[types.Part.from_text(text=latest or "Hello")])
            )

        config_kwargs: dict = {
            "system_instruction": full_system,
            "temperature": 0.3,
            "max_output_tokens": 256,
        }
        # Minimize voice latency on Gemini 2.5 series by disabling hidden thinking tokens.
        if self._settings.gemini_model.startswith("gemini-2.5"):
            config_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)

        try:
            response = await self._client.aio.models.generate_content(
                model=self._settings.gemini_model,
                contents=contents,
                config=types.GenerateContentConfig(**config_kwargs),
            )
            text = (response.text or "").strip()
            if not text:
                logger.warning("Gemini returned empty text; using safe fallback.")
                return "I want to make sure I help you accurately. Could you repeat that for me?"
            return sanitize_for_speech(text)
        except Exception as exc:
            logger.error(f"Gemini generation failed inside LangGraph node: {exc}")
            return (
                "I'm having a brief technical issue right now. "
                "Could you repeat that, or would you like me to connect you with a human representative?"
            )
