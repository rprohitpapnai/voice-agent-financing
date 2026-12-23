"""Shared LLM generation helper and prompt grounding utilities for graph nodes."""

from __future__ import annotations

import re
from typing import Protocol

from google import genai
from google.genai import types
from loguru import logger

from app.config import Settings
from graph.state import ConversationState, summarize_customer_facts
from services.language import build_language_instruction

_MARKDOWN_CLEANUP_RE = re.compile(r"[*_`#]+")
_CARS24_PRONUNCIATION_RE = re.compile(r"\bCARS\s*24\b", re.IGNORECASE)
_WANTS_DETAIL_RE = re.compile(
    r"\b(?:in\s+detail|more\s+detail|details?|tell\s+me\s+more|explain\s+(?:more|fully|clearly)|"
    r"step\s+by\s+step|elaborate|break\s+(?:it\s+)?down|walk\s+me\s+through)\b",
    re.IGNORECASE,
)


def wants_detailed_response(user_text: str) -> bool:
    """Return True only when the customer explicitly asks for a deeper explanation."""
    return bool(_WANTS_DETAIL_RE.search(user_text or ""))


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
    """Strip markdown and normalize brand pronunciation for Cartesia TTS."""
    cleaned = _MARKDOWN_CLEANUP_RE.sub("", text)
    cleaned = re.sub(r"^\s*[-•]\s+", "", cleaned, flags=re.MULTILINE)
    cleaned = _CARS24_PRONUNCIATION_RE.sub("Cars Twenty Four", cleaned)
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

    customer_tone = call.get("customer_tone")
    tone_guidance = call.get("tone_guidance")
    if customer_tone and customer_tone != "neutral" and tone_guidance:
        lines.append(f"Detected customer tone: {customer_tone}. {tone_guidance}")

    emp_rec = customer.get("employment_type")
    if isinstance(emp_rec, dict) and emp_rec.get("value") == "retired":
        lines.append(
            "SENIOR / RETIRED EXTRA-CARE MODE: The customer is retired / a pensioner. "
            "Speak with extra warmth, patience, respect ('aap' and 'ji' in Hindi/Hinglish), and zero jargon. "
            "Never pressure them to use mobile apps; proactively remind them that a Cars Twenty Four human "
            "financing specialist is always happy to call and assist them personally step by step."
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
        latest_user = (state.get("latest_user_message") or "").strip()
        call = state.get("call") or {}
        preferred_language = call.get("preferred_language") or "en"
        language_rule = build_language_instruction(preferred_language)
        detailed = wants_detailed_response(latest_user) or any(
            marker in node_instruction
            for marker in (
                "COMPLETE FINANCING OUTLOOK",
                "SAMPLE CARS TWENTY FOUR OPTIONS",
                "CAR-TO-CAR EMI COMPARISON",
            )
        )
        length_rule = (
            "The customer asked for detail. Give a clear step-by-step explanation in 4 to 5 short spoken sentences so every step is crystal clear."
            if detailed
            else "Be specific and concise: reply in 1 to 2 short spoken sentences (under 30 words). Only go deep if the customer asks."
        )
        full_system = (
            f"{system_instruction}\n\n"
            f"{state_block}\n\n"
            f"=== CURRENT TURN DIRECTIVE ===\n{node_instruction}\n"
            f"{language_rule}\n"
            f"{length_rule} Never use bullet points, numbering, or markdown symbols. "
            "Always say 'Cars Twenty Four' instead of 'CARS24' and speak in first person ('we')."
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
            "max_output_tokens": 340 if detailed else 150,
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
