"""LLM service factory backed by Google Gemini."""

from __future__ import annotations

from pipecat.services.google.llm import GoogleLLMService

from app.config import Settings


def create_llm_service(settings: Settings) -> GoogleLLMService:
    """Create a Google Gemini LLM service for the Phase 1 voice pipeline."""
    return GoogleLLMService(
        api_key=settings.google_api_key,
        settings=GoogleLLMService.Settings(
            model=settings.gemini_model,
            temperature=0.4,
        ),
    )
