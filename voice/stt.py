"""Speech-to-Text (STT) service factory backed by Deepgram."""

from __future__ import annotations

from pipecat.services.deepgram.stt import DeepgramSTTService

from app.config import Settings


def create_stt_service(settings: Settings) -> DeepgramSTTService:
    """Create a streaming Deepgram STT service."""
    return DeepgramSTTService(
        api_key=settings.deepgram_api_key,
        settings=DeepgramSTTService.Settings(
            model=settings.deepgram_model,
            language=settings.deepgram_language,
            smart_format=True,
            punctuate=True,
            numerals=True,
            interim_results=True,
        ),
    )
