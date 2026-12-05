"""Text-to-Speech (TTS) service factory backed by Cartesia."""

from __future__ import annotations

from pipecat.services.cartesia.tts import CartesiaTTSService

from app.config import Settings


def create_tts_service(settings: Settings) -> CartesiaTTSService:
    """Create a streaming Cartesia TTS service."""
    return CartesiaTTSService(
        api_key=settings.cartesia_api_key,
        settings=CartesiaTTSService.Settings(
            voice=settings.cartesia_voice_id,
            model=settings.cartesia_model,
        ),
    )
