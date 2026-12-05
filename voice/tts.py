"""Text-to-Speech (TTS) service factory backed by Cartesia."""

from __future__ import annotations

from pipecat.services.cartesia.tts import CartesiaTTSService

from app.config import Settings


def create_tts_service(settings: Settings) -> CartesiaTTSService:
    """Create a streaming Cartesia TTS service.

    Omits ``model`` when ``settings.cartesia_model`` is unset or blank so
    Pipecat preserves its built-in default Cartesia model instead of sending
    an empty ``model_id`` to Cartesia.
    """
    tts_kwargs: dict[str, str] = {"voice": settings.cartesia_voice_id}
    if settings.cartesia_model:
        tts_kwargs["model"] = settings.cartesia_model

    return CartesiaTTSService(
        api_key=settings.cartesia_api_key,
        settings=CartesiaTTSService.Settings(**tts_kwargs),
    )
