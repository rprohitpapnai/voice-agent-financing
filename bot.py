"""Entry point for the CARS24 AI Voice Agent (Phases 1–6).

Run locally with the built-in browser WebRTC UI + secure upload & monitoring routes:
    python bot.py -t webrtc
Then open http://localhost:7860/client in your browser.
"""

from __future__ import annotations

from fastapi import FastAPI
from loguru import logger
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport

from app.config import get_settings
from app.monitoring_routes import create_monitoring_router
from app.upload_routes import create_upload_router
from voice.pipeline import run_voice_bot
from voice.telephony import build_transport_params, extract_call_metadata

transport_params = build_transport_params()


def mount_upload_routes(fastapi_app: FastAPI) -> None:
    """Attach Phase 5 upload portal and Phase 6 redacted monitoring routes."""
    existing_paths = {getattr(r, "path", "") for r in fastapi_app.routes}
    if "/upload/{token}" not in existing_paths:
        fastapi_app.include_router(create_upload_router())
    if "/handoffs" not in existing_paths:
        fastapi_app.include_router(create_monitoring_router())


async def bot(runner_args: RunnerArguments) -> None:
    """Pipecat development runner entry point."""
    settings = get_settings()
    settings.validate()

    meta = extract_call_metadata(runner_args)
    logger.info(
        f"Starting CARS24 Voice Agent session={meta.session_id} channel={meta.channel} "
        f"(STT={settings.deepgram_model}/{settings.deepgram_language}, "
        f"LLM={settings.gemini_model}, TTS={settings.cartesia_model or 'default'})"
    )

    transport = await create_transport(runner_args, transport_params)
    await run_voice_bot(
        transport,
        settings,
        session_id=meta.session_id,
        handle_sigint=getattr(runner_args, "handle_sigint", False),
        handle_sigterm=getattr(runner_args, "handle_sigterm", False),
        idle_timeout_secs=getattr(runner_args, "pipeline_idle_timeout_secs", 300.0),
    )


if __name__ == "__main__":
    from pipecat.runner.run import app as runner_app
    from pipecat.runner.run import main

    mount_upload_routes(runner_app)
    main()
