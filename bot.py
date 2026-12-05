"""Entry point for the CARS24 AI Voice Agent (Phase 1 Voice PoC).

Run locally with the built-in browser WebRTC UI:
    python bot.py -t webrtc
Then open http://localhost:7860/client in your browser.
"""

from __future__ import annotations

from loguru import logger
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.transports.base_transport import TransportParams

from app.config import get_settings
from voice.pipeline import run_voice_bot

transport_params = {
    "webrtc": lambda: TransportParams(
        audio_in_enabled=True,
        audio_out_enabled=True,
    ),
}


async def bot(runner_args: RunnerArguments) -> None:
    """Pipecat development runner entry point."""
    settings = get_settings()
    settings.validate()

    logger.info(
        f"Starting CARS24 Voice Agent session "
        f"(STT={settings.deepgram_model}/{settings.deepgram_language}, "
        f"LLM={settings.gemini_model}, TTS={settings.cartesia_model})"
    )

    transport = await create_transport(runner_args, transport_params)
    await run_voice_bot(
        transport,
        settings,
        session_id=getattr(runner_args, "session_id", None),
        handle_sigint=getattr(runner_args, "handle_sigint", False),
        handle_sigterm=getattr(runner_args, "handle_sigterm", False),
        idle_timeout_secs=getattr(runner_args, "pipeline_idle_timeout_secs", 300.0),
    )


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()
