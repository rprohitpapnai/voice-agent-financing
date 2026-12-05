"""Pipecat real-time voice pipeline assembly and lifecycle management."""

from __future__ import annotations

from loguru import logger
from pipecat.frames.frames import LLMRunFrame
from pipecat.observers.user_bot_latency_observer import UserBotLatencyObserver
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.transports.base_transport import BaseTransport
from pipecat.workers.runner import WorkerRunner

from app.config import Settings
from voice.llm import create_llm_service
from voice.stt import create_stt_service
from voice.tts import create_tts_service
from voice.vad import create_vad_analyzer


def create_latency_observer() -> UserBotLatencyObserver:
    """Create a latency observer that logs turn-by-turn response latency."""
    observer = UserBotLatencyObserver()

    @observer.event_handler("on_first_bot_speech_latency")
    async def on_first_bot_speech_latency(obs, latency_seconds: float):
        logger.info(f"[Latency] First bot speech after connect: {latency_seconds * 1000:.0f} ms")

    @observer.event_handler("on_latency_measured")
    async def on_latency_measured(obs, latency_seconds: float):
        logger.info(f"[Latency] User-to-bot response latency: {latency_seconds * 1000:.0f} ms")

    return observer


def build_pipeline_worker(
    transport: BaseTransport,
    settings: Settings,
) -> tuple[PipelineWorker, LLMContext]:
    """Assemble the Phase 1 Pipecat voice pipeline and wrap it in a PipelineWorker."""
    stt = create_stt_service(settings)
    llm = create_llm_service(settings)
    tts = create_tts_service(settings)
    vad = create_vad_analyzer(settings)
    latency_observer = create_latency_observer()

    messages = [
        {
            "role": "system",
            "content": settings.system_prompt,
        }
    ]
    context = LLMContext(messages=messages)
    context_aggregator = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            vad_analyzer=vad,
        ),
    )

    pipeline = Pipeline(
        [
            transport.input(),
            stt,
            context_aggregator.user(),
            llm,
            tts,
            transport.output(),
            context_aggregator.assistant(),
        ]
    )

    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(
            enable_metrics=True,
            enable_usage_metrics=True,
        ),
        observers=[latency_observer],
        enable_rtvi=True,
    )

    return worker, context


async def run_voice_bot(
    transport: BaseTransport,
    settings: Settings,
    *,
    handle_sigint: bool = False,
) -> None:
    """Run the voice bot session for a connected transport."""
    worker, context = build_pipeline_worker(transport, settings)

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        logger.info("Client connected — sending initial CARS24 greeting")
        context.add_message(
            {
                "role": "user",
                "content": (
                    "Hello, I just joined the call. Please greet me briefly as the "
                    "CARS24 car-financing assistant and ask how you can help."
                ),
            }
        )
        await worker.queue_frames([LLMRunFrame()])

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        logger.info("Client disconnected — shutting down pipeline")
        await worker.cancel()

    runner = WorkerRunner(handle_sigint=handle_sigint)
    await runner.add_workers(worker)
    await runner.run()
