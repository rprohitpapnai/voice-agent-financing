"""Real-time Pipecat voice pipeline integrated with the Phase 2 LangGraph workflow."""

from __future__ import annotations

import uuid

from loguru import logger
from pipecat.frames.frames import TTSSpeakFrame
from pipecat.observers.user_bot_latency_observer import (
    LatencyBreakdown,
    UserBotLatencyObserver,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.services.google.llm import GoogleLLMService
from pipecat.transports.base_transport import BaseTransport, TransportParams
from pipecat.workers.runner import WorkerRunner

from app.config import Settings, get_settings
from graph.workflow import VoiceWorkflow
from voice.langgraph_processor import LangGraphLLMProcessor
from voice.stt import create_stt_service
from voice.tts import create_tts_service
from voice.vad import create_vad_analyzer

TRANSPORT_PARAMS = {
    "webrtc": lambda: TransportParams(
        audio_in_enabled=True,
        audio_out_enabled=True,
    ),
}


def create_llm_service(settings: Settings) -> GoogleLLMService:
    """Create a direct Google Gemini LLM service (Phase 1 / fallback option)."""
    return GoogleLLMService(
        api_key=settings.google_api_key,
        settings=GoogleLLMService.Settings(
            model=settings.gemini_model,
            system_instruction=settings.system_prompt,
        ),
    )


def create_langgraph_processor(
    settings: Settings,
    *,
    session_id: str | None = None,
    workflow: VoiceWorkflow | None = None,
) -> LangGraphLLMProcessor:
    """Create the stateful LangGraph conversation processor for a voice call."""
    resolved_workflow = workflow or VoiceWorkflow(settings=settings)
    return LangGraphLLMProcessor(
        resolved_workflow,
        session_id=session_id or f"call-{uuid.uuid4().hex[:12]}",
    )


def create_latency_observer() -> UserBotLatencyObserver:
    """Create an observer that logs first-audio and per-turn latency breakdowns."""
    observer = UserBotLatencyObserver()

    @observer.event_handler("on_first_bot_speech_latency")
    async def on_first_bot_speech_latency(obs: UserBotLatencyObserver, latency_secs: float):
        logger.info(f"[Metrics] First bot speech latency: {latency_secs:.3f}s")

    @observer.event_handler("on_latency_measured")
    async def on_latency_measured(obs: UserBotLatencyObserver, latency_secs: float):
        logger.info(f"[Metrics] User-to-bot latency: {latency_secs:.3f}s")

    @observer.event_handler("on_latency_breakdown")
    async def on_latency_breakdown(obs: UserBotLatencyObserver, breakdown: LatencyBreakdown):
        lines = breakdown.turn_contribution_lines()
        if lines:
            formatted = "\n  ".join(lines)
            logger.info(f"[Metrics] Latency breakdown:\n  {formatted}")

    return observer


def build_pipeline_worker(
    transport: BaseTransport,
    settings: Settings,
    *,
    session_id: str | None = None,
    use_langgraph: bool = True,
    workflow: VoiceWorkflow | None = None,
    idle_timeout_secs: float | None = 300.0,
) -> tuple[PipelineWorker, LLMContext]:
    """Assemble the Pipecat real-time voice pipeline and lifecycle hooks.

    Pipeline topology (Phase 2)::

        transport.input -> Deepgram STT -> user aggregator (Silero VAD)
            -> LangGraphLLMProcessor -> Cartesia TTS -> transport.output -> assistant aggregator

    Placing the assistant context aggregator after ``transport.output()`` ensures
    that barge-in interruptions only commit words actually played out to the
    customer into conversation history.
    """
    stt = create_stt_service(settings)
    tts = create_tts_service(settings)
    vad = create_vad_analyzer(settings)

    langgraph_processor: LangGraphLLMProcessor | None = None
    if use_langgraph:
        langgraph_processor = create_langgraph_processor(
            settings,
            session_id=session_id,
            workflow=workflow,
        )
        conversation_processor = langgraph_processor
    else:
        conversation_processor = create_llm_service(settings)

    context = LLMContext([{"role": "system", "content": settings.system_prompt}])
    context_aggregator = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(vad_analyzer=vad),
    )

    pipeline = Pipeline(
        [
            transport.input(),
            stt,
            context_aggregator.user(),
            conversation_processor,
            tts,
            transport.output(),
            context_aggregator.assistant(),
        ]
    )

    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(
            audio_in_sample_rate=16000,
            audio_out_sample_rate=24000,
            enable_metrics=True,
            enable_usage_metrics=True,
        ),
        idle_timeout_secs=idle_timeout_secs,
        observers=[create_latency_observer()],
    )

    registered_events = getattr(transport, "_event_handlers", {})
    if "on_client_connected" in registered_events:

        @transport.event_handler("on_client_connected")
        async def on_client_connected(t: BaseTransport, client):
            logger.info("Client connected — sending CARS24 greeting")
            if langgraph_processor is not None:
                langgraph_processor.workflow.upload_service.mark_call_started(
                    langgraph_processor.session_id
                )
                await langgraph_processor.seed_greeting(settings.greeting_text)
            await worker.queue_frames(
                [TTSSpeakFrame(text=settings.greeting_text, append_to_context=True)]
            )

    if "on_client_disconnected" in registered_events:

        @transport.event_handler("on_client_disconnected")
        async def on_client_disconnected(t: BaseTransport, client):
            logger.info("Client disconnected — shutting down pipeline")
            await worker.cancel()

    @worker.event_handler("on_pipeline_error")
    async def on_pipeline_error(w: PipelineWorker, frame):
        logger.error(f"Pipeline error from {frame.processor}: {frame.error}")

    return worker, context


# Alias preserved for backwards compatibility
build_pipeline = build_pipeline_worker


async def run_voice_bot(
    transport: BaseTransport,
    settings: Settings | None = None,
    *,
    session_id: str | None = None,
    handle_sigint: bool = False,
    handle_sigterm: bool = False,
    idle_timeout_secs: float | None = 300.0,
) -> None:
    """Build and execute the voice pipeline for a connected transport session."""
    resolved_settings = settings or get_settings()
    resolved_settings.validate()

    worker, _ = build_pipeline_worker(
        transport,
        resolved_settings,
        session_id=session_id,
        use_langgraph=True,
        idle_timeout_secs=idle_timeout_secs,
    )
    runner = WorkerRunner(
        handle_sigint=handle_sigint,
        handle_sigterm=handle_sigterm,
    )
    await runner.add_workers(worker)
    await runner.run()


# Alias preserved for backwards compatibility
run_bot = run_voice_bot


async def bot(runner_args: RunnerArguments) -> None:
    """Pipecat development runner entry point for browser WebRTC sessions."""
    settings = get_settings()
    settings.validate()

    session_id = runner_args.session_id or f"call-{uuid.uuid4().hex[:12]}"
    logger.info(
        f"Starting CARS24 voice session={session_id} "
        f"(Workflow=LangGraph, STT={settings.deepgram_model}/{settings.deepgram_language}, "
        f"LLM={settings.gemini_model}, TTS={settings.cartesia_model or 'default'})"
    )

    transport = await create_transport(runner_args, TRANSPORT_PARAMS)
    await run_bot(
        transport,
        settings,
        session_id=session_id,
        handle_sigint=runner_args.handle_sigint,
        handle_sigterm=runner_args.handle_sigterm,
        idle_timeout_secs=runner_args.pipeline_idle_timeout_secs,
    )


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()
