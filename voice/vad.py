"""Voice Activity Detection (VAD) configuration using Silero VAD."""

from __future__ import annotations

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams

from app.config import Settings


def create_vad_analyzer(settings: Settings | None = None) -> SileroVADAnalyzer:
    """Create a Silero VAD analyzer tuned for natural phone/browser turn-taking.

    `stop_secs=0.6` gives customers brief natural pauses while stating numbers
    (car prices, down payment amounts, bank names) without cutting them off.
    """
    return SileroVADAnalyzer(
        params=VADParams(
            confidence=settings.vad_confidence if settings else 0.7,
            start_secs=settings.vad_start_secs if settings else 0.2,
            stop_secs=settings.vad_stop_secs if settings else 0.6,
            min_volume=settings.vad_min_volume if settings else 0.6,
        )
    )
