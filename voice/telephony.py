"""Telephony transport configuration & call-metadata helpers for Exotel and Twilio (Phase 7).

Integrates with Pipecat's built-in ``create_transport(runner_args, transport_params)``
so the same voice pipeline runs seamlessly over browser WebRTC (local dev) as well
as Exotel or Twilio telephony WebSockets (production).
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any, Callable

from pipecat.runner.types import RunnerArguments
from pipecat.transports.base_transport import TransportParams
from pipecat.transports.websocket.fastapi import FastAPIWebsocketParams


@dataclass(frozen=True)
class CallMetadata:
    """Normalized call metadata extracted from WebRTC or telephony runner arguments."""

    session_id: str
    channel: str
    call_id: str | None = None
    stream_id: str | None = None
    caller_number: str | None = None
    dialed_number: str | None = None


def build_transport_params() -> dict[str, Callable[[], Any]]:
    """Return unified Pipecat transport parameter factories for WebRTC + telephony.

    Supported keys match ``pipecat.runner.utils.create_transport``:
    - ``webrtc``: Local browser microphone testing
    - ``exotel``: India PSTN telephony via Exotel Media Streams
    - ``twilio``: PSTN telephony via Twilio Media Streams
    """
    return {
        "webrtc": lambda: TransportParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
        ),
        "exotel": lambda: FastAPIWebsocketParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            # Pipecat's runner injects ExotelFrameSerializer and wav header automatically.
        ),
        "twilio": lambda: FastAPIWebsocketParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            # Pipecat's runner injects TwilioFrameSerializer and wav header automatically.
        ),
    }


def extract_call_metadata(runner_args: RunnerArguments) -> CallMetadata:
    """Extract normalized session ID, channel, and call metadata from RunnerArguments."""
    call_data = getattr(runner_args, "call_data", None)
    transport_type = getattr(runner_args, "transport_type", None) or "webrtc"
    explicit_session = getattr(runner_args, "session_id", None)

    call_id = None
    stream_id = None
    caller = None
    dialed = None

    if call_data is not None:
        call_id = getattr(call_data, "call_id", None) or (
            call_data.get("call_id") if isinstance(call_data, dict) else None
        )
        stream_id = getattr(call_data, "stream_id", None) or (
            call_data.get("stream_id") if isinstance(call_data, dict) else None
        )
        caller = getattr(call_data, "from_number", None) or (
            call_data.get("from") if isinstance(call_data, dict) else None
        )
        dialed = getattr(call_data, "to_number", None) or (
            call_data.get("to") if isinstance(call_data, dict) else None
        )

    session_id = explicit_session or call_id or f"call-{uuid.uuid4().hex[:12]}"
    return CallMetadata(
        session_id=session_id,
        channel=str(transport_type),
        call_id=call_id,
        stream_id=stream_id,
        caller_number=caller,
        dialed_number=dialed,
    )
