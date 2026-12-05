"""Smoke tests for the Phase 1 CARS24 voice pipeline wiring."""

from __future__ import annotations

import unittest
import warnings
from unittest.mock import MagicMock

from pipecat.processors.frame_processor import FrameProcessor
from pipecat.transports.base_transport import BaseTransport

import bot as bot_entrypoint
from app.config import Settings, load_system_prompt
from voice.pipeline import build_pipeline_worker


class _DummyProcessor(FrameProcessor):
    pass


class _DummyTransport(BaseTransport):
    def __init__(self) -> None:
        super().__init__()
        self._input = _DummyProcessor()
        self._output = _DummyProcessor()

    def input(self) -> FrameProcessor:
        return self._input

    def output(self) -> FrameProcessor:
        return self._output


class TestPhase1VoicePipeline(unittest.TestCase):
    def _sample_settings(self) -> Settings:
        return Settings(
            deepgram_api_key="test-deepgram-key",
            google_api_key="test-google-key",
            cartesia_api_key="test-cartesia-key",
            system_prompt=load_system_prompt(),
        )

    def test_system_prompt_loads_with_core_guardrails(self) -> None:
        prompt = load_system_prompt()
        self.assertIn("CARS24", prompt)
        self.assertIn("OTP", prompt)
        self.assertIn("do not independently approve or reject loans", prompt)

    def test_settings_validation_catches_missing_keys(self) -> None:
        settings = Settings(
            deepgram_api_key="your_deepgram_api_key_here",
            google_api_key="",
            cartesia_api_key="valid-key",
            system_prompt="test",
        )
        with self.assertRaises(ValueError) as ctx:
            settings.validate()
        self.assertIn("DEEPGRAM_API_KEY", str(ctx.exception))
        self.assertIn("GOOGLE_API_KEY", str(ctx.exception))

    def test_settings_validation_passes_with_keys(self) -> None:
        self._sample_settings().validate()

    def test_pipeline_builds_cleanly_without_pipecat_deprecations(self) -> None:
        settings = self._sample_settings()
        transport = _DummyTransport()

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", DeprecationWarning)
            worker, context = build_pipeline_worker(transport, settings)

        pipecat_deprecations = [
            str(w.message)
            for w in caught
            if "importlib-resources" not in str(w.message)
            and (
                "pipecat" in (w.filename or "").lower()
                or "deprecated" in str(w.message).lower()
            )
        ]
        self.assertEqual(
            pipecat_deprecations,
            [],
            f"Unexpected deprecation warnings: {pipecat_deprecations}",
        )
        self.assertIsNotNone(worker)
        self.assertEqual(len(context.get_messages()), 1)
        self.assertEqual(context.get_messages()[0]["role"], "system")

    def test_bot_entrypoint_exposes_webrtc_transport_params(self) -> None:
        self.assertTrue(callable(bot_entrypoint.bot))
        params = bot_entrypoint.transport_params["webrtc"]()
        self.assertTrue(params.audio_in_enabled)
        self.assertTrue(params.audio_out_enabled)

    def test_cartesia_tts_keeps_default_model_when_env_blank(self) -> None:
        from voice.tts import create_tts_service

        tts = create_tts_service(self._sample_settings())
        self.assertTrue(tts._settings.model)
        self.assertNotEqual(tts._settings.model, "")


if __name__ == "__main__":
    unittest.main()
