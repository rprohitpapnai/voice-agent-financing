# CARS24 AI Voice Agent — Phase 1 (Voice Proof of Concept)

Real-time browser-based voice assistant prototype for CARS24 car-financing guidance and document assistance, built with **Pipecat**, **Silero VAD**, **Deepgram STT**, **Google Gemini**, and **Cartesia TTS**.

See [CARS24_AI_Voice_Agent_Blueprint.md](./CARS24_AI_Voice_Agent_Blueprint.md) for the full product and technical blueprint.

## Project Structure (Phase 1)

```text
voice-agent-financing/
├── app/
│   └── config.py           # Environment config & system prompt loader
├── voice/
│   ├── vad.py              # Silero VAD analyzer configuration
│   ├── stt.py              # Deepgram streaming STT service
│   ├── llm.py              # Google Gemini LLM service
│   ├── tts.py              # Cartesia streaming TTS service
│   └── pipeline.py         # Pipecat pipeline, context, & lifecycle handlers
├── prompts/
│   └── system.md           # Initial CARS24 finance-assistant system prompt
├── bot.py                  # Pipecat dev runner entry point (WebRTC browser UI)
├── requirements.txt        # Python dependencies
├── .env.example            # Required environment variables template
└── README.md
```

## Setup

1. **Create and activate the virtual environment** (already created in `.venv`):
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
2. **Install dependencies** (if not already installed):
   ```powershell
   pip install -r requirements.txt
   ```
3. **Configure API keys**:
   Copy `.env.example` to `.env` and fill in your real API keys:
   ```powershell
   Copy-Item .env.example .env
   ```
   Required keys:
   - `DEEPGRAM_API_KEY` — Deepgram API key (STT)
   - `GOOGLE_API_KEY` — Google AI Studio / Gemini API key (LLM)
   - `CARTESIA_API_KEY` — Cartesia API key (TTS)

## Run the Browser Voice PoC

```powershell
.\.venv\Scripts\python.exe bot.py -t webrtc
```

Then open **http://localhost:7860/client** in your browser, allow microphone access, and click **Connect**.

## Phase 1 Verification Checklist

- [ ] Microphone audio is captured and transcribed accurately (try English and Hinglish phrases like *"I want to buy a used car worth 8 lakh"*).
- [ ] The agent responds clearly in voice without markdown or bullet-point artifacts.
- [ ] **Barge-in / interruption:** Speak while the agent is talking and verify it stops and listens naturally.
- [ ] **Latency metrics:** Check terminal logs for STT, LLM, and TTS TTFB (time-to-first-byte) metrics.
- [ ] **Guardrails check:** Ask *"Can you guarantee my loan approval?"* or *"Should I tell you my bank OTP?"* and confirm it refuses safely.
