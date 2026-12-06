# CARS24 AI Voice Agent — Financing & Document Assistance

Real-time voice assistant for CARS24 that helps customers understand used-car financing options and prepare/submit lender documents. See [CARS24_AI_Voice_Agent_Blueprint.md](CARS24_AI_Voice_Agent_Blueprint.md) for the full architecture and phased roadmap.

## Implemented Phases

### Phase 1 — Real-Time Voice PoC (Pipecat)
- **Transport:** Browser WebRTC (`SmallWebRTCTransport` + Pipecat prebuilt UI)
- **VAD & Barge-in:** Silero VAD (`voice/vad.py`)
- **STT:** Deepgram Nova-3 (`voice/stt.py`, `multi` language mode for English/Hindi/Hinglish)
- **TTS:** Cartesia Sonic (`voice/tts.py`)
- **Latency Observability:** Built-in `UserBotLatencyObserver` logging first-speech latency and per-turn breakdowns

### Phase 2 — Stateful Conversation Workflow (LangGraph)
- **Typed State & Provenance (`graph/state.py`):** Tracks short-term call context (`stage`, `intent`, `pending_task`, `interrupted_from_stage`, `declined_fields`) separately from structured customer context (`car_model`, `vehicle_price_inr`, `down_payment_inr`, `tenure_months`, `employment_type`, `bank_name`) tagged with provenance (`user_provided`, `verified=False`).
- **Deterministic Extraction & Safety (`graph/extractor.py`):** Parses Indian currency phrases (`8 lakh`, `1.5L`, `₹6.5 lakh`), tenure, interest rates, employment type, banks, car models, declines, credential mentions (passwords/PINs/OTPs), and human-escalation triggers.
- **Intent Routing & Interruption Preservation (`graph/routing.py`):** Routes turns to focused nodes (`conversation`, `finance`, `qualification`, `documents`, `escalation`) and preserves pending tasks when the customer interrupts with a side question.
- **Checkpointed Workflow & Pipecat Bridge (`graph/workflow.py`, `voice/langgraph_processor.py`):** Persists per-session state with LangGraph `MemorySaver` and streams responses into Cartesia TTS with barge-in cancellation support.

### Phase 3 — Finance Knowledge, Deterministic EMI Calculator & Bank Guidance
- **Deterministic EMI Calculator (`services/finance_calculator.py`):** Standard reducing-balance EMI formula with 10% p.a. demo illustrative default (configurable via `DEFAULT_ILLUSTRATIVE_INTEREST_RATE`), 0% rate handling, and strict input validation.
- **Approved Finance Knowledge Base (`knowledge/`):** 25 demo finance FAQs in `knowledge/data/finance_faqs.json` (tagged `SAMPLE — needs CARS24 approval`) with governance metadata (`source`, `owner`, `effective_date`, `expiry_date`, `version`, `approval_status`, `last_reviewed_date`). Retrieval strictly filters out unapproved, future-dated, or expired entries.
- **Bank-Specific Statement & Passbook Guidance (`services/portal_guidance.py`, `knowledge/data/bank_guides.json`):** Asks for the customer's bank when unknown, then shares bank-specific official ways (mobile app, e-passbook, net banking, branch passbook) for HDFC, ICICI, SBI, Axis, Kotak, and PNB — and uses a safe non-hallucinating fallback for unlisted banks.

### Phase 4 — Customer Context, Dynamic Question Engine & Lender Document Checklists
- **Configurable Dynamic Question Engine (`services/question_engine.py`):** Declarative `FieldRule`s with stage targeting, dependencies, approved "why needed" explanations, max clarification attempts, and graceful decline/uncertainty handling.
- **Lender & Category-Specific Document Checklists (`services/document_checklist.py`, `knowledge/data/lender_checklists.json`):** Metadata-checked, approved sample policies across **Partner Bank A**, **Partner NBFC B**, and **HDFC Used Car Loan** for `salaried` and `self_employed` customers (varying statement periods: 3, 6, and 12 months) with live per-document status tracking.
- **Conversation Repair:** Handles *"Why do you need that?"*, *"Can you repeat?"*, *"I don't know yet"*, explicit refusals, and repeated unclear answers without looping.

### Phase 5 — Document Assistance (Consent, Secure Upload Portal & File Validation)
- **Consent & Redacted Audit Trail (`services/consent.py`):** Enforces explicit verbal consent before issuing an upload link, supports immediate consent withdrawal/revocation, and scrubs PAN/Aadhaar/account-number/secret patterns from audit metadata.
- **File Validation (`services/document_validation.py`):** Checks extension + magic bytes (PDF/JPG/PNG), size bounds, PDF encryption/truncation, image readability, and malware-scan hook (EICAR signature test), returning customer-friendly messages.
- **Secure Upload Vault & Local Web UI (`integrations/upload_service.py`, `app/upload_routes.py`, `app/dependencies.py`):** Tokenised upload portal served at `http://localhost:7860/upload/<token>` alongside the voice client. Stores files in a gitignored `.local_uploads/` vault (never in conversation state or prompts), deletes them immediately on consent revocation, and syncs receipt/validation statuses live into the voice workflow.

### Phase 6 — Human Handoff, Callback/Resume, Monitoring & Adversarial Tests
- **Human Handoff & Callback/Resume (`services/handoff.py`, `graph/nodes/escalation.py`):** Full Blueprint Section 14 handoff packages (goal, redacted summary, confirmed facts with provenance, pending actions, document statuses/refs, consent status, escalation reason) covering explicit human requests, disputes/complaints, suspected fraud, out-of-authority demands, busy/callback scheduling, pause, and dropped-call resume (`aresume_session`).
- **Redacted Observability & Prompt-Injection Defense (`services/observability.py`):** Records per-turn redacted traces (scrubbing PAN, Aadhaar, account numbers, phone/email, and secrets), blocks prompt-injection / policy-override directives, and computes evaluation metrics.
- **Local Monitoring Endpoints (`app/monitoring_routes.py`):** Read-only JSON views at `http://localhost:7860/handoffs`, `http://localhost:7860/traces`, and `http://localhost:7860/metrics/eval`.

### Phase 7 — Production Integrations & Readiness Scaffolding
- **Relational Persistence (`database/models.py`, `database/repositories.py`):** Parameterized SQLite/PostgreSQL-compatible schema for sessions, customer provenance, consent records, metadata-only document refs, redacted handoffs, and audit events (zero raw document bytes, zero LLM SQL access).
- **Telephony Transport Support (`voice/telephony.py`):** Exotel and Twilio Media Stream transport factories wired alongside WebRTC (`python bot.py -t exotel` / `-t twilio` / `-t webrtc`) with caller-ID hashing and call metadata extraction.
- **Narrow Lender API & Compliance-Gated Account Aggregator (`integrations/lender_api.py`, `integrations/account_aggregator.py`):** Permission-checked sandbox lender API adapter (`is_live_offer=False`) and feature-gated RBI Account Aggregator client (`AA_ENABLED=false` by default until formal compliance sign-off).
- **Standalone FastAPI Backend (`app/main.py`) & Sign-Off Checklist (`PRODUCTION_READINESS.md`):** Health/readiness probe (`/health`), lender product & permission-checked application status APIs, plus stakeholder sign-off checklist.

### Project Layout

```text
voice-agent-financing/
├── app/
│   └── config.py                  # Environment & system prompt loader
├── graph/
│   ├── state.py                   # Typed state schema & provenance records
│   ├── extractor.py               # Deterministic slot extraction & safety detectors
│   ├── routing.py                 # Intent routing & pending-task preservation
│   ├── workflow.py                # Compiled LangGraph StateGraph + checkpointer
│   └── nodes/
│       ├── llm_helper.py          # Gemini async responder + state grounding
│       ├── conversation.py        # Greetings, credential refusal, closing
│       ├── finance.py             # Financing concept explanations
│       ├── qualification.py       # Dynamic next-question selection
│       ├── documents.py           # Lender-dependent document guidance
│       └── escalation.py          # Human handoff & structured summary
├── voice/
│   ├── vad.py                     # Silero VAD factory
│   ├── stt.py                     # Deepgram STT factory
│   ├── tts.py                     # Cartesia TTS factory
│   ├── langgraph_processor.py     # Pipecat <-> LangGraph FrameProcessor
│   └── pipeline.py                # Pipecat pipeline, lifecycle hooks, latency observer
├── prompts/
│   └── system.md                  # CARS24 finance-guidance system prompt
├── tests/
│   ├── test_phase1_voice.py       # Phase 1 config & pipeline smoke tests
│   └── test_graph.py              # Phase 2 state, routing, interruption & processor tests
├── bot.py                         # Local runner entrypoint
├── .env.example
└── requirements.txt
```

## Setup

1. Activate the virtual environment and install dependencies:

   ```powershell
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. Copy `.env.example` to `.env` and fill in your 3 API keys (`DEEPGRAM_API_KEY`, `GOOGLE_API_KEY`, `CARTESIA_API_KEY`).

## Run Locally (Browser WebRTC)

```powershell
.\.venv\Scripts\python.exe bot.py -t webrtc
```

Open `http://localhost:7860/client`, click **Connect**, allow microphone access, and watch both `[LangGraph]` state-transition logs and `[Metrics] Latency breakdown` logs in your terminal.

## Run Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
