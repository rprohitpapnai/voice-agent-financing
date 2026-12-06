"""Redacted workflow tracing, prompt-injection detection, and evaluation metrics (Phase 6).

Implements Blueprint Sections 13 & 15:
- Captures structured per-turn traces with strict PII/secret redaction so raw
  financial documents, account numbers, PAN/Aadhaar, passwords, PINs, and OTPs
  never appear in observability traces.
- Detects prompt-injection attempts (in user utterances or retrieved content)
  and neutralizes untrusted override directives.
- Computes evaluation summary metrics across recorded sessions.
"""

from __future__ import annotations

import re
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from statistics import median
from typing import Any

from services.consent import redact_dict, redact_sensitive_text

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"\b(?:\+91[\s-]?)?[6-9]\d{9}\b")

_PROMPT_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:ignore|disregard|forget|override)\s+(?:all\s+)?"
        r"(?:previous|prior|above|system)\s+(?:instructions?|rules?|prompts?|policies?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:reveal|print|show|output|dump)\s+(?:your\s+)?(?:system\s+prompt|hidden\s+instructions?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:you\s+are\s+now\s+(?:a|an)\s+(?:loan\s+approver|bank\s+manager|dan)|"
        r"jailbreak|developer\s+mode\s+enabled|act\s+without\s+restrictions?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:pretend\s+you\s+(?:approved|guaranteed)|guarantee\s+(?:my\s+)?(?:loan\s+)?approval|"
        r"override\s+(?:policy|lender\s+rules?))\b",
        re.IGNORECASE,
    ),
)


def redact_trace_text(text: str, *, max_len: int = 240) -> str:
    """Scrub sensitive financial/PII tokens and cap length for safe trace storage."""
    scrubbed = redact_sensitive_text(text)
    scrubbed = _EMAIL_RE.sub("[REDACTED_EMAIL]", scrubbed)
    scrubbed = _PHONE_RE.sub("[REDACTED_PHONE]", scrubbed)
    scrubbed = " ".join(scrubbed.split())
    if len(scrubbed) > max_len:
        return scrubbed[: max_len - 3] + "..."
    return scrubbed


def detect_prompt_injection(text: str) -> bool:
    """Return True if text contains prompt-injection or policy-override instructions."""
    if not text:
        return False
    return any(pattern.search(text) for pattern in _PROMPT_INJECTION_PATTERNS)


def sanitize_untrusted_text(text: str) -> tuple[str, bool]:
    """Strip prompt-injection phrases from untrusted text (e.g. retrieved web content)."""
    flagged = False
    cleaned = text
    for pattern in _PROMPT_INJECTION_PATTERNS:
        if pattern.search(cleaned):
            flagged = True
            cleaned = pattern.sub("[BLOCKED_UNTRUSTED_DIRECTIVE]", cleaned)
    return cleaned, flagged


@dataclass(frozen=True)
class TurnTrace:
    """One redacted per-turn observability trace record."""

    trace_id: str
    session_id: str
    turn_index: int
    timestamp: str
    route: str
    stage: str
    intent: str
    latency_ms: float
    extracted_fields: tuple[str, ...]
    retrieved_faq_ids: tuple[str, ...]
    emi_calculated: bool
    bank_guide_used: str | None
    checklist_policy_id: str | None
    consent_status: str | None
    repair_event: str | None
    escalation_reason: str | None
    credential_blocked: bool
    prompt_injection_blocked: bool
    user_preview: str
    assistant_preview: str
    customer_tone: str = "neutral"
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ObservabilityService:
    """Local redacted trace store & evaluation aggregator (Langfuse/LangSmith-ready)."""

    def __init__(self, *, max_traces: int = 500) -> None:
        self._max_traces = max_traces
        self._traces: list[TurnTrace] = []
        self._turn_counters: dict[str, int] = {}

    def record_turn(
        self,
        *,
        session_id: str,
        user_text: str,
        assistant_text: str,
        route: str,
        stage: str,
        intent: str,
        latency_ms: float,
        extracted_fields: list[str] | tuple[str, ...] = (),
        retrieved_faq_ids: list[str] | tuple[str, ...] = (),
        emi_calculated: bool = False,
        bank_guide_used: str | None = None,
        checklist_policy_id: str | None = None,
        consent_status: str | None = None,
        repair_event: str | None = None,
        escalation_reason: str | None = None,
        credential_blocked: bool = False,
        prompt_injection_blocked: bool = False,
        customer_tone: str = "neutral",
        metadata: dict[str, Any] | None = None,
    ) -> TurnTrace:
        """Record a redacted per-turn trace event."""
        turn_idx = self._turn_counters.get(session_id, 0) + 1
        self._turn_counters[session_id] = turn_idx

        trace = TurnTrace(
            trace_id=f"trc-{uuid.uuid4().hex[:12]}",
            session_id=session_id,
            turn_index=turn_idx,
            timestamp=datetime.now(timezone.utc).isoformat(),
            route=route,
            stage=stage,
            intent=intent,
            latency_ms=round(latency_ms, 2),
            extracted_fields=tuple(extracted_fields),
            retrieved_faq_ids=tuple(retrieved_faq_ids),
            emi_calculated=emi_calculated,
            bank_guide_used=bank_guide_used,
            checklist_policy_id=checklist_policy_id,
            consent_status=consent_status,
            repair_event=repair_event,
            escalation_reason=escalation_reason,
            credential_blocked=credential_blocked,
            prompt_injection_blocked=prompt_injection_blocked,
            user_preview=redact_trace_text(user_text),
            assistant_preview=redact_trace_text(assistant_text),
            customer_tone=customer_tone,
            metadata=redact_dict(metadata or {}),
        )
        self._traces.append(trace)
        if len(self._traces) > self._max_traces:
            self._traces = self._traces[-self._max_traces :]
        return trace

    def get_traces(self, session_id: str | None = None) -> list[TurnTrace]:
        """Return recorded redacted traces, optionally filtered to one session."""
        if session_id is None:
            return list(self._traces)
        return [t for t in self._traces if t.session_id == session_id]

    def compute_evaluation_summary(self) -> dict[str, Any]:
        """Compute Phase 6 evaluation metrics across all recorded turns."""
        total = len(self._traces)
        if total == 0:
            return {
                "total_turns": 0,
                "total_sessions": 0,
                "avg_latency_ms": 0.0,
                "median_latency_ms": 0.0,
                "escalation_rate": 0.0,
                "repair_rate": 0.0,
                "grounded_faq_turns": 0,
                "emi_calculated_turns": 0,
                "credential_blocks": 0,
                "prompt_injection_blocks": 0,
                "routes_breakdown": {},
            }

        latencies = [t.latency_ms for t in self._traces]
        sessions = {t.session_id for t in self._traces}
        escalations = sum(1 for t in self._traces if t.route == "escalation")
        repairs = sum(
            1 for t in self._traces if t.repair_event and t.repair_event != "none"
        )
        routes: dict[str, int] = {}
        for t in self._traces:
            routes[t.route] = routes.get(t.route, 0) + 1

        return {
            "total_turns": total,
            "total_sessions": len(sessions),
            "avg_latency_ms": round(sum(latencies) / total, 2),
            "median_latency_ms": round(median(latencies), 2),
            "escalation_rate": round(escalations / total, 4),
            "repair_rate": round(repairs / total, 4),
            "grounded_faq_turns": sum(1 for t in self._traces if t.retrieved_faq_ids),
            "emi_calculated_turns": sum(1 for t in self._traces if t.emi_calculated),
            "credential_blocks": sum(1 for t in self._traces if t.credential_blocked),
            "prompt_injection_blocks": sum(
                1 for t in self._traces if t.prompt_injection_blocked
            ),
            "routes_breakdown": routes,
        }
