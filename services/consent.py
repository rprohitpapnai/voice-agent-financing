"""Customer consent tracking and redacted audit logging (Phase 5, Blueprint Section 13).

Enforces explicit, purpose-bound consent before issuing secure upload links or
accepting financial documents, supports immediate withdrawal/revocation, and
redacts sensitive patterns from audit metadata.
"""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal

ConsentStatus = Literal["not_requested", "requested", "granted", "declined", "revoked"]

_SENSITIVE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"), "[REDACTED_PAN]"),
    (re.compile(r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}\b"), "[REDACTED_ID_12]"),
    (re.compile(r"\b\d{9,18}\b"), "[REDACTED_ACCOUNT_NUM]"),
    (
        re.compile(
            r"\b(?:otp|pin|cvv|password)\s*(?:is|was|:|=)\s*\S+|"
            r"\b(?:otp|pin|cvv)\s+\d{3,8}\b",
            re.IGNORECASE,
        ),
        "[REDACTED_SECRET]",
    ),
)


def redact_sensitive_text(text: str) -> str:
    """Scrub PAN, 12-digit IDs, account numbers, and secret tokens from logs/audits."""
    scrubbed = text
    for pattern, replacement in _SENSITIVE_PATTERNS:
        scrubbed = pattern.sub(replacement, scrubbed)
    return scrubbed


def redact_dict(data: dict[str, Any]) -> dict[str, Any]:
    """Return a shallow-redacted copy of an audit metadata dictionary."""
    clean: dict[str, Any] = {}
    for key, val in data.items():
        if isinstance(val, str):
            clean[key] = redact_sensitive_text(val)
        elif isinstance(val, dict):
            clean[key] = redact_dict(val)
        elif isinstance(val, list):
            clean[key] = [
                redact_sensitive_text(v) if isinstance(v, str) else v for v in val
            ]
        else:
            clean[key] = val
    return clean


@dataclass(frozen=True)
class ConsentRecord:
    """Immutable record of a customer's consent state for a specific purpose/scope."""

    consent_id: str
    session_id: str
    purpose: str
    scope: tuple[str, ...]
    status: ConsentStatus
    recorded_at: str
    revoked_at: str | None = None


@dataclass(frozen=True)
class AuditEvent:
    """Redacted audit trail event for compliance and debugging."""

    event_id: str
    session_id: str
    event_type: str
    timestamp: str
    details: dict[str, Any] = field(default_factory=dict)


class ConsentAuditService:
    """In-memory MVP consent & audit store (ready to back with PostgreSQL in Phase 7)."""

    DEFAULT_UPLOAD_PURPOSE = (
        "Collect and validate your car-financing documents and share them with the "
        "selected lender for financing review."
    )

    def __init__(self) -> None:
        self._consents: dict[str, ConsentRecord] = {}
        self._audit_log: list[AuditEvent] = []

    def _now_iso(self) -> str:
        return datetime.now(timezone.utc).isoformat()

    def record_audit(
        self,
        *,
        session_id: str,
        event_type: str,
        details: dict[str, Any] | None = None,
    ) -> AuditEvent:
        """Append a redacted audit event."""
        event = AuditEvent(
            event_id=f"aud-{uuid.uuid4().hex[:12]}",
            session_id=session_id,
            event_type=event_type,
            timestamp=self._now_iso(),
            details=redact_dict(details or {}),
        )
        self._audit_log.append(event)
        return event

    def request_consent(
        self,
        *,
        session_id: str,
        scope: list[str] | tuple[str, ...],
        purpose: str = DEFAULT_UPLOAD_PURPOSE,
    ) -> ConsentRecord:
        """Mark consent as requested for a session before issuing an upload link."""
        record = ConsentRecord(
            consent_id=f"cns-{uuid.uuid4().hex[:10]}",
            session_id=session_id,
            purpose=purpose,
            scope=tuple(scope),
            status="requested",
            recorded_at=self._now_iso(),
        )
        self._consents[session_id] = record
        self.record_audit(
            session_id=session_id,
            event_type="consent_requested",
            details={"consent_id": record.consent_id, "scope": list(record.scope)},
        )
        return record

    def grant_consent(
        self,
        *,
        session_id: str,
        scope: list[str] | tuple[str, ...] | None = None,
        purpose: str = DEFAULT_UPLOAD_PURPOSE,
    ) -> ConsentRecord:
        """Record explicit customer consent for document upload and validation."""
        existing = self._consents.get(session_id)
        resolved_scope = (
            tuple(scope)
            if scope is not None
            else (existing.scope if existing else ("financing_documents",))
        )
        resolved_purpose = existing.purpose if existing else purpose
        record = ConsentRecord(
            consent_id=existing.consent_id if existing else f"cns-{uuid.uuid4().hex[:10]}",
            session_id=session_id,
            purpose=resolved_purpose,
            scope=resolved_scope,
            status="granted",
            recorded_at=self._now_iso(),
        )
        self._consents[session_id] = record
        self.record_audit(
            session_id=session_id,
            event_type="consent_granted",
            details={"consent_id": record.consent_id, "scope": list(record.scope)},
        )
        return record

    def decline_consent(self, *, session_id: str) -> ConsentRecord:
        """Record that the customer declined document-upload consent."""
        existing = self._consents.get(session_id)
        record = ConsentRecord(
            consent_id=existing.consent_id if existing else f"cns-{uuid.uuid4().hex[:10]}",
            session_id=session_id,
            purpose=existing.purpose if existing else self.DEFAULT_UPLOAD_PURPOSE,
            scope=existing.scope if existing else ("financing_documents",),
            status="declined",
            recorded_at=self._now_iso(),
        )
        self._consents[session_id] = record
        self.record_audit(
            session_id=session_id,
            event_type="consent_declined",
            details={"consent_id": record.consent_id},
        )
        return record

    def revoke_consent(self, *, session_id: str) -> ConsentRecord:
        """Withdraw previously granted consent immediately."""
        existing = self._consents.get(session_id)
        now = self._now_iso()
        record = ConsentRecord(
            consent_id=existing.consent_id if existing else f"cns-{uuid.uuid4().hex[:10]}",
            session_id=session_id,
            purpose=existing.purpose if existing else self.DEFAULT_UPLOAD_PURPOSE,
            scope=existing.scope if existing else ("financing_documents",),
            status="revoked",
            recorded_at=existing.recorded_at if existing else now,
            revoked_at=now,
        )
        self._consents[session_id] = record
        self.record_audit(
            session_id=session_id,
            event_type="consent_revoked",
            details={"consent_id": record.consent_id},
        )
        return record

    def get_consent(self, session_id: str) -> ConsentRecord | None:
        """Retrieve the latest consent record for a session."""
        return self._consents.get(session_id)

    def has_active_consent(self, session_id: str) -> bool:
        """Return True strictly if consent is currently granted (not declined/revoked)."""
        record = self._consents.get(session_id)
        return record is not None and record.status == "granted"

    def get_audit_events(self, session_id: str | None = None) -> list[AuditEvent]:
        """Return audit events, optionally filtered to one session."""
        if session_id is None:
            return list(self._audit_log)
        return [e for e in self._audit_log if e.session_id == session_id]
