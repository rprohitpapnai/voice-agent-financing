"""Narrow, parameterized relational repository for CARS24 voice sessions (Phase 7).

Never exposes unrestricted SQL execution to any LLM or untrusted caller
(Blueprint Section 10). All reads/writes go through typed, validated methods
with automatic PII/secret redaction on audit and handoff payloads.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from database.models import SCHEMA_SQL, SessionRow
from integrations.upload_service import UploadedDocumentRecord
from services.consent import AuditEvent, ConsentRecord, redact_dict
from services.handoff import HandoffPackage


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def hash_caller_identifier(caller_number: str | None) -> str | None:
    """One-way SHA-256 hash for telephony caller numbers so raw PII stays out of indexes."""
    if not caller_number or not caller_number.strip():
        return None
    normalized = "".join(ch for ch in caller_number if ch.isdigit())
    if not normalized:
        return None
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:24]


class VoiceAgentRepository:
    """Parameterized SQLite repository (drop-in interface for PostgreSQL in production)."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn:
            for ddl in SCHEMA_SQL:
                self._conn.execute(ddl)

    def close(self) -> None:
        """Close the underlying database connection."""
        self._conn.close()

    def health_check(self) -> bool:
        """Verify database connectivity."""
        row = self._conn.execute("SELECT 1 AS ok").fetchone()
        return bool(row and row["ok"] == 1)

    def upsert_session(
        self,
        *,
        session_id: str,
        channel: str = "webrtc",
        caller_number: str | None = None,
        current_stage: str = "greeting",
        pending_task: str | None = None,
        consent_status: str = "not_requested",
    ) -> None:
        """Create or update a session row."""
        now = _utc_now()
        caller_hash = hash_caller_identifier(caller_number)
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO sessions (
                    session_id, channel, caller_hash, current_stage,
                    pending_task, consent_status, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    current_stage = excluded.current_stage,
                    pending_task = excluded.pending_task,
                    consent_status = excluded.consent_status,
                    updated_at = excluded.updated_at
                """,
                (
                    session_id,
                    channel,
                    caller_hash,
                    current_stage,
                    pending_task,
                    consent_status,
                    now,
                    now,
                ),
            )

    def upsert_customer_fields(
        self,
        session_id: str,
        customer_fields: dict[str, dict[str, Any]],
    ) -> None:
        """Persist typed customer fields with provenance (never promotes verified=True)."""
        self.upsert_session(session_id=session_id)
        with self._conn:
            for field_name, rec in customer_fields.items():
                if not isinstance(rec, dict) or "value" not in rec:
                    continue
                self._conn.execute(
                    """
                    INSERT INTO customer_fields (
                        session_id, field_name, field_value_json, source, verified, captured_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(session_id, field_name) DO UPDATE SET
                        field_value_json = excluded.field_value_json,
                        source = excluded.source,
                        verified = excluded.verified,
                        captured_at = excluded.captured_at
                    """,
                    (
                        session_id,
                        field_name,
                        json.dumps(rec["value"]),
                        str(rec.get("source", "user_provided")),
                        1 if rec.get("verified") else 0,
                        str(rec.get("captured_at") or _utc_now()),
                    ),
                )

    def get_session(self, session_id: str) -> SessionRow | None:
        """Fetch a session and its persisted structured customer fields."""
        row = self._conn.execute(
            "SELECT * FROM sessions WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        if row is None:
            return None

        field_rows = self._conn.execute(
            "SELECT * FROM customer_fields WHERE session_id = ?",
            (session_id,),
        ).fetchall()
        fields: dict[str, dict[str, Any]] = {}
        for fr in field_rows:
            fields[fr["field_name"]] = {
                "value": json.loads(fr["field_value_json"]),
                "source": fr["source"],
                "verified": bool(fr["verified"]),
                "captured_at": fr["captured_at"],
            }

        return SessionRow(
            session_id=row["session_id"],
            channel=row["channel"],
            caller_hash=row["caller_hash"],
            current_stage=row["current_stage"],
            pending_task=row["pending_task"],
            consent_status=row["consent_status"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            fields=fields,
        )

    def save_consent(self, record: ConsentRecord) -> None:
        """Persist a customer consent decision or revocation."""
        self.upsert_session(
            session_id=record.session_id,
            consent_status=record.status,
        )
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO consent_records (
                    consent_id, session_id, purpose, scope_json, status, recorded_at, revoked_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(consent_id) DO UPDATE SET
                    status = excluded.status,
                    revoked_at = excluded.revoked_at
                """,
                (
                    record.consent_id,
                    record.session_id,
                    record.purpose,
                    json.dumps(list(record.scope)),
                    record.status,
                    record.recorded_at,
                    record.revoked_at,
                ),
            )

    def save_document_record(
        self, session_id: str, record: UploadedDocumentRecord
    ) -> None:
        """Persist safe metadata-only document reference (never raw file bytes)."""
        self.upsert_session(session_id=session_id)
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO document_records (
                    document_ref, session_id, doc_id, doc_name, sha256,
                    detected_mime, file_size_bytes, status, customer_message, uploaded_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(document_ref) DO UPDATE SET
                    status = excluded.status,
                    customer_message = excluded.customer_message
                """,
                (
                    record.document_ref,
                    session_id,
                    record.doc_id,
                    record.doc_name,
                    record.sha256,
                    record.detected_mime,
                    record.file_size_bytes,
                    record.status,
                    record.customer_message,
                    record.uploaded_at,
                ),
            )

    def get_document_records(self, session_id: str) -> list[dict[str, Any]]:
        """List persisted safe document metadata rows for a session."""
        rows = self._conn.execute(
            "SELECT * FROM document_records WHERE session_id = ? ORDER BY uploaded_at ASC",
            (session_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def delete_session_documents(self, session_id: str) -> int:
        """Delete document metadata rows for a session (e.g. on consent withdrawal)."""
        with self._conn:
            cur = self._conn.execute(
                "DELETE FROM document_records WHERE session_id = ?",
                (session_id,),
            )
            return cur.rowcount

    def save_handoff(self, pkg: HandoffPackage) -> None:
        """Persist a redacted human handoff or callback package."""
        self.upsert_session(session_id=pkg.session_id, current_stage="escalation")
        redacted_payload = redact_dict(pkg.to_dict())
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO handoff_packages (
                    handoff_id, session_id, action, reason, status,
                    callback_preference, payload_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(handoff_id) DO UPDATE SET
                    status = excluded.status,
                    payload_json = excluded.payload_json
                """,
                (
                    pkg.handoff_id,
                    pkg.session_id,
                    pkg.action,
                    pkg.reason,
                    pkg.status,
                    pkg.callback_preference,
                    json.dumps(redacted_payload),
                    pkg.created_at,
                ),
            )

    def list_handoffs(self, session_id: str | None = None) -> list[dict[str, Any]]:
        """Retrieve persisted redacted handoff packages."""
        if session_id:
            rows = self._conn.execute(
                "SELECT payload_json FROM handoff_packages WHERE session_id = ? ORDER BY created_at DESC",
                (session_id,),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT payload_json FROM handoff_packages ORDER BY created_at DESC"
            ).fetchall()
        return [json.loads(r["payload_json"]) for r in rows]

    def save_audit_event(self, event: AuditEvent) -> None:
        """Persist a redacted audit event."""
        with self._conn:
            self._conn.execute(
                """
                INSERT OR IGNORE INTO audit_events (
                    event_id, session_id, event_type, details_json, timestamp
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    event.event_id,
                    event.session_id,
                    event.event_type,
                    json.dumps(redact_dict(event.details)),
                    event.timestamp,
                ),
            )
