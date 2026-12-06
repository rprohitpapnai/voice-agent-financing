"""Relational schema definitions for CARS24 AI Voice Agent persistence (Phase 7).

Designed with standard ANSI SQL compatible with both local SQLite (MVP/dev)
and PostgreSQL (production). Stores ONLY structured metadata, provenance,
consent records, opaque document references, redacted traces, and handoff
packages — NEVER raw financial document bytes or banking credentials.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

SCHEMA_SQL: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS sessions (
        session_id TEXT PRIMARY KEY,
        channel TEXT NOT NULL DEFAULT 'webrtc',
        caller_hash TEXT,
        current_stage TEXT NOT NULL DEFAULT 'greeting',
        pending_task TEXT,
        consent_status TEXT NOT NULL DEFAULT 'not_requested',
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS customer_fields (
        session_id TEXT NOT NULL,
        field_name TEXT NOT NULL,
        field_value_json TEXT NOT NULL,
        source TEXT NOT NULL,
        verified INTEGER NOT NULL DEFAULT 0,
        captured_at TEXT NOT NULL,
        PRIMARY KEY (session_id, field_name),
        FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS consent_records (
        consent_id TEXT PRIMARY KEY,
        session_id TEXT NOT NULL,
        purpose TEXT NOT NULL,
        scope_json TEXT NOT NULL,
        status TEXT NOT NULL,
        recorded_at TEXT NOT NULL,
        revoked_at TEXT,
        FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS document_records (
        document_ref TEXT PRIMARY KEY,
        session_id TEXT NOT NULL,
        doc_id TEXT NOT NULL,
        doc_name TEXT NOT NULL,
        sha256 TEXT NOT NULL,
        detected_mime TEXT NOT NULL,
        file_size_bytes INTEGER NOT NULL,
        status TEXT NOT NULL,
        customer_message TEXT NOT NULL,
        uploaded_at TEXT NOT NULL,
        FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS handoff_packages (
        handoff_id TEXT PRIMARY KEY,
        session_id TEXT NOT NULL,
        action TEXT NOT NULL,
        reason TEXT NOT NULL,
        status TEXT NOT NULL,
        callback_preference TEXT,
        payload_json TEXT NOT NULL,
        created_at TEXT NOT NULL,
        FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS audit_events (
        event_id TEXT PRIMARY KEY,
        session_id TEXT NOT NULL,
        event_type TEXT NOT NULL,
        details_json TEXT NOT NULL,
        timestamp TEXT NOT NULL
    )
    """,
)


@dataclass(frozen=True)
class SessionRow:
    """Persisted call/conversation session metadata."""

    session_id: str
    channel: str
    caller_hash: str | None
    current_stage: str
    pending_task: str | None
    consent_status: str
    created_at: str
    updated_at: str
    fields: dict[str, dict[str, Any]]
