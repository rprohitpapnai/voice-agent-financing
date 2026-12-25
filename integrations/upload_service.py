"""Mocked secure document upload & status tracking service (Phase 5 MVP).

Security & privacy design (Blueprint Section 11 & 13):
- Requires active explicit consent before minting upload links or accepting files.
- Stores uploaded bytes in an isolated local storage vault (never in LangGraph
  state, prompts, or observability traces).
- Returns only opaque ``document_ref`` IDs, SHA-256 digests, and validation
  statuses to the conversation workflow.
- Immediately deactivates links and cleans up local files when consent is revoked.
"""

from __future__ import annotations

import hashlib
import secrets
import shutil
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from loguru import logger

from services.consent import ConsentAuditService
from services.document_checklist import DocumentStatus, GeneratedChecklist
from services.document_validation import (
    MalwareScanner,
    default_mock_malware_scanner,
    validate_document_file,
)

DEFAULT_UPLOAD_TTL_MINUTES = 60


@dataclass
class UploadSession:
    """Tokenised upload session linked to a call and customer checklist."""

    token: str
    session_id: str
    lender_name: str
    customer_category: str
    allowed_docs: list[dict[str, Any]]
    created_at: str
    expires_at: str
    active: bool = True

    def is_expired(self, now: datetime | None = None) -> bool:
        check_now = now or datetime.now(timezone.utc)
        return check_now > datetime.fromisoformat(self.expires_at)


@dataclass(frozen=True)
class UploadedDocumentRecord:
    """Safe metadata-only reference for an uploaded document (contains NO raw bytes)."""

    document_ref: str
    doc_id: str
    doc_name: str
    original_filename: str
    sha256: str
    detected_mime: str
    file_size_bytes: int
    status: DocumentStatus
    customer_message: str
    issues: tuple[str, ...]
    uploaded_at: str


class SecureUploadService:
    """Local MVP secure upload vault & validation coordinator."""

    def __init__(
        self,
        *,
        consent_service: ConsentAuditService,
        storage_dir: Path | None = None,
        base_url: str = "http://localhost:7860",
        malware_scanner: MalwareScanner = default_mock_malware_scanner,
    ) -> None:
        self._consent = consent_service
        self._storage_dir = storage_dir or (
            Path(__file__).resolve().parent.parent / ".local_uploads"
        )
        self._base_url = base_url.rstrip("/")
        self._malware_scanner = malware_scanner

        self._sessions_by_token: dict[str, UploadSession] = {}
        self._tokens_by_session: dict[str, list[str]] = {}
        self._records_by_session: dict[str, dict[str, UploadedDocumentRecord]] = {}
        self._active_call_session_id: str | None = None

    def mark_call_started(self, session_id: str) -> None:
        """Bind /upload/latest to the newly connected live call so stale links never show."""
        self._active_call_session_id = session_id

    @property
    def consent_service(self) -> ConsentAuditService:
        """Return the bound ConsentAuditService."""
        return self._consent

    @property
    def base_url(self) -> str:
        """Return the base URL used to build upload links."""
        return self._base_url

    def create_upload_session(
        self,
        *,
        session_id: str,
        checklist: GeneratedChecklist | None = None,
        requested_doc_ids: list[str] | None = None,
        ttl_minutes: int = DEFAULT_UPLOAD_TTL_MINUTES,
    ) -> tuple[UploadSession, str]:
        """Mint a tokenised secure upload link after verifying explicit consent.

        Raises:
            PermissionError: If the customer has not granted active consent.
        """
        if not self._consent.has_active_consent(session_id):
            raise PermissionError(
                "Explicit customer consent is required before issuing a secure upload link."
            )

        # Reuse an existing active non-expired token for the same session if checklist matches
        existing_tokens = self._tokens_by_session.get(session_id) or []
        allowed_docs = self._build_allowed_docs(
            checklist, requested_doc_ids=requested_doc_ids
        )
        lender_name = checklist["lender_name"] if checklist else "Cars Twenty Four Financing"
        customer_category = checklist["customer_category"] if checklist else "general"

        for existing_token in reversed(existing_tokens):
            existing = self._sessions_by_token.get(existing_token)
            if existing and existing.active and not existing.is_expired():
                existing.allowed_docs = allowed_docs
                existing.lender_name = lender_name
                existing.customer_category = customer_category
                url = f"{self._base_url}/upload/{existing.token}"
                return existing, url

        now = datetime.now(timezone.utc)
        token = secrets.token_urlsafe(24)
        upload_session = UploadSession(
            token=token,
            session_id=session_id,
            lender_name=lender_name,
            customer_category=customer_category,
            allowed_docs=allowed_docs,
            created_at=now.isoformat(),
            expires_at=(now + timedelta(minutes=ttl_minutes)).isoformat(),
            active=True,
        )
        self._sessions_by_token[token] = upload_session
        self._tokens_by_session.setdefault(session_id, []).append(token)
        self._records_by_session.setdefault(session_id, {})

        url = f"{self._base_url}/upload/{token}"
        self._consent.record_audit(
            session_id=session_id,
            event_type="upload_link_issued",
            details={
                "token_prefix": token[:8],
                "lender_name": lender_name,
                "doc_count": len(allowed_docs),
            },
        )
        logger.info(f"[Upload] Issued secure upload link for session={session_id}: {url}")
        return upload_session, url

    @staticmethod
    def _build_allowed_docs(
        checklist: GeneratedChecklist | None,
        *,
        requested_doc_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        if checklist and checklist.get("items"):
            items = [
                {
                    "doc_id": item["doc_id"],
                    "name": item["name"],
                    "category": item["category"],
                    "required": item["required"],
                    "period_note": item.get("period_note", ""),
                }
                for item in checklist["items"]
            ]
        else:
            # Safe default slots if the customer hasn't locked in a specific lender yet
            items = [
                {
                    "doc_id": "pan_card",
                    "name": "PAN Card",
                    "category": "identity",
                    "required": True,
                    "period_note": "Clear copy",
                },
                {
                    "doc_id": "address_proof",
                    "name": "Address Proof (Aadhaar / Passport / DL)",
                    "category": "address",
                    "required": True,
                    "period_note": "Valid KYC document",
                },
                {
                    "doc_id": "income_proof",
                    "name": "Income Proof (Salary Slips, ITR, or Pension PPO)",
                    "category": "income",
                    "required": True,
                    "period_note": "Latest months / year",
                },
                {
                    "doc_id": "bank_statement",
                    "name": "Bank Statement PDF",
                    "category": "banking",
                    "required": True,
                    "period_note": "Last 3 to 6 months",
                },
            ]

        if not requested_doc_ids:
            return items

        requested_set = set(requested_doc_ids)

        def _matches_requested(doc: dict[str, Any]) -> bool:
            doc_id = doc["doc_id"]
            if doc_id in requested_set:
                return True
            if "bank_statement" in requested_set and doc.get("category") == "banking":
                return True
            if "income_proof" in requested_set and doc.get("category") == "income":
                return True
            if "address_proof" in requested_set and doc.get("category") == "address":
                return True
            if "pan_card" in requested_set and doc.get("category") == "identity":
                return True
            return False

        matched = [d for d in items if _matches_requested(d)]
        return matched if matched else items

    def get_upload_session(self, token: str) -> UploadSession | None:
        """Look up an upload session by token."""
        return self._sessions_by_token.get(token)

    def get_latest_active_session(self) -> UploadSession | None:
        """Return the latest active, non-expired, consented upload session.

        When a live voice call is active (via ``mark_call_started``), restricts
        results strictly to that call so prior sessions' links are never shown.
        """
        for sess in reversed(list(self._sessions_by_token.values())):
            if (
                self._active_call_session_id is not None
                and sess.session_id != self._active_call_session_id
            ):
                continue
            if (
                sess.active
                and not sess.is_expired()
                and self._consent.has_active_consent(sess.session_id)
            ):
                return sess
        return None

    def revoke_session_uploads(self, session_id: str) -> int:
        """Deactivate all upload links and delete local files for a revoked session."""
        tokens = self._tokens_by_session.get(session_id) or []
        deactivated = 0
        for tok in tokens:
            sess = self._sessions_by_token.get(tok)
            if sess and sess.active:
                sess.active = False
                deactivated += 1

        self._records_by_session.pop(session_id, None)

        session_dir = self._storage_dir / self._safe_segment(session_id)
        if session_dir.exists():
            shutil.rmtree(session_dir, ignore_errors=True)

        self._consent.record_audit(
            session_id=session_id,
            event_type="session_uploads_revoked_and_deleted",
            details={"deactivated_links": deactivated},
        )
        return deactivated

    def submit_document(
        self,
        *,
        token: str,
        doc_id: str,
        filename: str,
        content: bytes,
    ) -> UploadedDocumentRecord:
        """Validate and securely store an uploaded customer document.

        Raises:
            KeyError: Unknown token or unknown ``doc_id`` for the upload session.
            PermissionError: Token deactivated, expired, or consent revoked.
        """
        upload_session = self._sessions_by_token.get(token)
        if upload_session is None:
            raise KeyError("Invalid or unknown upload link.")
        if not upload_session.active or upload_session.is_expired():
            raise PermissionError("This upload link has expired or been deactivated.")
        if not self._consent.has_active_consent(upload_session.session_id):
            raise PermissionError(
                "Upload blocked because customer consent is not active for this session."
            )

        doc_meta = next(
            (d for d in upload_session.allowed_docs if d["doc_id"] == doc_id),
            None,
        )
        if doc_meta is None:
            raise KeyError(f"Document '{doc_id}' is not part of this upload session.")

        safe_name = Path(filename or "upload.bin").name
        validation = validate_document_file(
            filename=safe_name,
            content=content,
            doc_category=doc_meta.get("category", "general"),
            malware_scanner=self._malware_scanner,
        )

        doc_ref = f"docref-{uuid.uuid4().hex[:12]}"
        digest = hashlib.sha256(content).hexdigest()
        now_iso = datetime.now(timezone.utc).isoformat()

        # Persist to local encrypted-vault stand-in ONLY if not rejected/malware-flagged
        if validation.recommended_status in ("validated", "uploaded", "human_review_required"):
            session_dir = self._storage_dir / self._safe_segment(upload_session.session_id)
            session_dir.mkdir(parents=True, exist_ok=True)
            ext = Path(safe_name).suffix.lower() or ".bin"
            target_path = session_dir / f"{doc_ref}{ext}"
            target_path.write_bytes(content)

        record = UploadedDocumentRecord(
            document_ref=doc_ref,
            doc_id=doc_id,
            doc_name=doc_meta["name"],
            original_filename=safe_name,
            sha256=digest,
            detected_mime=validation.detected_mime,
            file_size_bytes=validation.file_size_bytes,
            status=validation.recommended_status,
            customer_message=validation.customer_message,
            issues=validation.issues,
            uploaded_at=now_iso,
        )
        self._records_by_session.setdefault(upload_session.session_id, {})[doc_id] = record

        self._consent.record_audit(
            session_id=upload_session.session_id,
            event_type="document_submitted",
            details={
                "document_ref": doc_ref,
                "doc_id": doc_id,
                "status": record.status,
                "mime": record.detected_mime,
                "size_bytes": record.file_size_bytes,
                "issues": list(record.issues),
            },
        )
        logger.info(
            f"[Upload] session={upload_session.session_id} doc_id={doc_id} "
            f"ref={doc_ref} status={record.status} size={record.file_size_bytes}B"
        )
        return record

    def get_session_document_records(
        self, session_id: str
    ) -> dict[str, UploadedDocumentRecord]:
        """Return latest safe metadata records for all uploaded documents in a session."""
        return dict(self._records_by_session.get(session_id) or {})

    @staticmethod
    def _safe_segment(value: str) -> str:
        return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in value)[:64]
