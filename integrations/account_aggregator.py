"""Compliance-gated Account Aggregator (RBI AA) integration adapter (Phase 7).

Strictly enforces Blueprint Section 6C:
- Disabled by default (``enabled=False``) until legal, compliance, FIU
  eligibility, and AA partner approvals are formally signed off.
- Never represents Account Aggregator as available when disabled.
- When enabled in authorised environments, enforces explicit purpose-bound,
  duration-limited customer consent artifacts with full revocation support.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Literal

AAConsentStatus = Literal["PENDING", "ACTIVE", "REJECTED", "REVOKED", "EXPIRED"]


class AAIntegrationDisabledError(RuntimeError):
    """Raised whenever Account Aggregator is invoked before compliance sign-off."""


@dataclass(frozen=True)
class AAConsentArtifact:
    """RBI Account Aggregator consent request / artifact representation."""

    consent_handle: str
    session_id: str
    fiu_id: str
    aa_partner: str
    purpose: str
    fi_types: tuple[str, ...]
    data_range_months: int
    consent_expires_at: str
    status: AAConsentStatus
    redirect_url: str
    created_at: str


class AccountAggregatorClient:
    """Feature- and compliance-gated RBI Account Aggregator client adapter."""

    def __init__(
        self,
        *,
        enabled: bool = False,
        fiu_id: str = "",
        aa_partner: str = "",
        base_redirect_url: str = "",
    ) -> None:
        self._enabled = enabled
        self._fiu_id = fiu_id.strip()
        self._aa_partner = aa_partner.strip()
        self._base_redirect_url = base_redirect_url.strip().rstrip("/")
        self._artifacts: dict[str, AAConsentArtifact] = {}

    @property
    def is_available(self) -> bool:
        """True ONLY when explicitly enabled AND authorised FIU/AA partner config is set."""
        return bool(
            self._enabled
            and self._fiu_id
            and self._aa_partner
            and self._base_redirect_url
        )

    def _require_available(self) -> None:
        if not self.is_available:
            raise AAIntegrationDisabledError(
                "Account Aggregator integration is not enabled or lacks confirmed FIU/AA "
                "compliance authorisation. Fall back to voice-guided download and secure upload."
            )

    def create_consent_request(
        self,
        *,
        session_id: str,
        purpose: str,
        data_range_months: int,
        fi_types: tuple[str, ...] = ("DEPOSIT",),
        consent_validity_days: int = 7,
    ) -> AAConsentArtifact:
        """Create a purpose-bound, duration-limited AA consent artifact."""
        self._require_available()
        if data_range_months < 1 or data_range_months > 24:
            raise ValueError("Requested AA data range must be between 1 and 24 months.")
        if consent_validity_days < 1 or consent_validity_days > 30:
            raise ValueError("AA consent validity must be between 1 and 30 days.")

        now = datetime.now(timezone.utc)
        handle = f"aa-{uuid.uuid4().hex[:14]}"
        artifact = AAConsentArtifact(
            consent_handle=handle,
            session_id=session_id,
            fiu_id=self._fiu_id,
            aa_partner=self._aa_partner,
            purpose=purpose,
            fi_types=fi_types,
            data_range_months=data_range_months,
            consent_expires_at=(now + timedelta(days=consent_validity_days)).isoformat(),
            status="PENDING",
            redirect_url=f"{self._base_redirect_url}/consent/{handle}",
            created_at=now.isoformat(),
        )
        self._artifacts[handle] = artifact
        return artifact

    def get_consent_status(self, consent_handle: str) -> AAConsentArtifact:
        """Check status of an existing AA consent artifact."""
        self._require_available()
        artifact = self._artifacts.get(consent_handle)
        if artifact is None:
            raise KeyError(f"Unknown AA consent handle: {consent_handle}")
        return artifact

    def revoke_consent(self, consent_handle: str) -> AAConsentArtifact:
        """Revoke an existing AA consent artifact immediately."""
        self._require_available()
        existing = self._artifacts.get(consent_handle)
        if existing is None:
            raise KeyError(f"Unknown AA consent handle: {consent_handle}")
        revoked = AAConsentArtifact(
            consent_handle=existing.consent_handle,
            session_id=existing.session_id,
            fiu_id=existing.fiu_id,
            aa_partner=existing.aa_partner,
            purpose=existing.purpose,
            fi_types=existing.fi_types,
            data_range_months=existing.data_range_months,
            consent_expires_at=existing.consent_expires_at,
            status="REVOKED",
            redirect_url=existing.redirect_url,
            created_at=existing.created_at,
        )
        self._artifacts[consent_handle] = revoked
        return revoked
