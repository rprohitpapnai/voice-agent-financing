"""Shared application service singletons (Blueprint Section 18).

Connects the FastAPI endpoints (health, upload portal, handoff/trace inspector,
lender status API) and the Pipecat/LangGraph voice sessions to shared backing
services and relational persistence.
"""

from __future__ import annotations

import os
from pathlib import Path

from database.repositories import VoiceAgentRepository
from integrations.account_aggregator import AccountAggregatorClient
from integrations.lender_api import MockLenderAPIClient
from integrations.upload_service import SecureUploadService
from services.consent import ConsentAuditService
from services.handoff import HandoffService
from services.observability import ObservabilityService

_consent_service: ConsentAuditService | None = None
_upload_service: SecureUploadService | None = None
_handoff_service: HandoffService | None = None
_observability_service: ObservabilityService | None = None
_repository: VoiceAgentRepository | None = None
_lender_api: MockLenderAPIClient | None = None
_aa_client: AccountAggregatorClient | None = None


def get_consent_service() -> ConsentAuditService:
    global _consent_service
    if _consent_service is None:
        _consent_service = ConsentAuditService()
    return _consent_service


def get_upload_service(*, base_url: str | None = None) -> SecureUploadService:
    global _upload_service
    if _upload_service is None:
        resolved_base = (
            base_url
            or os.getenv("UPLOAD_BASE_URL", "").strip()
            or "http://localhost:7860"
        )
        _upload_service = SecureUploadService(
            consent_service=get_consent_service(),
            base_url=resolved_base,
        )
    return _upload_service


def get_handoff_service() -> HandoffService:
    global _handoff_service
    if _handoff_service is None:
        _handoff_service = HandoffService()
    return _handoff_service


def get_observability_service() -> ObservabilityService:
    global _observability_service
    if _observability_service is None:
        _observability_service = ObservabilityService()
    return _observability_service


def get_repository(db_path: str | Path | None = None) -> VoiceAgentRepository:
    global _repository
    if _repository is None:
        resolved = db_path or (
            Path(__file__).resolve().parent.parent
            / ".local_data"
            / "cars24_voice_agent.db"
        )
        _repository = VoiceAgentRepository(resolved)
    return _repository


def get_lender_api() -> MockLenderAPIClient:
    global _lender_api
    if _lender_api is None:
        _lender_api = MockLenderAPIClient()
    return _lender_api


def get_account_aggregator_client(
    *,
    enabled: bool = False,
    fiu_id: str = "",
    aa_partner: str = "",
    redirect_url: str = "",
) -> AccountAggregatorClient:
    global _aa_client
    if _aa_client is None:
        _aa_client = AccountAggregatorClient(
            enabled=enabled,
            fiu_id=fiu_id,
            aa_partner=aa_partner,
            base_redirect_url=redirect_url,
        )
    return _aa_client


def reset_services() -> None:
    """Reset shared singletons (useful in isolated tests)."""
    global _consent_service, _upload_service, _handoff_service
    global _observability_service, _repository, _lender_api, _aa_client
    if _repository is not None:
        _repository.close()
    _consent_service = None
    _upload_service = None
    _handoff_service = None
    _observability_service = None
    _repository = None
    _lender_api = None
    _aa_client = None
