"""Standalone FastAPI backend service for CARS24 AI Voice Agent (Phase 7).

Exposes:
- ``GET /health`` — readiness/liveness probe + feature-gate status
- ``/upload/{token}`` — Phase 5 tokenised secure document upload portal
- ``/handoffs``, ``/traces``, ``/metrics/eval`` — Phase 6 redacted monitoring
- ``GET /api/v1/lenders/{lender_name}/product`` — narrow lender product lookup
- ``GET /api/v1/applications/{application_ref}/status`` — permission-checked status
"""

from __future__ import annotations

from dataclasses import asdict

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse

from app.dependencies import (
    get_account_aggregator_client,
    get_handoff_service,
    get_lender_api,
    get_observability_service,
    get_repository,
    get_upload_service,
)
from app.monitoring_routes import create_monitoring_router
from app.upload_routes import create_upload_router
from database.repositories import VoiceAgentRepository
from integrations.account_aggregator import AccountAggregatorClient
from integrations.lender_api import MockLenderAPIClient
from integrations.upload_service import SecureUploadService
from services.handoff import HandoffService
from services.observability import ObservabilityService


def create_app(
    *,
    repository: VoiceAgentRepository | None = None,
    upload_service: SecureUploadService | None = None,
    handoff_service: HandoffService | None = None,
    observability_service: ObservabilityService | None = None,
    lender_api: MockLenderAPIClient | None = None,
    aa_client: AccountAggregatorClient | None = None,
) -> FastAPI:
    """Construct the configured CARS24 Voice Agent backend FastAPI application."""
    api = FastAPI(
        title="CARS24 AI Voice Agent API",
        version="1.0.0-phase7",
        description="Car-financing guidance, secure document upload, handoff, and monitoring API.",
    )

    resolved_repo = repository or get_repository()
    resolved_upload = upload_service or get_upload_service()
    resolved_handoff = handoff_service or get_handoff_service()
    resolved_obs = observability_service or get_observability_service()
    resolved_lender = lender_api or get_lender_api()
    resolved_aa = aa_client or get_account_aggregator_client()

    api.include_router(create_upload_router(resolved_upload))
    api.include_router(
        create_monitoring_router(
            handoff_service=resolved_handoff,
            observability_service=resolved_obs,
        )
    )

    @api.get("/health")
    async def health():
        db_ok = resolved_repo.health_check()
        return JSONResponse(
            {
                "status": "ok" if db_ok else "degraded",
                "database": "healthy" if db_ok else "unavailable",
                "transports": ["webrtc", "exotel", "twilio"],
                "features": {
                    "emi_calculator": True,
                    "approved_finance_faqs": True,
                    "dynamic_lender_checklists": True,
                    "secure_upload_portal": True,
                    "redacted_observability": True,
                    "account_aggregator_enabled": resolved_aa.is_available,
                    "lender_api_mode": "mock_sandbox",
                },
            }
        )

    @api.get("/api/v1/lenders/{lender_name}/product")
    async def get_lender_product(lender_name: str):
        info = resolved_lender.get_product_info(lender_name=lender_name)
        if info is None:
            raise HTTPException(
                status_code=404,
                detail=f"No approved product terms found for lender '{lender_name}'.",
            )
        return JSONResponse(asdict(info))

    @api.get("/api/v1/applications/{application_ref}/status")
    async def get_application_status(
        application_ref: str,
        session_id: str = Query(..., min_length=3),
    ):
        try:
            record = resolved_lender.get_application_status(
                application_ref=application_ref,
                session_id=session_id,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        return JSONResponse(asdict(record))

    return api


app = create_app()
