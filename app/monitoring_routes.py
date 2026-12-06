"""FastAPI routes for inspecting redacted handoff packages, traces, and eval metrics (Phase 6)."""

from __future__ import annotations

from fastapi import APIRouter, Query
from fastapi.responses import JSONResponse

from app.dependencies import get_handoff_service, get_observability_service
from services.handoff import HandoffService
from services.observability import ObservabilityService


def create_monitoring_router(
    *,
    handoff_service: HandoffService | None = None,
    observability_service: ObservabilityService | None = None,
) -> APIRouter:
    """Create read-only JSON routes for redacted handoff packages, traces, and metrics."""
    router = APIRouter()

    def _handoffs() -> HandoffService:
        return handoff_service or get_handoff_service()

    def _obs() -> ObservabilityService:
        return observability_service or get_observability_service()

    @router.get("/handoffs")
    async def list_handoffs(session_id: str | None = Query(default=None)):
        items = [h.to_dict() for h in _handoffs().get_handoffs(session_id=session_id)]
        return JSONResponse({"count": len(items), "handoffs": items})

    @router.get("/traces")
    async def list_traces(session_id: str | None = Query(default=None)):
        items = [t.to_dict() for t in _obs().get_traces(session_id=session_id)]
        return JSONResponse({"count": len(items), "traces": items})

    @router.get("/metrics/eval")
    async def get_eval_summary():
        return JSONResponse(_obs().compute_evaluation_summary())

    return router
