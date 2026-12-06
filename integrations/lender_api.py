"""Narrow, permission-checked CARS24 & lender partner API adapter (Phase 7).

Follows Blueprint Sections 10 & 13:
- Exposes narrow, parameter-validated operations (product lookup, application
  status lookup, opaque document reference submission).
- Clearly flags whether figures come from a mock/sandbox adapter vs. a confirmed
  authorised lender offer (``is_live_offer=False`` in mock mode).
- Never transmits or accepts raw financial document bytes or banking credentials.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

ApplicationStage = Literal[
    "draft",
    "documents_pending",
    "under_lender_review",
    "additional_docs_required",
    "offer_issued",
    "closed",
]


@dataclass(frozen=True)
class LenderProductInfo:
    """Structured financing product terms returned by an authorised lender system."""

    lender_name: str
    product_id: str
    product_name: str
    min_tenure_months: int
    max_tenure_months: int
    indicative_rate_band_pct: tuple[float, float]
    fee_disclosure: str
    is_live_offer: bool = False
    source: str = "mock_sandbox"


@dataclass(frozen=True)
class ApplicationStatusRecord:
    """Permission-checked application & document progress snapshot."""

    application_ref: str
    session_id: str
    lender_name: str
    stage: ApplicationStage
    received_doc_refs: dict[str, str]
    pending_documents: tuple[str, ...]
    next_action: str
    is_live_system: bool = False


class LenderAPIClient(Protocol):
    """Protocol for authorised CARS24 / lender backend integrations."""

    def get_product_info(self, *, lender_name: str) -> LenderProductInfo | None:
        ...

    def get_application_status(
        self, *, application_ref: str, session_id: str
    ) -> ApplicationStatusRecord:
        ...

    def submit_document_reference(
        self,
        *,
        application_ref: str,
        session_id: str,
        doc_id: str,
        document_ref: str,
    ) -> ApplicationStatusRecord:
        ...


class MockLenderAPIClient:
    """Sandbox / MVP lender API adapter until live lender credentials are signed off."""

    _PRODUCTS: dict[str, LenderProductInfo] = {
        "partner bank a": LenderProductInfo(
            lender_name="Partner Bank A",
            product_id="pba-used-std",
            product_name="Used Car Loan (Standard)",
            min_tenure_months=12,
            max_tenure_months=72,
            indicative_rate_band_pct=(9.5, 13.5),
            fee_disclosure=(
                "Processing fee and documentation charges are disclosed in the "
                "lender's Key Fact Statement before sanction."
            ),
            is_live_offer=False,
            source="mock_sandbox",
        ),
        "partner nbfc b": LenderProductInfo(
            lender_name="Partner NBFC B",
            product_id="pnb-used-exp",
            product_name="Express Used Car Loan",
            min_tenure_months=12,
            max_tenure_months=60,
            indicative_rate_band_pct=(10.5, 15.0),
            fee_disclosure=(
                "Applicable processing and stamp-duty charges are confirmed in the "
                "lender's Key Fact Statement."
            ),
            is_live_offer=False,
            source="mock_sandbox",
        ),
        "hdfc used car loan": LenderProductInfo(
            lender_name="HDFC Used Car Loan",
            product_id="hdfc-used-sample",
            product_name="HDFC Used Car Loan (Sample)",
            min_tenure_months=12,
            max_tenure_months=84,
            indicative_rate_band_pct=(9.5, 14.0),
            fee_disclosure=(
                "Exact rates and processing fees depend on profile and vehicle and "
                "are confirmed in the official lender offer."
            ),
            is_live_offer=False,
            source="mock_sandbox",
        ),
    }

    def __init__(self) -> None:
        self._applications: dict[str, dict] = {}

    def register_application(
        self,
        *,
        application_ref: str,
        session_id: str,
        lender_name: str,
        required_doc_ids: list[str],
    ) -> ApplicationStatusRecord:
        """Create a mock application record bound strictly to ``session_id``."""
        self._applications[application_ref] = {
            "application_ref": application_ref,
            "session_id": session_id,
            "lender_name": lender_name,
            "required_doc_ids": list(required_doc_ids),
            "received_doc_refs": {},
        }
        return self._to_record(self._applications[application_ref])

    def get_product_info(self, *, lender_name: str) -> LenderProductInfo | None:
        key = lender_name.strip().lower()
        return self._PRODUCTS.get(key)

    def get_application_status(
        self, *, application_ref: str, session_id: str
    ) -> ApplicationStatusRecord:
        app = self._applications.get(application_ref)
        if app is None:
            raise KeyError(f"Application '{application_ref}' not found.")
        # Permission check: caller session must own this application reference!
        if app["session_id"] != session_id:
            raise PermissionError(
                "Access denied: session is not authorised to view this application."
            )
        return self._to_record(app)

    def submit_document_reference(
        self,
        *,
        application_ref: str,
        session_id: str,
        doc_id: str,
        document_ref: str,
    ) -> ApplicationStatusRecord:
        if not document_ref.startswith("docref-"):
            raise ValueError(
                "Only opaque validated document references ('docref-...') may be submitted."
            )
        app = self._applications.get(application_ref)
        if app is None:
            raise KeyError(f"Application '{application_ref}' not found.")
        if app["session_id"] != session_id:
            raise PermissionError(
                "Access denied: session is not authorised to update this application."
            )
        app["received_doc_refs"][doc_id] = document_ref
        return self._to_record(app)

    @staticmethod
    def _to_record(app: dict) -> ApplicationStatusRecord:
        received = dict(app["received_doc_refs"])
        pending = tuple(d for d in app["required_doc_ids"] if d not in received)
        if not pending:
            stage: ApplicationStage = "under_lender_review"
            next_action = (
                "All required document references have been submitted for lender review. "
                "Final eligibility and approval remain with the lender."
            )
        else:
            stage = "documents_pending"
            next_action = f"Pending required documents: {', '.join(pending)}."
        return ApplicationStatusRecord(
            application_ref=app["application_ref"],
            session_id=app["session_id"],
            lender_name=app["lender_name"],
            stage=stage,
            received_doc_refs=received,
            pending_documents=pending,
            next_action=next_action,
            is_live_system=False,
        )
