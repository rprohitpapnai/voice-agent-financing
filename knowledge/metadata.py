"""Typed metadata models and approval/effective-date checks for knowledge items."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Literal

ApprovalStatus = Literal["approved", "draft", "deprecated", "revoked"]


def parse_iso_date(value: str | None) -> date | None:
    """Parse an ISO-8601 YYYY-MM-DD date string or return None."""
    if not value:
        return None
    return date.fromisoformat(value)


@dataclass(frozen=True)
class KnowledgeItem:
    """An approved FAQ or finance explanation item with governance metadata."""

    id: str
    topic: str
    question: str
    answer: str
    keywords: tuple[str, ...]
    source: str
    owner: str
    institution: str
    customer_category: str
    effective_date: date
    expiry_date: date | None
    version: str
    approval_status: ApprovalStatus
    last_reviewed_date: date
    sample_notice: str = ""

    def is_currently_applicable(self, as_of: date | None = None) -> bool:
        """Return True only when approved and within effective/expiry dates."""
        check_date = as_of or date.today()
        if self.approval_status != "approved":
            return False
        if self.effective_date > check_date:
            return False
        if self.expiry_date is not None and check_date > self.expiry_date:
            return False
        return True


@dataclass(frozen=True)
class BankRetrievalMethod:
    """One official way a customer can obtain a bank statement or passbook."""

    channel: str
    label: str
    document_type: str
    official_url: str | None
    steps: tuple[str, ...]


@dataclass(frozen=True)
class BankPortalGuide:
    """Verified/demo bank-specific guidance for obtaining statements and passbooks."""

    id: str
    bank_name: str
    aliases: tuple[str, ...]
    official_domain: str
    methods: tuple[BankRetrievalMethod, ...]
    safety_note: str
    source: str
    owner: str
    effective_date: date
    expiry_date: date | None
    version: str
    approval_status: ApprovalStatus
    last_reviewed_date: date
    sample_notice: str = ""

    def is_currently_applicable(self, as_of: date | None = None) -> bool:
        """Return True only when approved and currently in effect."""
        check_date = as_of or date.today()
        if self.approval_status != "approved":
            return False
        if self.effective_date > check_date:
            return False
        if self.expiry_date is not None and check_date > self.expiry_date:
            return False
        return True

    def matches_bank(self, query: str) -> bool:
        """Return True if query matches this bank's canonical name or aliases."""
        norm = query.strip().lower()
        if not norm:
            return False
        if norm == self.bank_name.lower() or self.bank_name.lower() in norm:
            return True
        return any(alias.lower() == norm or alias.lower() in norm for alias in self.aliases)


@dataclass(frozen=True)
class DocumentSpec:
    """One document rule inside a lender/product checklist policy."""

    doc_id: str
    name: str
    category: str
    purpose: str
    required: bool
    period_note: str = ""
    statement_months: int | None = None


@dataclass(frozen=True)
class LenderChecklistPolicy:
    """Approved, effective-dated document requirement policy for a lender + category."""

    id: str
    lender_name: str
    aliases: tuple[str, ...]
    product_name: str
    customer_category: str
    documents: tuple[DocumentSpec, ...]
    policy_notes: str
    source: str
    owner: str
    effective_date: date
    expiry_date: date | None
    version: str
    approval_status: ApprovalStatus
    last_reviewed_date: date
    sample_notice: str = ""

    def is_currently_applicable(self, as_of: date | None = None) -> bool:
        """Return True only when approved and within effective/expiry dates."""
        check_date = as_of or date.today()
        if self.approval_status != "approved":
            return False
        if self.effective_date > check_date:
            return False
        if self.expiry_date is not None and check_date > self.expiry_date:
            return False
        return True

    def matches_lender(self, query: str) -> bool:
        """Return True if query matches this lender's canonical name or aliases."""
        norm = query.strip().lower()
        if not norm:
            return False
        if norm == self.lender_name.lower() or self.lender_name.lower() in norm:
            return True
        return any(alias.lower() == norm or alias.lower() in norm for alias in self.aliases)
