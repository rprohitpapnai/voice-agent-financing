"""Lender/product-specific document requirement & checklist engine (Phase 4).

Produces structured, customer-specific checklists with per-document status
tracking (Blueprint Sections 5.3 & 11) without using a universal hardcoded list.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Literal, TypedDict

from knowledge.ingestion import DEFAULT_LENDER_CHECKLISTS_PATH, load_lender_checklists
from knowledge.metadata import LenderChecklistPolicy

DocumentStatus = Literal[
    "not_requested",
    "requested",
    "customer_downloading",
    "upload_pending",
    "uploaded",
    "validation_pending",
    "validated",
    "rejected",
    "expired",
    "human_review_required",
]

VALID_DOCUMENT_STATUSES: frozenset[str] = frozenset(
    {
        "not_requested",
        "requested",
        "customer_downloading",
        "upload_pending",
        "uploaded",
        "validation_pending",
        "validated",
        "rejected",
        "expired",
        "human_review_required",
    }
)


class ChecklistItem(TypedDict):
    """One tracked document item in a customer's active checklist."""

    doc_id: str
    name: str
    category: str
    purpose: str
    required: bool
    period_note: str
    statement_months: int | None
    status: DocumentStatus


class GeneratedChecklist(TypedDict):
    """Structured lender- and category-specific checklist stored in workflow state."""

    policy_id: str
    lender_name: str
    product_name: str
    customer_category: str
    sample_notice: str
    policy_notes: str
    items: list[ChecklistItem]


class DocumentChecklistEngine:
    """Generates and updates structured document checklists from approved lender policies."""

    def __init__(
        self,
        policies: list[LenderChecklistPolicy] | None = None,
        *,
        data_path: Path = DEFAULT_LENDER_CHECKLISTS_PATH,
    ):
        self._policies = (
            policies if policies is not None else load_lender_checklists(data_path)
        )

    def supported_lenders(self, *, as_of: date | None = None) -> list[str]:
        """Return unique canonical lender names with currently approved policies."""
        seen: list[str] = []
        for p in self._policies:
            if p.is_currently_applicable(as_of=as_of) and p.lender_name not in seen:
                seen.append(p.lender_name)
        return seen

    def find_policy(
        self,
        *,
        lender_name: str,
        customer_category: str,
        as_of: date | None = None,
    ) -> LenderChecklistPolicy | None:
        """Find the approved, currently effective policy for a lender + customer category."""
        cat = customer_category.strip().lower()
        for policy in self._policies:
            if not policy.is_currently_applicable(as_of=as_of):
                continue
            if policy.customer_category.lower() != cat:
                continue
            if policy.matches_lender(lender_name):
                return policy
        return None

    def generate_checklist(
        self,
        *,
        lender_name: str,
        customer_category: str,
        existing_checklist: GeneratedChecklist | None = None,
        as_of: date | None = None,
    ) -> GeneratedChecklist | None:
        """Generate a dynamic checklist, preserving existing item statuses when possible."""
        policy = self.find_policy(
            lender_name=lender_name,
            customer_category=customer_category,
            as_of=as_of,
        )
        if policy is None:
            return None

        prior_statuses: dict[str, DocumentStatus] = {}
        if existing_checklist and existing_checklist.get("items"):
            for prev in existing_checklist["items"]:
                prior_statuses[prev["doc_id"]] = prev["status"]

        items: list[ChecklistItem] = []
        for doc in policy.documents:
            items.append(
                ChecklistItem(
                    doc_id=doc.doc_id,
                    name=doc.name,
                    category=doc.category,
                    purpose=doc.purpose,
                    required=doc.required,
                    period_note=doc.period_note,
                    statement_months=doc.statement_months,
                    status=prior_statuses.get(doc.doc_id, "requested"),
                )
            )

        return GeneratedChecklist(
            policy_id=policy.id,
            lender_name=policy.lender_name,
            product_name=policy.product_name,
            customer_category=policy.customer_category,
            sample_notice=policy.sample_notice,
            policy_notes=policy.policy_notes,
            items=items,
        )

    @staticmethod
    def update_item_status(
        checklist: GeneratedChecklist,
        doc_id: str,
        new_status: DocumentStatus,
    ) -> GeneratedChecklist:
        """Return a new checklist copy with the target document's status updated."""
        if new_status not in VALID_DOCUMENT_STATUSES:
            raise ValueError(f"Unsupported document status: {new_status}")

        updated_items: list[ChecklistItem] = []
        found = False
        for item in checklist["items"]:
            if item["doc_id"] == doc_id:
                updated_items.append({**item, "status": new_status})  # type: ignore[misc]
                found = True
            else:
                updated_items.append(dict(item))  # type: ignore[arg-type]

        if not found:
            raise KeyError(f"Document '{doc_id}' not found in checklist '{checklist['policy_id']}'.")

        return {**checklist, "items": updated_items}  # type: ignore[return-value]

    @staticmethod
    def get_statement_period_note(checklist: GeneratedChecklist | None) -> str | None:
        """Extract the lender's requested bank-statement period note from a checklist."""
        if not checklist:
            return None
        for item in checklist.get("items") or []:
            if item.get("category") == "banking":
                months = item.get("statement_months")
                if months:
                    return f"last {months} months"
                if item.get("period_note"):
                    return item["period_note"]
        return None

    @staticmethod
    def format_checklist_for_prompt(checklist: GeneratedChecklist) -> str:
        """Format a structured checklist cleanly for voice-friendly LLM grounding."""
        required_items = [i for i in checklist["items"] if i["required"]]
        optional_items = [i for i in checklist["items"] if not i["required"]]

        lines = [
            f"Dynamic document checklist for {checklist['lender_name']} "
            f"({checklist['product_name']}, {checklist['customer_category'].replace('_', '-')}):",
            "Required documents:",
        ]
        for item in required_items:
            period = f" ({item['period_note']})" if item.get("period_note") else ""
            lines.append(
                f"- {item['name']}{period} [status={item['status']}]: {item['purpose']}"
            )

        if optional_items:
            lines.append("Optional / supporting documents:")
            for item in optional_items:
                period = f" ({item['period_note']})" if item.get("period_note") else ""
                lines.append(
                    f"- {item['name']}{period} [status={item['status']}]: {item['purpose']}"
                )

        if checklist.get("policy_notes"):
            lines.append(f"Policy note: {checklist['policy_notes']}")
        lines.append(
            "Remind the customer that exact requirements depend on the lender and may change."
        )
        return "\n".join(lines)
