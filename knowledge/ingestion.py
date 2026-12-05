"""Ingestion utilities for loading and validating JSON knowledge base datasets."""

from __future__ import annotations

import json
from pathlib import Path

from knowledge.metadata import (
    BankPortalGuide,
    BankRetrievalMethod,
    DocumentSpec,
    KnowledgeItem,
    LenderChecklistPolicy,
    parse_iso_date,
)

KNOWLEDGE_DATA_DIR = Path(__file__).resolve().parent / "data"
DEFAULT_FINANCE_FAQS_PATH = KNOWLEDGE_DATA_DIR / "finance_faqs.json"
DEFAULT_BANK_GUIDES_PATH = KNOWLEDGE_DATA_DIR / "bank_guides.json"
DEFAULT_LENDER_CHECKLISTS_PATH = KNOWLEDGE_DATA_DIR / "lender_checklists.json"


def load_finance_faqs(path: Path = DEFAULT_FINANCE_FAQS_PATH) -> list[KnowledgeItem]:
    """Load and validate finance FAQ items from disk."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    items: list[KnowledgeItem] = []
    for entry in raw:
        eff = parse_iso_date(entry["effective_date"])
        reviewed = parse_iso_date(entry["last_reviewed_date"])
        if eff is None or reviewed is None:
            raise ValueError(f"Missing required date fields on FAQ item {entry.get('id')}")
        items.append(
            KnowledgeItem(
                id=entry["id"],
                topic=entry["topic"],
                question=entry["question"],
                answer=entry["answer"],
                keywords=tuple(entry.get("keywords") or ()),
                source=entry["source"],
                owner=entry["owner"],
                institution=entry.get("institution", "CARS24"),
                customer_category=entry.get("customer_category", "all"),
                effective_date=eff,
                expiry_date=parse_iso_date(entry.get("expiry_date")),
                version=entry["version"],
                approval_status=entry["approval_status"],
                last_reviewed_date=reviewed,
                sample_notice=entry.get("sample_notice", ""),
            )
        )
    return items


def load_bank_guides(path: Path = DEFAULT_BANK_GUIDES_PATH) -> list[BankPortalGuide]:
    """Load and validate bank-specific statement & passbook guides from disk."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    guides: list[BankPortalGuide] = []
    for entry in raw:
        eff = parse_iso_date(entry["effective_date"])
        reviewed = parse_iso_date(entry["last_reviewed_date"])
        if eff is None or reviewed is None:
            raise ValueError(f"Missing required date fields on bank guide {entry.get('id')}")
        methods = tuple(
            BankRetrievalMethod(
                channel=m["channel"],
                label=m["label"],
                document_type=m["document_type"],
                official_url=m.get("official_url"),
                steps=tuple(m.get("steps") or ()),
            )
            for m in entry.get("methods") or ()
        )
        guides.append(
            BankPortalGuide(
                id=entry["id"],
                bank_name=entry["bank_name"],
                aliases=tuple(entry.get("aliases") or ()),
                official_domain=entry["official_domain"],
                methods=methods,
                safety_note=entry["safety_note"],
                source=entry["source"],
                owner=entry["owner"],
                effective_date=eff,
                expiry_date=parse_iso_date(entry.get("expiry_date")),
                version=entry["version"],
                approval_status=entry["approval_status"],
                last_reviewed_date=reviewed,
                sample_notice=entry.get("sample_notice", ""),
            )
        )
    return guides


def load_lender_checklists(
    path: Path = DEFAULT_LENDER_CHECKLISTS_PATH,
) -> list[LenderChecklistPolicy]:
    """Load and validate lender/product document checklist policies from disk."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    policies: list[LenderChecklistPolicy] = []
    for entry in raw:
        eff = parse_iso_date(entry["effective_date"])
        reviewed = parse_iso_date(entry["last_reviewed_date"])
        if eff is None or reviewed is None:
            raise ValueError(f"Missing required date fields on policy {entry.get('id')}")
        docs = tuple(
            DocumentSpec(
                doc_id=d["doc_id"],
                name=d["name"],
                category=d["category"],
                purpose=d["purpose"],
                required=bool(d["required"]),
                period_note=d.get("period_note", ""),
                statement_months=d.get("statement_months"),
            )
            for d in entry.get("documents") or ()
        )
        policies.append(
            LenderChecklistPolicy(
                id=entry["id"],
                lender_name=entry["lender_name"],
                aliases=tuple(entry.get("aliases") or ()),
                product_name=entry["product_name"],
                customer_category=entry["customer_category"],
                documents=docs,
                policy_notes=entry.get("policy_notes", ""),
                source=entry["source"],
                owner=entry["owner"],
                effective_date=eff,
                expiry_date=parse_iso_date(entry.get("expiry_date")),
                version=entry["version"],
                approval_status=entry["approval_status"],
                last_reviewed_date=reviewed,
                sample_notice=entry.get("sample_notice", ""),
            )
        )
    return policies
