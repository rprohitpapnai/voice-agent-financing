"""Bank-specific statement & passbook retrieval guidance service (Phase 3+).

Provides narrow, approved-only lookup of official channels (mobile app,
e-passbook, net banking, branch passbook) for a customer's bank. Never invents
menu paths for unsupported banks.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

from knowledge.ingestion import DEFAULT_BANK_GUIDES_PATH, load_bank_guides
from knowledge.metadata import BankPortalGuide


class BankPortalGuidanceService:
    """Lookup service for approved bank statement and passbook retrieval guides."""

    def __init__(
        self,
        guides: list[BankPortalGuide] | None = None,
        *,
        data_path: Path = DEFAULT_BANK_GUIDES_PATH,
    ):
        self._guides = guides if guides is not None else load_bank_guides(data_path)

    def supported_banks(self, *, as_of: date | None = None) -> list[str]:
        """Return canonical names of all currently approved banks."""
        return [
            g.bank_name for g in self._guides if g.is_currently_applicable(as_of=as_of)
        ]

    def get_bank_guide(
        self,
        bank_name: str,
        *,
        as_of: date | None = None,
    ) -> BankPortalGuide | None:
        """Return the approved, currently applicable guide for a bank, or None."""
        if not bank_name or not bank_name.strip():
            return None
        for guide in self._guides:
            if not guide.is_currently_applicable(as_of=as_of):
                continue
            if guide.matches_bank(bank_name):
                return guide
        return None

    def format_guidance_for_prompt(
        self,
        bank_name: str,
        *,
        prefer_passbook: bool = False,
        as_of: date | None = None,
    ) -> str:
        """Format verified bank options cleanly for grounding the LLM response."""
        guide = self.get_bank_guide(bank_name, as_of=as_of)
        if guide is None:
            return (
                f"No verified bank-specific portal steps are loaded yet for '{bank_name}'. "
                "Do NOT invent app menu paths. Tell the customer they can get their bank "
                "statement PDF or passbook directly via their bank's official mobile app, "
                "official net-banking website, or home branch, and offer a human representative "
                "if they want live help."
            )

        methods = list(guide.methods)
        if prefer_passbook:
            methods.sort(
                key=lambda m: 0 if "passbook" in m.document_type else 1
            )

        lines = [
            f"Approved bank guidance for {guide.bank_name} (official domain: {guide.official_domain}, version {guide.version}):",
            "Available official ways to get the bank statement PDF or passbook:",
        ]
        for idx, method in enumerate(methods, start=1):
            step_text = " ".join(method.steps)
            lines.append(f"{idx}. {method.label} ({method.document_type}): {step_text}")
        lines.append(f"Safety requirement: {guide.safety_note}")
        lines.append(
            "Remind the customer to select the date range requested by the lender, "
            "save as PDF (or keep passbook pages clear and readable), and upload only "
            "through the approved secure upload link."
        )
        return "\n".join(lines)
