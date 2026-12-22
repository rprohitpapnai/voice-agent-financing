"""CARS24 Used-Car Inventory Adapter (Sample Catalog -> Production Inventory API).

Provides deterministic budget + body-type car discovery over 38 popular Indian
used cars. In production, swap the JSON loader inside ``InventoryService`` for
CARS24's live Inventory Search API without modifying LangGraph nodes.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

BodyType = Literal["hatchback", "sedan", "suv", "mpv"]

INVENTORY_STATUS = "SAMPLE — replace with live CARS24 Inventory API in production"
DEFAULT_INVENTORY_PATH = (
    Path(__file__).resolve().parent.parent / "knowledge" / "data" / "sample_inventory.json"
)


@dataclass(frozen=True)
class InventoryCar:
    """One indicative used-car listing in the CARS24 sample inventory."""

    id: str
    brand: str
    model: str
    variant: str
    year: int
    body_type: BodyType
    fuel: str
    transmission: str
    kms_driven: int
    mileage_kmpl: float
    seats: int
    indicative_price_inr: int
    highlight: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_short_spoken_label(self) -> str:
        lakh = self.indicative_price_inr / 100_000
        return (
            f"{self.year} {self.model} ({self.body_type.upper() if self.body_type in ('suv', 'mpv') else self.body_type}, "
            f"{self.fuel} {self.transmission}, around {lakh:g} lakh rupees)"
        )


class InventoryService:
    """Adapter for querying used cars by budget, body type, or model name."""

    def __init__(self, path: Path = DEFAULT_INVENTORY_PATH) -> None:
        raw = json.loads(path.read_text(encoding="utf-8"))
        self._cars: tuple[InventoryCar, ...] = tuple(InventoryCar(**item) for item in raw)
        self._by_model: dict[str, InventoryCar] = {c.model.lower(): c for c in self._cars}

    @property
    def cars(self) -> tuple[InventoryCar, ...]:
        return self._cars

    def get_by_model(self, model: str | None) -> InventoryCar | None:
        if not model:
            return None
        return self._by_model.get(model.strip().lower())

    def extract_models(self, text: str) -> list[str]:
        """Return every known inventory car model mentioned in text, in order."""
        found: list[tuple[int, str]] = []
        for car in self._cars:
            match = re.search(rf"\b{re.escape(car.model)}\b", text or "", re.IGNORECASE)
            if match:
                found.append((match.start(), car.model))
        return [name for _, name in sorted(found)]

    def search_by_budget(
        self,
        *,
        budget_inr: int,
        body_type: str | None = None,
        exclude_model: str | None = None,
        limit: int = 3,
    ) -> list[InventoryCar]:
        """Return up to ``limit`` cars best matching the customer's budget & body type."""
        pool = list(self._cars)
        if exclude_model:
            pool = [c for c in pool if c.model.lower() != exclude_model.lower()]

        body_norm = (body_type or "").strip().lower()
        if body_norm in ("hatchback", "sedan", "suv", "mpv"):
            filtered = [c for c in pool if c.body_type == body_norm]
            if filtered:
                pool = filtered

        if not pool:
            return []

        low = int(budget_inr * 0.72)
        high = int(budget_inr * 1.12)
        in_band = [c for c in pool if low <= c.indicative_price_inr <= high]

        if len(in_band) >= limit:
            ranked = sorted(
                in_band,
                key=lambda c: (
                    c.indicative_price_inr > budget_inr,  # prefer at-or-below budget first
                    abs(c.indicative_price_inr - budget_inr),
                ),
            )
            return ranked[:limit]

        # Otherwise combine in-band matches with closest cars by price
        remaining = [c for c in pool if c not in in_band]
        remaining.sort(key=lambda c: abs(c.indicative_price_inr - budget_inr))
        combined = sorted(in_band, key=lambda c: abs(c.indicative_price_inr - budget_inr)) + remaining
        return combined[:limit]


_DEFAULT_INVENTORY: InventoryService | None = None


def get_inventory_service() -> InventoryService:
    """Return a cached singleton InventoryService instance."""
    global _DEFAULT_INVENTORY
    if _DEFAULT_INVENTORY is None:
        _DEFAULT_INVENTORY = InventoryService()
    return _DEFAULT_INVENTORY
