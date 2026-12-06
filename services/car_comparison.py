"""Neutral car-to-car EMI comparison for confused or undecided customers.

Uses a SAMPLE indicative used-car price catalog (needs CARS24 approval /
live inventory integration) to suggest comparable alternatives to the car the
customer chose, and computes illustrative EMIs side by side with the same
down payment, tenure, and rate so the customer can decide for themselves.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from services.finance_calculator import (
    DEFAULT_DEMO_ANNUAL_RATE_PCT,
    DEFAULT_DEMO_TENURE_MONTHS,
    calculate_emi_from_vehicle,
)

CATALOG_STATUS = "SAMPLE — needs CARS24 approval / live inventory integration"


@dataclass(frozen=True)
class CatalogCar:
    """A sample used-car catalog entry with an indicative price."""

    model: str
    segment: str
    indicative_price_inr: int


_SAMPLE_CATALOG: tuple[CatalogCar, ...] = (
    CatalogCar("Alto", "entry_hatchback", 300_000),
    CatalogCar("Celerio", "entry_hatchback", 380_000),
    CatalogCar("WagonR", "entry_hatchback", 420_000),
    CatalogCar("Tiago", "entry_hatchback", 450_000),
    CatalogCar("i10", "entry_hatchback", 450_000),
    CatalogCar("Polo", "premium_hatchback", 550_000),
    CatalogCar("Swift", "premium_hatchback", 580_000),
    CatalogCar("Altroz", "premium_hatchback", 620_000),
    CatalogCar("i20", "premium_hatchback", 650_000),
    CatalogCar("Baleno", "premium_hatchback", 650_000),
    CatalogCar("Punch", "micro_suv", 650_000),
    CatalogCar("Amaze", "compact_sedan", 600_000),
    CatalogCar("Dzire", "compact_sedan", 620_000),
    CatalogCar("Vento", "sedan", 650_000),
    CatalogCar("Honda City", "sedan", 850_000),
    CatalogCar("Nexon", "compact_suv", 800_000),
    CatalogCar("Venue", "compact_suv", 800_000),
    CatalogCar("XUV300", "compact_suv", 800_000),
    CatalogCar("Brezza", "compact_suv", 850_000),
    CatalogCar("Sonet", "compact_suv", 850_000),
    CatalogCar("Ertiga", "mpv", 850_000),
    CatalogCar("Creta", "midsize_suv", 1_100_000),
    CatalogCar("Seltos", "midsize_suv", 1_150_000),
    CatalogCar("Thar", "offroad_suv", 1_300_000),
    CatalogCar("Scorpio", "large_suv", 1_300_000),
    CatalogCar("Harrier", "large_suv", 1_500_000),
    CatalogCar("Innova", "mpv", 1_500_000),
    CatalogCar("XUV700", "large_suv", 1_700_000),
    CatalogCar("Fortuner", "large_suv", 2_800_000),
)

_BY_NAME = {car.model.lower(): car for car in _SAMPLE_CATALOG}


def get_catalog_car(model: str | None) -> CatalogCar | None:
    """Look up a sample catalog car by model name (case-insensitive)."""
    if not model:
        return None
    return _BY_NAME.get(model.strip().lower())


def extract_car_models(text: str) -> list[str]:
    """Return every catalog car model mentioned in the text, in order of appearance."""
    found: list[tuple[int, str]] = []
    for car in _SAMPLE_CATALOG:
        match = re.search(rf"\b{re.escape(car.model)}\b", text or "", re.IGNORECASE)
        if match:
            found.append((match.start(), car.model))
    return [name for _, name in sorted(found)]


def suggest_alternatives(
    base_model: str,
    base_price_inr: int,
    *,
    count: int = 2,
) -> list[CatalogCar]:
    """Suggest comparable alternatives: closest same-segment car + nearest cheaper option."""
    base = get_catalog_car(base_model)
    base_segment = base.segment if base else None
    others = [c for c in _SAMPLE_CATALOG if c.model.lower() != base_model.lower()]

    picks: list[CatalogCar] = []
    same_segment = sorted(
        (c for c in others if c.segment == base_segment),
        key=lambda c: abs(c.indicative_price_inr - base_price_inr),
    )
    if same_segment:
        picks.append(same_segment[0])

    cheaper = sorted(
        (
            c
            for c in others
            if c.indicative_price_inr < base_price_inr and c not in picks
        ),
        key=lambda c: base_price_inr - c.indicative_price_inr,
    )
    if cheaper:
        picks.append(cheaper[0])

    if len(picks) < count:
        nearest = sorted(
            (c for c in others if c not in picks),
            key=lambda c: abs(c.indicative_price_inr - base_price_inr),
        )
        picks.extend(nearest[: count - len(picks)])

    return picks[:count]


@dataclass(frozen=True)
class CarEMIOption:
    """Illustrative EMI for one car in a comparison."""

    model: str
    price_inr: int
    price_source: str  # "customer_provided" or "sample_catalog"
    down_payment_inr: int
    monthly_emi_inr: int
    total_interest_inr: int
    tenure_months: int
    annual_interest_rate_pct: float


@dataclass(frozen=True)
class CarComparisonResult:
    """Neutral side-by-side car EMI comparison."""

    options: tuple[CarEMIOption, ...]

    def to_neutral_spoken_summary(self) -> str:
        if not self.options:
            return ""
        first = self.options[0]
        years = first.tenure_months / 12
        tenure_label = (
            f"{int(years)} years" if first.tenure_months % 12 == 0 else f"{first.tenure_months} months"
        )
        parts = [
            f"Using the same {first.down_payment_inr:,} rupees down payment over {tenure_label} "
            f"at an illustrative {first.annual_interest_rate_pct:g} percent:"
        ]
        for opt in self.options:
            price_note = "your price" if opt.price_source == "customer_provided" else "indicative price"
            parts.append(
                f"{opt.model} at about {opt.price_inr:,} rupees ({price_note}) comes to an EMI of around "
                f"{opt.monthly_emi_inr:,} rupees per month."
            )
        emis = [o.monthly_emi_inr for o in self.options]
        spread = max(emis) - min(emis)
        if spread > 0:
            parts.append(
                f"The monthly EMI difference across these options is about {spread:,} rupees."
            )
        return " ".join(parts)


def compare_cars(
    cars: list[tuple[str, int, str]],
    *,
    down_payment_inr: float = 0.0,
    annual_interest_rate_pct: float = DEFAULT_DEMO_ANNUAL_RATE_PCT,
    tenure_months: int = DEFAULT_DEMO_TENURE_MONTHS,
) -> CarComparisonResult:
    """Compare illustrative EMIs for ``(model, price_inr, price_source)`` tuples.

    If the down payment is not below a car's price, that car uses zero down
    payment so every option remains a valid loan comparison.
    """
    options: list[CarEMIOption] = []
    for model, price, source in cars:
        dp = float(down_payment_inr) if 0 <= down_payment_inr < price else 0.0
        emi = calculate_emi_from_vehicle(
            vehicle_price_inr=float(price),
            down_payment_inr=dp,
            annual_interest_rate_pct=annual_interest_rate_pct,
            tenure_months=tenure_months,
            is_illustrative=True,
        )
        options.append(
            CarEMIOption(
                model=model,
                price_inr=int(price),
                price_source=source,
                down_payment_inr=int(dp),
                monthly_emi_inr=emi.monthly_emi_inr,
                total_interest_inr=emi.total_interest_inr,
                tenure_months=tenure_months,
                annual_interest_rate_pct=float(annual_interest_rate_pct),
            )
        )
    return CarComparisonResult(options=tuple(options))
