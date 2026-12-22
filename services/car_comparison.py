"""Neutral car-to-car EMI & spec comparison backed by the CARS24 InventoryService.

Uses the 38-car SAMPLE used-car inventory catalog (replace with CARS24's live
Inventory API in production) to suggest cars by budget/body-type and compute
strictly neutral side-by-side EMI + spec comparisons.
"""

from __future__ import annotations

from dataclasses import dataclass

from integrations.inventory_service import (
    INVENTORY_STATUS,
    InventoryCar,
    get_inventory_service,
)
from services.finance_calculator import (
    DEFAULT_DEMO_ANNUAL_RATE_PCT,
    DEFAULT_DEMO_TENURE_MONTHS,
    calculate_emi_from_vehicle,
)

CATALOG_STATUS = INVENTORY_STATUS


@dataclass(frozen=True)
class CatalogCar:
    """Backwards-compatible view of a catalog car entry."""

    model: str
    segment: str
    indicative_price_inr: int


def get_catalog_car(model: str | None) -> CatalogCar | None:
    """Look up a sample catalog car by model name (case-insensitive)."""
    car = get_inventory_service().get_by_model(model)
    if car is None:
        return None
    return CatalogCar(
        model=car.model,
        segment=car.body_type,
        indicative_price_inr=car.indicative_price_inr,
    )


def get_inventory_car(model: str | None) -> InventoryCar | None:
    """Return the full rich InventoryCar record for a model name."""
    return get_inventory_service().get_by_model(model)


def extract_car_models(text: str) -> list[str]:
    """Return every catalog car model mentioned in the text, in order of appearance."""
    return get_inventory_service().extract_models(text)


def suggest_cars_for_budget(
    *,
    budget_inr: int,
    body_type: str | None = None,
    exclude_model: str | None = None,
    limit: int = 3,
) -> list[InventoryCar]:
    """Return up to ``limit`` sample CARS24 cars matching budget and optional body type."""
    return get_inventory_service().search_by_budget(
        budget_inr=budget_inr,
        body_type=body_type,
        exclude_model=exclude_model,
        limit=limit,
    )


def suggest_alternatives(
    base_model: str,
    base_price_inr: int,
    *,
    body_type: str | None = None,
    count: int = 2,
) -> list[CatalogCar]:
    """Suggest comparable alternatives: same body-type car + nearest cheaper option."""
    inv = get_inventory_service()
    base = inv.get_by_model(base_model)
    target_body = body_type or (base.body_type if base else None)
    others = [c for c in inv.cars if c.model.lower() != base_model.lower()]

    picks: list[InventoryCar] = []
    if target_body:
        same_body = sorted(
            (c for c in others if c.body_type == target_body),
            key=lambda c: abs(c.indicative_price_inr - base_price_inr),
        )
        if same_body:
            picks.append(same_body[0])

    cheaper = sorted(
        (c for c in others if c.indicative_price_inr < base_price_inr and c not in picks),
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

    return [
        CatalogCar(model=c.model, segment=c.body_type, indicative_price_inr=c.indicative_price_inr)
        for c in picks[:count]
    ]


@dataclass(frozen=True)
class CarEMIOption:
    """Illustrative EMI plus practical specs for one car in a comparison."""

    model: str
    price_inr: int
    price_source: str  # "customer_provided" or "sample_catalog"
    down_payment_inr: int
    monthly_emi_inr: int
    total_interest_inr: int
    tenure_months: int
    annual_interest_rate_pct: float
    year: int | None = None
    body_type: str | None = None
    fuel: str | None = None
    transmission: str | None = None
    mileage_kmpl: float | None = None
    seats: int | None = None
    highlight: str | None = None


@dataclass(frozen=True)
class CarComparisonResult:
    """Neutral side-by-side car EMI and spec comparison."""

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
            spec_bits: list[str] = []
            if opt.year:
                spec_bits.append(str(opt.year))
            if opt.body_type:
                spec_bits.append(opt.body_type.upper() if opt.body_type in ("suv", "mpv") else opt.body_type)
            if opt.fuel and opt.transmission:
                spec_bits.append(f"{opt.fuel} {opt.transmission}")
            if opt.mileage_kmpl:
                spec_bits.append(f"~{opt.mileage_kmpl:g} km/l")
            spec_str = f" ({', '.join(spec_bits)})" if spec_bits else ""
            hl = f" — known for {opt.highlight}" if opt.highlight else ""
            parts.append(
                f"{opt.model}{spec_str} at about {opt.price_inr:,} rupees ({price_note}) comes to an "
                f"illustrative EMI of around {opt.monthly_emi_inr:,} rupees per month{hl}."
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
    """Compare illustrative EMIs and key specs for ``(model, price_inr, price_source)`` tuples."""
    inv = get_inventory_service()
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
        inv_car = inv.get_by_model(model)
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
                year=inv_car.year if inv_car else None,
                body_type=inv_car.body_type if inv_car else None,
                fuel=inv_car.fuel if inv_car else None,
                transmission=inv_car.transmission if inv_car else None,
                mileage_kmpl=inv_car.mileage_kmpl if inv_car else None,
                seats=inv_car.seats if inv_car else None,
                highlight=inv_car.highlight if inv_car else None,
            )
        )
    return CarComparisonResult(options=tuple(options))


def format_budget_suggestions_for_prompt(
    cars: list[InventoryCar],
    *,
    down_payment_inr: float = 0.0,
    annual_interest_rate_pct: float = DEFAULT_DEMO_ANNUAL_RATE_PCT,
    tenure_months: int = DEFAULT_DEMO_TENURE_MONTHS,
) -> str:
    """Build a concise prompt block listing budget-matching sample CARS24 cars with EMIs."""
    if not cars:
        return ""
    lines = ["=== SAMPLE CARS TWENTY FOUR OPTIONS IN THIS BUDGET (INDICATIVE) ==="]
    for idx, car in enumerate(cars, start=1):
        dp = float(down_payment_inr) if 0 <= down_payment_inr < car.indicative_price_inr else 0.0
        emi = calculate_emi_from_vehicle(
            vehicle_price_inr=float(car.indicative_price_inr),
            down_payment_inr=dp,
            annual_interest_rate_pct=annual_interest_rate_pct,
            tenure_months=tenure_months,
            is_illustrative=True,
        )
        lines.append(
            f"{idx}. {car.to_short_spoken_label()} — illustrative EMI ~{emi.monthly_emi_inr:,} rupees/month "
            f"(~{car.mileage_kmpl:g} km/l; {car.highlight})."
        )
    lines.append(
        "Share these 2 to 3 indicative options concisely and ask if they would like to compare any of them "
        "side by side (never push a single car; note actual prices depend on exact car condition and year)."
    )
    return "\n".join(lines)
