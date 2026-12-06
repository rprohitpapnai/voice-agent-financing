"""Deterministic reducing-balance EMI calculator for car financing (Phase 3).

All financial arithmetic lives in deterministic, independently tested Python code
rather than inside the LLM (Blueprint Section 5.1 & Section 10).
"""

from __future__ import annotations

from dataclasses import dataclass

DEFAULT_DEMO_ANNUAL_RATE_PCT = 10.0
DEFAULT_DEMO_TENURE_MONTHS = 60
MIN_TENURE_MONTHS = 6
MAX_TENURE_MONTHS = 120
MAX_ANNUAL_RATE_PCT = 36.0


@dataclass(frozen=True)
class EMICalculationResult:
    """Structured output of a deterministic EMI calculation."""

    principal_inr: int
    annual_interest_rate_pct: float
    tenure_months: int
    monthly_emi_inr: int
    total_payable_inr: int
    total_interest_inr: int
    is_illustrative: bool = True
    rate_source: str = "demo_illustrative_default"
    vehicle_price_inr: int | None = None
    down_payment_inr: int | None = None

    def to_spoken_summary(self) -> str:
        """Format the result as a concise, voice-friendly summary."""
        years = self.tenure_months / 12
        tenure_label = (
            f"{int(years)} years"
            if self.tenure_months % 12 == 0
            else f"{self.tenure_months} months"
        )
        qualifier = "illustrative " if self.is_illustrative else ""
        rate_str = f"{self.annual_interest_rate_pct:g} percent"
        return (
            f"For a loan amount of {self.principal_inr:,} rupees over {tenure_label} "
            f"at an {qualifier}interest rate of {rate_str} per year, "
            f"the {qualifier}monthly EMI would be around {self.monthly_emi_inr:,} rupees, "
            f"with total interest of about {self.total_interest_inr:,} rupees and "
            f"total repayment of about {self.total_payable_inr:,} rupees. "
            "Please note this is an illustrative estimate and not a final lender offer."
        )


def calculate_emi(
    *,
    principal_inr: float,
    annual_interest_rate_pct: float = DEFAULT_DEMO_ANNUAL_RATE_PCT,
    tenure_months: int = DEFAULT_DEMO_TENURE_MONTHS,
    is_illustrative: bool = True,
    rate_source: str = "demo_illustrative_default",
    vehicle_price_inr: int | None = None,
    down_payment_inr: int | None = None,
) -> EMICalculationResult:
    """Compute reducing-balance EMI with strict input validation and 0% handling.

    Formula (Blueprint Section 10)::

        EMI = P * r * (1 + r)^n / ((1 + r)^n - 1)

    Where ``P`` is principal, ``r = (annual_interest_rate_pct / 100) / 12`` is
    the monthly interest rate, and ``n = tenure_months`` is the number of
    monthly instalments. For ``annual_interest_rate_pct == 0``, ``EMI = P / n``.

    Raises:
        ValueError: If any input is out of valid financial bounds.
    """
    if principal_inr <= 0:
        raise ValueError("Principal loan amount must be greater than zero.")
    if annual_interest_rate_pct < 0 or annual_interest_rate_pct > MAX_ANNUAL_RATE_PCT:
        raise ValueError(
            f"Annual interest rate must be between 0% and {MAX_ANNUAL_RATE_PCT}%."
        )
    if not isinstance(tenure_months, int) or isinstance(tenure_months, bool):
        raise ValueError("Tenure must be an integer number of months.")
    if tenure_months < MIN_TENURE_MONTHS or tenure_months > MAX_TENURE_MONTHS:
        raise ValueError(
            f"Tenure must be between {MIN_TENURE_MONTHS} and {MAX_TENURE_MONTHS} months."
        )

    principal = int(round(principal_inr))

    if annual_interest_rate_pct == 0:
        exact_emi = principal / tenure_months
    else:
        monthly_rate = (annual_interest_rate_pct / 100.0) / 12.0
        growth = (1.0 + monthly_rate) ** tenure_months
        exact_emi = principal * monthly_rate * growth / (growth - 1.0)

    monthly_emi = int(round(exact_emi))
    total_payable = int(round(exact_emi * tenure_months))
    total_interest = max(0, total_payable - principal)

    return EMICalculationResult(
        principal_inr=principal,
        annual_interest_rate_pct=float(annual_interest_rate_pct),
        tenure_months=tenure_months,
        monthly_emi_inr=monthly_emi,
        total_payable_inr=total_payable,
        total_interest_inr=total_interest,
        is_illustrative=is_illustrative,
        rate_source=rate_source,
        vehicle_price_inr=vehicle_price_inr,
        down_payment_inr=down_payment_inr,
    )


def calculate_emi_from_vehicle(
    *,
    vehicle_price_inr: float,
    down_payment_inr: float = 0.0,
    annual_interest_rate_pct: float = DEFAULT_DEMO_ANNUAL_RATE_PCT,
    tenure_months: int = DEFAULT_DEMO_TENURE_MONTHS,
    is_illustrative: bool = True,
    rate_source: str = "demo_illustrative_default",
) -> EMICalculationResult:
    """Validate vehicle price and down payment, then calculate reducing-balance EMI."""
    if vehicle_price_inr <= 0:
        raise ValueError("Vehicle price must be greater than zero.")
    if down_payment_inr < 0:
        raise ValueError("Down payment cannot be negative.")
    if down_payment_inr >= vehicle_price_inr:
        raise ValueError(
            "Down payment must be less than the vehicle price to require a loan."
        )

    principal = vehicle_price_inr - down_payment_inr
    return calculate_emi(
        principal_inr=principal,
        annual_interest_rate_pct=annual_interest_rate_pct,
        tenure_months=tenure_months,
        is_illustrative=is_illustrative,
        rate_source=rate_source,
        vehicle_price_inr=int(round(vehicle_price_inr)),
        down_payment_inr=int(round(down_payment_inr)),
    )


@dataclass(frozen=True)
class ReverseEMIResult:
    """Structured output of a deterministic reverse-EMI affordability calculation."""

    target_monthly_emi_inr: int
    annual_interest_rate_pct: float
    tenure_months: int
    max_loan_amount_inr: int
    down_payment_inr: int
    indicative_car_budget_inr: int
    total_payable_inr: int
    total_interest_inr: int
    is_illustrative: bool = True

    def to_spoken_summary(self) -> str:
        """Format the affordable budget as a concise, voice-friendly summary."""
        years = self.tenure_months / 12
        tenure_label = (
            f"{int(years)} years"
            if self.tenure_months % 12 == 0
            else f"{self.tenure_months} months"
        )
        rate_str = f"{self.annual_interest_rate_pct:g} percent"
        if self.down_payment_inr > 0:
            return (
                f"With a monthly EMI of {self.target_monthly_emi_inr:,} rupees over {tenure_label} "
                f"at an illustrative {rate_str} per year, you could look at a loan of around "
                f"{self.max_loan_amount_inr:,} rupees, which with your {self.down_payment_inr:,} rupees "
                f"down payment gives an illustrative car budget of around {self.indicative_car_budget_inr:,} rupees."
            )
        return (
            f"With a monthly EMI of {self.target_monthly_emi_inr:,} rupees over {tenure_label} "
            f"at an illustrative {rate_str} per year, that works out to an illustrative loan and "
            f"car budget of around {self.indicative_car_budget_inr:,} rupees before any down payment."
        )


def calculate_affordable_budget(
    *,
    target_monthly_emi_inr: float,
    down_payment_inr: float = 0.0,
    annual_interest_rate_pct: float = DEFAULT_DEMO_ANNUAL_RATE_PCT,
    tenure_months: int = DEFAULT_DEMO_TENURE_MONTHS,
    is_illustrative: bool = True,
) -> ReverseEMIResult:
    """Compute the illustrative loan amount and car budget from a target monthly EMI."""
    if target_monthly_emi_inr <= 0:
        raise ValueError("Target monthly EMI must be greater than zero.")
    if down_payment_inr < 0:
        raise ValueError("Down payment cannot be negative.")
    if annual_interest_rate_pct < 0 or annual_interest_rate_pct > MAX_ANNUAL_RATE_PCT:
        raise ValueError(
            f"Annual interest rate must be between 0% and {MAX_ANNUAL_RATE_PCT}%."
        )
    if not isinstance(tenure_months, int) or isinstance(tenure_months, bool):
        raise ValueError("Tenure must be an integer number of months.")
    if tenure_months < MIN_TENURE_MONTHS or tenure_months > MAX_TENURE_MONTHS:
        raise ValueError(
            f"Tenure must be between {MIN_TENURE_MONTHS} and {MAX_TENURE_MONTHS} months."
        )

    emi = float(target_monthly_emi_inr)
    if annual_interest_rate_pct == 0:
        exact_loan = emi * tenure_months
    else:
        monthly_rate = (annual_interest_rate_pct / 100.0) / 12.0
        growth = (1.0 + monthly_rate) ** tenure_months
        exact_loan = emi * (growth - 1.0) / (monthly_rate * growth)

    max_loan = int(round(exact_loan))
    dp_int = int(round(down_payment_inr))
    car_budget = max_loan + dp_int
    total_payable = int(round(emi * tenure_months))
    total_interest = max(0, total_payable - max_loan)

    return ReverseEMIResult(
        target_monthly_emi_inr=int(round(emi)),
        annual_interest_rate_pct=float(annual_interest_rate_pct),
        tenure_months=tenure_months,
        max_loan_amount_inr=max_loan,
        down_payment_inr=dp_int,
        indicative_car_budget_inr=car_budget,
        total_payable_inr=total_payable,
        total_interest_inr=total_interest,
        is_illustrative=is_illustrative,
    )


@dataclass(frozen=True)
class EMIComparisonResult:
    """Neutral side-by-side comparison of multiple illustrative EMI options."""

    options: tuple[EMICalculationResult, ...]
    comparison_dimension: str  # "tenure" or "down_payment"

    def to_neutral_spoken_summary(self) -> str:
        """Render a strictly neutral tradeoff summary without pushing any option."""
        parts: list[str] = []
        for opt in self.options:
            years = opt.tenure_months / 12
            tenure_label = (
                f"{int(years)} years"
                if opt.tenure_months % 12 == 0
                else f"{opt.tenure_months} months"
            )
            if self.comparison_dimension == "down_payment" and opt.down_payment_inr is not None:
                parts.append(
                    f"With a {opt.down_payment_inr:,} rupees down payment over {tenure_label}, "
                    f"the illustrative EMI is around {opt.monthly_emi_inr:,} rupees per month "
                    f"(total interest about {opt.total_interest_inr:,} rupees)."
                )
            else:
                parts.append(
                    f"Over {tenure_label}, the illustrative EMI is around {opt.monthly_emi_inr:,} "
                    f"rupees per month (total interest about {opt.total_interest_inr:,} rupees)."
                )

        if len(self.options) >= 2 and self.comparison_dimension == "tenure":
            shorter, longer = self.options[0], self.options[-1]
            monthly_diff = abs(shorter.monthly_emi_inr - longer.monthly_emi_inr)
            interest_diff = abs(longer.total_interest_inr - shorter.total_interest_inr)
            parts.append(
                f"The shorter tenure saves around {interest_diff:,} rupees in total interest, "
                f"while the longer tenure keeps your monthly EMI lower by about {monthly_diff:,} rupees."
            )
        return " ".join(parts)


def compare_emi_by_tenures(
    *,
    vehicle_price_inr: float,
    down_payment_inr: float = 0.0,
    tenures_months: tuple[int, ...] = (36, 60),
    annual_interest_rate_pct: float = DEFAULT_DEMO_ANNUAL_RATE_PCT,
    rate_source: str = "demo_illustrative_default",
) -> EMIComparisonResult:
    """Compare illustrative EMIs across two or more tenures in ascending order."""
    unique_sorted = tuple(sorted(set(tenures_months)))
    if len(unique_sorted) < 2:
        raise ValueError("Provide at least two distinct tenures to compare.")
    options = tuple(
        calculate_emi_from_vehicle(
            vehicle_price_inr=vehicle_price_inr,
            down_payment_inr=down_payment_inr,
            annual_interest_rate_pct=annual_interest_rate_pct,
            tenure_months=months,
            is_illustrative=True,
            rate_source=rate_source,
        )
        for months in unique_sorted
    )
    return EMIComparisonResult(options=options, comparison_dimension="tenure")
