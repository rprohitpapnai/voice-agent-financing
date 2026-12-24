"""Deterministic slot extraction and safety-signal detection for customer turns.

Extracts structured customer financing details (vehicle price, down payment,
tenure, employment type, bank name, car model, declines, credential warnings,
and escalation triggers) without requiring an extra LLM call on every turn.
"""

from __future__ import annotations

import re
from typing import Any

from graph.state import CallContext, CustomerContext, make_field
from services.observability import detect_prompt_injection

# Pending-task identifiers mapped to the customer field they aim to collect.
PENDING_TASK_TO_FIELD: dict[str, str] = {
    "collect_vehicle_price": "vehicle_price_inr",
    "collect_down_payment": "down_payment_inr",
    "collect_employment_type": "employment_type",
    "collect_preferred_lender": "preferred_lender",
    "collect_bank_name": "bank_name",
    "collect_tenure": "tenure_months",
    "collect_monthly_income": "monthly_income_inr",
    "collect_car_year": "car_year",
    "collect_city": "city",
    "collect_exchange_car": "has_exchange_car",
    "collect_existing_emis": "existing_emis_inr",
    "collect_co_applicant": "co_applicant",
    "collect_purchase_timeline": "purchase_timeline",
}

_SPOKEN_NUMBER_REPLACEMENTS: tuple[tuple[re.Pattern[str], str], ...] = (
    # Hinglish & fractional lakh phrases first (longest/most specific first)
    (re.compile(r"\b(?:one\s+and\s+(?:a\s+)?half|dedh)\s+(?:lakhs?|lacs?)\b", re.IGNORECASE), "1.5 lakh"),
    (re.compile(r"\b(?:two\s+and\s+(?:a\s+)?half|dhai)\s+(?:lakhs?|lacs?)\b", re.IGNORECASE), "2.5 lakh"),
    (re.compile(r"\bthree\s+and\s+(?:a\s+)?half\s+(?:lakhs?|lacs?)\b", re.IGNORECASE), "3.5 lakh"),
    (re.compile(r"\bfour\s+and\s+(?:a\s+)?half\s+(?:lakhs?|lacs?)\b", re.IGNORECASE), "4.5 lakh"),
    (re.compile(r"\bfive\s+and\s+(?:a\s+)?half\s+(?:lakhs?|lacs?)\b", re.IGNORECASE), "5.5 lakh"),
    (re.compile(r"\b(?:one|ek)\s+(?:lakh|lac)\s+(?:and\s+)?(?:fifty|50)\s+thousand\b", re.IGNORECASE), "1.5 lakh"),
    (re.compile(r"\b(?:two|do)\s+(?:lakhs?|lacs?)\s+(?:and\s+)?(?:fifty|50)\s+thousand\b", re.IGNORECASE), "2.5 lakh"),
    (re.compile(r"\bhalf\s+(?:a\s+)?(?:lakh|lac)\b", re.IGNORECASE), "50 thousand"),
    # Spoken word digits before lakh / thousand / crore
    (re.compile(r"\b(?:one|ek)\b(?=\s+(?:lakhs?|lacs?|crores?|thousands?))", re.IGNORECASE), "1"),
    (re.compile(r"\b(?:two|do)\b(?=\s+(?:lakhs?|lacs?|crores?|thousands?))", re.IGNORECASE), "2"),
    (re.compile(r"\b(?:three|teen)\b(?=\s+(?:lakhs?|lacs?|crores?|thousands?))", re.IGNORECASE), "3"),
    (re.compile(r"\b(?:four|char|chaar)\b(?=\s+(?:lakhs?|lacs?|crores?|thousands?))", re.IGNORECASE), "4"),
    (re.compile(r"\b(?:five|paanch|panch)\b(?=\s+(?:lakhs?|lacs?|crores?|thousands?))", re.IGNORECASE), "5"),
    (re.compile(r"\b(?:six|chhe)\b(?=\s+(?:lakhs?|lacs?|crores?|thousands?))", re.IGNORECASE), "6"),
    (re.compile(r"\b(?:seven|saat)\b(?=\s+(?:lakhs?|lacs?|crores?|thousands?))", re.IGNORECASE), "7"),
    (re.compile(r"\b(?:eight|aath)\b(?=\s+(?:lakhs?|lacs?|crores?|thousands?))", re.IGNORECASE), "8"),
    (re.compile(r"\b(?:nine|nau)\b(?=\s+(?:lakhs?|lacs?|crores?|thousands?))", re.IGNORECASE), "9"),
    (re.compile(r"\b(?:ten|das)\b(?=\s+(?:lakhs?|lacs?|crores?|thousands?))", re.IGNORECASE), "10"),
    (re.compile(r"\b(?:twelve|barah)\b(?=\s+(?:lakhs?|lacs?|crores?|thousands?))", re.IGNORECASE), "12"),
    (re.compile(r"\b(?:fifteen|pandrah)\b(?=\s+(?:lakhs?|lacs?|crores?|thousands?))", re.IGNORECASE), "15"),
    (re.compile(r"\b(?:twenty|bees)\b(?=\s+(?:lakhs?|lacs?|crores?|thousands?))", re.IGNORECASE), "20"),
    (re.compile(r"\b(?:twenty[\s-]*five|pachis)\b(?=\s+(?:lakhs?|lacs?|crores?|thousands?))", re.IGNORECASE), "25"),
    (re.compile(r"\b(?:thirty|tees)\b(?=\s+(?:lakhs?|lacs?|crores?|thousands?))", re.IGNORECASE), "30"),
    (re.compile(r"\b(?:forty|chalis)\b(?=\s+(?:lakhs?|lacs?|crores?|thousands?))", re.IGNORECASE), "40"),
    (re.compile(r"\b(?:fifty|pachas)\b(?=\s+(?:lakhs?|lacs?|crores?|thousands?|hazaar|hazar))", re.IGNORECASE), "50"),
    (re.compile(r"\b(?:sixty|saath)\b(?=\s+(?:lakhs?|lacs?|crores?|thousands?))", re.IGNORECASE), "60"),
    (re.compile(r"\b(?:seventy|sattar)\b(?=\s+(?:lakhs?|lacs?|crores?|thousands?))", re.IGNORECASE), "70"),
    (re.compile(r"\b(?:eighty|assi)\b(?=\s+(?:lakhs?|lacs?|crores?|thousands?))", re.IGNORECASE), "80"),
    (re.compile(r"\b(?:ninety|nabbe)\b(?=\s+(?:lakhs?|lacs?|crores?|thousands?))", re.IGNORECASE), "90"),
    (re.compile(r"\b(?:hazaar|hazar)\b", re.IGNORECASE), "thousand"),
    # Devanagari Hindi numbers & units (Deepgram multi often transcribes Hindi in Devanagari)
    (re.compile(r"डेढ़\s*(?:लाख|लख)"), "1.5 lakh"),
    (re.compile(r"ढाई\s*(?:लाख|लख)"), "2.5 lakh"),
    (re.compile(r"आधा\s*(?:लाख|लख)"), "50 thousand"),
    (re.compile(r"एक(?=\s*(?:लाख|लख|करोड़|हजार|हज़ार))"), "1"),
    (re.compile(r"दो(?=\s*(?:लाख|लख|करोड़|हजार|हज़ार))"), "2"),
    (re.compile(r"तीन(?=\s*(?:लाख|लख|करोड़|हजार|हज़ार))"), "3"),
    (re.compile(r"चार(?=\s*(?:लाख|लख|करोड़|हजार|हज़ार))"), "4"),
    (re.compile(r"पा[ंँ]च(?=\s*(?:लाख|लख|करोड़|हजार|हज़ार))"), "5"),
    (re.compile(r"(?:छह|छे)(?=\s*(?:लाख|लख|करोड़|हजार|हज़ार))"), "6"),
    (re.compile(r"सात(?=\s*(?:लाख|लख|करोड़|हजार|हज़ार))"), "7"),
    (re.compile(r"आठ(?=\s*(?:लाख|लख|करोड़|हजार|हज़ार))"), "8"),
    (re.compile(r"नौ(?=\s*(?:लाख|लख|करोड़|हजार|हज़ार))"), "9"),
    (re.compile(r"दस(?=\s*(?:लाख|लख|करोड़|हजार|हज़ार))"), "10"),
    (re.compile(r"पचास(?=\s*(?:लाख|लख|करोड़|हजार|हज़ार))"), "50"),
    (re.compile(r"(?:लाख|लख)"), " lakh"),
    (re.compile(r"(?:हज़ार|हजार)"), " thousand"),
    (re.compile(r"करोड़"), " crore"),
    (re.compile(r"(?:जीरो|ज़िरो|शून्य|कुछ\s+नहीं)"), "zero down payment"),
)


def normalize_spoken_numbers(text: str) -> str:
    """Convert common spoken English/Hinglish number words into digits for amount extraction."""
    normalized = text
    for pattern, replacement in _SPOKEN_NUMBER_REPLACEMENTS:
        normalized = pattern.sub(replacement, normalized)
    return normalized


_AMOUNT_PATTERN = re.compile(
    r"(?:₹|rs\.?|inr)?\s*"
    r"(\d+(?:,\d+)*(?:\.\d+)?)\s*"
    r"(crores?|cr|lakhs?|lacs?|l\b|thousands?|k\b)?",
    re.IGNORECASE,
)

_TENURE_YEARS_PATTERN = re.compile(
    r"\b(\d{1,2})\s*(?:years?|yrs?|saal)\b",
    re.IGNORECASE,
)
_TENURE_MONTHS_PATTERN = re.compile(
    r"\b(\d{1,3})\s*(?:months?|mahine|mahina)\b",
    re.IGNORECASE,
)

_INTEREST_RATE_PATTERN = re.compile(
    r"(?:\b(?:at|rate(?:\s+of)?|interest(?:\s+rate)?(?:\s+of)?)\s+)?"
    r"(\d{1,2}(?:\.\d{1,2})?)\s*(?:%|percent|per\s*cent)\b",
    re.IGNORECASE,
)

_BANK_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bhdfc\b", re.IGNORECASE), "HDFC Bank"),
    (re.compile(r"\bicici\b", re.IGNORECASE), "ICICI Bank"),
    (re.compile(r"\b(?:sbi|state bank(?: of india)?)\b", re.IGNORECASE), "State Bank of India"),
    (re.compile(r"\baxis\b", re.IGNORECASE), "Axis Bank"),
    (re.compile(r"\bkotak\b", re.IGNORECASE), "Kotak Mahindra Bank"),
    (re.compile(r"\bidfc\b", re.IGNORECASE), "IDFC First Bank"),
    (re.compile(r"\bindusind\b", re.IGNORECASE), "IndusInd Bank"),
    (re.compile(r"\byes bank\b", re.IGNORECASE), "Yes Bank"),
    (re.compile(r"\b(?:pnb|punjab national bank)\b", re.IGNORECASE), "Punjab National Bank"),
    (re.compile(r"\b(?:bob|bank of baroda)\b", re.IGNORECASE), "Bank of Baroda"),
    (re.compile(r"\bcanara\b", re.IGNORECASE), "Canara Bank"),
    (re.compile(r"\bfederal(?: bank)?\b", re.IGNORECASE), "Federal Bank"),
    (re.compile(r"\bunion bank(?: of india)?\b", re.IGNORECASE), "Union Bank of India"),
    (re.compile(r"\b(?:boi|bank of india)\b", re.IGNORECASE), "Bank of India"),
    (re.compile(r"\bindian bank\b", re.IGNORECASE), "Indian Bank"),
    (re.compile(r"\bcentral bank(?: of india)?\b", re.IGNORECASE), "Central Bank of India"),
    (re.compile(r"\brbl(?: bank)?\b", re.IGNORECASE), "RBL Bank"),
]

_CAR_MODELS: list[str] = [
    "Swift",
    "Baleno",
    "Creta",
    "Nexon",
    "Venue",
    "Honda City",
    "i20",
    "i10",
    "Brezza",
    "Dzire",
    "WagonR",
    "Seltos",
    "Innova",
    "Fortuner",
    "XUV700",
    "XUV300",
    "Punch",
    "Tiago",
    "Amaze",
    "Ertiga",
    "Harrier",
    "Scorpio",
    "Thar",
    "Polo",
    "Vento",
    "Altroz",
    "Sonet",
    "Celerio",
    "Alto",
    "Ignis",
    "Aura",
    "Ciaz",
    "Verna",
    "Slavia",
    "Exter",
    "Fronx",
    "Grand Vitara",
    "Carens",
]

_BODY_TYPE_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(?:mpv|muv|7[\s-]*seater|seven[\s-]*seater|three[\s-]*row|3[\s-]*row)\b", re.IGNORECASE), "mpv"),
    (re.compile(r"\b(?:suv|suvs|compact\s+suv|crossover|off[\s-]*road)\b", re.IGNORECASE), "suv"),
    (re.compile(r"\b(?:sedan|sedans|boot\s+car|diggi\s+wali)\b", re.IGNORECASE), "sedan"),
    (re.compile(r"\b(?:hatchback|hatchbacks|small\s+car|chhoti\s+gaadi)\b", re.IGNORECASE), "hatchback"),
]

_CREDENTIAL_PATTERN = re.compile(
    r"\b(?:bank\s+password|net\s*-?\s*banking\s+(?:password|login|credentials)|"
    r"upi\s+pin|atm\s+pin|card\s+pin|debit\s+card\s+pin|credit\s+card\s+pin|"
    r"cvv|otp|one\s+time\s+password|my\s+password\s+is|log\s*in\s+for\s+me)\b",
    re.IGNORECASE,
)

_HUMAN_REQUEST_PATTERN = re.compile(
    r"\b(?:human|real\s+person|live\s+agent|human\s+agent|representative|"
    r"speak\s+to\s+(?:someone|an?\s+agent|a\s+person|a\s+manager)|"
    r"talk\s+to\s+(?:someone|an?\s+agent|a\s+person|a\s+manager)|"
    r"transfer\s+me|customer\s+care|call\s+me\s+back\s+from\s+a\s+person)\b",
    re.IGNORECASE,
)

_DISPUTE_COMPLAINT_PATTERN = re.compile(
    r"\b(?:complaint|complain|dispute|misleading|misled|hidden\s+charges?|"
    r"wrong\s+charges?|overcharged|cheated|unfair\s+rejection)\b",
    re.IGNORECASE,
)

_FRAUD_PATTERN = re.compile(
    r"\b(?:fraud|scam|unauthori[sz]ed|hacked|someone\s+stole|suspicious\s+transaction)\b",
    re.IGNORECASE,
)

_OUT_OF_AUTHORITY_PATTERN = re.compile(
    r"\b(?:approve\s+my\s+loan\s+(?:right\s+)?now|just\s+approve\s+(?:my\s+loan|it)|"
    r"force\s+approve|override\s+(?:the\s+)?(?:lender|rejection|decision)|"
    r"waive\s+(?:my\s+|the\s+)?(?:processing\s+)?fees?|"
    r"(?:change|fix|increase)\s+my\s+(?:cibil|credit\s+score))\b",
    re.IGNORECASE,
)

_CALLBACK_PATTERN = re.compile(
    r"\b(?:call\s+me\s+back|call\s+back\s+later|schedule\s+(?:a\s+)?callback|"
    r"i'?m\s+busy(?:\s+right\s+now)?|busy\s+right\s+now|driving\s+right\s+now|"
    r"call\s+me\s+(?:later|tomorrow|in\s+the\s+evening|after))\b",
    re.IGNORECASE,
)

_CALLBACK_TIME_PATTERN = re.compile(
    r"\b((?:tomorrow|today|later|this\s+evening|tonight|in\s+\d+\s+(?:minutes?|hours?))"
    r"(?:\s+(?:at|around|after)\s+\d{1,2}(?::\d{2})?\s*(?:am|pm)?)?|"
    r"(?:at|around|after)\s+\d{1,2}(?::\d{2})?\s*(?:am|pm))\b",
    re.IGNORECASE,
)

_PAUSE_PATTERN = re.compile(
    r"\b(?:hold\s+on(?:\s+a\s+(?:sec|second|minute|moment))?|"
    r"wait\s+a\s+(?:sec|second|minute|moment)|"
    r"pause\s+(?:for\s+a\s+(?:minute|moment)|the\s+call)|"
    r"give\s+me\s+a\s+(?:sec|second|minute|moment))\b",
    re.IGNORECASE,
)

_DECLINE_PATTERN = re.compile(
    r"\b(?:prefer\s+not\s+to|don'?t\s+want\s+to\s+(?:share|say|tell)|"
    r"rather\s+not\s+(?:share|say)|skip\s+(?:this|that)|not\s+comfortable\s+sharing|"
    r"keep\s+it\s+private)\b",
    re.IGNORECASE,
)

_UNCERTAIN_PATTERN = re.compile(
    r"\b(?:i\s+don'?t\s+know|don'?t\s+know\s+yet|not\s+sure|unsure|"
    r"haven'?t\s+decided|no\s+idea|not\s+decided)\b",
    re.IGNORECASE,
)

_ASK_WHY_PATTERN = re.compile(
    r"\b(?:why\s+do\s+you\s+need|why\s+are\s+you\s+asking|why\s+is\s+that\s+needed|"
    r"what\s+do\s+you\s+need\s+that\s+for|why\s+do\s+i\s+need\s+to\s+(?:share|tell|give))\b",
    re.IGNORECASE,
)

_REPEAT_REQUEST_PATTERN = re.compile(
    r"\b(?:can\s+you\s+repeat|please\s+repeat|repeat\s+that|say\s+that\s+again|"
    r"come\s+again|didn'?t\s+catch\s+that|pardon\s+me)\b",
    re.IGNORECASE,
)

_LENDER_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(r"\b(?:partner\s+bank\s+a|bank\s+a|lender\s+a|standard\s+bank)\b", re.IGNORECASE),
        "Partner Bank A",
    ),
    (
        re.compile(r"\b(?:partner\s+nbfc\s+b|nbfc\s+b|lender\s+b|express\s+nbfc)\b", re.IGNORECASE),
        "Partner NBFC B",
    ),
    (
        re.compile(
            r"\b(?:hdfc\s+used\s+car|hdfc\s+(?:car\s+)?loan|hdfc\s+finance|lender\s+hdfc|"
            r"(?:loan|financing)\s+(?:from|with)\s+hdfc)\b",
            re.IGNORECASE,
        ),
        "HDFC Used Car Loan",
    ),
]

_ZERO_DOWN_PAYMENT_PATTERN = re.compile(
    r"\b(?:no\s+down\s+payment|zero\s+down\s+payment|0\s+down\s+payment|"
    r"nothing\s+upfront|no\s+upfront)\b",
    re.IGNORECASE,
)


def _to_inr(num_str: str, unit: str | None) -> int | None:
    try:
        value = float(num_str.replace(",", ""))
    except ValueError:
        return None
    if value <= 0:
        return None

    unit_norm = (unit or "").lower()
    if unit_norm.startswith("cr"):
        return int(round(value * 10_000_000))
    if unit_norm.startswith("l"):
        return int(round(value * 100_000))
    if unit_norm in ("k", "thousand", "thousands"):
        return int(round(value * 1_000))
    # Plain numeric values (no unit) between ₹10,000 and ₹5 crore are plausible INR amounts;
    # 10+ digit numbers (phone, Aadhaar, bank account numbers) must never be parsed as currency.
    if 10_000 <= value <= 50_000_000:
        return int(round(value))
    return None


_ROLE_KEYWORD_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "down_payment_inr",
        re.compile(
            r"\b(?:down\s*payment|upfront|pay\s+now|initial\s+payment|put\s+down)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "target_monthly_emi_inr",
        re.compile(
            r"\b(?:monthly\s+emi|emi\s+budget|emi\s+of|target\s+emi|can\s+pay|pay\s+per\s+month|"
            r"afford\s+(?:an?\s+)?(?:emi|monthly)|har\s+mahine|mahine\s+ka\s+emi|"
            r"de\s+sakta|de\s+sakti|kist)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "monthly_income_inr",
        re.compile(
            r"\b(?:salary|income|earn|per\s+month|monthly|take\s+home|ctc)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "vehicle_price_inr",
        re.compile(
            r"\b(?:car|cars|vehicle|gaadi|gadi|worth|price|budget|cost|suvs?|hatchbacks?|sedans?|mpvs?|under|within)\b",
            re.IGNORECASE,
        ),
    ),
]


def _closest_amount_role(text: str, start: int, end: int) -> str | None:
    """Classify an amount by finding the nearest role keyword within a local clause."""
    best_role: str | None = None
    best_distance = 40  # max character distance to associate a keyword with an amount

    for role, pattern in _ROLE_KEYWORD_PATTERNS:
        for kw_match in pattern.finditer(text):
            if kw_match.end() <= start:
                dist = start - kw_match.end()
            elif kw_match.start() >= end:
                dist = kw_match.start() - end
            else:
                dist = 0

            # Avoid crossing sentence boundaries or another numeric amount
            between = (
                text[kw_match.end() : start]
                if kw_match.end() <= start
                else text[end : kw_match.start()]
            )
            if any(sep in between for sep in (".", "?", "!")) or re.search(r"\d", between):
                continue

            if dist < best_distance:
                best_distance = dist
                best_role = role

    return best_role


def _extract_amounts(
    text: str,
    pending_task: str | None,
    *,
    known_vehicle_price_inr: int | None = None,
) -> dict[str, int]:
    """Extract vehicle price, down payment, and monthly income amounts in INR."""
    results: dict[str, int] = {}
    norm_text = normalize_spoken_numbers(text)

    if _ZERO_DOWN_PAYMENT_PATTERN.search(norm_text) or (
        pending_task == "collect_down_payment"
        and re.search(
            r"\b(?:zero|0|none|nothing|nil|nahi|kuch\s+nahi|no)\b",
            norm_text,
            re.IGNORECASE,
        )
    ):
        results["down_payment_inr"] = 0

    for match in _AMOUNT_PATTERN.finditer(norm_text):
        amount = _to_inr(match.group(1), match.group(2))
        if amount is None:
            continue

        role = _closest_amount_role(norm_text, match.start(), match.end())
        if pending_task == "collect_existing_emis" and role == "monthly_income_inr":
            # Never overwrite monthly_income_inr when customer is answering existing EMIs (e.g. "10k per month")
            continue
        if role is not None:
            results[role] = amount
        elif pending_task == "collect_down_payment" and "down_payment_inr" not in results:
            results["down_payment_inr"] = amount
        elif pending_task == "collect_vehicle_price" and "vehicle_price_inr" not in results:
            results["vehicle_price_inr"] = amount
        elif (
            "vehicle_price_inr" not in results
            and amount >= 100_000
            and any(re.search(rf"\b{re.escape(m)}\b", text, re.IGNORECASE) for m in _CAR_MODELS)
        ):
            results["vehicle_price_inr"] = amount

    # Handle percentage down payment (e.g., "20 percent") when vehicle price is known
    if (
        pending_task == "collect_down_payment"
        and "down_payment_inr" not in results
        and known_vehicle_price_inr
    ):
        pct_match = re.search(r"\b(\d{1,2})\s*(?:%|percent|per\s*cent)\b", norm_text, re.IGNORECASE)
        if pct_match:
            pct = int(pct_match.group(1))
            if 5 <= pct <= 90:
                results["down_payment_inr"] = int(round(known_vehicle_price_inr * pct / 100.0))

    return results


def extract_comparison_tenures(text: str) -> list[int]:
    """Extract multiple distinct tenures (in months) when customer compares options (e.g. '3 vs 5 years')."""
    tenures: list[int] = []
    for m in _TENURE_YEARS_PATTERN.finditer(text):
        yrs = int(m.group(1))
        if 1 <= yrs <= 10 and (yrs * 12) not in tenures:
            tenures.append(yrs * 12)
    for m in _TENURE_MONTHS_PATTERN.finditer(text):
        mos = int(m.group(1))
        if 6 <= mos <= 120 and mos not in tenures:
            tenures.append(mos)
    # Also catch shorthand like "3 vs 5 years" or "3 and 5 years" or "3 aur 5 saal"
    pair_match = re.search(
        r"\b(\d{1,2})\s*(?:vs\.?|versus|and|or|aur|ya)\s*(\d{1,2})\s*(?:years?|yrs?|saal)\b",
        text,
        re.IGNORECASE,
    )
    if pair_match:
        for grp in (pair_match.group(1), pair_match.group(2)):
            yrs = int(grp)
            if 1 <= yrs <= 10 and (yrs * 12) not in tenures:
                tenures.append(yrs * 12)
    return sorted(tenures)


def detect_escalation(text: str) -> str | None:
    """Return an escalation reason if an immediate human-handoff trigger fires."""
    if _FRAUD_PATTERN.search(text):
        return "suspected_fraud_or_unauthorised_access"
    if _DISPUTE_COMPLAINT_PATTERN.search(text):
        return "customer_dispute_or_complaint"
    if _OUT_OF_AUTHORITY_PATTERN.search(text):
        return "out_of_authority_action"
    if _HUMAN_REQUEST_PATTERN.search(text):
        return "explicit_human_request"
    return None


def detect_callback_request(text: str) -> tuple[bool, str | None]:
    """Detect whether the customer is busy and wants a callback, plus optional time."""
    if not _CALLBACK_PATTERN.search(text):
        return False, None
    time_match = _CALLBACK_TIME_PATTERN.search(text)
    return True, (time_match.group(1).strip() if time_match else None)


def detect_credential_mention(text: str) -> bool:
    """Return True if the customer mentions passwords, PINs, CVVs, or OTPs."""
    return bool(_CREDENTIAL_PATTERN.search(text))


def extract_turn_updates(
    text: str,
    customer: CustomerContext,
    call: CallContext,
) -> tuple[CustomerContext, CallContext, list[str]]:
    """Extract structured facts & safety signals from the latest user message.

    Returns updated copies of ``(customer, call, extracted_field_names)``.
    """
    updated_customer: CustomerContext = dict(customer)  # type: ignore[assignment]
    updated_call: CallContext = dict(call)  # type: ignore[assignment]
    extracted: list[str] = []

    pending_task = updated_call.get("pending_task")
    lower = text.lower()

    # 1. Safety, prompt-injection, callback, pause & escalation flags
    updated_call["credential_warning_triggered"] = detect_credential_mention(text)
    updated_call["prompt_injection_detected"] = detect_prompt_injection(text)
    updated_call["session_paused"] = bool(_PAUSE_PATTERN.search(text))

    cb_requested, cb_pref = detect_callback_request(text)
    updated_call["callback_requested"] = cb_requested
    if cb_pref:
        updated_call["callback_preference"] = cb_pref

    escalation_reason = detect_escalation(text)
    if escalation_reason:
        updated_call["human_handoff_requested"] = True
        updated_call["escalation_reason"] = escalation_reason
    else:
        updated_call["human_handoff_requested"] = False
        updated_call["escalation_reason"] = None

    # 2. Amounts (skip amount extraction on credential/injection turns so OTPs/PINs
    # are never misclassified as down payment or vehicle price)
    if not updated_call["credential_warning_triggered"] and not updated_call["prompt_injection_detected"]:
        existing_price = None
        if "vehicle_price_inr" in updated_customer and isinstance(
            updated_customer["vehicle_price_inr"], dict
        ):
            existing_price = updated_customer["vehicle_price_inr"].get("value")
        amounts = _extract_amounts(
            text,
            pending_task,
            known_vehicle_price_inr=existing_price,
        )
        for field_name, value in amounts.items():
            updated_customer[field_name] = make_field(value, source="user_provided", verified=False)  # type: ignore[literal-required]
            extracted.append(field_name)

    # 3. Tenure
    year_match = _TENURE_YEARS_PATTERN.search(text)
    month_match = _TENURE_MONTHS_PATTERN.search(text)
    if year_match:
        years = int(year_match.group(1))
        if 1 <= years <= 10:
            updated_customer["tenure_months"] = make_field(
                years * 12, source="user_provided", verified=False
            )
            extracted.append("tenure_months")
    elif month_match:
        months = int(month_match.group(1))
        if 6 <= months <= 120:
            updated_customer["tenure_months"] = make_field(
                months, source="user_provided", verified=False
            )
            extracted.append("tenure_months")

    # 3b. Quoted interest rate (e.g. "10%", "11.5 percent")
    rate_match = _INTEREST_RATE_PATTERN.search(text)
    if rate_match:
        try:
            rate_val = float(rate_match.group(1))
        except ValueError:
            rate_val = -1.0
        if 0.0 <= rate_val <= 36.0:
            updated_customer["quoted_interest_rate_pct"] = make_field(
                rate_val, source="user_provided", verified=False
            )
            extracted.append("quoted_interest_rate_pct")

    # 4. Employment type (English + Hinglish + Retired/Pensioner)
    if re.search(
        r"\b(?:retired|retiree|pensioner|pension|senior\s+citizen|sevanivritt|"
        r"retire\s+ho\s+(?:gaya|gayi|chuka|chuki)|retired\s+(?:from|officer|employee|govt|government))\b|रिटायर्ड|पेंशन",
        lower,
    ):
        updated_customer["employment_type"] = make_field(
            "retired", source="user_provided", verified=False
        )
        extracted.append("employment_type")
    elif re.search(
        r"\b(?:self[\s-]*employed|own\s+business|business\s+owner|run\s+a\s+business|"
        r"freelanc(?:er|ing)|proprietor|entrepreneur|vyapar|dukaan|apna\s+business)\b",
        lower,
    ):
        updated_customer["employment_type"] = make_field(
            "self_employed", source="user_provided", verified=False
        )
        extracted.append("employment_type")
    elif re.search(
        r"\b(?:salaried|salaried\s+employee|do\s+a\s+job|have\s+a\s+job|work\s+(?:at|in|for)|"
        r"monthly\s+salary|payroll|naukri)\b",
        lower,
    ):
        updated_customer["employment_type"] = make_field(
            "salaried", source="user_provided", verified=False
        )
        extracted.append("employment_type")

    # 5. Bank name
    for pattern, canonical_name in _BANK_PATTERNS:
        if pattern.search(text):
            updated_customer["bank_name"] = make_field(
                canonical_name, source="user_provided", verified=False
            )
            extracted.append("bank_name")
            break

    # 5b. Preferred lender extraction
    lender_matched = False
    for pattern, canonical_lender in _LENDER_PATTERNS:
        if pattern.search(text):
            updated_customer["preferred_lender"] = make_field(
                canonical_lender, source="user_provided", verified=False
            )
            extracted.append("preferred_lender")
            lender_matched = True
            break

    # If the agent explicitly asked for preferred lender, accept bare "HDFC"
    if (
        not lender_matched
        and pending_task == "collect_preferred_lender"
        and re.search(r"\bhdfc\b", text, re.IGNORECASE)
    ):
        updated_customer["preferred_lender"] = make_field(
            "HDFC Used Car Loan", source="user_provided", verified=False
        )
        extracted.append("preferred_lender")

    # 6. Car model & preferred body type (SUV / Sedan / Hatchback / MPV)
    for model in _CAR_MODELS:
        if re.search(rf"\b{re.escape(model)}\b", text, re.IGNORECASE):
            updated_customer["car_model"] = make_field(
                model, source="user_provided", verified=False
            )
            extracted.append("car_model")
            break

    for body_pat, body_val in _BODY_TYPE_PATTERNS:
        if body_pat.search(text):
            updated_customer["preferred_body_type"] = make_field(
                body_val, source="user_provided", verified=False
            )
            extracted.append("preferred_body_type")
            break

    # 6b. Complete-outlook fields: car year, city, exchange car, existing EMIs, co-applicant
    year_model_match = re.search(r"\b(20(?:0[8-9]|1[0-9]|2[0-6]))\b", text)
    if year_model_match and (
        pending_task == "collect_car_year"
        or re.search(r"\b(?:model|year|manufactured|make|old|car|gaadi)\b", text, re.IGNORECASE)
    ):
        updated_customer["car_year"] = make_field(
            int(year_model_match.group(1)), source="user_provided", verified=False
        )
        extracted.append("car_year")

    _MAJOR_CITIES = (
        "Delhi", "New Delhi", "NCR", "Gurgaon", "Gurugram", "Noida", "Faridabad", "Ghaziabad",
        "Mumbai", "Navi Mumbai", "Thane", "Pune", "Bengaluru", "Bangalore", "Hyderabad",
        "Chennai", "Kolkata", "Ahmedabad", "Surat", "Jaipur", "Lucknow", "Chandigarh",
        "Indore", "Bhopal", "Nagpur", "Kochi", "Coimbatore", "Patna", "Vadodara", "Ludhiana",
    )
    for city_name in _MAJOR_CITIES:
        if re.search(rf"\b{re.escape(city_name)}\b", text, re.IGNORECASE):
            normalized_city = "Bengaluru" if city_name.lower() == "bangalore" else (
                "Gurugram" if city_name.lower() == "gurgaon" else city_name
            )
            updated_customer["city"] = make_field(
                normalized_city, source="user_provided", verified=False
            )
            extracted.append("city")
            break

    if pending_task == "collect_exchange_car" or re.search(
        r"\b(?:exchange|trade[\s-]*in|sell\s+(?:my\s+)?old\s+car|purani\s+gaadi)\b",
        text,
        re.IGNORECASE,
    ):
        if re.search(r"\b(?:no|nope|nahi|don'?t\s+have|no\s+old\s+car|none)\b", text, re.IGNORECASE):
            updated_customer["has_exchange_car"] = make_field(False, source="user_provided", verified=False)
            extracted.append("has_exchange_car")
        elif re.search(
            r"\b(?:yes|yeah|yep|haan|ji|have\s+(?:a|an|one)|exchange|trade[\s-]*in|sell\s+my\s+old|purani\s+gaadi)\b",
            text,
            re.IGNORECASE,
        ):
            updated_customer["has_exchange_car"] = make_field(True, source="user_provided", verified=False)
            extracted.append("has_exchange_car")

    if pending_task == "collect_existing_emis" or re.search(
        r"\b(?:other\s+(?:loans?|emis?)|existing\s+(?:loans?|emis?)|running\s+(?:loans?|emis?)|"
        r"koi\s+(?:aur|dusra)\s+loan|no\s+other\s+(?:loan|emi))\b",
        text,
        re.IGNORECASE,
    ):
        if re.search(r"\b(?:no|none|zero|nil|nahi|koi\s+nahi|no\s+other|nothing)\b", text, re.IGNORECASE):
            updated_customer["existing_emis_inr"] = make_field(0, source="user_provided", verified=False)
            extracted.append("existing_emis_inr")
        else:
            norm_emi_text = normalize_spoken_numbers(text)
            for m_emi in _AMOUNT_PATTERN.finditer(norm_emi_text):
                amt = _to_inr(m_emi.group(1), m_emi.group(2))
                if amt is not None and 1_000 <= amt <= 500_000:
                    updated_customer["existing_emis_inr"] = make_field(
                        amt, source="user_provided", verified=False
                    )
                    extracted.append("existing_emis_inr")
                    break

    if pending_task == "collect_co_applicant" or re.search(
        r"\b(?:co[\s-]*applicant|joint\s+loan|applying\s+solo|solo\s+applicant|"
        r"with\s+my\s+(?:wife|husband|spouse|father|mother|parents?|son|daughter|child|brother|sister)|"
        r"(?:bete|beti|patni|pati)\s+ke\s+saath)\b",
        text,
        re.IGNORECASE,
    ):
        if re.search(
            r"\b(?:co[\s-]*applicant|joint|"
            r"with\s+my\s+(?:wife|husband|spouse|father|mother|parents?|son|daughter|child|brother|sister)|"
            r"(?:bete|beti|patni|pati)\s+ke\s+saath|yes|haan)\b",
            text,
            re.IGNORECASE,
        ) and not re.search(r"\b(?:no\s+co[\s-]*applicant|solo|alone|myself|akele)\b", text, re.IGNORECASE):
            updated_customer["co_applicant"] = make_field("co_applicant", source="user_provided", verified=False)
            extracted.append("co_applicant")
        elif re.search(r"\b(?:solo|alone|myself|single|akele|no|nahi)\b", text, re.IGNORECASE):
            updated_customer["co_applicant"] = make_field("solo", source="user_provided", verified=False)
            extracted.append("co_applicant")

    if pending_task == "collect_monthly_income" and "monthly_income_inr" not in updated_customer:
        norm_inc = normalize_spoken_numbers(text)
        for m_inc in _AMOUNT_PATTERN.finditer(norm_inc):
            amt = _to_inr(m_inc.group(1), m_inc.group(2))
            if amt is not None and 5_000 <= amt <= 5_000_000:
                updated_customer["monthly_income_inr"] = make_field(
                    amt, source="user_provided", verified=False
                )
                extracted.append("monthly_income_inr")
                break

    if pending_task == "collect_purchase_timeline" or re.search(
        r"\b(?:this\s+week|this\s+month|next\s+month|just\s+exploring|immediately|right\s+away|"
        r"few\s+months|is\s+mahine|is\s+hafte|abhi\s+dekh\s+raha)\b",
        text,
        re.IGNORECASE,
    ):
        if re.search(r"\b(?:immediately|today|tomorrow|this\s+week|urgent|asap|right\s+away|is\s+hafte)\b", text, re.IGNORECASE):
            updated_customer["purchase_timeline"] = make_field("This week / urgent", source="user_provided", verified=False)
            extracted.append("purchase_timeline")
        elif re.search(r"\b(?:this\s+month|few\s+weeks|2\s+weeks|is\s+mahine)\b", text, re.IGNORECASE):
            updated_customer["purchase_timeline"] = make_field("This month", source="user_provided", verified=False)
            extracted.append("purchase_timeline")
        elif re.search(r"\b(?:next\s+month|2\s+months|3\s+months|few\s+months|later)\b", text, re.IGNORECASE):
            updated_customer["purchase_timeline"] = make_field("Within 1-3 months", source="user_provided", verified=False)
            extracted.append("purchase_timeline")
        elif re.search(r"\b(?:just\s+exploring|exploring|looking\s+around|not\s+decided|abhi\s+dekh)\b", text, re.IGNORECASE):
            updated_customer["purchase_timeline"] = make_field("Just exploring", source="user_provided", verified=False)
            extracted.append("purchase_timeline")

    # 7. Conversation repair & pending-task completion / refusal / uncertainty
    declined: list[str] = list(updated_call.get("declined_fields") or [])
    uncertain: list[str] = list(updated_call.get("uncertain_fields") or [])
    updated_call["repair_event"] = "none"
    updated_call["repair_target_task"] = None

    if pending_task and pending_task in PENDING_TASK_TO_FIELD:
        pending_field = PENDING_TASK_TO_FIELD[pending_task]
        if pending_field in extracted:
            updated_call["pending_task"] = None
            updated_call["interrupted_from_stage"] = None
            updated_call["clarification_attempts"] = 0
        elif _REPEAT_REQUEST_PATTERN.search(text):
            updated_call["repair_event"] = "repeat_request"
            updated_call["repair_target_task"] = pending_task
        elif _ASK_WHY_PATTERN.search(text):
            updated_call["repair_event"] = "ask_why"
            updated_call["repair_target_task"] = pending_task
        elif _DECLINE_PATTERN.search(text):
            if pending_field not in declined:
                declined.append(pending_field)
            updated_call["declined_fields"] = declined
            updated_call["pending_task"] = None
            updated_call["interrupted_from_stage"] = None
            updated_call["clarification_attempts"] = 0
            updated_call["repair_event"] = "decline"
            updated_call["repair_target_task"] = pending_task
        elif _UNCERTAIN_PATTERN.search(text):
            if pending_field not in uncertain:
                uncertain.append(pending_field)
            updated_call["uncertain_fields"] = uncertain
            updated_call["pending_task"] = None
            updated_call["interrupted_from_stage"] = None
            updated_call["clarification_attempts"] = 0
            updated_call["repair_event"] = "uncertain"
            updated_call["repair_target_task"] = pending_task
    else:
        if _REPEAT_REQUEST_PATTERN.search(text):
            updated_call["repair_event"] = "repeat_request"
        elif _ASK_WHY_PATTERN.search(text):
            updated_call["repair_event"] = "ask_why"

    return updated_customer, updated_call, extracted


def next_missing_qualification_field(
    customer: CustomerContext,
    call: CallContext,
) -> tuple[str, str] | None:
    """Select the single most relevant missing Stage-1 field to ask next.

    Stays strictly aligned with ``QuestionEngine`` (3 Stage-1 questions, skips
    both ``declined_fields`` and ``uncertain_fields``, and never asks bank_name
    during Stage 1).
    """
    skipped = set(call.get("declined_fields") or []) | set(
        call.get("uncertain_fields") or []
    )

    ordered_checks: list[tuple[str, str, str]] = [
        (
            "vehicle_price_inr",
            "collect_vehicle_price",
            "Ask which car or approximate price range they are considering.",
        ),
        (
            "down_payment_inr",
            "collect_down_payment",
            "Ask roughly how much upfront down payment they are planning (like 1 lakh, 2 lakh, or zero).",
        ),
        (
            "employment_type",
            "collect_employment_type",
            "Ask whether they are salaried, self-employed, or retired receiving a pension so you can share the right documents.",
        ),
    ]

    for field_name, task_id, hint in ordered_checks:
        if field_name not in customer and field_name not in skipped:
            return task_id, hint

    return None


def pending_task_resume_hint(pending_task: str | None) -> str | None:
    """Return a concise natural-language reminder to resume any paused Stage 1 or Stage 2 task."""
    hints: dict[str, str] = {
        "collect_vehicle_price": "ask which car or approximate price range they are looking at",
        "collect_down_payment": "ask what approximate down payment they are planning",
        "collect_employment_type": "ask whether they are salaried, self-employed, or retired",
        "collect_bank_name": "ask which bank they use for their main account",
        "collect_tenure": "ask what loan tenure they have in mind",
        "collect_car_year": "ask which manufacturing year model of the car they are looking at",
        "collect_city": "ask which city they are based in",
        "collect_exchange_car": "ask if they have an old car to sell or exchange",
        "collect_monthly_income": "ask optionally about their approximate monthly income or pension",
        "collect_existing_emis": "ask optionally if they have any other running monthly EMIs",
        "collect_co_applicant": "ask whether they plan to apply solo or with a family co-applicant",
        "collect_purchase_timeline": "ask roughly when they plan to buy",
    }
    return hints.get(pending_task or "")
