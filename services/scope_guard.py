"""Strict financing-only domain scope classifier (English & Hindi/Hinglish).

Allows all used-car financing, loan concepts, EMI, eligibility, documents,
bank portals, and call-control turns, while catching off-topic queries
(weather, sports, jokes, coding, recipes, politics, general chit-chat, etc.)
before they reach the LLM.
"""

from __future__ import annotations

import re

_UNRELATED_LOAN_RE = re.compile(
    r"\b(?:home\s+loan|personal\s+loan|education\s+loan|gold\s+loan|"
    r"business\s+loan|bike\s+loan|two[\s-]*wheeler\s+loan|credit\s+card\s+apply)\b",
    re.IGNORECASE,
)

_CAR_MENTION_RE = re.compile(
    r"\b(?:car|cars|gaadi|gadi|vehicle|auto|used\s+car|pre[\s-]*owned|cars\s*24)\b",
    re.IGNORECASE,
)

_EXPLICIT_OUT_OF_SCOPE_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Sports, entertainment, pop culture, jokes
    re.compile(
        r"\b(?:cricket|ipl|football|soccer|world\s+cup|match\s+score|who\s+won|"
        r"movie|movies|bollywood|hollywood|netflix|song|songs|music|lyrics|"
        r"tell\s+(?:me\s+)?a\s+joke|joke|jokes|riddle|poem|story|shayari|"
        r"actor|actress|celebrity)\b",
        re.IGNORECASE,
    ),
    # Weather, news, politics, geography, general trivia
    re.compile(
        r"\b(?:weather|temperature|forecast|rain\s+today|mausam|"
        r"prime\s+minister|president|election|politics|news\s+today|"
        r"capital\s+of|who\s+is\s+the\s+(?:pm|president|ceo)|"
        r"history\s+of|science\s+fact)\b",
        re.IGNORECASE,
    ),
    # Food, recipes, travel, fitness, medical, relationships
    re.compile(
        r"\b(?:recipe|cook|cooking|biryani|pizza|restaurant|hotel|flight|train\s+ticket|"
        r"workout|gym|diet|weight\s+loss|doctor|medicine|headache|fever|"
        r"girlfriend|boyfriend|dating|astrology|horoscope)\b",
        re.IGNORECASE,
    ),
    # Coding, homework, general AI tasks, crypto/stocks
    re.compile(
        r"\b(?:python|javascript|java|c\+\+|html|css|sql|write\s+(?:a\s+)?code|"
        r"debug\s+my|homework|essay|translate\s+this|bitcoin|crypto|stock\s+market|"
        r"share\s+price|nifty|sensex|mutual\s+fund|gold\s+price|home\s+loan|"
        r"personal\s+loan|education\s+loan)\b",
        re.IGNORECASE,
    ),
)

_FINANCING_DOMAIN_RE = re.compile(
    r"\b(?:car|cars|gaadi|gadi|vehicle|auto|used\s+car|pre[\s-]*owned|"
    r"cars\s*24|cars\s+twenty\s+four|"
    r"loan|financ(?:e|ing)|emi|kist|down\s+payment|tenure|interest|byaj|"
    r"rate|processing\s+fee|fees?|charges?|prepayment|foreclosure|"
    r"cibil|credit\s+score|hypothecation|rc\s+transfer|stamp\s+duty|"
    r"eligib(?:le|ility)|approv(?:e|al)|co[\s-]*applicant|guarantor|"
    r"budget|price|cost|lakh|lac|crore|thousand|rupees?|inr|rs|"
    r"salaried|self[\s-]*employed|business|income|salary|retired|pension|pensioner|ppo|senior\s+citizen|monthly|saal|mahine|"
    r"document|docs?|checklist|pan|aadhaar|aadhar|kyc|itr|payslip|pay\s*slip|"
    r"salary\s+slip|bank|statement|passbook|upload|download|pdf|portal|link|"
    r"hdfc|icici|sbi|axis|kotak|idfc|indusind|nbfc|lender|"
    r"swift|baleno|creta|nexon|city|i20|wagonr|brezza|fortuner|innova|seltos|venue|punch|dzire|"
    r"ignis|aura|ciaz|verna|slavia|exter|fronx|grand\s+vitara|carens|ertiga|harrier|scorpio|thar|"
    r"suv|sedan|hatchback|mpv|7[\s-]*seater|mileage|automatic|manual|"
    r"hyundai|maruti|suzuki|tata|honda|mahindra|kia|toyota|skoda|volkswagen|mg|renault)\b",
    re.IGNORECASE,
)

_CALL_CONTROL_RE = re.compile(
    r"\b(?:hi|hello|hey|namaste|good\s+(?:morning|afternoon|evening)|"
    r"yes|yeah|yep|no|nope|okay|ok|sure|haan|ji|nahi|theek|bilkul|"
    r"english|hindi|hinglish|repeat|again|pardon|didn'?t\s+catch|"
    r"hold\s+on|wait|pause|busy|call\s+me\s+back|callback|"
    r"human|agent|representative|manager|transfer|help|support|"
    r"thank\s+you|thanks|shukriya|bye|goodbye|done|nothing\s+else|"
    r"detail|details|explain|more|why|skip|prefer\s+not|not\s+sure|don'?t\s+know|"
    r"consent|agree|proceed|decline|revoke|withdraw|status|uploaded)\b",
    re.IGNORECASE,
)

_HAS_NUMBER_RE = re.compile(r"\d")


def is_out_of_scope(
    user_text: str,
    *,
    has_extracted_fields: bool = False,
    has_active_pending_task: bool = False,
) -> bool:
    """Return True when the utterance is clearly outside car-financing scope."""
    text = (user_text or "").strip()
    if not text:
        return False

    # Never block turns where the extractor already captured a car-financing field
    if has_extracted_fields:
        return False

    # Unrelated loan types (home/personal/education/gold loan) without car mention are out of scope
    if _UNRELATED_LOAN_RE.search(text) and not _CAR_MENTION_RE.search(text):
        return True

    # If the utterance explicitly mentions car financing / loan domain terms, keep it in scope
    if _FINANCING_DOMAIN_RE.search(text):
        return False

    # Explicit off-topic topics (sports, weather, jokes, coding, recipes, unrelated loans, etc.)
    if any(pattern.search(text) for pattern in _EXPLICIT_OUT_OF_SCOPE_PATTERNS):
        return True

    # Allow call-control utterances (greetings, confirmations, language choice, pause, human request)
    if _CALL_CONTROL_RE.search(text):
        return False

    # Allow numeric answers when we are waiting for a numeric/profile slot
    if has_active_pending_task and _HAS_NUMBER_RE.search(text):
        return False

    # Catch general-knowledge questions ("who is...", "what is the capital...", "write me...")
    if re.search(
        r"^\s*(?:who\s+is|who\s+was|when\s+was|where\s+is|write\s+(?:me\s+)?a|sing\s+a|play\s+a)\b",
        text,
        re.IGNORECASE,
    ):
        return True

    return False
