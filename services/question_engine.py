"""Configurable dynamic question engine for Phase 4 (Blueprint Section 9).

Replaces hardcoded linear questionnaires with declarative FieldRules supporting
stage targeting, customer-category filtering, field dependencies, approved
'why needed' explanations, max clarification attempts, and graceful decline handling.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from graph.state import CallContext, CustomerContext, get_field_value

RepairEvent = Literal[
    "none",
    "ask_why",
    "uncertain",
    "decline",
    "repeat_request",
    "clarification_limit_reached",
]


@dataclass(frozen=True)
class FieldRule:
    """Declarative rule governing when and how to ask for a customer field."""

    field_name: str
    task_id: str
    description: str
    required: bool
    stages: tuple[str, ...]
    customer_categories: tuple[str, ...] = ("all",)
    depends_on: tuple[str, ...] = ()
    question_hint: str = ""
    why_needed: str = ""
    clarification_hint: str = ""
    max_clarification_attempts: int = 2
    sensitive: bool = False
    impact_if_declined: str = ""


DEFAULT_FIELD_RULES: tuple[FieldRule, ...] = (
    FieldRule(
        field_name="vehicle_price_inr",
        task_id="collect_vehicle_price",
        description="Approximate price or car model the customer is considering",
        required=True,
        stages=("qualification", "finance_explanation"),
        question_hint="Ask which car or approximate price range they are considering.",
        why_needed=(
            "Knowing the approximate car price helps estimate a realistic loan amount "
            "and illustrative monthly EMI."
        ),
        clarification_hint=(
            "Politely ask for just a rough budget in lakhs, for example 6 lakh or 8 lakh."
        ),
        max_clarification_attempts=2,
        sensitive=False,
        impact_if_declined=(
            "Without a price range, I can still explain financing concepts and document "
            "requirements, though I won't be able to calculate an illustrative EMI."
        ),
    ),
    FieldRule(
        field_name="down_payment_inr",
        task_id="collect_down_payment",
        description="Approximate upfront down payment planned",
        required=True,
        stages=("qualification", "finance_explanation"),
        depends_on=("vehicle_price_inr",),
        question_hint=(
            "Ask roughly how much upfront down payment they are planning — give gentle examples "
            "like 1 lakh, 2 lakh, or zero for now, and reassure them a rough guess is completely fine."
        ),
        why_needed=(
            "Your down payment determines the approximate loan amount you would need "
            "to borrow, which directly affects your illustrative EMI."
        ),
        clarification_hint=(
            "Reassure them an exact number isn't needed—even a rough idea like 1 lakh "
            "or zero down payment is fine."
        ),
        max_clarification_attempts=2,
        sensitive=False,
        impact_if_declined=(
            "That's completely fine. We can continue without a down payment figure and "
            "focus on general financing or document preparation."
        ),
    ),
    FieldRule(
        field_name="employment_type",
        task_id="collect_employment_type",
        description="Whether the customer is salaried, self-employed, or retired/pensioner",
        required=True,
        stages=("qualification", "documents"),
        question_hint=(
            "Ask warmly whether they are salaried, running their own business, or retired receiving a pension "
            "so you can share the right document checklist."
        ),
        why_needed=(
            "Income proof depends on your profile — for example salary slips, Income Tax Returns, "
            "or pension documents for retired applicants."
        ),
        clarification_hint=(
            "Ask simply whether their main income comes from a salaried job, their own business, "
            "or a retirement pension."
        ),
        max_clarification_attempts=2,
        sensitive=False,
        impact_if_declined=(
            "No problem—I can still share the general document categories, though exact "
            "income proof requirements depend on whether an applicant is salaried, self-employed, or retired."
        ),
    ),
    FieldRule(
        field_name="preferred_lender",
        task_id="collect_preferred_lender",
        description="Preferred financing lender or loan partner",
        required=False,
        stages=(),  # Disabled: Cars Twenty Four finances directly; never ask dummy Partner A/B names
        depends_on=("employment_type",),
        question_hint=(
            "Ask if they have a specific lender in mind—such as Partner Bank A, "
            "Partner NBFC B, or HDFC—so you can pull that lender's exact document checklist."
        ),
        why_needed=(
            "Different lenders have different document lists and bank statement periods, "
            "so knowing your lender lets me give you an accurate checklist."
        ),
        clarification_hint=(
            "Let them know if they haven't picked a lender yet, we can walk through "
            "a sample partner checklist to help them prepare."
        ),
        max_clarification_attempts=2,
        sensitive=False,
        impact_if_declined=(
            "No worries if you haven't chosen a lender yet—I can explain the common "
            "document categories and show how requirements differ across lenders."
        ),
    ),
    FieldRule(
        field_name="bank_name",
        task_id="collect_bank_name",
        description="Customer's primary bank for statement or passbook guidance",
        required=False,
        stages=("documents",),  # Only ask during documents stage, never during Stage 1 brief
        question_hint=(
            "Ask which bank they primarily use so you can guide them through getting "
            "their bank statement or passbook (or offer a human executive call if they prefer)."
        ),
        why_needed=(
            "Each bank has its own official mobile app and net-banking menu, so knowing "
            "your bank lets me give you the right steps to download your statement or passbook."
        ),
        clarification_hint=(
            "Ask for just the name of the bank where their main account is held, "
            "for example HDFC, ICICI, SBI, or Axis."
        ),
        max_clarification_attempts=2,
        sensitive=False,
        impact_if_declined=(
            "That's totally fine—I can still give you general steps that work across "
            "most official bank apps and websites."
        ),
    ),
    # === Stage 2: Opt-in Complete Financing Outlook ("Trust Ladder": Easy -> Value -> Sensitive) ===
    FieldRule(
        field_name="car_year",
        task_id="collect_car_year",
        description="Manufacturing year of the used car",
        required=True,
        stages=("complete_outlook",),
        question_hint="Ask which manufacturing year model of the car they are looking at, for example 2019 or 2021.",
        why_needed=(
            "Used-car loan tenure depends on the car's age, because lenders usually cap car age plus loan tenure around 10 to 12 years."
        ),
        clarification_hint="Ask for just the approximate model year of the car, like 2020 or 2022.",
        max_clarification_attempts=2,
        sensitive=False,
        impact_if_declined="No problem, we'll keep the standard tenure estimate for now.",
    ),
    FieldRule(
        field_name="city",
        task_id="collect_city",
        description="Customer's city for RTO and serviceability",
        required=True,
        stages=("complete_outlook",),
        question_hint="Ask which city they are based in so we can check serviceability and local RC transfer.",
        why_needed="Loan serviceability, RTO hypothecation, and local specialist support depend on your city.",
        clarification_hint="Just the city name, such as Delhi, Mumbai, Pune, or Bengaluru, is enough.",
        max_clarification_attempts=2,
        sensitive=False,
        impact_if_declined="That's fine, we can still give you the general financing outlook.",
    ),
    FieldRule(
        field_name="has_exchange_car",
        task_id="collect_exchange_car",
        description="Whether the customer has an old car to exchange or sell",
        required=True,
        stages=("complete_outlook",),
        question_hint="Ask if they have an existing old car they plan to sell or exchange with Cars Twenty Four to boost their down payment.",
        why_needed="Exchanging an old car with Cars Twenty Four can increase your down payment and lower your monthly EMI.",
        clarification_hint="Ask simply yes or no: do they have an old car they'd like to exchange?",
        max_clarification_attempts=2,
        sensitive=False,
        impact_if_declined="No problem, we'll base the outlook on your planned cash down payment.",
    ),
    FieldRule(
        field_name="purchase_timeline",
        task_id="collect_purchase_timeline",
        description="When the customer plans to buy the car",
        required=False,
        stages=(),  # Captured passively if mentioned; kept out of spoken Stage 2 loop to avoid survey fatigue
        question_hint="Ask gently when they are planning to buy — for example this week, this month, or just exploring for now.",
        why_needed="Knowing your timeline helps us decide whether to share upload steps right away or simply give you a summary to review at your own pace.",
        clarification_hint="Ask simply if they plan to buy soon (this week or this month) or are just exploring.",
        max_clarification_attempts=2,
        sensitive=False,
        impact_if_declined="No problem at all, take your time.",
    ),
    FieldRule(
        field_name="monthly_income_inr",
        task_id="collect_monthly_income",
        description="Approximate monthly income or pension (sensitive, consent-first)",
        required=False,
        stages=("complete_outlook",),
        depends_on=("employment_type",),
        question_hint=(
            "First reassure them this is completely optional and we never ask for OTP or password, "
            "then ask roughly what their monthly income or pension range is so you can check EMI comfort."
        ),
        why_needed=(
            "Comparing your EMI against monthly income or pension helps show a comfortable budget fit. "
            "Sharing it is completely optional."
        ),
        clarification_hint="Let them know even a rough range is fine, or they can skip this step.",
        max_clarification_attempts=1,
        sensitive=True,
        impact_if_declined=(
            "You do not need to share your income right now; we can continue with "
            "financing education and document preparation."
        ),
    ),
    FieldRule(
        field_name="existing_emis_inr",
        task_id="collect_existing_emis",
        description="Any other running monthly loan EMIs",
        required=True,
        stages=("complete_outlook",),
        question_hint="Ask optionally if they currently pay any other monthly loan EMIs, and roughly how much per month (or none).",
        why_needed="Other running EMIs affect how much monthly budget remains comfortably available for a car loan.",
        clarification_hint="Ask simply if they have any other running EMIs right now, or if it's zero.",
        max_clarification_attempts=2,
        sensitive=True,
        impact_if_declined="No problem at all — we'll skip existing EMIs in the outlook.",
    ),
    FieldRule(
        field_name="co_applicant",
        task_id="collect_co_applicant",
        description="Whether applying solo or with a co-applicant",
        required=True,
        stages=("complete_outlook",),
        question_hint=(
            "Ask whether they plan to apply solo or jointly with an earning family member "
            "(such as a spouse, son, or daughter) as a co-applicant to help with tenure or eligibility."
        ),
        why_needed="Adding an earning family co-applicant can strengthen eligibility and unlock longer loan tenure.",
        clarification_hint="Ask simply: will you be applying on your own, or jointly with a family member?",
        max_clarification_attempts=2,
        sensitive=False,
        impact_if_declined="No problem, we'll note it as a standard individual outlook for now.",
    ),
)


class QuestionEngine:
    """Evaluates FieldRules against CustomerContext and CallContext to choose next actions."""

    def __init__(self, rules: tuple[FieldRule, ...] = DEFAULT_FIELD_RULES):
        self._rules = rules
        self._by_task = {r.task_id: r for r in rules}
        self._by_field = {r.field_name: r for r in rules}

    @property
    def rules(self) -> tuple[FieldRule, ...]:
        """Return configured field rules."""
        return self._rules

    def get_rule_by_task(self, task_id: str | None) -> FieldRule | None:
        """Look up a FieldRule by its pending task identifier."""
        return self._by_task.get(task_id or "")

    def get_rule_by_field(self, field_name: str) -> FieldRule | None:
        """Look up a FieldRule by its CustomerContext field name."""
        return self._by_field.get(field_name)

    def select_next_rule(
        self,
        customer: CustomerContext,
        call: CallContext,
        *,
        stage: str,
    ) -> FieldRule | None:
        """Select the highest-priority missing, eligible FieldRule for the given stage."""
        declined = set(call.get("declined_fields") or [])
        uncertain = set(call.get("uncertain_fields") or [])
        employment = get_field_value(customer, "employment_type")

        for rule in self._rules:
            if stage not in rule.stages:
                continue
            if rule.field_name in customer:
                continue
            if rule.field_name in declined or rule.field_name in uncertain:
                continue
            if (
                "all" not in rule.customer_categories
                and (employment is None or employment not in rule.customer_categories)
            ):
                continue
            # Check dependencies: every dependency must be present OR already handled
            deps_ok = all(
                (dep in customer or dep in declined or dep in uncertain)
                for dep in rule.depends_on
            )
            if not deps_ok:
                continue
            return rule

        return None

    def build_repair_directive(
        self,
        *,
        repair_event: RepairEvent,
        rule: FieldRule | None,
        last_question: str | None = None,
    ) -> str | None:
        """Return an approved, polite repair instruction for the active conversation event."""
        if repair_event == "none":
            return None

        if repair_event == "repeat_request":
            if last_question:
                return (
                    "The customer asked you to repeat yourself. Calmly and warmly rephrase "
                    f"your previous point without sounding frustrated: '{last_question}'."
                )
            return (
                "The customer asked you to repeat yourself. Calmly rephrase your previous "
                "guidance in one or two short sentences."
            )

        if repair_event == "ask_why":
            if rule is not None:
                consent_note = (
                    " Reassure them this detail is optional and only collected with their consent."
                    if rule.sensitive
                    else ""
                )
                return (
                    f"The customer asked why this information is needed. Explain clearly: "
                    f"{rule.why_needed}{consent_note} Then gently re-ask without pressuring them."
                )
            return (
                "Explain clearly why the information helps give accurate financing or "
                "document guidance, and reassure them they can skip it if they prefer."
            )

        if repair_event == "decline":
            if rule is not None:
                return (
                    f"The customer declined to share '{rule.field_name}'. Respect their choice "
                    f"immediately without pressure, and briefly mention: {rule.impact_if_declined}"
                )
            return (
                "The customer declined to answer. Respect their choice without pressure and "
                "explain how we can continue."
            )

        if repair_event == "uncertain":
            if rule is not None:
                return (
                    f"The customer is unsure about '{rule.field_name}'. Reassure them that's "
                    f"completely fine, {rule.impact_if_declined} Move smoothly to the next helpful step."
                )
            return (
                "The customer said they are not sure. Reassure them that's completely fine "
                "and suggest a simple next step."
            )

        if repair_event == "clarification_limit_reached":
            return (
                "You have already tried clarifying this detail a couple of times. "
                "Do NOT keep repeating the same question. Politely offer to either move on "
                "with general guidance or connect them with a CARS24 human representative."
            )

        return None
