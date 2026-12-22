"""Tests for neutral car-to-car EMI comparison for confused customers."""

from __future__ import annotations

import unittest

from graph.workflow import VoiceWorkflow
from services.car_comparison import (
    compare_cars,
    extract_car_models,
    suggest_alternatives,
)


class _CapGen:
    def __init__(self) -> None:
        self.directives: list[str] = []

    async def agenerate(self, *, system_instruction: str, state, node_instruction: str) -> str:
        self.directives.append(node_instruction)
        return "Here is a neutral side-by-side comparison."


class TestCarComparisonService(unittest.TestCase):
    def test_extracts_models_and_suggests_alternatives(self) -> None:
        self.assertEqual(extract_car_models("Swift ya Creta, confused hoon"), ["Swift", "Creta"])
        alts = suggest_alternatives("Swift", 600_000, count=2)
        self.assertEqual(len(alts), 2)
        self.assertNotIn("Swift", [a.model for a in alts])
        # First alternative is from the same premium hatchback segment
        self.assertIn(alts[0].model, {"Baleno", "i20", "Altroz", "Polo"})

    def test_compare_cars_is_neutral_and_uses_same_terms(self) -> None:
        result = compare_cars(
            [("Swift", 600_000, "customer_provided"), ("Creta", 1_100_000, "sample_catalog")],
            down_payment_inr=150_000,
            annual_interest_rate_pct=10.0,
            tenure_months=60,
        )
        self.assertEqual(len(result.options), 2)
        self.assertLess(result.options[0].monthly_emi_inr, result.options[1].monthly_emi_inr)
        summary = result.to_neutral_spoken_summary()
        self.assertIn("Swift", summary)
        self.assertIn("Creta", summary)
        self.assertIn("difference", summary)
        self.assertNotIn("you should", summary.lower())


class TestCarComparisonWorkflow(unittest.IsolatedAsyncioTestCase):
    async def test_confused_customer_gets_car_comparison_for_chosen_car(self) -> None:
        gen = _CapGen()
        wf = VoiceWorkflow(system_prompt="Cars Twenty Four assistant.", generator=gen)

        await wf.ainvoke_turn("car-sess-1", "I like the Swift for 6 lakh")
        s = await wf.ainvoke_turn("car-sess-1", "Honestly I am confused, samajh nahi aaya")
        self.assertEqual(s["route"], "finance")
        self.assertEqual(s["call"]["intent"], "car_comparison")
        cmp_state = s["call"]["last_car_comparison"]
        self.assertIsNotNone(cmp_state)
        models = [o["model"] for o in cmp_state["options"]]
        self.assertEqual(models[0], "Swift")
        self.assertEqual(cmp_state["options"][0]["price_inr"], 600_000)
        self.assertEqual(len(models), 3)
        self.assertIn("CAR-TO-CAR", gen.directives[-1])
        self.assertIn("NEUTRAL", gen.directives[-1])

    async def test_explicit_two_car_comparison(self) -> None:
        gen = _CapGen()
        wf = VoiceWorkflow(system_prompt="Cars Twenty Four assistant.", generator=gen)
        s = await wf.ainvoke_turn("car-sess-2", "Nexon vs Creta, which car EMI is better?")
        self.assertEqual(s["call"]["intent"], "car_comparison")
        models = [o["model"] for o in s["call"]["last_car_comparison"]["options"]]
        self.assertEqual(models, ["Nexon", "Creta"])
        self.assertIn("km/l", gen.directives[-1])

    async def test_budget_body_type_suggestions_and_followup_compare_them(self) -> None:
        from integrations.inventory_service import get_inventory_service

        inv = get_inventory_service()
        self.assertGreaterEqual(len(inv.cars), 35)
        self.assertEqual({c.body_type for c in inv.cars}, {"hatchback", "sedan", "suv", "mpv"})

        gen = _CapGen()
        wf = VoiceWorkflow(system_prompt="Cars Twenty Four assistant.", generator=gen)
        sid = "car-budget-1"

        # 1. Ask for SUVs around 9 lakh -> suggests 3 SUVs and stores them in state
        s1 = await wf.ainvoke_turn(sid, "Show me SUVs under 9 lakh")
        self.assertEqual(s1["route"], "finance")
        self.assertEqual(s1["call"]["intent"], "budget_car_suggestions")
        suggested = s1["call"]["suggested_cars"]
        self.assertEqual(len(suggested), 3)
        self.assertTrue(all(c["body_type"] == "suv" for c in suggested))
        self.assertIn("SAMPLE CARS TWENTY FOUR OPTIONS", gen.directives[-1])

        # 2. Follow up with "Compare those two" -> compares first 2 suggested SUVs neutrally
        s2 = await wf.ainvoke_turn(sid, "Compare those two")
        self.assertEqual(s2["call"]["intent"], "car_comparison")
        compared = s2["call"]["last_car_comparison"]["options"]
        self.assertEqual(len(compared), 2)
        self.assertEqual([o["model"] for o in compared], [suggested[0]["model"], suggested[1]["model"]])
        self.assertIn("NEUTRAL", gen.directives[-1])

    async def test_reverse_emi_automatically_suggests_matching_cars(self) -> None:
        gen = _CapGen()
        wf = VoiceWorkflow(system_prompt="Cars Twenty Four assistant.", generator=gen)
        s = await wf.ainvoke_turn("car-rev-1", "I can pay 15,000 per month for a sedan")
        self.assertEqual(s["route"], "finance")
        self.assertIsNotNone(s["call"]["last_reverse_emi"])
        suggested = s["call"]["suggested_cars"]
        self.assertEqual(len(suggested), 3)
        self.assertTrue(all(c["body_type"] == "sedan" for c in suggested))
        self.assertIn("SAMPLE CARS TWENTY FOUR OPTIONS", gen.directives[-1])


if __name__ == "__main__":
    unittest.main()
