"""
Step 31: two MiniBench changes during the round that started 2026-12-14. Offline tests for
- a failed draft being replaced by the next model with share left (providers not yet asked first) until the
  target is reached or none is left;
- the plan's order: the share with most room first, then the one with the largest part of its share left, so
  Gemini 3.6 Flash and OpenRouter are used too.

Run: uv run python -m unittest discover -s tests
"""
import asyncio
import sys
import time
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import offline_env  # noqa: E402, F401  (before main)

import main  # noqa: E402
import minibench  # noqa: E402
import providers  # noqa: E402

import test_minibench_step29 as s29  # noqa: E402

AZ, GF, GQ, OR = "azure-gpt-5-mini", "gemini-3.6-flash", "groq-qwen3.8-27b", "openrouter"
MODELS = [("or1", "openrouter", OR), ("or2", "openrouter", OR), ("az", "azure", AZ), ("gf", "gemini", GF), ("gq", "groq", GQ)]
FULL = {AZ: 83.0, GF: 10.0, GQ: 20.0, OR: 12.0}


class OrderTest(unittest.TestCase):
    def run_day(self, questions: int, target: int = 2) -> list[list[str]]:
        room = dict(FULL)
        plans = []
        for _ in range(questions):
            plan = minibench.plan_drafts(MODELS, room, target=target, day_room=room, full=FULL)
            for model, _, quota in MODELS:
                if model in plan:
                    room[quota] -= 1
            plans.append(plan)
        return plans

    def test_the_partner_of_the_big_share_rotates(self) -> None:
        plans = self.run_day(8)
        self.assertEqual(plans[:3], [["az", "gq"], ["or1", "az"], ["az", "gf"]])
        for plan in plans:
            self.assertIn("az", plan)
        self.assertEqual({m for plan in plans[3:] for m in plan}, {"az", "gq", "or1", "gf"})

    def test_two_providers_on_as_many_questions_as_before(self) -> None:
        plans = self.run_day(12 + 10 + 20)
        self.assertEqual({len(plan) for plan in plans}, {2})

    def test_tried_providers_come_last(self) -> None:
        room = {**FULL, GF: 2.0}  # OpenRouter has the larger part left
        rest = [m for m in MODELS if m[0] not in ("az", "gq")]
        self.assertEqual(
            minibench.plan_drafts(rest, room, target=1, day_room=room, full=FULL, tried={"azure", "groq"}), ["or1"])
        rest = [m for m in MODELS if m[0] not in ("or1", "gf")]
        self.assertEqual(
            minibench.plan_drafts(rest, room, target=1, day_room=room, full=FULL, tried={"openrouter", "azure", "groq"}),
            ["az"])  # no untried provider left: a further model of a tried one


class ReplacementTest(unittest.TestCase):
    """The real bot: OpenRouter's two models, Azure, Gemini 3.6 Flash and Groq; drafts themselves faked."""

    def setUp(self) -> None:
        s29.restore_patches(self)

    def draft(self, failing: set[str], target: int = 2, deadline: float | None = None):
        bot, guards = s29.build_bot(s29.FakeProviders(), forecasts=[])
        bot.minibench_deadline = deadline
        question = s29.mb_question()
        asked: list[str] = []

        async def forecast(model, q, research, note=""):
            provider = providers.provider_of(main.registry_name(model))
            asked.append(provider)
            if provider in failing:
                raise providers.ProviderHttpError(provider, 500, "x")
            return "draft"

        with mock.patch.object(bot, "_forecast_with_model", forecast), mock.patch.object(minibench, "DRAFT_TARGET", target):
            planned = bot._draft_models_for(question)
            first = asyncio.run(gather(bot, planned, question))
            models, outcomes = asyncio.run(bot._replace_failed_drafts(question, "r", planned, first))
        succeeded, failed = main.split_ensemble_outcomes(models, outcomes)
        return asked, succeeded, failed, models

    def test_the_failure_of_2026_12_14_is_replaced(self) -> None:
        asked, succeeded, failed, _ = self.draft({"groq"})
        self.assertEqual(asked[:2], ["azure", "groq"])
        self.assertEqual(len(asked), 3)
        self.assertEqual(len(succeeded), 2)
        self.assertIn(asked[2], ("gemini", "openrouter"))
        self.assertEqual(len(failed), 1)

    def test_it_goes_on_until_none_is_left(self) -> None:
        asked, succeeded, failed, models = self.draft({"groq", "gemini", "openrouter"})
        self.assertEqual(len(succeeded), 1)  # Azure
        self.assertEqual(sorted(set(asked)), ["azure", "gemini", "groq", "openrouter"])
        self.assertEqual(len(models), len(set(models)))  # no model asked twice
        self.assertEqual(len(models), 6)  # three OpenRouter models, Azure, Gemini, Groq

    def test_a_provider_out_of_share_is_not_asked(self) -> None:
        with mock.patch.dict(minibench.SHARES, {GF: 0, OR: 0}):
            asked, succeeded, _, _ = self.draft({"groq"})
        self.assertEqual(asked, ["azure", "groq"])
        self.assertEqual(len(succeeded), 1)

    def test_near_the_close_one_draft_is_enough(self) -> None:
        asked, succeeded, _, _ = self.draft({"groq"}, deadline=time.monotonic() - 1)
        self.assertEqual((len(asked), len(succeeded)), (2, 1))
        asked, succeeded, _, _ = self.draft({"azure", "groq"}, deadline=time.monotonic() - 1)
        self.assertGreaterEqual(len(succeeded), 1)  # none in hand: still replaced


async def gather(bot, models, question):
    return await asyncio.gather(*(bot._forecast_with_model(m, question, "r") for m in models), return_exceptions=True)


if __name__ == "__main__":
    unittest.main()
