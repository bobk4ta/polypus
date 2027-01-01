"""
Step 31: two MiniBench changes during the round that started 2026-12-14. Offline tests for
- a failed draft being replaced by the next model with share left (providers not yet asked first) until the
  target is reached or none is left;
- the plan's order: the partner with the largest part of its share left first, so Gemini 3.6 Flash and
  OpenRouter are used too. (Step 36: gpt-5-mini is planned apart, and may be asked again after a failure.)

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
    def run_day(self, questions: int) -> list[list[str]]:
        room = dict(FULL)
        plans = []
        for done in range(questions):
            plan = minibench.plan_question(MODELS, room, 4, room, dict.fromkeys(room, questions - done), FULL)
            for name in plan:
                room[next(q for m, _, q in MODELS if m == minibench.drafted_by(name))] -= 1
            plans.append(plan)
        return plans

    def test_the_partner_rotates(self) -> None:
        partners = [[m for m in plan if not m.startswith("az")] for plan in self.run_day(40)]
        self.assertEqual(partners[:3], [["gq"], ["or1"], ["gf"]])
        self.assertEqual({m for plan in partners[3:8] for m in plan}, {"gq", "or1", "gf"})

    def test_every_question_of_a_busy_day_gets_four_drafts_from_two_providers(self) -> None:
        full = {**FULL, AZ: 400.0}
        with mock.patch.dict(FULL, full):
            plans = self.run_day(12 + 10 + 20)
        self.assertEqual({len(plan) for plan in plans}, {4})
        for plan in plans:
            self.assertGreaterEqual(len({m.split("#")[0] for m in plan}), 2)
            self.assertLessEqual(sum(m.startswith("az") for m in plan), 3)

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
        self.assertEqual(len(succeeded), 2)  # Azure twice: no other provider answered (step 36)
        self.assertEqual(sorted(set(asked)), ["azure", "gemini", "groq", "openrouter"])
        self.assertEqual(len(models), len(set(models)))  # no partner model asked twice, each draft its own name
        self.assertEqual(asked, ["azure", "groq", "openrouter", "gemini", "azure"])

    def test_a_provider_out_of_share_is_not_asked(self) -> None:
        with mock.patch.dict(minibench.SHARES, {GF: 0, OR: 0}):
            asked, succeeded, _, _ = self.draft({"groq"})
        self.assertEqual(asked, ["azure", "groq", "azure"])
        self.assertEqual(len(succeeded), 2)

    def test_near_the_close_one_draft_is_enough(self) -> None:
        asked, succeeded, _, _ = self.draft({"groq"}, deadline=time.monotonic() - 1)
        self.assertEqual((len(asked), len(succeeded)), (2, 1))
        asked, succeeded, _, _ = self.draft({"azure", "groq"}, deadline=time.monotonic() - 1)
        self.assertGreaterEqual(len(succeeded), 1)  # none in hand: still replaced


async def gather(bot, models, question):
    return await asyncio.gather(*(bot._forecast_with_model(m, question, "r") for m in models), return_exceptions=True)


if __name__ == "__main__":
    unittest.main()
