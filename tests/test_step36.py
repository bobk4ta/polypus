"""
Step 36, offline. Part B: 10% on the side a status quo calls impossible, and both tails beyond P10 and P90
(numeric_floor.py), on the CDF that would be posted (after standardization and the median of the drafts).
Part C: 4 drafts per MiniBench question and 6 per tournament question, up to 3 of them gpt-5-mini's; Azure's limits
per run, day, month and in requests; Groq's brief cut to what its prompt limit leaves.

Run: uv run python -m unittest discover -s tests -v
"""
import asyncio
import json
import os
import random
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import offline_env  # noqa: E402, F401  (before main: no test may reach the network)
import httpx  # noqa: E402
import main  # noqa: E402
import minibench  # noqa: E402
import numpy as np  # noqa: E402
import providers  # noqa: E402
import test_minibench_step29 as s29  # noqa: E402
import tournament  # noqa: E402
from forecasting_tools import DateQuestion, NumericDistribution, NumericQuestion, Percentile  # noqa: E402
from numeric_floor import (  # noqa: E402
    ExactBoundsDistribution,
    ShapedDistribution,
    StatusQuo,
    status_quo_distribution,
    tailed_distribution,
)

LEVELS = (0.1, 0.2, 0.4, 0.6, 0.8, 0.9)


def question(low=0.0, high=100.0, open_lower=True, open_upper=True, zero_point=None, cdf_size=201) -> NumericQuestion:
    return NumericQuestion(
        question_text="How many?", id_of_post=1, page_url="https://www.metaculus.com/questions/1", lower_bound=low,
        upper_bound=high, open_lower_bound=open_lower, open_upper_bound=open_upper, zero_point=zero_point,
        cdf_size=cdf_size, resolution_criteria="rc", fine_print="",
    )


def levels(*values: float) -> list[Percentile]:
    return [Percentile(percentile=p, value=v) for p, v in zip(LEVELS, values, strict=True)]


def posted(distribution: NumericDistribution) -> np.ndarray:
    return np.array([p.percentile for p in distribution.get_cdf()])


def raw(distribution: NumericDistribution) -> np.ndarray:
    """The CDF on the grid before standardization."""
    bins = distribution.cdf_size - 1
    return np.array([distribution._get_cdf_at(i / bins) for i in range(bins + 1)])


def median(drafts: list[NumericDistribution], q) -> NumericDistribution:
    bot = main.polypus(llms={"default": main.ensemble_llm(main.ENSEMBLE_MODELS[0]), "parser": main.free_openrouter_llm(0.0),
                             "summarizer": main.free_openrouter_llm(0.3), "researcher": main.NEWS_RESEARCHER})
    return asyncio.run(bot._aggregate_predictions(drafts, q))


class StatusQuoSideTest(unittest.TestCase):
    FLOOR = levels(50.2, 50.2, 50.2, 50.2, 60, 70)  # can only rise from 50.2 (bin 100 of 200)
    CEILING = levels(30, 40, 50.2, 50.2, 50.2, 50.2)  # can only fall from it

    def test_floor_keeps_ten_percent_below_halving_every_percent_of_the_range(self) -> None:
        cdf = raw(status_quo_distribution(self.FLOOR, question(), StatusQuo(50.2, 0.6)))
        self.assertAlmostEqual(cdf[100], 0.10, delta=1e-4)
        self.assertAlmostEqual(cdf[98], 0.05, delta=1e-4)  # 1% of the range is two bins
        self.assertAlmostEqual(cdf[96], 0.025, delta=1e-4)
        self.assertAlmostEqual(cdf[104] - cdf[100], 0.9 * 0.6, delta=2e-3)  # the rest scaled to 90%

    def test_ceiling_is_the_mirror_image(self) -> None:
        cdf = raw(status_quo_distribution(self.CEILING, question(), StatusQuo(50.2, 0.6)))
        self.assertAlmostEqual(1 - cdf[101], 0.10, delta=1e-4)
        self.assertAlmostEqual(1 - cdf[103], 0.05, delta=1e-4)
        self.assertAlmostEqual(cdf[101] - cdf[97], 0.9 * 0.6, delta=2e-3)

    def test_an_outcome_on_the_impossible_side_is_no_longer_ruled_out(self) -> None:
        # As in the results review: the outcome is two bins past the value. Before: about the minimum slope.
        floor = posted(status_quo_distribution(self.FLOOR, question(), StatusQuo(50.2, 0.6)))
        ceiling = posted(status_quo_distribution(self.CEILING, question(), StatusQuo(50.2, 0.6)))
        self.assertGreater(floor[99] - floor[98], 0.015)
        self.assertGreater(ceiling[103] - ceiling[102], 0.015)

    def test_coarse_discrete_question_halves_every_bin(self) -> None:
        q = question(-0.5, 10.5, open_lower=False, open_upper=True, cdf_size=12)
        cdf = raw(status_quo_distribution(levels(4, 4, 4, 4, 6, 7), q, StatusQuo(4, 0.5)))
        below = np.diff(cdf)[:4]  # outcomes 0..3
        self.assertAlmostEqual(cdf[0], 0.0)
        self.assertAlmostEqual(cdf[4], 0.10, delta=1e-4)
        for smaller, larger in zip(below, below[1:]):
            self.assertAlmostEqual(larger / smaller, 2, delta=0.02)

    def test_closed_bound_gets_no_mass_outside_and_the_side_still_sums_to_ten_percent(self) -> None:
        q = question(open_lower=False, open_upper=False)
        value = 2.2  # bin 4: the side has four bins, then the closed bound
        cdf = posted(status_quo_distribution(levels(2.2, 2.2, 2.2, 2.2, 20, 30), q, StatusQuo(value, 0.6)))
        self.assertEqual(cdf[0], 0.0)
        self.assertEqual(cdf[-1], 1.0)
        self.assertAlmostEqual(cdf[4], 0.10, delta=0.005)

    def test_value_at_a_closed_bound_changes_nothing_there(self) -> None:
        q = question(open_lower=False)
        low = posted(status_quo_distribution(levels(0, 0, 0, 0, 5, 9), q, StatusQuo(0, 0.7)))
        self.assertEqual(low[0], 0.0)
        self.assertAlmostEqual(low[4], 0.7, delta=0.01)
        q = question(open_upper=False)
        high = posted(status_quo_distribution(levels(80, 90, 100, 100, 100, 100), q, StatusQuo(100, 0.7)))
        self.assertEqual(high[-1], 1.0)
        self.assertAlmostEqual(high[-1] - high[-5], 0.7, delta=0.01)

    def test_value_at_an_open_bound_keeps_ten_percent_outside(self) -> None:
        cdf = posted(status_quo_distribution(levels(0, 0, 0, 0, 5, 9), question(), StatusQuo(0, 0.7)))
        self.assertAlmostEqual(cdf[0], 0.10, delta=0.005)

    def test_ten_percent_survives_the_median_and_standardization(self) -> None:
        q = question()
        drafts = [
            status_quo_distribution(levels(50.2, 50.2, 50.2, 50.2, 60 + i, 70 + 2 * i), q, StatusQuo(50.2, chance))
            for i, chance in enumerate((0.5, 0.65, 0.8, 0.95))
        ]
        for count in (1, 3, 4):
            with self.subTest(drafts=count):
                final = median(drafts[:count], q)
                self.assertIsInstance(final, ExactBoundsDistribution)
                cdf = posted(final)
                # Standardization adds its own minimum slope, once per draft and once for the median.
                self.assertTrue(0.098 < cdf[100] < 0.112, cdf[100])
                self.assertLessEqual(np.diff(cdf).max(), 0.19 + 1e-9)
        ceilings = [status_quo_distribution(self.CEILING, q, StatusQuo(50.2, c)) for c in (0.5, 0.65, 0.8)]
        self.assertTrue(0.098 < 1 - posted(median(ceilings, q))[101] < 0.112)

    def test_the_free_side_has_the_new_tail(self) -> None:
        q = question()
        cdf = raw(status_quo_distribution(self.FLOOR, q, StatusQuo(50.2, 0.6)))
        # Above P90 (70, scaled to 0.91): halving every P80-P90 distance (10).
        self.assertAlmostEqual(1 - cdf[140], 0.09, delta=2e-4)
        self.assertAlmostEqual(1 - cdf[160], 0.045, delta=2e-4)
        self.assertAlmostEqual(1 - cdf[200], 0.09 / 8, delta=2e-4)  # outside the open bound


class TailTest(unittest.TestCase):
    VALUES = (40, 42, 48, 52, 56, 60)  # P10-P20 is 2, P80-P90 is 4

    def both(self, q, values=None):
        points = levels(*(values or self.VALUES))
        return tailed_distribution(points, q), NumericDistribution.from_question(points, q)

    def test_open_bounds(self) -> None:
        new, old = self.both(question())
        cdf = raw(new)
        self.assertAlmostEqual(cdf[80], 0.10, delta=1e-4)
        self.assertAlmostEqual(cdf[76], 0.05, delta=1e-4)  # 38: one P10-P20 distance below P10
        self.assertAlmostEqual(cdf[72], 0.025, delta=1e-4)
        self.assertAlmostEqual(1 - cdf[128], 0.05, delta=1e-4)  # 64
        self.assertAlmostEqual(1 - cdf[200], 0.10 / 2**10, delta=1e-4)  # outside: what the formula gives there
        self.assertAlmostEqual(raw(old)[0], 0.05, delta=1e-6)  # was half of P10, whatever the distance
        np.testing.assert_allclose(cdf[80:121], raw(old)[80:121], atol=1.1e-5)  # unchanged between P10 and P90

    def test_near_open_bound_keeps_mass_outside(self) -> None:
        new, _ = self.both(question(39, 62))
        cdf = raw(new)
        self.assertAlmostEqual(cdf[0], 0.10 * 2 ** (-1 / 2), delta=1e-4)
        self.assertAlmostEqual(1 - cdf[-1], 0.10 * 2 ** (-2 / 4), delta=1e-4)

    def test_closed_bounds_end_at_zero_and_one(self) -> None:
        new, old = self.both(question(36, 64, open_lower=False, open_upper=False))
        cdf = raw(new)
        self.assertAlmostEqual(cdf[0], 0.0)
        self.assertAlmostEqual(cdf[-1], 1.0)
        at_bound = 2 ** (-4 / 2)
        half_way = np.interp(38, np.linspace(36, 64, 201), cdf)
        self.assertAlmostEqual(half_way, 0.10 * (0.5 - at_bound) / (1 - at_bound), delta=5e-4)
        final = posted(median([new], question(36, 64, open_lower=False, open_upper=False)))
        self.assertEqual((final[0], final[-1]), (0.0, 1.0))

    def test_log_scaled_range_works_in_location_space(self) -> None:
        q = question(1, 10_000, zero_point=0)  # four decades: 50 bins each
        new, old = self.both(q, (100, 200, 400, 800, 1000, 2000))
        cdf, step = raw(new), np.log10(2) * 50  # P10-P20 and P80-P90 are a factor of 2
        self.assertAlmostEqual(np.interp(100 - step, range(201), cdf), 0.05, delta=5e-4)
        top = np.log10(2000) * 50
        self.assertAlmostEqual(1 - np.interp(top + step, range(201), cdf), 0.05, delta=5e-4)
        np.testing.assert_allclose(cdf[101:165], raw(old)[101:165], atol=1.1e-5)
        posted(median([new, new, new], q))

    def test_narrow_percentiles_halve_over_half_a_bin_or_five_percent_of_the_width(self) -> None:
        cdf = raw(self.both(question(), (50, 50, 50, 50, 50, 50.001))[0])
        self.assertAlmostEqual(cdf[99], 0.025, delta=2e-3)  # half a bin: two halvings a bin
        cdf = raw(self.both(question(), (30, 30, 40, 50, 60, 70))[0])
        self.assertAlmostEqual(cdf[56], 0.05, delta=2e-3)  # 5% of 40 is 2: four bins

    def test_outer_percentile_outside_the_range_keeps_todays_cdf_on_that_side(self) -> None:
        new, old = self.both(question(), (-5, 5, 20, 60, 90, 120))
        np.testing.assert_allclose(raw(new), raw(old), atol=1.1e-5)
        new, old = self.both(question(), (-5, 5, 20, 60, 70, 80))  # only the lower one is outside
        np.testing.assert_allclose(raw(new)[:161], raw(old)[:161], atol=1.1e-5)
        self.assertLess(1 - raw(new)[-1], 0.03)
        self.assertAlmostEqual(1 - raw(old)[-1], 0.05, delta=1e-6)

    def test_random_forecasts_are_always_valid(self) -> None:
        # get_cdf validates against Metaculus's rules; the median standardizes once more.
        rng = random.Random(36)
        for _ in range(60):
            zero = rng.choice((None, 0.0))
            low = rng.choice((1.0, 10.0)) if zero is not None else rng.choice((-50.0, 0.0))
            size = rng.choice((201, 201, 12, 52))
            q = question(low, low + rng.choice((20.0, 1000.0)), rng.random() < 0.5, rng.random() < 0.5, zero, size)
            span = q.upper_bound - q.lower_bound
            values = sorted(q.lower_bound + span * rng.random() ** rng.choice((1, 4)) for _ in LEVELS)
            new, old = self.both(q, values)
            cdf = posted(median([new, new], q))
            self.assertGreaterEqual(np.diff(cdf).min(), 5e-5 - 1e-9)
            locations = [new._nominal_location_to_cdf_location(v) for v in (values[0], values[-1])]
            inside = [i for i in range(size) if locations[0] + 0.03 < i / (size - 1) < locations[1] - 0.03]
            if size == 201 and zero is None:
                np.testing.assert_allclose(raw(new)[inside], raw(old)[inside], atol=2e-5)


class EveryPathTest(unittest.TestCase):
    """Drafts, revisions and the critic's own forecast all go through the two reasoning parsers."""

    def setUp(self) -> None:
        self.bot = main.polypus(llms={"default": main.ensemble_llm(main.ENSEMBLE_MODELS[0]),
                                      "parser": main.free_openrouter_llm(0.0),
                                      "summarizer": main.free_openrouter_llm(0.3), "researcher": main.NEWS_RESEARCHER})
        main._current_forecaster.set(main.ensemble_llm(main.ENSEMBLE_MODELS[0]))

    def test_numeric_and_status_quo_answers(self) -> None:
        text = "\n".join(f"Percentile {int(p * 100)}: {v}" for p, v in zip(LEVELS, TailTest.VALUES))
        got = asyncio.run(self.bot._reasoning_to_forecast(question(), text)).prediction_value
        self.assertIsInstance(got, ShapedDistribution)
        self.assertLess(raw(got)[0], 0.001)
        text = ("Status quo value: 50.2\nChance of no change: 60%\n" +
                "\n".join(f"Percentile {int(p.percentile * 100)}: {p.value}" for p in StatusQuoSideTest.FLOOR))
        got = asyncio.run(self.bot._reasoning_to_forecast(question(), text)).prediction_value
        self.assertAlmostEqual(raw(got)[100], 0.10, delta=1e-4)

    def test_dates(self) -> None:
        q = DateQuestion(
            question_text="When?", id_of_post=1, page_url="https://www.metaculus.com/questions/1",
            lower_bound=datetime(2027, 1, 1, tzinfo=timezone.utc), upper_bound=datetime(2028, 1, 1, tzinfo=timezone.utc),
            open_lower_bound=False, open_upper_bound=True, resolution_criteria="rc", fine_print="",
        )
        days = ("2027-03-01", "2027-03-11", "2027-03-21", "2027-04-01", "2027-04-11", "2027-04-21")
        text = "\n".join(f"Percentile {int(p * 100)}: {d}" for p, d in zip(LEVELS, days))
        got = asyncio.run(self.bot._reasoning_to_forecast(q, text)).prediction_value
        self.assertIsInstance(got, ShapedDistribution)
        self.assertTrue(got.is_date)
        cdf = posted(median([got, got], q))
        self.assertEqual(cdf[0], 0.0)
        self.assertLess(1 - cdf[-1], 0.002)  # the bound is 25 halvings away (was 5%)

    def test_an_impossible_status_quo_falls_back_to_the_percentiles_with_the_new_tails(self) -> None:
        text = "Status quo value: 400\nChance of no change: 50%"
        with mock.patch.object(main.logger, "warning"):
            got = self.bot._numeric_distribution(question(), levels(*TailTest.VALUES), text)
        np.testing.assert_allclose(raw(got), raw(tailed_distribution(levels(*TailTest.VALUES), question())))


# ------------------------------------------------------------------ Part C: the drafts

AZ, GF, GQ, OR = "azure-gpt-5-mini", "gemini-3.6-flash", "groq-qwen3.8-27b", "openrouter"
GPT = providers.AZURE_GPT5_MINI
MODELS = [("or1", "openrouter", OR), ("or2", "openrouter", OR), (GPT, "azure", AZ), ("gf", "gemini", GF), ("gq", "groq", GQ)]
ROOM = {AZ: 100.0, GF: 10.0, GQ: 20.0, OR: 12.0}
TIGHT, QUIET = dict.fromkeys(ROOM, 60.0), dict.fromkeys(ROOM, 1.0)
AZURE_ENV = {"AZURE_OPENAI_API_KEY": "a", "AZURE_OPENAI_ENDPOINT": "https://x.services.ai.azure.com/openai/v1"}


class PlanTest(unittest.TestCase):
    def plan(self, target: int, remaining: dict, room: dict | None = None) -> list[str]:
        room = {**ROOM, **(room or {})}
        return minibench.plan_question(MODELS, room, target, room, remaining, ROOM)

    def replace(self, need: int, asked: list[str], answered: list[str], tried: set[str], room: dict | None = None) -> list[str]:
        room = {**ROOM, **(room or {})}
        return minibench.plan_replacements(MODELS, room, need, asked, answered, tried, room, ROOM)

    def test_three_gpt_5_mini_drafts_and_one_partner_while_shares_are_tight(self) -> None:
        self.assertEqual(self.plan(4, TIGHT), [GPT, f"{GPT}#2", f"{GPT}#3", "gq"])

    def test_one_of_each_partner_when_the_shares_cover_every_question_left(self) -> None:
        self.assertEqual(self.plan(4, QUIET), ["or1", GPT, "gf", "gq"])
        self.assertEqual(self.plan(6, QUIET), ["or1", GPT, f"{GPT}#2", f"{GPT}#3", "gf", "gq"])

    def test_every_other_provider_out(self) -> None:
        out = {GF: 0.0, GQ: 0.0, OR: 0.0}
        for target in (4, 6):
            self.assertEqual(self.plan(target, TIGHT, out), [GPT, f"{GPT}#2", f"{GPT}#3"])

    def test_gpt_5_mini_out_leaves_the_partners_within_their_shares(self) -> None:
        self.assertEqual(self.plan(4, QUIET, {AZ: 0.0}), ["or1", "or2", "gf", "gq"])
        self.assertEqual(len(self.plan(4, TIGHT, {AZ: 0.0})), 1)
        self.assertEqual(self.plan(4, TIGHT, dict.fromkeys(ROOM, 0.0)), [])

    def test_gpt_5_mini_never_takes_more_than_its_room(self) -> None:
        self.assertEqual(sum(m.startswith(GPT) for m in self.plan(4, TIGHT, {AZ: 2.9})), 2)

    def test_a_failed_draft_goes_to_another_provider_then_to_gpt_5_mini(self) -> None:
        asked, answered = [GPT, f"{GPT}#2", "gq"], [GPT, f"{GPT}#2"]
        self.assertEqual(self.replace(1, asked, answered, {"azure", "groq"}), ["or1"])
        none_left = {GF: 0.0, OR: 0.0}
        self.assertEqual(self.replace(1, asked, answered, {"azure", "groq"}, none_left), [f"{GPT}#3"])

    def test_gpt_5_mini_stops_at_three_answers_and_four_requests(self) -> None:
        three = [GPT, f"{GPT}#2", f"{GPT}#3"]
        out = {GF: 0.0, GQ: 0.0, OR: 0.0}
        self.assertEqual(self.replace(1, three, three, {"azure"}, out), [])
        self.assertEqual(self.replace(2, three, three[:2], {"azure"}, out), [f"{GPT}#4"])
        self.assertEqual(self.replace(3, [*three, f"{GPT}#4"], three[:1], {"azure"}, out), [])

    def test_a_partners_second_model_comes_last(self) -> None:
        three = [GPT, f"{GPT}#2", f"{GPT}#3"]
        self.assertEqual(self.replace(1, [*three, "or1", "gf", "gq"], three, {"azure", "openrouter", "gemini", "groq"}), ["or2"])

    def test_tournament_outlook_counts_its_own_rate(self) -> None:
        noon = datetime(2027, 1, 4, 12, 0, tzinfo=timezone.utc)
        outlook = minibench.Outlook(todo=2, now=noon, expects_more=False, per_day=6.0)
        self.assertAlmostEqual(outlook.remaining(minibench.QUOTA_ZONES[OR]), 2 + 3)
        self.assertAlmostEqual(outlook.remaining(minibench.QUOTA_ZONES[GF]), 2 + 5)  # to 08:00 UTC the next day


class DraftRunTest(unittest.TestCase):
    """The real bot with fake providers (test_minibench_step29's); OpenRouter can only fail offline, so it is off."""

    def setUp(self) -> None:
        s29.restore_patches(self)
        env = mock.patch.dict(os.environ, s29.KEYS)
        env.start()
        self.addCleanup(env.stop)
        self.fake = s29.FakeProviders()
        self.unguarded = [(owner, name, getattr(owner, name)) for owner, name in (
            (httpx.AsyncClient, "send"), (httpx.Client, "send"), (s29.requests.Session, "request"),
            (s29.GeneralLlm, "_mockable_direct_call_to_model"))]

    def build(self, **kwargs):
        """A new bot; the guards of an earlier one in the same test are taken off first (a run has one)."""
        for owner, name, original in self.unguarded:
            setattr(owner, name, original)
        bot, guards = s29.build_bot(self.fake, forecasts=[], **kwargs)
        guards.providers.off["openrouter"] = "test"
        return bot, guards

    def forecast(self, outlook=None, target: str = "minibench", q=None, fail=(), prepare=None):
        self.fake.fail = set(fail)
        bot, guards = self.build(ledger=s29.ledger_with())
        bot.minibench_outlook = outlook
        if target == "tournament":
            bot.minibench_target = "tournament"
            bot.tournament_project = tournament.TEST_STAND_IN
        if prepare is not None:
            prepare(bot, guards.providers)
        q = q or s29.mb_question(target="minibench" if target == "minibench" else "bot-testing-area")
        report = s29.run_forecast(bot, q)
        self.assertNotIsInstance(report, BaseException, msg=repr(report)[:300])
        return bot, guards, report, q.page_url

    BUSY = minibench.Outlook(todo=60, now=s29.NOW, expects_more=False)

    def test_three_separate_gpt_5_mini_requests_and_a_partner(self) -> None:
        bot, guards, report, url = self.forecast(self.BUSY)
        self.assertEqual(bot.draft_providers[url], {"azure": 3, "groq": 1})
        self.assertEqual(self.fake.calls["gpt-5-mini"], 3)
        for name in ("azure/gpt-5-mini: ", "azure/gpt-5-mini#2: ", "azure/gpt-5-mini#3: "):
            self.assertIn(name, report.explanation)
        self.assertEqual(providers.MODELS[GPT].body, {"reasoning_effort": "medium"})
        self.assertAlmostEqual(guards.providers.azure_usd_in_flight, 0.0)

    def test_every_other_provider_out_gives_three(self) -> None:
        def off(bot, registry):
            registry.off.update(gemini="test", groq="test")

        bot, _, _, url = self.forecast(self.BUSY, prepare=off)
        self.assertEqual((bot.draft_providers[url], bot.draft_failures[url]), ({"azure": 3}, {}))

    def test_a_failed_partner_is_replaced_by_another(self) -> None:
        bot, _, _, url = self.forecast(self.BUSY, fail={"qwen/qwen3.8-27b"})
        self.assertEqual((bot.draft_providers[url], bot.draft_failures[url]), ({"azure": 3, "gemini": 1}, {"groq": 1}))

    def test_the_tournament_aims_at_six(self) -> None:
        outlook = minibench.Outlook(todo=1, now=s29.NOW, expects_more=False)
        bot, _, _, url = self.forecast(outlook, target="tournament")
        self.assertEqual(bot.draft_targets[url], 6)
        self.assertEqual(bot.draft_providers[url], {"azure": 3, "gemini": 1, "groq": 1})

    def test_gpt_5_mini_as_the_critic_replaces_one_of_its_drafts(self) -> None:
        seen = {}
        real = main.polypus._critique_and_revise

        async def spy(bot, question_, research, drafts):
            out = await real(bot, question_, research, drafts)
            seen["weights"] = list(bot._vote_weights[question_.page_url])
            return out

        def no_gemini_critic(bot, registry):
            registry.off[providers.GEMINI_CRITIC] = "test"

        with mock.patch.object(main.polypus, "_critique_and_revise", spy):
            self.forecast(self.BUSY, prepare=no_gemini_critic)
        self.assertEqual(seen["weights"], [0, 2, 2, 2, 2])  # first gpt-5-mini draft out, its critic forecast in

    def test_repeated_drafts_keep_their_own_status_quo_line(self) -> None:
        bot, _ = self.build()
        q = question()
        text = "Status quo value: 50.2\nChance of no change: 60%"

        async def one(name: str) -> None:
            main._current_forecaster.set(main.ensemble_llm(name))
            main._current_draft.set(name)
            bot._numeric_distribution(q, StatusQuoSideTest.FLOOR, text)

        async def both() -> None:
            await asyncio.gather(one(GPT), one(f"{GPT}#2"))

        asyncio.run(both())
        self.assertEqual([name for name, _, _ in bot._status_quos[q.page_url]], [GPT, f"{GPT}#2"])

    def test_live_checks_show_the_new_plan(self) -> None:
        for target, expected in (("bot-testing-area", "drafts=4 target=4 by_provider=azure:3,groq:1"),
                                 ("tournament-test", "drafts=5 target=6 by_provider=azure:3,gemini:1,groq:1")):
            with self.subTest(target=target):
                bot, guards = self.build(ledger=s29.ledger_with(), target=target)
                posts = [s29.listing_post(46900 + i) for i in range(11)]
                for post in posts:
                    post["projects"]["default_project"] = {"id": 32977, "slug": "bot-testing-area"}

                def get(client, path, params=None):
                    if path == "/users/me":
                        return {"id": 7}
                    return {"results": [] if "forecaster_id" in params else posts, "next": None}

                class Client:
                    def get_question_by_post_id(self, post_id):
                        return s29.mb_question(post_id, target="bot-testing-area")

                async def publish(*args, **kwargs):
                    return True

                log = minibench.SafeLog(clock=lambda: s29.NOW)
                with mock.patch.object(main, "_metaculus_get", get), mock.patch.object(main, "publish_minibench_forecast", publish):
                    asyncio.run(main.run_minibench(
                        bot, Client(), guards, target, 45, log, minibench.PendingComments(None), minibench.SearchLedger(None),
                        now=lambda: s29.NOW, clock=lambda: 0.0, sleep=lambda s: None, cup_active=lambda: False, max_questions=1))
                done = [line for line in log.lines if " question-done " in line]
                self.assertEqual(len(done), 1)
                self.assertIn(expected, done[0])

    # ---- Groq's brief (C3)

    def groq_prompt(self, question_length: int) -> tuple[str | None, dict[str, int]]:
        sent: list[str] = []
        original = self.fake.llm

        def llm(request):
            body = json.loads(request.content)
            if body["model"] == "qwen/qwen3.8-27b":
                sent.append(body["messages"][0]["content"])
            return original(request)

        with mock.patch.object(self.fake, "llm", llm), \
                mock.patch.object(main.polypus, "_compact_brief", lambda *a: "fact " * 760 + "\n\n" + main.COMPACT_BRIEF_NOTE):
            q = s29.mb_question().model_copy(update={"fine_print": "detail " * (question_length // 7)})
            bot, _, _, url = self.forecast(self.BUSY, q=q)
        self.assertEqual(bot._no_compact_brief, set())  # cleared after the question
        return (sent[0] if sent else None), bot.draft_providers[url]

    def test_a_long_question_cuts_the_brief_and_groq_still_drafts(self) -> None:
        short, _ = self.groq_prompt(700)
        self.assertEqual(short.count("fact "), 760)  # fits as it is
        room = 3 * providers.MODELS[providers.GROQ_QWEN].max_input_tokens - len(short)
        cut, drafted = self.groq_prompt(700 + room + 1500)
        self.assertLessEqual(providers.estimate_tokens(cut), providers.MODELS[providers.GROQ_QWEN].max_input_tokens)
        self.assertIn(main.COMPACT_BRIEF_CUT, cut)
        self.assertGreaterEqual(5 * cut.count("fact"), main.MIN_COMPACT_BRIEF_CHARS)
        self.assertIn(main.COMPACT_BRIEF_NOTE[:40], cut)
        self.assertEqual(drafted, {"azure": 3, "groq": 1})

    def test_a_question_that_leaves_no_room_is_not_planned_for_groq(self) -> None:
        sent, drafted = self.groq_prompt(12_000)
        self.assertIsNone(sent)
        self.assertEqual(drafted, {"azure": 3, "gemini": 1})  # another partner instead


# ------------------------------------------------------------------ Part C: Azure's limits


class AzureLimitsTest(unittest.TestCase):
    def registry(self, **kwargs) -> providers.ProviderRegistry:
        env = {**AZURE_ENV, "MAX_AZURE_CALLS_PER_RUN": "150", "AZURE_MAX_USD_PER_RUN": "0.75"}
        return providers.ProviderRegistry(env=env, day_caps=minibench.SHARES, azure_usd_day_cap=2.00,
                                          azure_usd_month_cap=12.00, **kwargs)

    def refused(self, registry, reason: str) -> None:
        self.assertIn(reason, registry.unavailable_reason(GPT) or "")
        self.assertEqual(int(main.minibench_room(registry)[AZ]), 0)  # the plan sees the same limit

    def test_free_to_draft_below_every_limit(self) -> None:
        registry = self.registry(azure_usd_day_floor=1.0, azure_usd_month_floor=8.0, day_floors={AZ: 200})
        self.assertIsNone(registry.unavailable_reason(GPT))
        self.assertGreater(main.minibench_room(registry)[AZ], 3)

    def test_run_dollars(self) -> None:
        registry = self.registry()
        registry.azure_usd = 0.74
        self.refused(registry, "Azure cost cap")

    def test_day_dollars(self) -> None:
        self.refused(self.registry(azure_usd_day_floor=1.99), "Azure day cap")

    def test_month_dollars_are_a_hard_stop(self) -> None:
        self.refused(self.registry(azure_usd_month_floor=11.99), "Azure month cap")

    def test_requests_a_day_with_dollars_left(self) -> None:
        # 2026-12-28, 18:46 UTC: $0.164 of the day left, but every request of the day used: no draft, and the plan
        # still counted 25.
        self.refused(self.registry(azure_usd_day_floor=0.336, day_floors={AZ: 400}), "per-day cap reached (400/400)")
        self.assertEqual(main.minibench_room(self.registry(day_floors={AZ: 398}))[AZ], 2)

    def test_requests_a_run(self) -> None:
        registry = self.registry()
        registry.calls[AZ] = 150
        self.refused(registry, "per-run cap reached (150/150)")

    def test_drafts_sent_together_cannot_pass_a_cap_together(self) -> None:
        started = []

        async def answer(request):
            started.append(1)
            await asyncio.sleep(0.01)
            return httpx.Response(200, json={"choices": [{"message": {"content": "x"}, "finish_reason": "stop"}],
                                             "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20}})

        registry = self.registry(azure_usd_month_floor=11.93, transport=httpx.MockTransport(answer), sleep=s29.no_sleep)

        async def three():
            llm = main.ensemble_llm(GPT)
            return await asyncio.gather(*(registry.call(llm, "p", None, lambda: None) for _ in range(3)), return_exceptions=True)

        out = asyncio.run(three())
        self.assertEqual(len(started), 2)  # $0.07 left: two worst cases of $0.028 fit, not three
        self.assertEqual(sum(isinstance(o, providers.ProviderUnavailable) for o in out), 1)
        self.assertAlmostEqual(registry.azure_usd_in_flight, 0.0)

    def test_critic_keeps_dollars_and_requests_for_drafts(self) -> None:
        self.assertIsNone(main.minibench_azure_critic_refusal(self.registry(), GPT, 5_000))
        for kwargs, why in (({"azure_usd_day_floor": 1.6}, "day is kept"), ({"azure_usd_month_floor": 11.6}, "month is kept"),
                            ({"day_floors": {AZ: 340}}, "requests are kept")):
            self.assertIn(why, main.minibench_azure_critic_refusal(self.registry(**kwargs), GPT, 5_000) or "")

    def test_shares_with_the_tournament_keep_the_same_azure_limits(self) -> None:
        alone, shared = main.MINIBENCH_ONLY_SHARES, tournament.SHARED
        for shares in (alone, shared):
            self.assertEqual((shares.azure_usd_day, shares.azure_usd_month, shares.requests[AZ]), (2.00, 12.00, 400))
        reserve = tournament.share_reserve(datetime(2027, 1, 1, tzinfo=timezone.utc), 0)
        self.assertLess(reserve.azure_usd_month, shared.azure_usd_month / 2)
        self.assertLess(reserve.azure_usd, shared.azure_usd_day / 2)

    def test_the_cup_has_no_month_cap_and_its_own_limits(self) -> None:
        cup = providers.ProviderRegistry(env=AZURE_ENV)
        self.assertIsNone(cup.azure_usd_month_cap)
        self.assertEqual((cup.azure_usd_cap, cup.per_run[AZ], cup.day_cap(providers.QUOTAS[AZ])), (0.15, 6, 12))


class MonthLedgerTest(unittest.TestCase):
    NOW = datetime(2027, 1, 20, 12, 0, tzinfo=timezone.utc)

    def run_with(self, path, forecasts):
        """What run_minibench does at its start: count, set the caps, write the allowance of a lost ledger."""
        ledger = providers.ProviderLedger(path, now=lambda: self.NOW, track_day_usd=True, track_minibench=True)
        registry = providers.ProviderRegistry(ledger=ledger, env=AZURE_ENV)
        counted = main.count_minibench_usage(registry, minibench.SearchLedger(None), forecasts, self.NOW)
        if counted.mode == "stateless":
            ledger.add_month_usd("azure", minibench.AZURE_USD_LOST_LEDGER)
        return ledger, counted

    def test_a_lost_ledger_is_never_zero_and_later_runs_remember_it(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "ledger.json"
            forecasts = [(i, datetime(2027, 1, 5, i % 24, tzinfo=timezone.utc)) for i in range(40)]
            _, nothing = self.run_with(None, [])
            self.assertEqual(nothing.azure_usd_month, minibench.AZURE_USD_LOST_LEDGER)
            ledger, lost = self.run_with(path, forecasts)
            expected = 40 * minibench.AZURE_USD_PER_FORECAST + minibench.AZURE_USD_LOST_LEDGER
            self.assertAlmostEqual(lost.azure_usd_month, expected)
            ledger.add_usd("azure", 0.5)
            _, later = self.run_with(path, forecasts)
            self.assertEqual(later.mode, "ledger")
            self.assertAlmostEqual(later.azure_usd_month, expected + 0.5)

    def test_a_kept_ledger_starts_each_month_at_its_own_count(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "ledger.json"
            december = providers.ProviderLedger(path, now=lambda: datetime(2026, 12, 31, tzinfo=timezone.utc),
                                                track_day_usd=True, track_minibench=True)
            december.add_usd("azure", 3.0)
            _, january = self.run_with(path, [])
            self.assertEqual((january.mode, january.azure_usd_month), ("ledger", 0.0))


if __name__ == "__main__":
    unittest.main()
