"""
Offline tests for v4.3: numeric questions whose answer stays at a known value
if nothing happens (numeric_floor.py). The prompt asks for the status quo value
and the chance of no change; that share goes on the value, none on the
impossible side, within Metaculus's CDF limits (checked on the CDF that would be
posted, after forecasting-tools' standardization and the 3-model median).
No network: the LLMs are stubs.

Run: uv run python -m unittest discover -s tests -v
"""
import asyncio
import sys
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import offline_env  # noqa: E402, F401  (before main: no test may reach the network)
import main  # noqa: E402
import numpy as np  # noqa: E402
from forecasting_tools import (  # noqa: E402
    DiscreteQuestion,
    NumericDistribution,
    NumericQuestion,
    Percentile,
)
from numeric_floor import (  # noqa: E402
    ExactBoundsDistribution,
    ShapedDistribution,
    StatusQuo,
    apply_status_quo,
    exact_bounds_distribution,
    parse_status_quo,
    status_quo_direction,
    status_quo_share,
)

# Metaculus's per-bin cap for 200 bins (forecasting-tools: 0.2, less 5% wiggle room).
BIN_CAP = 0.19
RECORD = 239.24  # 45869: NVDA's record close, the answer if no new record is set


def nvda(open_lower: bool = True) -> NumericQuestion:
    return NumericQuestion(
        question_text="What will be the all-time highest close price of NVDA before January 1, 2027?",
        id_of_post=45869, page_url="https://www.metaculus.com/questions/45869",
        lower_bound=236, upper_bound=275, open_lower_bound=open_lower, open_upper_bound=True,
        resolution_criteria="rc", fine_print="", unit_of_measure="$",
    )


def percentiles(*pairs: tuple[float, float]) -> list[Percentile]:
    return [Percentile(percentile=p, value=v) for p, v in pairs]


def posted_cdf(distribution: NumericDistribution) -> np.ndarray:
    return np.array([p.percentile for p in distribution.get_cdf()])


def floor_bin(question: NumericQuestion, value: float) -> int:
    bins = question.cdf_size - 1
    return int((value - question.lower_bound) / (question.upper_bound - question.lower_bound) * bins)


def reasoning(value: str, chance: str, *pairs: tuple[int, float]) -> str:
    lines = "\n".join(f"Percentile {p}: {v}" for p, v in pairs)
    return f"(g) The record stays unless...\n\nStatus quo value: {value}\nChance of no change: {chance}\n{lines}"


MODEL_ANSWERS = [  # (chance, percentiles) as three models might answer 45869 under the new prompt
    (0.65, ((10, RECORD), (20, RECORD), (40, RECORD), (60, RECORD), (80, 250), (90, 262))),
    (0.55, ((10, RECORD), (20, RECORD), (40, RECORD), (60, 244), (80, 255), (90, 268))),
    (0.70, ((10, RECORD), (20, RECORD), (40, RECORD), (60, RECORD), (80, 246), (90, 258))),
]


class ParseTest(unittest.TestCase):
    def test_value_and_chance(self) -> None:
        self.assertEqual(parse_status_quo(reasoning("239.24", "65%")), StatusQuo(239.24, 0.65))
        self.assertEqual(parse_status_quo("Status quo value: $1,239.5 (record close)\nChance of no change: 7.5 %"),
                         StatusQuo(1239.5, 0.075))
        self.assertEqual(parse_status_quo("**Status quo value:** 40\n**Chance of no change:** 30%"),
                         StatusQuo(40, 0.30))

    def test_last_pair_wins(self) -> None:
        text = "Status quo value: 100\nChance of no change: 10%\n...\n" + reasoning("239.24", "60%")
        self.assertEqual(parse_status_quo(text), StatusQuo(239.24, 0.60))

    def test_none_or_missing(self) -> None:
        self.assertIsNone(parse_status_quo(reasoning("none", "none")))
        self.assertIsNone(parse_status_quo(reasoning("239.24", "none")))
        self.assertIsNone(parse_status_quo("Percentile 10: 5\nPercentile 90: 9"))
        self.assertIsNone(parse_status_quo(reasoning("239.24", "140%")))


class PromptTest(unittest.TestCase):
    def test_numeric_prompt_asks_for_status_quo(self) -> None:
        bot = main.polypus(llms={"default": main.ensemble_llm(main.ENSEMBLE_MODELS[0]),
                                 "parser": main.free_openrouter_llm(0.0),
                                 "summarizer": main.free_openrouter_llm(0.3),
                                 "researcher": main.NEWS_RESEARCHER})
        with mock.patch.object(main.polypus, "_numeric_prompt_to_forecast", mock.AsyncMock()) as n:
            asyncio.run(bot._run_forecast_on_numeric(nvda(), "research"))
        prompt = n.await_args.args[1]
        self.assertIn("(g) The status quo value", prompt)
        self.assertIn("the current record when the question asks for an all-time high", prompt)
        self.assertIn("a count or total so far that can only grow", prompt)
        self.assertIn("estimate the probability that nothing moves it before the deadline", prompt)
        self.assertIn('Put exactly your estimated "chance of no change" of the distribution at that value', prompt)
        self.assertIn("Never put a percentile where the outcome is impossible", prompt)
        self.assertIn("never past a status quo value", prompt)
        # Validated 2026-11-07 (step 13): how to turn "a +32% move in 38 trading days" into a chance.
        self.assertIn("z = |ln(level / current value)| / (annual volatility × √(trading days left / 252))", prompt)
        self.assertIn("2 × (1 − Φ(z)): z 0.5 → 62%, 1.0 → 32%, 1.5 → 13%, 2.0 → 5%, 2.5 → 1%", prompt)
        self.assertIn("the chance of no change is 100% minus it", prompt)
        answer = prompt[prompt.index("The last thing you write"):]
        self.assertLess(answer.index("Status quo value: XX"), answer.index("Chance of no change: XX%"))
        self.assertLess(answer.index("Chance of no change: XX%"), answer.index("Percentile 10: XX"))


class BeforeTest(unittest.TestCase):
    """Why the model's percentiles alone are not enough (forecasting-tools as is)."""

    def test_equal_percentiles_cannot_hold_a_large_share(self) -> None:
        q = nvda()
        plain = NumericDistribution.from_question(percentiles(
            (0.1, RECORD), (0.2, RECORD), (0.4, RECORD), (0.6, RECORD), (0.8, 250), (0.9, 262)), q)
        cdf = posted_cdf(plain)
        k = floor_bin(q, RECORD)
        self.assertGreater(cdf[k], 0.10)  # >10% below the record: impossible
        self.assertLess(cdf[k + 4] - cdf[k], 0.25)  # 65% intended


class FloorTest(unittest.TestCase):
    def check(self, distribution: ExactBoundsDistribution, q: NumericQuestion, value: float, chance: float,
              direction: str = "floor") -> tuple[float, float]:
        cdf = posted_cdf(distribution)
        self.assertLessEqual(np.diff(cdf).max(), BIN_CAP)
        at, impossible = status_quo_share(distribution, StatusQuo(value, chance), direction)
        self.assertAlmostEqual(at, chance, delta=0.02)
        self.assertLess(impossible, 0.01)
        return at, impossible

    def test_floor_share_matches_chance(self) -> None:
        q = nvda()
        for chance in (0.05, 0.15, 0.35, 0.65, 0.9):
            with self.subTest(chance=chance):
                built = apply_status_quo(percentiles((0.1, RECORD), (0.5, 245), (0.9, 265)), q,
                                         StatusQuo(RECORD, chance))
                self.check(exact_bounds_distribution(built, q), q, RECORD, chance)

    def test_never_below_the_floor(self) -> None:
        # The model put P10 and P20 below the record: impossible; they move to it.
        q = nvda()
        built = apply_status_quo(percentiles((0.1, 236.5), (0.2, 238), (0.4, 242), (0.6, 248), (0.8, 256),
                                             (0.9, 265)), q, StatusQuo(RECORD, 0.3))
        start = q.lower_bound + floor_bin(q, RECORD) * (q.upper_bound - q.lower_bound) / 200
        self.assertTrue(all(p.value >= start - 1e-9 for p in built))
        self.check(exact_bounds_distribution(built, q), q, RECORD, 0.3)

    def test_share_starts_in_the_bin_holding_the_value(self) -> None:
        q = nvda()
        dist = exact_bounds_distribution(apply_status_quo(
            percentiles((0.1, RECORD), (0.9, 265)), q, StatusQuo(RECORD, 0.65)), q)
        pmf = np.diff(posted_cdf(dist))
        k = floor_bin(q, RECORD)
        self.assertGreater(pmf[k], 0.15)  # the outcome's own bin gets close to the cap
        self.assertLess(pmf[k - 1], 0.001)

    def test_large_share_at_one_value(self) -> None:
        q = nvda()
        for chance in (0.9, 0.99, 1.0):
            with self.subTest(chance=chance):
                built = apply_status_quo(percentiles(*[(p / 100, RECORD) for p in (10, 20, 40, 60, 80, 90)]),
                                         q, StatusQuo(RECORD, chance))
                dist = exact_bounds_distribution(built, q)
                cdf = posted_cdf(dist)  # forecasting-tools validation passes
                self.assertLessEqual(np.diff(cdf).max(), BIN_CAP)
                at, impossible = status_quo_share(dist, StatusQuo(RECORD, chance), "floor")
                self.assertGreater(at, min(chance, 0.97) - 0.02)
                self.assertLess(impossible, 0.01)

    def test_closed_lower_bound_at_the_value(self) -> None:
        # A count that is already at the question's closed minimum (0) and can only grow.
        q = NumericQuestion(question_text="How many?", id_of_post=1, page_url="u", lower_bound=0,
                            upper_bound=50, open_lower_bound=False, open_upper_bound=True)
        pairs = ((0.1, 0), (0.2, 0), (0.4, 0), (0.6, 0), (0.8, 2), (0.9, 5))
        dist = exact_bounds_distribution(apply_status_quo(percentiles(*pairs), q, StatusQuo(0, 0.7)), q)
        _, below = self.check(dist, q, 0, 0.7)
        self.assertEqual(below, 0)
        # forecasting-tools' own distribution moves values near a closed bound and loses the first bins.
        plain_cdf = posted_cdf(NumericDistribution.from_question(percentiles(*pairs), q))
        self.assertLess(plain_cdf[4], 0.5)

    def test_ceiling(self) -> None:
        # The lowest price before a deadline: the current low can only fall.
        q = NumericQuestion(question_text="Lowest?", id_of_post=1, page_url="u", lower_bound=50,
                            upper_bound=120, open_lower_bound=True, open_upper_bound=True)
        pairs = ((0.1, 70), (0.2, 80), (0.4, 95), (0.6, 95), (0.8, 95), (0.9, 99))  # P90 above: impossible
        self.assertEqual(status_quo_direction(percentiles(*pairs), 95), "ceiling")
        built = apply_status_quo(percentiles(*pairs), q, StatusQuo(95, 0.6))
        self.assertTrue(all(p.value <= 95.35 + 1e-9 for p in built))  # nothing past the bin holding 95
        self.check(exact_bounds_distribution(built, q), q, 95, 0.6, "ceiling")

    def test_discrete_question(self) -> None:
        q = DiscreteQuestion(question_text="How many?", id_of_post=1, page_url="u", lower_bound=-0.5,
                             upper_bound=20.5, open_lower_bound=False, open_upper_bound=True, cdf_size=22)
        dist = exact_bounds_distribution(apply_status_quo(
            percentiles((0.1, 3), (0.2, 3), (0.4, 3), (0.8, 6), (0.9, 9)), q, StatusQuo(3, 0.5)), q)
        cdf = posted_cdf(dist)
        self.assertEqual(len(cdf), 22)
        at, below = status_quo_share(dist, StatusQuo(3, 0.5), "floor")
        self.assertAlmostEqual(at, 0.5, delta=0.03)
        self.assertLess(below, 0.01)
        self.assertAlmostEqual(np.diff(cdf)[3], 0.5, delta=0.03)  # all of it on the outcome 3

    def test_not_applied(self) -> None:
        q = nvda()
        self.assertIsNone(apply_status_quo(percentiles((0.1, 240), (0.9, 260)), q, StatusQuo(300, 0.5)))
        self.assertIsNone(apply_status_quo(percentiles((0.1, 230), (0.9, 260)), q, StatusQuo(245, 0.5)))


class BotTest(unittest.TestCase):
    def setUp(self) -> None:
        self.bot = main.polypus(llms={"default": main.ensemble_llm(main.ENSEMBLE_MODELS[0]),
                                      "parser": main.free_openrouter_llm(0.0),
                                      "summarizer": main.free_openrouter_llm(0.3),
                                      "researcher": main.NEWS_RESEARCHER})

    def forecast(self, model: str, text: str, pairs) -> NumericDistribution:
        main._current_forecaster.set(main.ensemble_llm(model))
        parsed = percentiles(*[(p / 100, v) for p, v in pairs])
        with mock.patch.object(main.GeneralLlm, "invoke", mock.AsyncMock(return_value=text)), \
                mock.patch.object(main, "structure_output", mock.AsyncMock(return_value=parsed)):
            return asyncio.run(self.bot._numeric_prompt_to_forecast(nvda(), "prompt")).prediction_value

    def test_three_models_median_posts_the_share(self) -> None:
        predictions = [
            self.forecast(model, reasoning(str(RECORD), f"{chance:.0%}", *pairs), pairs)
            for model, (chance, pairs) in zip([*main.ENSEMBLE_MODELS, main.providers.AZURE_GPT5_MINI], MODEL_ANSWERS, strict=True)
        ]
        self.assertTrue(all(isinstance(p, ExactBoundsDistribution) for p in predictions))
        posted = asyncio.run(self.bot._aggregate_predictions(predictions, nvda()))
        self.assertIsInstance(posted, ExactBoundsDistribution)
        cdf = posted_cdf(posted)
        self.assertLessEqual(np.diff(cdf).max(), BIN_CAP)
        # Step 36: 90% of the models' share at the record, 10% below it.
        at, below = status_quo_share(posted, StatusQuo(RECORD, 0.65), "floor")
        self.assertAlmostEqual(at, 0.9 * 0.65, delta=0.03)
        self.assertAlmostEqual(below, 0.10, delta=0.01)
        # The posted 10th percentile is still at the start of the record's bin.
        p10 = posted.get_percentiles_at_target_heights([0.1])[0].value
        self.assertAlmostEqual(p10, 239.12, delta=0.02)
        line = main.status_quo_line(self.bot._status_quos[nvda().page_url], posted)
        self.assertIn("nvidia/nemotron-3-ultra-550b-a55b 239.24 (floor), 65%", line)
        self.assertRegex(line, r"posted 5\d\.\d% at 239\.24, (9\.\d|10\.\d)% below it")

    def test_without_status_quo_only_the_tails_are_ours(self) -> None:
        pairs = ((10, 241), (20, 244), (40, 248), (60, 254), (80, 262), (90, 270))
        prediction = self.forecast(main.ENSEMBLE_MODELS[0], reasoning("none", "none", *pairs), pairs)
        self.assertIs(type(prediction), ShapedDistribution)
        plain = NumericDistribution.from_question(percentiles(*[(p / 100, v) for p, v in pairs]), nvda())
        self.assertEqual(prediction.declared_percentiles, plain.declared_percentiles)
        self.assertNotIn(nvda().page_url, self.bot._status_quos)

    def test_unusable_status_quo_falls_back(self) -> None:
        pairs = ((10, 241), (20, 244), (40, 248), (60, 254), (80, 262), (90, 270))
        with self.assertLogs(main.logger, "WARNING") as logs:
            prediction = self.forecast(main.ENSEMBLE_MODELS[0], reasoning("400", "50%", *pairs), pairs)
        self.assertIs(type(prediction), ShapedDistribution)
        plain = NumericDistribution.from_question(percentiles(*[(p / 100, v) for p, v in pairs]), nvda())
        self.assertEqual(prediction.declared_percentiles, plain.declared_percentiles)
        self.assertIn("not applied", logs.output[0])


if __name__ == "__main__":
    unittest.main()
