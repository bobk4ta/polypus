"""
Offline tests for main.compact_forecast on numeric and date forecasts (step 23):
a percentile at or beyond an open bound prints as ">X" / "<X" (as the previous-
forecast line from the API's CDF always did), never as the bound itself; at a
closed bound the bound prints as is. compact_forecast writes the job summary's
lines and the critic/update lines of the comment.

Run: uv run python -m unittest discover -s tests -v
"""
import asyncio
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import offline_env  # noqa: E402, F401  (before main: keeps real keys out)
import main  # noqa: E402
from forecasting_tools import DateQuestion, NumericDistribution, NumericQuestion, NumericReport, Percentile  # noqa: E402

HEIGHTS = (0.1, 0.2, 0.4, 0.6, 0.8, 0.9)


def question(open_lower: bool, open_upper: bool, low: float = 0.0, high: float = 250000.0) -> NumericQuestion:
    return NumericQuestion(
        question_text="How many?", id_of_post=1, id_of_question=1, page_url="u",
        upper_bound=high, lower_bound=low, open_upper_bound=open_upper, open_lower_bound=open_lower,
    )


def draft(q: NumericQuestion, values: list[float]) -> NumericDistribution:
    return NumericDistribution.from_question([Percentile(percentile=h, value=v) for h, v in zip(HEIGHTS, values)], q)


def median(q: NumericQuestion, drafts: list[NumericDistribution]) -> NumericDistribution:
    """The way the bot aggregates numeric drafts (forecasting-tools' median CDF)."""
    return asyncio.run(NumericReport.aggregate_predictions(drafts, q))


def parts(line: str) -> dict[str, str]:
    assert line.startswith("percentiles "), line
    return dict(item.split(": ", 1) for item in line.removeprefix("percentiles ").split(", "))


class OpenUpperBoundTest(unittest.TestCase):
    """The 45340 case: upper bound 250,000 open, most of the mass above it."""

    def setUp(self) -> None:
        self.q = question(open_lower=False, open_upper=True)
        self.drafts = [
            draft(self.q, [200000, 240000, 270000, 300000, 340000, 380000]),
            draft(self.q, [210000, 245000, 280000, 310000, 350000, 390000]),
            draft(self.q, [190000, 235000, 265000, 295000, 330000, 370000]),
        ]

    def test_the_median_beyond_the_bound_prints_as_above_it(self) -> None:
        med = median(self.q, self.drafts)
        cdf_top = med.get_cdf()[-1].percentile
        self.assertLess(cdf_top, 0.4)  # most of the mass is above 250,000
        got = parts(main.compact_forecast(med))
        for h in ("40%", "60%", "80%", "90%"):
            self.assertEqual(got[h], ">250000")
        self.assertFalse(got["10%"].startswith((">", "<")))
        self.assertLess(float(got["10%"]), 250000)

    def test_a_single_draft_beyond_the_bound_prints_as_above_it(self) -> None:
        got = parts(main.compact_forecast(self.drafts[0]))
        self.assertEqual(got["90%"], ">250000")
        self.assertEqual(got["10%"], "200000")

    def test_never_the_bound_itself_without_the_sign(self) -> None:
        for prediction in [median(self.q, self.drafts), *self.drafts]:
            self.assertNotIn(": 250000", main.compact_forecast(prediction))


class OpenLowerBoundTest(unittest.TestCase):
    def test_mass_below_the_lower_bound_prints_as_below_it(self) -> None:
        q = question(open_lower=True, open_upper=False, low=100.0, high=1000.0)
        drafts = [draft(q, [20, 50, 80, 110, 300, 600]), draft(q, [30, 60, 90, 130, 350, 700])]
        got = parts(main.compact_forecast(median(q, drafts)))
        for h in ("10%", "20%", "40%"):
            self.assertEqual(got[h], "<100")
        self.assertFalse(got["80%"].startswith(("<", ">")))
        self.assertGreater(float(got["80%"]), 100)


class ClosedBoundsTest(unittest.TestCase):
    def test_inside_the_range_plain_values_close_to_the_declared_ones(self) -> None:
        q = question(open_lower=False, open_upper=False, low=0.0, high=200.0)
        d = draft(q, [20, 40, 80, 120, 160, 180])
        got = parts(main.compact_forecast(d))
        for h, v in zip(("10%", "20%", "40%", "60%", "80%", "90%"), (20, 40, 80, 120, 160, 180)):
            self.assertFalse(got[h].startswith(("<", ">")), got)
            self.assertAlmostEqual(float(got[h]), v, delta=3)

    def test_closed_bounds_never_get_a_sign(self) -> None:
        q = question(open_lower=False, open_upper=False, low=0.0, high=200.0)
        d = draft(q, [1, 2, 3, 197, 198, 199])
        self.assertNotRegex(main.compact_forecast(d), "[<>]")

    def test_the_cdf_reader_keeps_closed_bounds_plain(self) -> None:
        xs = [float(i) for i in range(201)]
        cdf = [0.0, 0.95] + [0.95] * 198 + [1.0]  # closed: nothing outside; 95% in the first bin
        # 10% .. 90% all fall in the first bin [0, 1]: linear inside it, no sign
        self.assertEqual(
            main._cdf_percentiles(xs, cdf, False),
            "percentiles 10%: 0.105263, 20%: 0.210526, 40%: 0.421053, 60%: 0.631579, 80%: 0.842105, 90%: 0.947368",
        )

    def test_the_cdf_reader_at_an_open_upper_bound(self) -> None:
        xs = [float(i) for i in range(201)]
        cdf = [0.0] + [0.6] * 199 + [0.9]  # exactly 90% at or below 200, 10% above
        got = parts(main._cdf_percentiles(xs, cdf, False))
        self.assertEqual(got["90%"], ">200")  # at the open bound
        self.assertEqual(got["80%"], "199.667")  # 199 + (0.8 - 0.6) / 0.3


class DateTest(unittest.TestCase):
    def test_open_upper_date_bound(self) -> None:
        start = datetime(2026, 12, 1, tzinfo=timezone.utc)
        end = datetime(2027, 1, 10, tzinfo=timezone.utc)
        q = DateQuestion(
            question_text="When?", id_of_post=4, id_of_question=4, page_url="u",
            upper_bound=end, lower_bound=start, open_upper_bound=True, open_lower_bound=False,
        )
        stamps = [datetime(2026, 12, d, tzinfo=timezone.utc).timestamp() for d in (5, 20)] + [
            datetime(2027, 1, d, tzinfo=timezone.utc).timestamp() for d in (8, 12, 14, 16)
        ]
        d = NumericDistribution.from_question([Percentile(percentile=h, value=v) for h, v in zip(HEIGHTS, stamps)], q)
        got = parts(main.compact_forecast(d))
        self.assertEqual(got["10%"], "2026-12-05")
        self.assertEqual(got["40%"], "2027-01-08")
        for h in ("60%", "80%", "90%"):
            self.assertEqual(got[h], ">2027-01-10")


if __name__ == "__main__":
    unittest.main()
