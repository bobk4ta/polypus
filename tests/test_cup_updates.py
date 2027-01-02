"""
Offline tests for v5.2's weekly updates in the Cup run (main.select_cup_questions
and its use): new questions first, then updates of questions whose last forecast
by this bot is at least 7 days old, oldest first, 3 questions in total; the
selection never looks at the previous forecast's value; the 7-day limit is also
checked again before forecasting; the update comment; the job summary; the
Metaculus requests (the listing carries the last forecast, so selecting costs
none). No network: questions are built locally, Metaculus is a fake session.

Run: uv run python -m unittest discover -s tests -v
"""
import asyncio
import json
import re
import sys
import time
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import offline_env  # noqa: E402, F401  (before main: keeps real keys out)
import main  # noqa: E402
from bot_helpers import RunGuards  # noqa: E402
from forecasting_tools import (  # noqa: E402
    BinaryQuestion,
    BinaryReport,
    ConditionalQuestion,
    DateQuestion,
    MetaculusClient,
    MultipleChoiceQuestion,
    NumericQuestion,
    ReasonedPrediction,
)
from test_ensemble import make_bot  # noqa: E402
from test_run_outcome import patch_globals  # noqa: E402

NOW = datetime(2026, 11, 17, 7, 7, tzinfo=timezone.utc)
CUP = {"default_project_id": 33108, "tournament_slugs": ["metaculus-cup-fall-2026"]}
PLENTY = {"llm_calls_left": 60, "metaculus_requests_left": 19}


def my_forecasts(age: timedelta | None, values: list[float] | None = None, now: datetime = NOW) -> dict:
    if age is None:
        return {}
    start = (now - age).timestamp()
    entry = {"start_time": start, "end_time": None, "forecast_values": values or [0.77, 0.23]}
    return {"question": {"my_forecasts": {"history": [entry], "latest": entry}}}


def binary(qid: int, age: timedelta | None = None, close_in: timedelta = timedelta(days=30),
           p_yes: float = 0.23, forecasted: bool | None = None, now: datetime = NOW) -> BinaryQuestion:
    return BinaryQuestion(
        question_text=f"Question {qid}?",
        id_of_post=1000 + qid,
        id_of_question=qid,
        page_url=f"https://www.metaculus.com/questions/{1000 + qid}",
        close_time=NOW + close_in,
        already_forecasted=age is not None if forecasted is None else forecasted,
        api_json=my_forecasts(age, [1 - p_yes, p_yes], now),
        **CUP,
    )


def select(questions, max_questions: int = 3, now: datetime = NOW, **left) -> main.CupSelection:
    return main.select_cup_questions(questions, max_questions, now=now, **{**PLENTY, **left})


def ids(questions) -> list[int]:
    return [q.id_of_question for q in questions]


def cup_env() -> dict[str, int]:
    text = (REPO_ROOT / ".github" / "workflows" / "run_bot_on_metaculus_cup.yaml").read_text()
    return {k: int(v) for k, v in re.findall(r'^\s+(MAX_\w+): "(\d+)"', text, re.M)}


class SelectionRuleTest(unittest.TestCase):
    def test_new_questions_first_then_oldest_updates(self) -> None:
        questions = [
            binary(1, age=timedelta(days=9)),
            binary(2, close_in=timedelta(days=20)),  # new
            binary(3, age=timedelta(days=15)),
            binary(4, close_in=timedelta(days=5)),  # new, closes sooner
            binary(5, age=timedelta(days=12)),
        ]
        selection = select(questions)
        self.assertEqual(ids(selection.new), [4, 2])  # soonest-closing first, as before v5.2
        self.assertEqual(ids(selection.updates), [3])  # one free slot: the oldest forecast
        self.assertEqual(ids(selection.questions), [4, 2, 3])
        self.assertEqual(selection.due, 3)

    def test_no_new_questions_three_updates_oldest_first(self) -> None:
        questions = [binary(i, age=timedelta(days=d)) for i, d in ((1, 8), (2, 20), (3, 7.5), (4, 11), (5, 16))]
        selection = select(questions)
        self.assertEqual(selection.new, [])
        self.assertEqual(ids(selection.updates), [2, 5, 4])
        self.assertEqual(set(selection.previous), {2, 5, 4})

    def test_enough_new_questions_means_no_updates(self) -> None:
        questions = [binary(i) for i in range(1, 5)] + [binary(9, age=timedelta(days=30))]
        selection = select(questions)
        self.assertEqual(len(selection.new), 3)
        self.assertEqual(selection.updates, [])
        self.assertEqual(selection.previous, {})

    def test_three_in_total_from_the_cup_workflow(self) -> None:
        total = cup_env()["MAX_QUESTIONS_PER_RUN"]
        self.assertEqual(total, 3)
        for new_count in range(0, 5):
            with self.subTest(new=new_count):
                questions = [binary(100 + i) for i in range(new_count)]
                questions += [binary(i, age=timedelta(days=8 + i)) for i in range(1, 11)]
                selection = select(questions, max_questions=total)
                self.assertEqual(len(selection.questions), total)
                self.assertEqual(len(selection.new), min(new_count, total))
                self.assertEqual(len(selection.updates), total - min(new_count, total))
                self.assertEqual(len({q.id_of_question for q in selection.questions}), total)

    def test_the_value_of_the_previous_forecast_never_matters(self) -> None:
        ages = [9, 13, 8, 21, 10]
        reference = None
        for values in ([0.01, 0.5, 0.99, 0.3, 0.7], [0.99, 0.02, 0.5, 0.5, 0.01], [0.5] * 5):
            questions = [binary(i + 1, age=timedelta(days=a), p_yes=p) for i, (a, p) in enumerate(zip(ages, values))]
            got = ids(select(questions).updates)
            reference = reference or got
            self.assertEqual(got, reference)
        self.assertEqual(reference, [4, 2, 5])
        # Nothing in the rule reads a forecast value or the community prediction.
        import inspect

        source = inspect.getsource(main.select_cup_questions)
        rule = source[: source.index("found = previous_forecast(q)")]
        for word in ("forecast_values", "community", "prediction", "previous_forecast("):
            self.assertNotIn(word, rule.split('"""')[-1])

    def test_ties_are_broken_by_question_id(self) -> None:
        questions = [binary(i, age=timedelta(days=10)) for i in (7, 3, 5, 1)]
        self.assertEqual(ids(select(questions).updates), [1, 3, 5])

    def test_conditional_questions_are_left_out(self) -> None:
        conditional = mock.MagicMock(spec=ConditionalQuestion)
        conditional.already_forecasted = True
        selection = select([conditional, binary(1, age=timedelta(days=9))])
        self.assertEqual(ids(selection.updates), [1])

    def test_closing_within_24_hours_only_if_the_calls_left_cover_it(self) -> None:
        worst, posts = main.LLM_CALLS_PER_QUESTION_WORST_CASE, main.METACULUS_REQUESTS_PER_QUESTION
        self.assertEqual(worst, 19)  # 6 utility + 5 drafts twice + critique + 2 revisions
        questions = [
            binary(1, age=timedelta(days=20), close_in=timedelta(hours=10)),  # oldest, closes soon
            binary(2, age=timedelta(days=15)),
            binary(3, age=timedelta(days=12)),
            binary(4, age=timedelta(days=9)),
            binary(10, close_in=timedelta(days=3)),  # new
        ]
        # Plenty left: taken like any other.
        self.assertEqual(ids(select(questions).updates), [1, 2])
        # One question already chosen; what is left after reserving its worst case is one short.
        short_llm = select(questions, llm_calls_left=2 * worst - 1)
        self.assertEqual(ids(short_llm.updates), [2, 3])
        self.assertIn("closes within 24 h", short_llm.notes[0])
        short_metaculus = select(questions, metaculus_requests_left=2 * posts - 1)
        self.assertEqual(ids(short_metaculus.updates), [2, 3])
        # Exactly enough: taken.
        self.assertEqual(ids(select(questions, llm_calls_left=2 * worst).updates), [1, 2])
        # A question closing in more than 24 hours is never skipped for this reason.
        later = [binary(1, age=timedelta(days=20), close_in=timedelta(hours=25))]
        self.assertEqual(ids(select(later, llm_calls_left=0).updates), [1])

    def test_the_cup_caps_never_skip_a_question_closing_soon(self) -> None:
        env = cup_env()
        questions = [binary(i, age=timedelta(days=10 + i), close_in=timedelta(hours=2)) for i in range(1, 4)]
        selection = select(
            questions,
            max_questions=env["MAX_QUESTIONS_PER_RUN"],
            llm_calls_left=env["MAX_LLM_CALLS_PER_RUN"],
            metaculus_requests_left=env["MAX_METACULUS_REQUESTS_PER_RUN"] - 1,  # after the listing
        )
        self.assertEqual(ids(selection.updates), [3, 2, 1])


class SevenDayLimitTest(unittest.TestCase):
    def test_boundary(self) -> None:
        week = timedelta(days=main.UPDATE_MIN_AGE_DAYS)
        self.assertEqual(main.UPDATE_MIN_AGE_DAYS, 7)
        self.assertEqual(ids(select([binary(1, age=week)]).updates), [1])
        self.assertEqual(select([binary(1, age=week - timedelta(seconds=1))]).updates, [])
        self.assertEqual(select([binary(1, age=timedelta(days=1))]).updates, [])
        self.assertEqual(select([binary(1, age=timedelta(0))]).updates, [])

    def test_daily_runs_update_a_question_at_most_once_in_seven_days(self) -> None:
        # Seven daily runs at 07:07 UTC, some later than others; the question is updated whenever chosen.
        last = NOW - timedelta(days=8)
        posted = []
        for day in range(30):
            now = NOW + timedelta(days=day, minutes=(day * 37) % 90)
            q = binary(1, age=NOW - last)
            if select([q], now=now).updates:
                posted.append(now)
                last = now
        self.assertGreaterEqual(len(posted), 3)
        for earlier, later in zip(posted, posted[1:]):
            self.assertGreaterEqual(later - earlier, timedelta(days=7))
            self.assertLessEqual(later - earlier, timedelta(days=8, minutes=90))  # start times vary by < 90 min

    def test_latest_of_history_and_latest_counts(self) -> None:
        q = binary(1, age=timedelta(days=20))
        recent = {"start_time": (NOW - timedelta(days=2)).timestamp(), "end_time": None, "forecast_values": [0.4, 0.6]}
        q.api_json["question"]["my_forecasts"]["history"].append(recent)
        self.assertEqual(main.last_forecast_time(q), NOW - timedelta(days=2))
        self.assertEqual(select([q]).updates, [])

    def test_unknown_time_is_never_updated(self) -> None:
        q = binary(1, forecasted=True)  # already forecast, but no my_forecasts in the listing
        selection = select([q])
        self.assertEqual(selection.updates, [])
        self.assertIn("last forecast time unknown", selection.notes[0])

    def test_the_bot_refuses_a_question_forecast_less_than_seven_days_ago(self) -> None:
        bot = make_bot(publish=True)
        bot.min_update_age_days = main.UPDATE_MIN_AGE_DAYS
        bot.skip_previously_forecasted_questions = False
        calls = []

        async def fake_prediction(question, research):
            calls.append(question.id_of_question)
            return ReasonedPrediction(prediction_value=0.4, reasoning="because")

        real_now = datetime.now(timezone.utc)  # the check reads the real clock
        recent = binary(1, age=timedelta(days=6, hours=23), now=real_now)
        unknown = binary(2, forecasted=True)
        old = binary(3, age=timedelta(days=8), now=real_now)
        with mock.patch.object(bot, "_make_prediction", side_effect=fake_prediction), mock.patch.object(
            bot, "summarize_research", mock.AsyncMock(return_value="summary")
        ), mock.patch.object(BinaryReport, "publish_report_to_metaculus", mock.AsyncMock()) as publish:
            reports = asyncio.run(bot.forecast_questions([recent, unknown, old], return_exceptions=True))
        for refused in reports[:2]:  # forecasting-tools wraps the exception
            self.assertTrue(all(isinstance(e, main.UpdateTooSoon) for e in main._leaf_exceptions(refused)), refused)
        self.assertIsInstance(reports[2], BinaryReport)
        self.assertEqual(set(calls), {3})  # no LLM work on the refused ones
        publish.assert_awaited_once()
        # A refusal is a bug, so the run exits 1.
        outcome = main.classify_run(reports, RunGuards(max_llm_calls=10, max_metaculus_requests=20))
        self.assertEqual(outcome.exit_code, 1)

    def test_other_modes_keep_rerunning_freely(self) -> None:
        self.assertIsNone(main.polypus.min_update_age_days)  # --post-id and test questions: unchanged
        source = (REPO_ROOT / "main.py").read_text()
        self.assertEqual(source.count("template_bot.min_update_age_days = UPDATE_MIN_AGE_DAYS"), 1)
        cup_branch = source[source.index('elif run_mode == "metaculus_cup":'): source.index('elif run_mode == "test_questions":')]
        self.assertIn("template_bot.min_update_age_days = UPDATE_MIN_AGE_DAYS", cup_branch)
        self.assertIn("select_cup_questions(", cup_branch)


class PreviousForecastTest(unittest.TestCase):
    def test_binary(self) -> None:
        found = main.previous_forecast(binary(1, age=timedelta(days=9), p_yes=0.23))
        self.assertEqual(found.value, "23.0%")
        self.assertEqual(found.time, NOW - timedelta(days=9))

    def test_multiple_choice(self) -> None:
        q = MultipleChoiceQuestion(
            question_text="Which?", options=["A", "B", "C"], id_of_post=2, id_of_question=2, page_url="u",
            already_forecasted=True, api_json=my_forecasts(timedelta(days=9), [0.2, 0.5, 0.3]),
        )
        self.assertEqual(main.previous_forecast(q).value, "A: 20.0%, B: 50.0%, C: 30.0%")
        q.api_json["question"]["my_forecasts"]["latest"]["forecast_values"] = [0.2, 0.8]  # options changed
        self.assertEqual(main.previous_forecast(q).value, "(value not readable from the API)")

    def numeric(self, cls=NumericQuestion, scaling: dict | None = None, **kwargs):
        cdf = [0.0 + i / 200 for i in range(201)]  # uniform over the range
        api = my_forecasts(timedelta(days=9), cdf)
        api["question"]["scaling"] = scaling or {"range_min": 0.0, "range_max": 200.0, "zero_point": None}
        return cls(
            question_text="How many?", id_of_post=3, id_of_question=3, page_url="u", already_forecasted=True,
            upper_bound=scaling["range_max"] if scaling else 200.0, lower_bound=scaling["range_min"] if scaling else 0.0,
            open_upper_bound=False, open_lower_bound=False, api_json=api, **kwargs,
        )

    def test_numeric_from_the_scaling_and_from_continuous_range(self) -> None:
        self.assertEqual(
            main.previous_forecast(self.numeric()).value,
            "percentiles 10%: 20, 20%: 40, 40%: 80, 60%: 120, 80%: 160, 90%: 180",
        )
        q = self.numeric()
        q.api_json["question"]["scaling"]["continuous_range"] = [1000 + 10 * i for i in range(201)]
        self.assertEqual(
            main.previous_forecast(q).value,
            "percentiles 10%: 1200, 20%: 1400, 40%: 1800, 60%: 2200, 80%: 2600, 90%: 2800",
        )

    def test_numeric_with_mass_outside_the_range(self) -> None:
        q = self.numeric()
        q.api_json["question"]["my_forecasts"]["latest"]["forecast_values"] = [0.15] + [0.5] * 199 + [0.85]
        value = main.previous_forecast(q).value
        self.assertTrue(value.startswith("percentiles 10%: <0, 20%: "), value)
        self.assertTrue(value.endswith("90%: >200"), value)

    def test_date(self) -> None:
        start = datetime(2026, 12, 1, tzinfo=timezone.utc).timestamp()
        end = datetime(2027, 1, 10, tzinfo=timezone.utc).timestamp()
        q = DateQuestion(
            question_text="When?", id_of_post=4, id_of_question=4, page_url="u", already_forecasted=True,
            upper_bound=datetime.fromtimestamp(end, tz=timezone.utc), lower_bound=datetime.fromtimestamp(start, tz=timezone.utc),
            open_upper_bound=False, open_lower_bound=False,
            api_json={**my_forecasts(timedelta(days=9), [i / 200 for i in range(201)])},
        )
        q.api_json["question"]["scaling"] = {"range_min": start, "range_max": end, "zero_point": None}
        value = main.previous_forecast(q).value
        self.assertTrue(value.startswith("percentiles 10%: 2026-12-05, 20%: 2026-12-09"), value)

    def test_no_forecast(self) -> None:
        self.assertIsNone(main.previous_forecast(binary(1)))


def update_bot(previous: dict[int, main.PreviousForecast]) -> main.polypus:
    bot = make_bot(publish=True)
    bot.skip_previously_forecasted_questions = False
    bot.update_previous = previous
    return bot


def run_selected(questions):
    """Select as the Cup run does, then forecast the selection (fake drafts at 40%, publishing mocked)."""
    selection = select(questions)
    bot = update_bot(selection.previous)

    async def fake_prediction(question, research):
        return ReasonedPrediction(prediction_value=0.4, reasoning="because")

    with mock.patch.object(bot, "_make_prediction", side_effect=fake_prediction), mock.patch.object(
        bot, "summarize_research", mock.AsyncMock(return_value="summary")
    ), mock.patch.object(BinaryReport, "publish_report_to_metaculus", mock.AsyncMock()) as publish:
        reports = asyncio.run(bot.forecast_questions(selection.questions, return_exceptions=True))
    return selection, reports, publish


class UpdateCommentTest(unittest.TestCase):
    def test_update_comment_starts_with_update_and_the_previous_forecast(self) -> None:
        _, reports, publish = run_selected([binary(1, close_in=timedelta(days=2)),
                                                    binary(2, age=timedelta(days=9, hours=2), p_yes=0.23)])
        new, update = reports
        self.assertEqual(publish.await_count, 2)
        self.assertTrue(update.explanation.startswith(
            "# Update — SUMMARY\nPrevious forecast by this bot (2026-11-08 05:07 UTC): 23.0%\n"
            "Automatic update: this bot's last forecast on this question was at least 7 days old"
        ), update.explanation[:300])
        self.assertIn(f"Bot version: {main.BOT_VERSION}", update.explanation)
        self.assertIn("Posted median", update.summary)  # forecasting-tools still finds its sections
        self.assertTrue(update.research and update.forecast_rationales)
        # A new question's comment is unchanged.
        self.assertTrue(new.explanation.startswith(f"# SUMMARY\nBot version: {main.BOT_VERSION}\n"))
        self.assertAlmostEqual(update.prediction, 0.4)

    def test_version_line(self) -> None:
        self.assertEqual(
            main.BOT_VERSION,
            "v5.5 (multi-provider ensemble + critic, own CDF tails, repeated gpt-5-mini drafts, weekly updates, measured weather and price data, source page, news: Tavily + Exa + follow-up search + market APIs)",
        )
        # The per-question pipeline is unchanged.
        self.assertEqual(main.PIPELINE_VERSION, "v5.5")


class JobSummaryTest(unittest.TestCase):
    def test_new_and_updates_listed_apart_with_old_and_new_values(self) -> None:
        questions = [binary(1, close_in=timedelta(days=2)), binary(2, age=timedelta(days=9), p_yes=0.23),
                     binary(3, age=timedelta(days=12), p_yes=0.61)]
        selection, reports, _ = run_selected(questions)
        guards = RunGuards(max_llm_calls=10, max_metaculus_requests=20)
        updates = main.update_results(reports, selection)
        self.assertEqual([(u.previous.value, u.new_value) for u in updates], [("61.0%", "40.0%"), ("23.0%", "40.0%")])
        text = main.run_summary_markdown(main.classify_run(reports, guards), guards, None, updates=updates,
                                         selection_note="**Cup selection**: note")
        self.assertIn("**Cup selection**: note", text)
        self.assertIn("**New forecasts posted (1)**\n- https://www.metaculus.com/questions/1001\n", text)
        self.assertIn("**Updates posted (2)**: last forecast at least 7 days old; old → new", text)
        self.assertIn("- https://www.metaculus.com/questions/1003 (Question 3?): 61.0% (posted 2026-11-05 07:07 UTC) → 40.0%",
                      text)
        self.assertIn("- https://www.metaculus.com/questions/1002 (Question 2?): 23.0% (posted 2026-11-08 07:07 UTC) → 40.0%",
                      text)
        self.assertNotIn("**Posted (", text)

    def test_skipped_update_is_not_listed_as_posted(self) -> None:
        selection = select([binary(2, age=timedelta(days=9))])
        skipped = main.EnsembleTooSmall("too few", page_url="https://www.metaculus.com/questions/1002", failures=[])
        guards = RunGuards(max_llm_calls=10, max_metaculus_requests=20)
        reports = [skipped]
        updates = main.update_results(reports, selection)
        self.assertEqual(updates, [])
        text = main.run_summary_markdown(main.classify_run(reports, guards), guards, None, updates=updates)
        self.assertIn("**New forecasts posted (0)**\n- none", text)
        self.assertIn("**Updates posted (0)**", text)
        self.assertIn("**Skipped (1)", text)

    def test_group_subquestions_sharing_a_page_url(self) -> None:
        outcome = main.RunOutcome(["https://www.metaculus.com/questions/9"] * 2, [], False, [])
        previous = main.PreviousForecast(NOW, "10.0%")
        update = main.UpdateResult("https://www.metaculus.com/questions/9", "Group (A)", previous, "12.0%")
        guards = RunGuards(max_llm_calls=10, max_metaculus_requests=20)
        text = main.run_summary_markdown(outcome, guards, None, updates=[update])
        self.assertIn("**New forecasts posted (1)**", text)
        self.assertIn("**Updates posted (1)**", text)

    def test_other_runs_keep_the_old_format(self) -> None:
        outcome = main.RunOutcome(["https://www.metaculus.com/questions/1"], [], False, [])
        guards = RunGuards(max_llm_calls=10, max_metaculus_requests=20)
        text = main.run_summary_markdown(outcome, guards, None)
        self.assertIn("**Posted (1)**\n- https://www.metaculus.com/questions/1", text)
        self.assertNotIn("Updates posted", text)


def post_json(qid: int, age_days: float | None) -> dict:
    question = {
        "id": qid, "type": "binary", "status": "open", "title": f"Question {qid}?",
        "scheduled_close_time": "2026-12-31T00:00:00Z", "open_time": "2026-10-01T00:00:00Z",
        "description": "", "resolution_criteria": "", "fine_print": "", "aggregations": {},
        "my_forecasts": {"history": [], "latest": None},
    }
    if age_days is not None:
        entry = {"start_time": (NOW - timedelta(days=age_days)).timestamp(), "end_time": None,
                 "forecast_values": [0.7, 0.3]}
        question["my_forecasts"] = {"history": [entry], "latest": entry}
    return {
        "id": 1000 + qid, "question": question,
        "projects": {"default_project": {"id": 33108}, "tournament": [{"slug": "metaculus-cup-fall-2026"}]},
    }


class MetaculusRequestsTest(unittest.TestCase):
    """The last forecast comes with the one listing request; the run stays inside its Metaculus cap and spacing."""

    def setUp(self) -> None:
        patch_globals(self)
        self.sent: list[tuple[float, str, str]] = []

        def fake_request(session, method, url, *args, **kwargs):
            self.sent.append((time.monotonic(), method.upper(), url))
            response = requests.Response()
            response.status_code = 200
            body = {"results": [post_json(i, age) for i, age in ((1, None), (2, 9), (3, 15), (4, 3), (5, 8))]}
            response._content = json.dumps(body).encode() if method.upper() == "GET" else b"{}"
            return response

        patcher = mock.patch.object(requests.Session, "request", fake_request)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_listing_once_then_selection_sends_nothing(self) -> None:
        env = cup_env()
        guards = RunGuards(max_llm_calls=env["MAX_LLM_CALLS_PER_RUN"],
                           max_metaculus_requests=env["MAX_METACULUS_REQUESTS_PER_RUN"],
                           min_metaculus_interval=0.05).install()
        client = MetaculusClient(base_url="https://www.metaculus.com/api", token="test",
                                 sleep_seconds_between_requests=0, sleep_jitter_seconds=0)
        questions = client.get_all_open_questions_from_tournament(33108)
        self.assertEqual(guards.metaculus_requests, 1)
        self.assertEqual([m for _, m, _ in self.sent], ["GET"])
        selection = main.select_cup_questions(
            questions, env["MAX_QUESTIONS_PER_RUN"], now=NOW,
            llm_calls_left=guards.max_llm_calls - guards.llm_calls,
            metaculus_requests_left=guards.max_metaculus_requests - guards.metaculus_requests,
        )
        self.assertEqual(guards.metaculus_requests, 1)  # selecting sent nothing
        self.assertEqual(ids(selection.new), [1])
        self.assertEqual(ids(selection.updates), [3, 2])  # 4 is 3 days old, 5 is newer than 2
        self.assertEqual(selection.previous[3].value, "30.0%")
        # Posting the three (forecast + comment each) under the same guards.
        for q in selection.questions:
            client.post_binary_question_prediction(q.id_of_question, 0.4)
            client.post_question_comment(q.id_of_post, "# SUMMARY\nx")
        self.assertEqual(guards.metaculus_requests, 1 + 3 * main.METACULUS_REQUESTS_PER_QUESTION)
        self.assertLessEqual(guards.metaculus_requests, env["MAX_METACULUS_REQUESTS_PER_RUN"])
        self.assertFalse(guards.budget_exceeded)
        gaps = [b[0] - a[0] for a, b in zip(self.sent, self.sent[1:])]
        self.assertTrue(all(gap >= 0.05 for gap in gaps), gaps)

    def test_cup_caps_and_spacing(self) -> None:
        env = cup_env()
        self.assertEqual(env["MAX_METACULUS_REQUESTS_PER_RUN"], 20)
        # One listing page (up to 100 open questions) + forecast and comment per question.
        self.assertLessEqual(1 + env["MAX_QUESTIONS_PER_RUN"] * main.METACULUS_REQUESTS_PER_QUESTION,
                             env["MAX_METACULUS_REQUESTS_PER_RUN"])
        self.assertEqual(RunGuards(max_llm_calls=1, max_metaculus_requests=1).min_metaculus_interval, 3.0)
        source = (REPO_ROOT / "main.py").read_text()
        self.assertNotIn("min_metaculus_interval", source)  # main.py keeps the 3 s default
        cup_branch = source[source.index('elif run_mode == "metaculus_cup":'): source.index('elif run_mode == "test_questions":')]
        self.assertEqual(cup_branch.count("get_all_open_questions_from_tournament"), 1)


if __name__ == "__main__":
    unittest.main()
