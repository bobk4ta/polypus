"""
Offline tests for v3's research order (AskNews if its key is set and it works,
else the free sources, else no research), the comment's research lines, and
multiple-choice renormalization. No network: AskNews, the free sources and
the LLMs are mocked.

Run: uv run python -m unittest discover -s tests -v
"""
import asyncio
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import offline_env  # noqa: E402, F401  (before main: keeps the real Tavily key out)
import main  # noqa: E402
from bot_helpers import RunGuards  # noqa: E402
from forecasting_tools import (  # noqa: E402
    BinaryQuestion,
    BinaryReport,
    GeneralLlm,
    MultipleChoiceQuestion,
    ReasonedPrediction,
)
from free_news import FreeNewsResult, NewsItem  # noqa: E402

QUERIES = main.SearchQueries("Sudan famine IPC", "Sudan famine history")


def question(n: int = 1) -> BinaryQuestion:
    return BinaryQuestion(
        question_text=f"Question {n}?",
        id_of_post=n,
        page_url=f"https://www.metaculus.com/questions/{n}",
        default_project_id=32977,
        tournament_slugs=["bot-testing-area"],
        resolution_criteria="rc",
        fine_print="fp",
    )


def found() -> FreeNewsResult:
    return FreeNewsResult(
        items=[
            NewsItem("Famine declared", "https://a.org/1", "a.org", "2026-10-30", "latest", 0,
                     text="Excerpt."),
            NewsItem("History of IPC", "https://b.org/2", "b.org", "2026-09-01", "archive", 0),
        ],
        searches=[("latest", "Sudan famine IPC sourcelang:english"),
                  ("archive", "Sudan famine history sourcelang:english")],
        requests=6,
    )


class FallbackOrderTest(unittest.TestCase):
    def setUp(self) -> None:
        self.guards = RunGuards(
            max_llm_calls=100,
            max_metaculus_requests=0,
            max_asknews_calls=14,
            max_asknews_calls_per_question=main.MAX_ASKNEWS_CALLS_PER_QUESTION,
            max_news_requests=24,
            max_news_requests_per_question=main.MAX_NEWS_REQUESTS_PER_QUESTION,
        )
        self.bot = main.polypus(
            publish_reports_to_metaculus=False,
            llms={
                "default": main.ensemble_llm(main.ENSEMBLE_MODELS[0]),
                "summarizer": main.free_openrouter_llm(0.3),
                "researcher": main.NEWS_RESEARCHER,
                "parser": main.free_openrouter_llm(0.0),
            },
        )
        self.bot.run_guards = self.guards
        self.bot.free_news = mock.Mock(gdelt_disabled_reason=None)
        self.bot.free_news.research = mock.AsyncMock(return_value=found())
        self.asknews = mock.AsyncMock(return_value=("AskNews articles", 4))
        self.writer = mock.AsyncMock(return_value=QUERIES)
        for name, value in [("_search_asknews", self.asknews), ("_write_search_queries", self.writer)]:
            patcher = mock.patch.object(main.polypus, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def research(self, asknews_key: str = "") -> str:
        with mock.patch.dict(os.environ, {"ASKNEWS_API_KEY": asknews_key}):
            return asyncio.run(self.bot.run_research(question()))

    def record(self) -> main.ResearchRecord:
        return self.bot._research_records[question().page_url]

    def test_asknews_works(self) -> None:
        self.assertEqual(self.research("key"), "AskNews articles")
        self.bot.free_news.research.assert_not_awaited()
        self.writer.assert_awaited_once()
        self.assertEqual(self.record().provider, "AskNews")

    def test_no_asknews_key_uses_free_sources(self) -> None:
        for key in ["", "REPLACE_ME"]:
            with self.subTest(key=key):
                self.asknews.reset_mock()
                self.assertEqual(self.research(key), found().text)
                self.asknews.assert_not_awaited()
                self.assertEqual(self.record().provider, "GDELT")
                self.assertEqual(self.record().notes, ["AskNews not configured (no ASKNEWS_API_KEY)", "Tavily not configured (no TAVILY_API_KEY)"])
        self.bot.free_news.research.assert_awaited_with(QUERIES.latest, QUERIES.archive)
        self.assertEqual(self.writer.await_count, 2)  # once per question

    def test_asknews_empty_uses_free_sources(self) -> None:
        self.asknews.return_value = ("Here are the relevant news articles:\n\nNo articles were found.", 0)
        self.assertEqual(self.research("key"), found().text)
        self.assertEqual(self.record().notes, ["AskNews found no articles; free sources tried", "Tavily not configured (no TAVILY_API_KEY)"])
        self.writer.assert_awaited_once()  # the same queries for both

    def test_asknews_error_then_free_sources_in_same_question(self) -> None:
        self.asknews.side_effect = RuntimeError("boom")
        self.assertEqual(self.research("key"), found().text)
        self.assertEqual(self.bot.asknews_disabled_reason, "RuntimeError")
        self.assertEqual(self.record().provider, "GDELT")

    def test_free_sources_find_nothing(self) -> None:
        self.bot.free_news.research.return_value = FreeNewsResult(errors=["no latest results for `x`"])
        note = self.research()
        self.assertTrue(note.startswith(main.RESEARCH_SKIPPED_PREFIX), note)
        self.assertIn("found nothing (no latest results for `x`)", note)
        self.assertIsNone(self.record().provider)

    def test_free_sources_crash_does_not_fail(self) -> None:
        self.bot.free_news.research.side_effect = KeyError("bug")
        note = self.research()
        self.assertTrue(note.startswith(main.RESEARCH_SKIPPED_PREFIX), note)
        self.assertIn("free news search failed (KeyError)", note)

    def test_gdelt_off_earlier_skips_without_llm_call(self) -> None:
        self.bot.free_news.gdelt_disabled_reason = "GDELT HTTP 429 (rate limited)"
        note = self.research()
        self.assertIn("GDELT failed earlier in this run (GDELT HTTP 429 (rate limited))", note)
        self.writer.assert_not_awaited()
        self.bot.free_news.research.assert_not_awaited()

    def test_free_news_run_cap(self) -> None:
        self.guards.news_requests = 23  # 1 left < MIN_NEWS_REQUESTS_TO_START
        note = self.research()
        self.assertIn("free-news request cap was reached (23/24)", note)
        self.bot.free_news.research.assert_not_awaited()

    def test_researcher_created_from_guards(self) -> None:
        self.bot.free_news = None
        with mock.patch.object(main.FreeNewsResearcher, "research", mock.AsyncMock(return_value=found())):
            self.research()
        self.assertIsInstance(self.bot.free_news, main.FreeNewsResearcher)
        self.assertEqual(self.bot.free_news._try_charge, self.guards.try_charge_news_request)


class CommentTest(unittest.TestCase):
    def test_free_news_lines(self) -> None:
        record = main.ResearchRecord(
            provider="GDELT", queries=QUERIES, free_news=found(),
            notes=["AskNews not configured (no ASKNEWS_API_KEY)"],
        )
        text = "\n".join(main.research_header_lines(record))
        for part in [
            "*News research*: free news search, GDELT DOC 2.0 API (The GDELT Project, https://www.gdeltproject.org/)",
            "- Latest-news query (last 14 days): `Sudan famine IPC`",
            "- Archive query (last 3 months): `Sudan famine history`",
            "- GDELT search (latest): `Sudan famine IPC sourcelang:english`",
            "- Articles used (2, readable text for 1; listed with links in the research section): "
            "a.org (2026-10-30), b.org (2026-09-01)",
            "- Note: AskNews not configured (no ASKNEWS_API_KEY)",
        ]:
            self.assertIn(part, text)

    def test_asknews_and_none_lines(self) -> None:
        text = "\n".join(main.research_header_lines(main.ResearchRecord(provider="AskNews", queries=QUERIES)))
        self.assertIn("*News research*: AskNews", text)
        self.assertIn("- Latest news (last 48 h): `Sudan famine IPC`", text)
        failed = main.ResearchRecord(queries=QUERIES, free_news=FreeNewsResult(
            searches=[("latest", "q")], errors=["GDELT HTTP 429 (rate limited)"]))
        text = "\n".join(main.research_header_lines(failed))
        self.assertIn("*News research*: none", text)
        self.assertIn("- Search problems: GDELT HTTP 429 (rate limited)", text)
        self.assertIn("none", main.research_header_lines(None)[0])

    def test_posted_comment_has_research_lines_and_sources(self) -> None:
        bot = main.polypus(
            publish_reports_to_metaculus=True,
            predictions_per_research_report=3,
            required_successful_predictions=2 / 3,
            llms={
                "default": main.ensemble_llm(main.ENSEMBLE_MODELS[0]),
                "summarizer": main.free_openrouter_llm(0.3),
                "researcher": main.NEWS_RESEARCHER,
                "parser": main.free_openrouter_llm(0.0),
            },
        )
        bot.run_guards = RunGuards(max_llm_calls=100, max_metaculus_requests=0, max_news_requests=24)
        bot.free_news = mock.Mock(gdelt_disabled_reason=None)
        bot.free_news.research = mock.AsyncMock(return_value=found())

        async def fake_prediction(q, research):
            self.assertIn("Famine declared", research)  # forecasters get the articles
            return ReasonedPrediction(prediction_value=0.3, reasoning="because")

        with mock.patch.dict(os.environ, {"ASKNEWS_API_KEY": ""}), mock.patch.object(
            bot, "_make_prediction", side_effect=fake_prediction
        ), mock.patch.object(
            main.polypus, "_write_search_queries", mock.AsyncMock(return_value=QUERIES)
        ), mock.patch.object(
            GeneralLlm, "invoke", mock.AsyncMock(return_value="Summary of a.org and b.org.")
        ), mock.patch.object(BinaryReport, "publish_report_to_metaculus", mock.AsyncMock()):
            report = asyncio.run(bot.forecast_questions([question()], return_exceptions=True))[0]
        self.assertIsInstance(report, BinaryReport)
        comment = report.explanation
        self.assertIn("Bot version: v5.5 (multi-provider ensemble + critic, own CDF tails, repeated gpt-5-mini drafts, weekly updates, measured weather and price data, source page, news: Tavily + Exa + follow-up search + market APIs)", comment)
        self.assertIn("- Latest-news query (last 14 days): `Sudan famine IPC`", comment)
        self.assertIn("Source: [a.org](https://a.org/1)", comment)  # research section
        self.assertIn("Summary of a.org and b.org.", comment)  # research summary


def option_list_text(**probabilities: float) -> main.ParsedOptionList:
    return main.ParsedOptionList(
        predicted_options=[
            main.ParsedOption(option_name=name, probability=p) for name, p in probabilities.items()
        ]
    )


class RenormalizeTest(unittest.TestCase):
    def probabilities(self, parsed: main.ParsedOptionList) -> dict[str, float]:
        result, _ = main.renormalize_option_list(parsed)
        return {o.option_name: o.probability for o in result.predicted_options}

    def test_within_range_renormalized(self) -> None:
        # Nemotron Ultra's 0.95 on post 45330 (2026-10-29), rejected before v3.
        got = self.probabilities(option_list_text(Labour=0.35, National=0.5, Neither=0.05, Other=0.05))
        self.assertAlmostEqual(sum(got.values()), 1.0)
        self.assertAlmostEqual(got["Labour"], 0.35 / 0.95)
        self.assertAlmostEqual(got["National"], 0.5 / 0.95)
        _, total = main.renormalize_option_list(option_list_text(A=0.6, B=0.35))
        self.assertAlmostEqual(total, 0.95)

    def test_range_boundaries(self) -> None:
        for total in (0.85, 1.15):
            got = self.probabilities(option_list_text(A=total / 2, B=total / 2))
            self.assertAlmostEqual(got["A"], 0.5)
        for total in (0.84, 1.16, 0.0, 2.0):
            with self.subTest(total=total), self.assertRaises(ValueError):
                main.renormalize_option_list(option_list_text(A=total / 2, B=total / 2))
        with self.assertRaises(ValueError):
            main.renormalize_option_list(main.ParsedOptionList(predicted_options=[]))

    def test_minimum_option_probability(self) -> None:
        got = self.probabilities(option_list_text(A=0.9, B=0.0, C=0.0))
        self.assertAlmostEqual(got["B"], main.MC_MIN_OPTION_PROBABILITY)
        self.assertAlmostEqual(got["C"], main.MC_MIN_OPTION_PROBABILITY)
        self.assertAlmostEqual(sum(got.values()), 1.0)
        self.assertTrue(all(p >= main.MC_MIN_OPTION_PROBABILITY for p in got.values()))

    def forecast(self, parsed: main.ParsedOptionList):
        bot = main.polypus(
            publish_reports_to_metaculus=False,
            llms={
                "default": main.ensemble_llm(main.ENSEMBLE_MODELS[0]),
                "summarizer": main.free_openrouter_llm(0.3),
                "researcher": "no_research",
                "parser": main.free_openrouter_llm(0.0),
            },
        )
        q = MultipleChoiceQuestion(
            question_text="Which?", options=["A", "B", "C"], id_of_post=2,
            page_url="https://www.metaculus.com/questions/2",
        )

        async def run():
            main._current_forecaster.set(main.ensemble_llm(main.ENSEMBLE_MODELS[0]))
            return await bot._multiple_choice_prompt_to_forecast(q, "prompt")

        with mock.patch.object(GeneralLlm, "invoke", mock.AsyncMock(return_value="A: 50%...")), \
                mock.patch.object(main, "structure_output", mock.AsyncMock(return_value=parsed)) as parse:
            prediction = asyncio.run(run())
        self.assertIs(parse.call_args.kwargs["output_type"], main.ParsedOptionList)
        return prediction

    def test_forecast_renormalized_and_logged(self) -> None:
        with self.assertLogs(main.logger, level="WARNING") as logs:
            prediction = self.forecast(option_list_text(A=0.5, B=0.3, C=0.15))
        got = {o.option_name: o.probability for o in prediction.prediction_value.predicted_options}
        self.assertAlmostEqual(got["A"], 0.5 / 0.95)
        self.assertIn("Renormalized nvidia/nemotron-3-ultra-550b-a55b's option probabilities", logs.output[0])
        self.assertIn("summed to 0.9500", logs.output[0])

    def test_forecast_summing_to_one_not_logged(self) -> None:
        with mock.patch.object(main.logger, "warning") as warning:
            self.forecast(option_list_text(A=0.5, B=0.3, C=0.2))
        warning.assert_not_called()

    def test_forecast_far_off_rejected(self) -> None:
        # The model is dropped from the median (EnsembleRuleTest covers that).
        with self.assertRaises(ValueError):
            self.forecast(option_list_text(A=0.5, B=0.2, C=0.1))


if __name__ == "__main__":
    unittest.main()
