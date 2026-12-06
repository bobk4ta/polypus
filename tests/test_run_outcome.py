"""
Offline tests for the unattended Cup run: AskNews errors never fail the run
(and turn AskNews off for the rest of it), skipped questions exit 0 and are
listed in the job summary, real problems exit 1. No network: AskNews
responses come from a patched httpx transport, forecasts are mocked.

Run: uv run python -m unittest discover -s tests -v
"""
import asyncio
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

import httpx
import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import offline_env  # noqa: E402, F401  (before main: keeps the real Tavily key out)
import main  # noqa: E402
from bot_helpers import (  # noqa: E402
    MetaculusRateLimited,
    ScoredTournamentRefused,
    RunGuards,
    check_environment,
)
from forecasting_tools import BinaryQuestion, BinaryReport, GeneralLlm, ReasonedPrediction  # noqa: E402
from free_news import FreeNewsResult, NewsItem  # noqa: E402


def patch_globals(test: unittest.TestCase) -> None:
    # RunGuards.install() patches these process-wide; restore them afterwards.
    for owner, name in [
        (httpx.AsyncClient, "send"),
        (httpx.Client, "send"),
        (requests.Session, "request"),
        (GeneralLlm, "_mockable_direct_call_to_model"),
    ]:
        patcher = mock.patch.object(owner, name, getattr(owner, name))
        patcher.start()
        test.addCleanup(patcher.stop)


def question(n: int) -> BinaryQuestion:
    return BinaryQuestion(
        question_text=f"Question {n}?",
        id_of_post=n,
        page_url=f"https://www.metaculus.com/questions/{n}",
        default_project_id=32977,
        tournament_slugs=["bot-testing-area"],
        resolution_criteria="rc",
        fine_print="fp",
    )


def free_result(found: bool = True) -> FreeNewsResult:
    result = FreeNewsResult(searches=[("latest", "a sourcelang:english")])
    if found:
        result.items = [NewsItem("Headline", "https://n.org/1", "n.org", "2026-11-01", "latest", 0)]
    else:
        result.errors = ["GDELT HTTP 429 (rate limited)"]
    return result


class AskNewsErrorTest(unittest.TestCase):
    """Any AskNews error: the free sources take over in the same run, AskNews isn't called again."""

    def setUp(self) -> None:
        patch_globals(self)
        self.guards = RunGuards(
            max_llm_calls=100,
            max_metaculus_requests=0,
            max_asknews_calls=14,
            max_asknews_calls_per_question=main.MAX_ASKNEWS_CALLS_PER_QUESTION,
            max_news_requests=24,
            max_news_requests_per_question=main.MAX_NEWS_REQUESTS_PER_QUESTION,
        ).install()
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
        # The free sources are mocked here (test_free_news.py covers them).
        self.bot.free_news = mock.Mock(gdelt_disabled_reason=None)
        self.bot.free_news.research = mock.AsyncMock(return_value=free_result())
        self.sent: list[str] = []
        env = mock.patch.dict(os.environ, {"ASKNEWS_API_KEY": "test-key"})
        env.start()
        self.addCleanup(env.stop)

    def research_with_response(self, response: httpx.Response) -> list[str]:
        """Research two questions; AskNews always answers `response`."""

        async def transport(_self, request: httpx.Request) -> httpx.Response:
            self.sent.append(request.url.path)
            response.request = request
            return response

        query_writer = mock.AsyncMock(return_value="LATEST: a\nARCHIVE: b")
        with mock.patch.object(
            httpx.AsyncHTTPTransport, "handle_async_request", transport
        ), mock.patch.object(GeneralLlm, "invoke", query_writer):
            research = [asyncio.run(self.bot.run_research(question(n))) for n in (1, 2)]
        self.assertEqual(query_writer.await_count, 2)  # one query-writer call per question
        return research

    def check_turned_off(self, response: httpx.Response) -> None:
        first, second = self.research_with_response(response)
        self.assertEqual(self.sent, ["/v1/news/search"])  # one request, then never again
        expected = free_result().text
        self.assertEqual([first, second], [expected, expected])  # free sources, same question
        self.assertEqual(self.bot.free_news.research.await_count, 2)
        self.bot.free_news.research.assert_awaited_with("a", "b")
        reason = self.bot.asknews_disabled_reason
        self.assertIsNotNone(reason)
        records = self.bot._research_records
        self.assertEqual(records[question(1).page_url].provider, "GDELT")
        self.assertEqual(
            records[question(1).page_url].notes,
            [f"AskNews failed ({reason}); free sources tried", "Tavily not configured (no TAVILY_API_KEY)"],
        )
        self.assertEqual(
            records[question(2).page_url].notes,
            [f"AskNews failed earlier in this run ({reason})", "Tavily not configured (no TAVILY_API_KEY)"],
        )
        self.assertFalse(self.guards.budget_exceeded)

    def test_auth_error(self) -> None:
        self.check_turned_off(httpx.Response(401, json={"code": 401000, "detail": "Unauthorized"}))
        self.assertEqual(self.bot.asknews_disabled_reason, "UnauthorizedError")

    def test_quota_exhausted(self) -> None:
        self.check_turned_off(httpx.Response(403, json={"code": 403011, "detail": "Out of calls"}))

    def test_rate_limited(self) -> None:
        self.check_turned_off(httpx.Response(429, json={"code": 429000, "detail": "Slow down"}))

    def test_server_error_without_json(self) -> None:
        self.check_turned_off(httpx.Response(502, text="<html>Bad gateway</html>"))

    def test_network_error(self) -> None:
        async def transport(_self, request: httpx.Request) -> httpx.Response:
            self.sent.append(request.url.path)
            raise httpx.ConnectError("unreachable", request=request)

        with mock.patch.object(
            httpx.AsyncHTTPTransport, "handle_async_request", transport
        ), mock.patch.object(GeneralLlm, "invoke", mock.AsyncMock(return_value="")):
            research = [asyncio.run(self.bot.run_research(question(n))) for n in (1, 2)]
        self.assertEqual(research, [free_result().text] * 2)
        self.assertEqual(self.bot.asknews_disabled_reason, "ConnectError")
        self.assertFalse(self.guards.budget_exceeded)

    def test_asknews_and_free_sources_fail(self) -> None:
        self.bot.free_news.research.return_value = free_result(found=False)
        first, _ = self.research_with_response(
            httpx.Response(401, json={"code": 401000, "detail": "Unauthorized"})
        )
        self.assertTrue(first.startswith(main.RESEARCH_SKIPPED_PREFIX), first)
        self.assertIn("AskNews failed (UnauthorizedError)", first)
        self.assertIn("GDELT HTTP 429 (rate limited)", first)
        # The note goes into the comment as-is (no summary LLM call).
        self.assertEqual(asyncio.run(self.bot.summarize_research(question(1), first)), first)

    def test_own_cap_refusal_is_a_cap_breach(self) -> None:
        # The budget check before a question normally prevents this; if the
        # guard has to refuse, the forecast still goes ahead but the run exits 1.
        self.guards.max_asknews_calls_per_question = 0
        research = self.research_with_response(httpx.Response(200, json={}))
        self.assertEqual(self.sent, [])
        self.assertEqual(research[0], free_result().text)
        self.assertTrue(self.guards.budget_exceeded)
        self.assertEqual(main.classify_run([], self.guards).exit_code, 1)


class RunOutcomeTest(unittest.TestCase):
    """Exit code: 0 for posted / skipped / planned 429 stop; 1 for real problems."""

    def setUp(self) -> None:
        self.guards = RunGuards(max_llm_calls=30, max_metaculus_requests=20)

    def reports(self, forecasts_per_question: list[dict[str, float | Exception]]) -> list:
        """Real forecasting-tools reports (and exception wrapping) for mocked model outcomes."""
        bot = main.polypus(
            publish_reports_to_metaculus=True,
            predictions_per_research_report=len(main.ENSEMBLE_MODELS),
            required_successful_predictions=main.MIN_ENSEMBLE_MODELS / len(main.ENSEMBLE_MODELS),
            llms={
                "default": main.ensemble_llm(main.ENSEMBLE_MODELS[0]),
                "summarizer": main.free_openrouter_llm(0.3),
                "researcher": "no_research",
                "parser": main.free_openrouter_llm(0.0),
            },
        )
        questions = [question(n) for n in range(1, len(forecasts_per_question) + 1)]
        by_url = {q.page_url: f for q, f in zip(questions, forecasts_per_question)}

        async def fake_prediction(q, research):
            model = main._current_forecaster.get().model.removeprefix("openrouter/")
            outcome = by_url[q.page_url][model]
            if isinstance(outcome, BaseException):
                raise outcome
            return ReasonedPrediction(prediction_value=outcome, reasoning="because")

        with mock.patch.object(bot, "_make_prediction", side_effect=fake_prediction), mock.patch.object(
            bot, "summarize_research", mock.AsyncMock(return_value="summary")
        ), mock.patch.object(BinaryReport, "publish_report_to_metaculus", mock.AsyncMock()):
            return asyncio.run(bot.forecast_questions(questions, return_exceptions=True))

    @staticmethod
    def outcomes(*values: float | Exception) -> dict[str, float | Exception]:
        return dict(zip(main.ENSEMBLE_MODELS, values, strict=True))

    def test_partly_skipped_run_succeeds(self) -> None:
        reports = self.reports(
            [
                self.outcomes(0.2, 0.3, 0.4),
                self.outcomes(0.2, ValueError("unparseable"), TimeoutError()),
            ]
        )
        outcome = main.classify_run(reports, self.guards)
        self.assertEqual(outcome.exit_code, 0, outcome.problems)
        self.assertEqual(outcome.posted, ["https://www.metaculus.com/questions/1"])
        self.assertEqual(len(outcome.skipped), 1)
        url, why = outcome.skipped[0]
        self.assertEqual(url, "https://www.metaculus.com/questions/2")
        self.assertIn("ValueError", why)
        self.assertIn("TimeoutError", why)
        summary = main.run_summary_markdown(outcome, self.guards, None)
        self.assertIn("succeeded", summary)
        self.assertIn("Skipped (1)", summary)
        self.assertIn("https://www.metaculus.com/questions/2", summary)

    def test_all_attempted_skipped_fails(self) -> None:
        down = self.outcomes(TimeoutError(), TimeoutError(), 0.5)
        outcome = main.classify_run(self.reports([down, down]), self.guards)
        self.assertEqual(len(outcome.skipped), 2)
        self.assertEqual(outcome.exit_code, 1)
        self.assertIn("free models may be down", outcome.problems[0])

    def test_openrouter_auth_error_fails(self) -> None:
        import litellm

        rejected = litellm.AuthenticationError(
            message="No auth credentials found", llm_provider="openrouter", model="m"
        )
        reports = self.reports([self.outcomes(0.2, 0.3, 0.4), self.outcomes(rejected, rejected, 0.5)])
        outcome = main.classify_run(reports, self.guards)
        self.assertEqual(outcome.skipped, [])
        self.assertEqual(outcome.exit_code, 1)
        self.assertIn("OpenRouter auth error", outcome.problems[0])

    def test_no_new_questions_succeeds(self) -> None:
        self.assertEqual(main.classify_run([], self.guards).exit_code, 0)

    def test_asknews_off_does_not_fail(self) -> None:
        outcome = main.classify_run(self.reports([self.outcomes(0.2, 0.3, 0.4)]), self.guards)
        self.assertEqual(outcome.exit_code, 0)
        summary = main.run_summary_markdown(outcome, self.guards, "RateLimitExceededError")
        self.assertIn("turned off after an error (RateLimitExceededError)", summary)
        self.assertIn("**Free news (GDELT, last resort)**: not used this run", summary)

    def test_planned_metaculus_429_stop_succeeds(self) -> None:
        self.guards.metaculus_rate_limited = True
        stop = MetaculusRateLimited("Metaculus returned 429; stopping without retry")
        outcome = main.classify_run(
            self.reports([self.outcomes(0.2, 0.3, 0.4)]) + [stop], self.guards
        )
        self.assertEqual(outcome.exit_code, 0, outcome.problems)
        self.assertTrue(outcome.stopped_on_metaculus_429)
        self.assertIn("429", main.run_summary_markdown(outcome, self.guards, None))

    def test_metaculus_request_cap_fails(self) -> None:
        self.guards.budget_exceeded = True  # set by the guard when the cap refuses
        outcome = main.classify_run([MetaculusRateLimited("cap of 20 reached")], self.guards)
        self.assertEqual(outcome.exit_code, 1)

    def test_other_errors_fail(self) -> None:
        metaculus_error = requests.HTTPError("403 Forbidden for url: /api/questions/forecast/")
        for error in [metaculus_error, RuntimeError("bug"), ScoredTournamentRefused("no")]:
            with self.subTest(error=error):
                outcome = main.classify_run([error], self.guards)
                self.assertEqual(outcome.exit_code, 1)
                self.assertIn("failed", main.run_summary_markdown(outcome, self.guards, None))

    def test_llm_cap_fails(self) -> None:
        self.guards.budget_exceeded = True
        outcome = main.classify_run(self.reports([self.outcomes(0.2, 0.3, 0.4)]), self.guards)
        self.assertEqual(outcome.exit_code, 1)


class MetaculusStopTest(unittest.TestCase):
    def test_no_request_after_429(self) -> None:
        patch_globals(self)
        sent: list[str] = []

        def fake_request(session, method, url, *args, **kwargs):
            sent.append(url)
            response = requests.Response()
            response.status_code = 429
            return response

        with mock.patch.object(requests.Session, "request", fake_request):
            guards = RunGuards(
                max_llm_calls=0, max_metaculus_requests=20, min_metaculus_interval=0
            ).install()
            session = requests.Session()
            with self.assertRaises(MetaculusRateLimited):
                session.get("https://www.metaculus.com/api/posts/")
            with self.assertRaises(MetaculusRateLimited):
                session.get("https://www.metaculus.com/api/posts/")
        self.assertEqual(len(sent), 1)
        self.assertTrue(guards.metaculus_rate_limited)
        self.assertFalse(guards.budget_exceeded)


class EnvironmentTest(unittest.TestCase):
    def test_missing_keys_exit_1(self) -> None:
        for missing in ["METACULUS_TOKEN", "OPENROUTER_API_KEY"]:
            env = {"METACULUS_TOKEN": "t", "OPENROUTER_API_KEY": "k"}
            del env[missing]
            with self.subTest(missing=missing), mock.patch.dict(os.environ, env, clear=True):
                with self.assertRaises(SystemExit) as raised, mock.patch("builtins.print"):
                    check_environment(strict=True)
                self.assertEqual(raised.exception.code, 1)


if __name__ == "__main__":
    unittest.main()
