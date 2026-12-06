"""
Offline tests for --research-only (main.run_research_only) and RunGuards'
Metaculus read-only mode: only query writing, news research and the research
summary run, under the usual caps and the tournament lock; nothing is
forecast or posted. No network: Metaculus answers from a fake requests
transport, Tavily from an httpx MockTransport, the LLMs from a stub that
still goes through RunGuards' LLM counter.

Run: uv run python -m unittest discover -s tests -v
"""
import asyncio
import json
import os
import subprocess
import sys
import unittest
from datetime import date
from pathlib import Path
from unittest import mock

import httpx
import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import offline_env  # noqa: E402, F401  (before main: keeps the real Tavily key out)
import main  # noqa: E402
from bot_helpers import (  # noqa: E402
    LlmCallBudgetExceeded,
    MetaculusRateLimited,
    MetaculusWriteRefused,
    RunGuards,
    ScoredTournamentRefused,
)
from forecasting_tools import BinaryQuestion, BinaryReport, GeneralLlm  # noqa: E402
import tavily_news  # noqa: E402
from tavily_news import TavilyResearcher  # noqa: E402
from test_tavily import SAMPLE, FakeTavily, patch_send, results_json  # noqa: E402

TODAY = date(2026, 11, 4)
MARKET_JSON = json.dumps({"results": [{
    "title": "Famine declared in Sudan in 2026?", "url": "https://polymarket.com/event/sudan-famine-2026",
    "content": "Yes 34%", "published_date": "2026-11-03",
}]})


def question(n: int, project: int = 32977, slug: str = "bot-testing-area") -> BinaryQuestion:
    return BinaryQuestion(
        question_text=f"Question {n}?",
        id_of_post=n,
        page_url=f"https://www.metaculus.com/questions/{n}",
        default_project_id=project,
        tournament_slugs=[slug],
        resolution_criteria="rc",
        fine_print="fp",
    )


class FakeMetaculusClient:
    """Like MetaculusClient.get_question_by_post_id: one GET to metaculus.com per post."""

    def __init__(self, *questions: BinaryQuestion) -> None:
        self.questions = {q.id_of_post: q for q in questions}

    def get_question_by_post_id(self, post_id: int) -> BinaryQuestion:
        requests.get(f"https://www.metaculus.com/api/posts/{post_id}/", timeout=5)
        return self.questions[post_id]


async def fake_invoke(llm: GeneralLlm, prompt: str) -> str:
    await GeneralLlm._mockable_direct_call_to_model(llm, prompt)  # counted and capped by RunGuards
    if "LATEST: <query>" in prompt:
        return ("LATEST: Sudan famine declaration November 2026\nARCHIVE: history of famine declarations\n"
                "MARKET: Will famine be declared in Sudan in 2026?")
    return "Summary of the sources."


class ResearchOnlyTest(unittest.TestCase):
    def setUp(self) -> None:
        patch_send(self)
        self.sent: list[tuple[str, str]] = []  # Metaculus requests that got through

        def fake_request(session, method, url, *args, **kwargs):
            self.sent.append((method.upper(), url))
            response = requests.Response()
            response.status_code = 200
            return response

        for owner, name, value in [
            (requests.Session, "request", fake_request),
            (GeneralLlm, "_mockable_direct_call_to_model", mock.AsyncMock(return_value="ok")),
            (GeneralLlm, "invoke", fake_invoke),
            # Anything that forecasts or posts fails the test.
            (main.polypus, "_make_prediction", mock.AsyncMock(side_effect=AssertionError("forecast"))),
            (main.polypus, "forecast_questions", mock.AsyncMock(side_effect=AssertionError("forecast"))),
            (main.polypus, "_run_individual_question", mock.AsyncMock(side_effect=AssertionError("forecast"))),
            (BinaryReport, "publish_report_to_metaculus", mock.AsyncMock(side_effect=AssertionError("post"))),
        ]:
            patcher = mock.patch.object(owner, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = mock.patch.dict(os.environ, {"ASKNEWS_API_KEY": "", "TAVILY_API_KEY": "tvly-test-key"})
        patcher.start()
        self.addCleanup(patcher.stop)

    def bot(self, max_llm_calls: int = 30, max_metaculus_requests: int = 20,
            max_tavily_searches: int = 6) -> main.polypus:
        # The same guard settings as main.py, with the given per-run caps.
        self.guards = RunGuards(
            max_llm_calls=max_llm_calls,
            max_metaculus_requests=max_metaculus_requests,
            min_metaculus_interval=0,
            max_asknews_calls=0,
            max_asknews_calls_per_question=main.MAX_ASKNEWS_CALLS_PER_QUESTION,
            max_news_requests=0,
            max_news_requests_per_question=main.MAX_NEWS_REQUESTS_PER_QUESTION,
            max_tavily_searches=max_tavily_searches,
            max_tavily_searches_per_question=main.MAX_TAVILY_SEARCHES_PER_QUESTION,
        ).install()
        bot = main.polypus(
            publish_reports_to_metaculus=True,
            llms={
                "default": main.ensemble_llm(main.ENSEMBLE_MODELS[0]),
                "summarizer": main.free_openrouter_llm(0.3),
                "researcher": main.NEWS_RESEARCHER,
                "parser": main.free_openrouter_llm(0.0),
            },
        )
        bot.run_guards = self.guards
        self.web = FakeTavily(*[httpx.Response(200, text=SAMPLE), httpx.Response(200, text=MARKET_JSON),
                                httpx.Response(200, text=results_json("Background"))] * 2)
        bot.tavily = TavilyResearcher("tvly-test-key", self.guards.try_charge_tavily_search,
                                      transport=httpx.MockTransport(self.web), today=lambda: TODAY)
        return bot

    def run_research_only(self, bot: main.polypus, *questions: BinaryQuestion) -> list[str]:
        client = FakeMetaculusClient(*questions)
        return asyncio.run(main.run_research_only(bot, client, [q.id_of_post for q in questions]))

    def test_only_queries_research_and_summary(self) -> None:
        bot = self.bot()
        reports = self.run_research_only(bot, question(1), question(2))
        self.assertEqual(len(reports), 2)
        for n, report in enumerate(reports, 1):
            for part in [
                f"## Question {n}?",
                "*News research*: Tavily web search (basic search)",
                "- Latest-news query: `Sudan famine declaration November 2026`",
                "- Tavily search (latest): news since 2026-10-21: `Sudan famine declaration November 2026`",
                "- Market query: `Will famine be declared in Sudan in 2026?`",
                "- Tavily search (market): forecasting platforms: `Will famine be declared in Sudan in 2026?`",
                "- Tavily search (archive): general: `history of famine declarations`",
                "- Forecasting-platform pages found (1):",
                "- Sources used (",
                "Research summary:\nSummary of the sources.",
            ]:
                self.assertIn(part, report)
        # 1 query + 1 summary per question; no forecast, parse or post
        self.assertEqual(self.guards.llm_calls, 4)
        self.assertEqual(self.guards.tavily_searches, 6)
        self.assertTrue(all(b["exclude_domains"] == ["tavily.com"] for b in self.web.bodies))
        self.assertEqual([b.get("include_domains") for b in self.web.bodies],
                         [None, tavily_news.MARKET_DOMAINS, None] * 2)
        self.assertEqual([m for m, _ in self.sent], ["GET", "GET"])
        main.polypus._make_prediction.assert_not_awaited()
        main.polypus.forecast_questions.assert_not_awaited()
        BinaryReport.publish_report_to_metaculus.assert_not_awaited()
        self.assertFalse(bot.publish_reports_to_metaculus)
        self.assertTrue(self.guards.metaculus_read_only)
        self.assertEqual(main.classify_run([], self.guards).exit_code, 0)

    def test_metaculus_writes_refused_before_sending(self) -> None:
        self.bot()
        self.guards.metaculus_read_only = True
        for send in (requests.post, requests.put, requests.delete):
            with self.subTest(send=send.__name__), self.assertRaises(MetaculusWriteRefused):
                send("https://www.metaculus.com/api/questions/forecast/", json=[], timeout=5)
        self.assertEqual(self.sent, [])
        self.assertTrue(self.guards.budget_exceeded)  # would exit 1
        requests.get("https://www.metaculus.com/api/posts/1/", timeout=5)
        self.assertEqual(self.sent, [("GET", "https://www.metaculus.com/api/posts/1/")])

    def test_writes_allowed_in_normal_runs(self) -> None:
        self.bot()
        requests.post("https://www.metaculus.com/api/comments/create/", json={}, timeout=5)
        self.assertEqual([m for m, _ in self.sent], ["POST"])

    def test_tavily_cap_holds(self) -> None:
        bot = self.bot(max_tavily_searches=3)
        reports = self.run_research_only(bot, question(1), question(2))
        self.assertEqual(self.guards.tavily_searches, 3)
        self.assertEqual(len(self.web.bodies), 3)
        self.assertIn("Tavily search cap reached (3/3 used)", reports[1])
        self.assertIn(main.RESEARCH_SKIPPED_PREFIX, reports[1])  # free-news cap 0 here too
        self.assertEqual(self.guards.llm_calls, 2)  # no query or summary call for question 2

    def test_llm_cap_aborts(self) -> None:
        bot = self.bot(max_llm_calls=1)
        with self.assertRaises(LlmCallBudgetExceeded):
            self.run_research_only(bot, question(1))
        self.assertEqual(self.guards.llm_calls, 1)
        self.assertTrue(self.guards.budget_exceeded)

    def test_metaculus_cap_holds(self) -> None:
        bot = self.bot(max_metaculus_requests=1)
        with self.assertRaises(MetaculusRateLimited):
            self.run_research_only(bot, question(1), question(2))
        self.assertEqual(len(self.sent), 1)
        self.assertTrue(self.guards.budget_exceeded)

    def test_scored_tournament_refused(self) -> None:
        bot = self.bot()
        with self.assertRaises(ScoredTournamentRefused):
            self.run_research_only(bot, question(1, project=33121, slug="fall-futureeval-2026"))
        self.assertEqual((self.guards.llm_calls, self.guards.tavily_searches), (0, 0))


class CommandLineTest(unittest.TestCase):
    """Argument checks run before any key is read or request sent."""

    def run_main(self, *args: str) -> subprocess.CompletedProcess:
        # Set-but-empty keys: main.py's load_dotenv() never overrides them.
        env = {**os.environ, "METACULUS_TOKEN": "", "OPENROUTER_API_KEY": "", "TAVILY_API_KEY": "",
               "ASKNEWS_API_KEY": ""}
        return subprocess.run([sys.executable, "main.py", *args], cwd=REPO_ROOT, env=env,
                              capture_output=True, text=True, timeout=120, check=False)

    def test_several_posts_only_with_research_only(self) -> None:
        result = self.run_main("--post-id", "1", "2")
        self.assertEqual(result.returncode, 2)
        self.assertIn("only allowed with --research-only", result.stderr)

    def test_research_only_needs_posts(self) -> None:
        result = self.run_main("--research-only")
        self.assertEqual(result.returncode, 2)
        self.assertIn("--research-only needs --post-id", result.stderr)


if __name__ == "__main__":
    unittest.main()
