"""
Offline tests for the per-run AskNews call cap (RunGuards in bot_helpers.py)
and the research-skipped path in main.py. No network: AskNews requests go to
an httpx MockTransport.

Run: uv run python -m unittest discover -s tests -v
"""
import asyncio
import sys
import unittest
from pathlib import Path
from unittest import mock

import httpx
import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import offline_env  # noqa: E402, F401  (before main: keeps the real Tavily key out)
from bot_helpers import (  # noqa: E402
    AskNewsBudgetExceeded,
    RunGuards,
    asknews_request_cost,
)

SEARCH = "https://api.asknews.app/v1/news/search"


class AskNewsCostTest(unittest.TestCase):
    def test_costs(self) -> None:
        self.assertEqual(asknews_request_cost("/v1/news/search", {"strategy": "latest news"}), 1)
        self.assertEqual(
            asknews_request_cost("/v1/news/search", {"strategy": "latest news", "historical": "true"}), 5
        )
        self.assertEqual(asknews_request_cost("/v1/news/search", {"strategy": "news knowledge"}), 5)
        self.assertEqual(asknews_request_cost("/v1/news/search", {}), 5)

    def test_other_endpoints_refused(self) -> None:
        with self.assertRaises(AskNewsBudgetExceeded):
            asknews_request_cost("/v1/chat/deepnews", {})


class AskNewsCapTest(unittest.TestCase):
    def setUp(self) -> None:
        from forecasting_tools import GeneralLlm

        # install() patches these process-wide; restore them afterwards.
        for owner, name in [
            (httpx.AsyncClient, "send"),
            (httpx.Client, "send"),
            (requests.Session, "request"),
            (GeneralLlm, "_mockable_direct_call_to_model"),
        ]:
            patcher = mock.patch.object(owner, name, getattr(owner, name))
            patcher.start()
            self.addCleanup(patcher.stop)
        self.sent: list[str] = []
        self.guards = RunGuards(max_llm_calls=0, max_metaculus_requests=0, max_asknews_calls=7).install()

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.sent.append(request.url.params.get("strategy", ""))
        return httpx.Response(200, json={})

    def test_cap_refuses_before_sending(self) -> None:
        async def run() -> None:
            async with httpx.AsyncClient(transport=httpx.MockTransport(self.handler)) as client:
                await client.get(SEARCH, params={"strategy": "latest news"})  # 1
                await client.get(SEARCH, params={"strategy": "news knowledge"})  # 6
                await client.get(SEARCH, params={"strategy": "latest news"})  # 7
                with self.assertRaises(AskNewsBudgetExceeded):
                    await client.get(SEARCH, params={"strategy": "latest news"})  # 8 > 7

        asyncio.run(run())
        self.assertEqual(self.sent, ["latest news", "news knowledge", "latest news"])
        self.assertEqual(self.guards.asknews_calls, 7)

    def test_per_question_cap(self) -> None:
        self.guards.max_asknews_calls = 100
        self.guards.max_asknews_calls_per_question = 7

        async def run() -> None:
            async with httpx.AsyncClient(transport=httpx.MockTransport(self.handler)) as client:
                self.guards.start_asknews_question()
                await client.get(SEARCH, params={"strategy": "latest news"})  # 1
                await client.get(SEARCH, params={"strategy": "news knowledge"})  # 6
                await client.get(SEARCH, params={"strategy": "latest news"})  # 7
                with self.assertRaises(AskNewsBudgetExceeded):
                    await client.get(SEARCH, params={"strategy": "latest news"})  # 8 > 7
                self.guards.start_asknews_question()  # next question starts at 0
                await client.get(SEARCH, params={"strategy": "news knowledge"})

        asyncio.run(run())
        self.assertEqual(self.guards.asknews_calls, 12)

    def make_bot(self):
        import main

        bot = main.polypus(
            publish_reports_to_metaculus=False,
            llms={
                "default": main.ensemble_llm(main.ENSEMBLE_MODELS[0]),
                "summarizer": main.free_openrouter_llm(0.3),
                "researcher": "asknews/news-summaries",
                "parser": main.free_openrouter_llm(0.0),
            },
        )
        bot.run_guards = self.guards
        return bot

    def with_asknews_key(self) -> None:
        import os

        env = mock.patch.dict(os.environ, {"ASKNEWS_API_KEY": "test-key"})
        env.start()
        self.addCleanup(env.stop)

    def test_asknews_cap_short_falls_back_to_free_sources(self) -> None:
        import main
        from free_news import FreeNewsResult, NewsItem

        self.with_asknews_key()
        bot = self.make_bot()
        self.guards.asknews_calls = 7  # none left (step 37: one call a question)
        self.guards.max_news_requests = 24
        found = FreeNewsResult(items=[NewsItem("H", "https://n.org/1", "n.org", "2026-11-01", "latest", 0)])
        bot.free_news = mock.Mock(gdelt_disabled_reason=None)
        bot.free_news.research = mock.AsyncMock(return_value=found)
        question = mock.Mock(question_text="q", page_url="u")
        with mock.patch.object(
            main.polypus, "_search_asknews", side_effect=AssertionError("searched")
        ), mock.patch.object(
            main.polypus, "_write_search_queries",
            mock.AsyncMock(return_value=main.SearchQueries("l", "a")),
        ) as writer:
            research = asyncio.run(bot._run_news_research(question))
        self.assertEqual(research, found.text)
        writer.assert_awaited_once()
        bot.free_news.research.assert_awaited_once_with("l", "a")
        self.assertIn("AskNews call cap reached (7/7 used", bot._research_records["u"].notes[0])

    def test_research_skipped_when_no_source_can_run(self) -> None:
        import main

        self.with_asknews_key()
        bot = self.make_bot()
        self.guards.asknews_calls = 7  # none left (step 37: one call a question)
        self.guards.max_news_requests = main.MIN_NEWS_REQUESTS_TO_START - 1
        question = mock.Mock(question_text="q", page_url="u")
        with mock.patch.object(
            main.polypus, "_search_asknews", side_effect=AssertionError("searched")
        ), mock.patch.object(
            main.polypus, "_write_search_queries", side_effect=AssertionError("LLM call")
        ):
            research = asyncio.run(bot._run_news_research(question))
        self.assertTrue(research.startswith(main.RESEARCH_SKIPPED_PREFIX))
        self.assertIn("AskNews call cap reached", research)
        self.assertIn("free-news request cap was reached", research)
        self.assertIn("without news research", research)
        # The note is posted as-is, without an LLM summary call.
        self.assertEqual(asyncio.run(bot.summarize_research(question, research)), research)

    def test_research_uses_written_queries(self) -> None:
        import main

        self.with_asknews_key()
        bot = self.make_bot()
        question = mock.Mock(
            question_text="Will X happen?", page_url="u", resolution_criteria="rc", fine_print="fp"
        )
        llm = mock.AsyncMock(return_value="LATEST: x news this week\n**ARCHIVE:** x history base rate")
        searched = mock.AsyncMock(return_value=("articles", 3))
        with mock.patch.object(main.GeneralLlm, "invoke", llm), mock.patch.object(
            main.polypus, "_search_asknews", searched
        ):
            research = asyncio.run(bot._run_news_research(question))
        self.assertEqual(research, "articles")
        prompt = llm.call_args.args[0]
        for part in ["Will X happen?", "rc", "fp"]:
            self.assertIn(part, prompt)
        queries = searched.call_args.args[0]
        self.assertEqual(
            (queries.latest, queries.archive), ("x news this week", "x history base rate")
        )
        record = bot._research_records["u"]
        self.assertEqual((record.provider, record.queries), ("AskNews", queries))

    def test_query_writer_failure_falls_back_to_question_text(self) -> None:
        import main

        bot = self.make_bot()
        question = mock.Mock(question_text="Will X happen?", resolution_criteria="", fine_print="")
        with mock.patch.object(main.GeneralLlm, "invoke", side_effect=TimeoutError()):
            queries = asyncio.run(bot._write_search_queries(question))
        self.assertEqual((queries.latest, queries.archive), ("Will X happen?", "Will X happen?"))
        self.assertTrue(queries.note)


class SearchQueryParseTest(unittest.TestCase):
    def test_parse(self) -> None:
        import main

        q = main.parse_search_queries("Sure!\nLATEST: a b c\nARCHIVE: \"d e\"\nMARKET: Will g happen?\n", fallback="f")
        self.assertEqual(q, main.SearchQueries("a b c", "d e", "", "Will g happen?"))
        # No MARKET line: the question text is the market query.
        q = main.parse_search_queries("LATEST: a\nARCHIVE: d\n", fallback="f")
        self.assertEqual((q.latest, q.archive, q.market), ("a", "d", "f"))
        self.assertIn("no market query", q.note)
        q = main.parse_search_queries("- **latest**: a\n", fallback="f")
        self.assertEqual((q.latest, q.archive), ("a", "f"))
        self.assertTrue(q.note)
        q = main.parse_search_queries("LATEST: " + "x" * 500 + "\nARCHIVE: y", fallback="f")
        self.assertEqual(len(q.latest), main.MAX_SEARCH_QUERY_CHARS)


if __name__ == "__main__":
    unittest.main()
