"""
Offline tests for v4's Tavily research (tavily_news.py, RunGuards' Tavily caps
and request check, polypus._try_tavily) and the research order AskNews ->
Tavily -> GDELT (one request) -> none. No network: Tavily answers from an
httpx MockTransport; AskNews, GDELT and the LLMs are mocked.

Run: uv run python -m unittest discover -s tests -v
"""
import asyncio
import json
import os
import re
import sys
import unittest
from datetime import date
from pathlib import Path
from unittest import mock

import httpx
import requests
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import offline_env  # noqa: E402, F401  (before main: keeps the real Tavily key out)
import main  # noqa: E402
import free_news  # noqa: E402
import tavily_news  # noqa: E402
from bot_helpers import RunGuards, TavilyRequestRefused  # noqa: E402
from forecasting_tools import BinaryQuestion, BinaryReport, GeneralLlm, ReasonedPrediction  # noqa: E402
from free_news import FreeNewsResult, NewsItem  # noqa: E402
from tavily_news import TavilyError, TavilyResearcher  # noqa: E402

FIXTURES = REPO_ROOT / "tests" / "fixtures"
# Real responses from the 2026-11-04 verification run (post 43327): the
# latest-news query as a news search and the archive query as a general search.
SAMPLE = (FIXTURES / "tavily_search_news.json").read_text()
GENERAL_SAMPLE = (FIXTURES / "tavily_search_general.json").read_text()
TODAY = date(2026, 11, 4)
QUERIES = main.SearchQueries("Sudan famine IPC El Fasher", "Sudan famine declaration history")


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


def results_json(*titles: str) -> str:
    return json.dumps({
        "query": "q",
        "results": [
            {"title": t, "url": f"https://www.example{n}.org/a", "content": f"About {t}.",
             "score": 0.5, "published_date": "Mon, 02 Nov 2026 10:00:00 GMT"}
            for n, t in enumerate(titles)
        ],
        "response_time": 1.0,
    })


class FakeTavily:
    """MockTransport handler: answers each request from a queue, records what was sent."""

    def __init__(self, *responses: httpx.Response) -> None:
        self.responses = list(responses)
        self.bodies: list[dict] = []
        self.auth: list[str] = []
        self.paths: list[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.paths.append(request.url.path)
        self.bodies.append(json.loads(request.content))
        self.auth.append(request.headers.get("authorization", ""))
        return self.responses.pop(0)


def patch_send(test: unittest.TestCase) -> None:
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


############################## PARSER ##############################


class ParserTest(unittest.TestCase):
    def test_saved_samples(self) -> None:
        for sample, kind in ((SAMPLE, "latest"), (GENERAL_SAMPLE, "archive")):
            with self.subTest(kind=kind):
                items = tavily_news.parse_tavily_response(200, sample, kind)
                data = json.loads(sample)
                self.assertEqual(len(items), len(data["results"]))
                self.assertEqual([i.title for i in items], [" ".join(r["title"].split()) for r in data["results"]])
                self.assertEqual([i.rank for i in items], list(range(len(items))))  # Tavily's order
                for item, raw in zip(items, data["results"]):
                    self.assertEqual(item.url, raw["url"])
                    self.assertFalse(item.domain.startswith("www."))
                    self.assertIn(item.domain, raw["url"])
                    # published_date is missing or null for some results
                    self.assertRegex(item.date, r"^\d{4}-\d{2}-\d{2}$" if raw.get("published_date") else r"^$")
                    self.assertEqual(item.kind, kind)
                    self.assertTrue(item.text)
                    self.assertLessEqual(len(item.text), free_news.MAX_EXCERPT_CHARS + 2)
        latest = tavily_news.parse_tavily_response(200, SAMPLE, "latest")
        self.assertEqual((latest[0].domain, latest[0].date), ("harbour-gazette.example", "2026-10-26"))
        self.assertEqual((latest[1].domain, latest[1].date), ("ferry-facts.example", ""))
        archive = tavily_news.parse_tavily_response(200, GENERAL_SAMPLE, "archive")
        self.assertEqual((archive[0].domain, archive[0].date), ("lake-history.example", "2016-07-04"))

    def test_dates(self) -> None:
        parse = tavily_news.parse_published_date
        self.assertEqual(parse("Tue, 11 Mar 2025 17:00:00 GMT"), "2025-03-11")
        self.assertEqual(parse("2026-10-30T08:15:00Z"), "2026-10-30")
        self.assertEqual(parse("2026-10-30"), "2026-10-30")
        for value in (None, "", "sometime", 12):
            self.assertEqual(parse(value), "")

    def test_bad_results_skipped_and_long_content_cut(self) -> None:
        body = json.dumps({"results": [
            {"title": "", "url": "https://a.org/1", "content": "x"},
            {"title": "No URL", "url": "ftp://a.org/2", "content": "x"},
            "not a dict",
            {"title": "  Spaced\n title ", "url": "https://www.b.org/3", "content": "word " * 1000},
        ]})
        items = tavily_news.parse_tavily_response(200, body, "archive")
        self.assertEqual([(i.title, i.domain, i.date, i.rank) for i in items], [("Spaced title", "b.org", "", 0)])
        self.assertTrue(items[0].text.endswith(" …"))
        self.assertLessEqual(len(items[0].text), free_news.MAX_EXCERPT_CHARS + 2)

    def test_no_results(self) -> None:
        self.assertEqual(tavily_news.parse_tavily_response(200, '{"results": []}', "latest"), [])

    def test_errors(self) -> None:
        detail = '{"detail": {"error": "This request exceeds your plan\'s set usage limit. Contact support@tavily.com"}}'
        for status, label in [
            (401, "invalid or missing API key"),
            (429, "rate limited"),
            (432, "plan usage limit reached"),
            (433, "pay-as-you-go limit reached"),
            (434, "flex tier capacity exceeded"),
            (400, "bad request"),
            (500, "server error"),
            (503, "server error"),
            (418, "error"),
        ]:
            with self.subTest(status=status), self.assertRaises(TavilyError) as caught:
                tavily_news.parse_tavily_response(status, detail, "latest")
            self.assertEqual(str(caught.exception), f"Tavily HTTP {status} ({label})")
            self.assertNotIn("support@", str(caught.exception))  # goes into the comment
        for body in ("<html>Bad gateway</html>", "[]", '{"results": "x"}', '{"answer": "a"}'):
            with self.subTest(body=body), self.assertRaises(TavilyError):
                tavily_news.parse_tavily_response(200, body, "latest")

    def test_research_text_and_selection(self) -> None:
        result = tavily_news.TavilyResult(items=free_news.select_items(
            tavily_news.parse_tavily_response(200, results_json("L1", "L2"), "latest"),
            tavily_news.parse_tavily_response(200, results_json("A1", "L1"), "archive"),
            terms=[],
        ))
        # Duplicates (same URL) keep the latest-news copy; Tavily's order is kept.
        self.assertEqual([(i.title, i.kind) for i in result.items], [("L1", "latest"), ("L2", "latest")])
        text = result.text
        self.assertIn("(Tavily web search)", text)
        self.assertIn("*Latest news (last 14 days):*", text)
        self.assertIn("**L1**\nAbout L1.\nPublished: 2026-11-02\nSource: [example0.org](https://www.example0.org/a)", text)


############################## REQUESTS AND CAPS ##############################


class RequestBodyTest(unittest.TestCase):
    def test_latest_is_recent_news_and_archive_is_general(self) -> None:
        latest = tavily_news.search_body("Sudan famine", "latest", TODAY)
        archive = tavily_news.search_body("Sudan history", "archive", TODAY)
        for body in (latest, archive):
            self.assertEqual(body["search_depth"], "basic")  # 1 credit
            for key in ("auto_parameters", "include_answer", "include_raw_content", "include_images"):
                self.assertIs(body[key], False)
            self.assertNotIn("max_age_hours", body)
            self.assertEqual(body["exclude_domains"], ["tavily.com"])  # no credit cost
            self.assertIsNone(tavily_news.basic_search_problem("/search", body))
        self.assertEqual((latest["topic"], latest["start_date"]), ("news", "2026-10-21"))
        self.assertEqual(archive["topic"], "general")
        self.assertNotIn("start_date", archive)
        self.assertEqual(tavily_news.describe_search(latest), "news since 2026-10-21: `Sudan famine`")
        self.assertEqual(tavily_news.describe_search(archive), "general: `Sudan history`")

    def test_anything_costlier_is_a_problem(self) -> None:
        body = tavily_news.search_body("q", "latest", TODAY)
        problem = tavily_news.basic_search_problem
        self.assertIn("only /search", problem("/extract", body))
        self.assertIn("only /search", problem("/crawl", body))
        self.assertIn("only /search", problem("/research", body))
        self.assertIn("search_depth", problem("/search", {**body, "search_depth": "advanced"}))
        self.assertIn("auto_parameters", problem("/search", {**body, "auto_parameters": True}))
        self.assertIn("include_answer", problem("/search", {**body, "include_answer": "advanced"}))
        self.assertIn("include_raw_content", problem("/search", {**body, "include_raw_content": "markdown"}))
        self.assertIn("auto_parameters", problem("/search", {k: v for k, v in body.items() if k != "auto_parameters"}))
        self.assertIn("auto_parameters", problem("/search", {**body, "auto_parameters": 0}))
        self.assertIn("unexpected parameters", problem("/search", {**body, "max_age_hours": 0}))
        self.assertIn("unexpected parameters", problem("/search", {**body, "chunks_per_source": 3}))
        self.assertIn("JSON object", problem("/search", None))

    def test_tavily_com_exclusion_required(self) -> None:
        body = tavily_news.search_body("q", "archive", TODAY)
        problem = tavily_news.basic_search_problem
        self.assertIn("exclude_domains", problem("/search", {k: v for k, v in body.items() if k != "exclude_domains"}))
        self.assertIn("exclude_domains", problem("/search", {**body, "exclude_domains": []}))
        self.assertIn("exclude_domains", problem("/search", {**body, "exclude_domains": "tavily.com"}))
        # each body gets its own list: changing one can't change the constant
        body["exclude_domains"].append("example.org")
        self.assertEqual(tavily_news.search_body("q", "latest", TODAY)["exclude_domains"], ["tavily.com"])


class TavilyCapTest(unittest.TestCase):
    def test_per_question_and_per_run(self) -> None:
        self.assertEqual(main.MAX_TAVILY_SEARCHES_PER_QUESTION, 3)
        guards = RunGuards(max_llm_calls=0, max_metaculus_requests=0, max_tavily_searches=6,
                           max_tavily_searches_per_question=main.MAX_TAVILY_SEARCHES_PER_QUESTION)
        charges = []
        for _ in range(3):  # three questions
            guards.start_tavily_question()
            charges.append([guards.try_charge_tavily_search() for _ in range(4)])
        self.assertEqual(charges, [[True, True, True, False], [True, True, True, False], [False] * 4])
        self.assertEqual(guards.tavily_searches, 6)
        self.assertFalse(guards.budget_exceeded)  # a refused charge never fails the run
        self.assertIn("Tavily searches: 6/6", guards.summary())

    def test_test_bot_cap(self) -> None:
        guards = RunGuards(max_llm_calls=0, max_metaculus_requests=0, max_tavily_searches=3,
                           max_tavily_searches_per_question=3)
        guards.start_tavily_question()
        self.assertEqual([guards.try_charge_tavily_search() for _ in range(4)], [True, True, True, False])
        guards.start_tavily_question()
        self.assertFalse(guards.try_charge_tavily_search())


class RequestGuardTest(unittest.TestCase):
    """RunGuards.install(): nothing reaches api.tavily.com uncharged or costlier than basic search."""

    def setUp(self) -> None:
        patch_send(self)
        self.guards = RunGuards(max_llm_calls=0, max_metaculus_requests=0, max_tavily_searches=4,
                                max_tavily_searches_per_question=2).install()
        self.web = FakeTavily(*[httpx.Response(200, text=results_json("T"))] * 4)

    def post(self, path: str, body: dict) -> None:
        async def run() -> None:
            async with httpx.AsyncClient(transport=httpx.MockTransport(self.web)) as client:
                await client.post(f"https://api.tavily.com{path}", json=body)

        asyncio.run(run())

    def test_charged_basic_search_passes(self) -> None:
        self.guards.start_tavily_question()
        self.assertTrue(self.guards.try_charge_tavily_search())
        self.post("/search", tavily_news.search_body("q", "latest", TODAY))
        self.assertEqual(self.web.paths, ["/search"])

    def test_uncharged_request_refused(self) -> None:
        with self.assertRaises(TavilyRequestRefused):
            self.post("/search", tavily_news.search_body("q", "latest", TODAY))
        self.assertEqual(self.web.paths, [])
        self.assertTrue(self.guards.budget_exceeded)  # a bug: the run exits 1
        self.assertEqual(main.classify_run([], self.guards).exit_code, 1)

    def test_one_charge_one_request(self) -> None:
        self.guards.start_tavily_question()
        self.guards.try_charge_tavily_search()
        self.post("/search", tavily_news.search_body("q", "latest", TODAY))
        with self.assertRaises(TavilyRequestRefused):
            self.post("/search", tavily_news.search_body("q", "latest", TODAY))
        self.assertEqual(len(self.web.paths), 1)

    def test_costlier_requests_refused_even_if_charged(self) -> None:
        body = tavily_news.search_body("q", "latest", TODAY)
        for path, bad in [
            ("/search", {**body, "search_depth": "advanced"}),
            ("/search", {**body, "auto_parameters": True}),
            ("/search", {k: v for k, v in body.items() if k != "exclude_domains"}),
            ("/extract", {"urls": ["https://a.org"]}),
        ]:
            self.guards.start_tavily_question()
            self.guards.try_charge_tavily_search()
            with self.subTest(path=path), self.assertRaises(TavilyRequestRefused):
                self.post(path, bad)
        self.assertEqual(self.web.paths, [])

    def test_other_hosts_unaffected(self) -> None:
        async def run() -> None:
            async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200))) as client:
                await client.get("https://api.gdeltproject.org/api/v2/doc/doc")

        asyncio.run(run())
        self.assertEqual(self.guards.tavily_requests_sent, 0)


############################## RESEARCHER ##############################


class ResearcherTest(unittest.TestCase):
    def setUp(self) -> None:
        patch_send(self)
        self.guards = RunGuards(max_llm_calls=0, max_metaculus_requests=0, max_tavily_searches=4,
                                max_tavily_searches_per_question=2).install()

    def researcher(self, web: FakeTavily) -> TavilyResearcher:
        return TavilyResearcher("tvly-test-key", self.guards.try_charge_tavily_search,
                                transport=httpx.MockTransport(web), today=lambda: TODAY)

    def research(self, researcher: TavilyResearcher) -> tavily_news.TavilyResult:
        self.guards.start_tavily_question()
        return asyncio.run(researcher.research(QUERIES.latest, QUERIES.archive))

    def test_two_basic_searches_per_question(self) -> None:
        web = FakeTavily(httpx.Response(200, text=SAMPLE), httpx.Response(200, text=GENERAL_SAMPLE))
        researcher = self.researcher(web)
        result = self.research(researcher)
        self.assertEqual(web.paths, ["/search", "/search"])
        self.assertEqual(web.auth, ["Bearer tvly-test-key"] * 2)
        self.assertEqual([(b["topic"], b["query"]) for b in web.bodies],
                         [("news", QUERIES.latest), ("general", QUERIES.archive)])
        self.assertTrue(all(b["search_depth"] == "basic" for b in web.bodies))
        self.assertTrue(all(b["exclude_domains"] == ["tavily.com"] for b in web.bodies))
        latest = [i for i in result.items if i.kind == "latest"]
        self.assertEqual(len(latest), min(tavily_news.MAX_LATEST_ITEMS, len(json.loads(SAMPLE)["results"])))
        self.assertEqual(len(result.items), tavily_news.MAX_ITEMS)  # 5 latest + 5 of 6 background
        self.assertEqual(result.items[-1].kind, "archive")
        self.assertEqual(result.errors, [])
        self.assertEqual(self.guards.tavily_searches, 2)
        self.assertIn("WORKING (2 of 2", researcher.status())

    def test_any_error_turns_tavily_off_without_retry(self) -> None:
        cases = [
            httpx.Response(401, json={"detail": {"error": "Unauthorized: missing or invalid API key."}}),
            httpx.Response(429, json={"detail": {"error": "blocked"}}, headers={"Retry-After": "60"}),
            httpx.Response(432, json={"detail": {"error": "exceeds your plan's set usage limit"}}),
            httpx.Response(433, json={"detail": {"error": "exceeds the pay-as-you-go limit"}}),
            httpx.Response(500, json={"detail": {"error": "Internal Server Error"}}),
            httpx.Response(502, text="<html>Bad gateway</html>"),
            httpx.Response(200, text="not json"),
        ]
        for response in cases:
            with self.subTest(status=response.status_code):
                self.guards.tavily_searches = self.guards.tavily_requests_sent = 0
                web = FakeTavily(response)
                researcher = self.researcher(web)
                result = self.research(researcher)
                self.assertEqual(len(web.paths), 1)  # no retry, archive search not sent
                self.assertEqual(result.items, [])
                self.assertIsNotNone(researcher.disabled_reason)
                self.assertEqual(result.errors, [researcher.disabled_reason])
                self.assertIn("FAILED", researcher.status())
                self.assertFalse(self.guards.budget_exceeded)

    def test_network_error(self) -> None:
        def unreachable(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("unreachable", request=request)

        researcher = TavilyResearcher("k", self.guards.try_charge_tavily_search,
                                      transport=httpx.MockTransport(unreachable), today=lambda: TODAY)
        result = self.research(researcher)
        self.assertEqual(researcher.disabled_reason, "Tavily ConnectError")
        self.assertEqual(result.items, [])

    def test_archive_error_keeps_latest_results(self) -> None:
        web = FakeTavily(httpx.Response(200, text=SAMPLE), httpx.Response(432, json={}))
        researcher = self.researcher(web)
        result = self.research(researcher)
        self.assertTrue(result.items)
        self.assertEqual(result.errors, ["Tavily HTTP 432 (plan usage limit reached)"])
        self.assertEqual(researcher.disabled_reason, "Tavily HTTP 432 (plan usage limit reached)")

    def test_no_results_is_not_an_error(self) -> None:
        web = FakeTavily(httpx.Response(200, text='{"results": []}'), httpx.Response(200, text='{"results": []}'))
        researcher = self.researcher(web)
        result = self.research(researcher)
        self.assertEqual(result.items, [])
        self.assertIsNone(researcher.disabled_reason)
        self.assertEqual(len(result.errors), 2)
        self.assertIn("NO RESULTS (2 search(es))", researcher.status())

    def test_cap_stops_before_sending(self) -> None:
        self.guards.max_tavily_searches = 1
        web = FakeTavily(httpx.Response(200, text=SAMPLE))
        result = self.research(self.researcher(web))
        self.assertEqual(len(web.paths), 1)
        self.assertIn("Tavily search cap reached", result.errors)
        self.assertTrue(result.items)


############################## RESEARCH ORDER ##############################


class FallbackOrderTest(unittest.TestCase):
    """AskNews -> Tavily -> GDELT (one request) -> none; none of it fails the run."""

    def setUp(self) -> None:
        patch_send(self)
        self.guards = RunGuards(
            max_llm_calls=100, max_metaculus_requests=0,
            max_asknews_calls=14, max_asknews_calls_per_question=main.MAX_ASKNEWS_CALLS_PER_QUESTION,
            max_news_requests=24, max_news_requests_per_question=main.MAX_NEWS_REQUESTS_PER_QUESTION,
            max_tavily_searches=4, max_tavily_searches_per_question=main.MAX_TAVILY_SEARCHES_PER_QUESTION,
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
        self.gdelt = FreeNewsResult(
            items=[NewsItem("GDELT headline", "https://g.org/1", "g.org", "2026-11-01", "latest", 0)],
            searches=[("latest", "Sudan famine sourcelang:english")],
        )
        self.bot.free_news = mock.Mock(gdelt_disabled_reason=None)
        self.bot.free_news.research = mock.AsyncMock(return_value=self.gdelt)
        self.asknews = mock.AsyncMock(return_value=("AskNews articles", 4))
        self.writer = mock.AsyncMock(return_value=QUERIES)
        for name, value in [("_search_asknews", self.asknews), ("_write_search_queries", self.writer)]:
            patcher = mock.patch.object(main.polypus, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.env = {"ASKNEWS_API_KEY": "", "TAVILY_API_KEY": "tvly-test-key"}

    def use_tavily(self, *responses: httpx.Response) -> FakeTavily:
        web = FakeTavily(*responses)
        self.bot.tavily = TavilyResearcher(
            "tvly-test-key", self.guards.try_charge_tavily_search,
            transport=httpx.MockTransport(web), today=lambda: TODAY,
        )
        return web

    def research(self, n: int = 1) -> str:
        with mock.patch.dict(os.environ, self.env):
            return asyncio.run(self.bot.run_research(question(n)))

    def record(self, n: int = 1) -> main.ResearchRecord:
        return self.bot._research_records[question(n).page_url]

    def ok(self) -> list[httpx.Response]:
        return [httpx.Response(200, text=SAMPLE), httpx.Response(200, text=results_json("Background"))]

    def test_asknews_first(self) -> None:
        web = self.use_tavily(*self.ok())
        self.env["ASKNEWS_API_KEY"] = "key"
        self.assertEqual(self.research(), "AskNews articles")
        self.assertEqual(web.paths, [])
        self.bot.free_news.research.assert_not_awaited()

    def test_tavily_when_asknews_not_configured(self) -> None:
        web = self.use_tavily(*self.ok())
        text = self.research()
        self.assertEqual(len(web.paths), 2)
        self.assertIn("(Tavily web search)", text)
        self.assertEqual(self.record().provider, "Tavily")
        self.assertEqual(self.record().notes, ["AskNews not configured (no ASKNEWS_API_KEY)"])
        self.bot.free_news.research.assert_not_awaited()
        self.writer.assert_awaited_once()

    def test_tavily_after_asknews_error(self) -> None:
        self.use_tavily(*self.ok())
        self.env["ASKNEWS_API_KEY"] = "key"
        self.asknews.side_effect = RuntimeError("boom")
        self.assertIn("(Tavily web search)", self.research())
        self.assertEqual(self.record().provider, "Tavily")
        self.writer.assert_awaited_once()  # the same queries for both

    def test_tavily_error_then_gdelt_then_tavily_skipped(self) -> None:
        web = self.use_tavily(httpx.Response(432, json={"detail": {"error": "limit"}}))
        self.assertEqual(self.research(1), self.gdelt.text)  # same question
        self.assertEqual(self.record(1).provider, "GDELT")
        self.assertIn("Tavily found nothing; GDELT tried", self.record(1).notes)
        self.assertEqual(self.record(1).tavily.errors, ["Tavily HTTP 432 (plan usage limit reached)"])
        self.assertEqual(self.research(2), self.gdelt.text)
        self.assertEqual(len(web.paths), 1)  # nothing more sent to Tavily this run
        self.assertIn("Tavily failed earlier in this run (Tavily HTTP 432 (plan usage limit reached))",
                      self.record(2).notes)
        self.assertFalse(self.guards.budget_exceeded)
        self.assertEqual(main.classify_run([], self.guards).exit_code, 0)

    def test_tavily_empty_then_gdelt(self) -> None:
        self.use_tavily(httpx.Response(200, text='{"results": []}'), httpx.Response(200, text='{"results": []}'))
        self.assertEqual(self.research(), self.gdelt.text)
        self.assertEqual(self.record().provider, "GDELT")

    def test_not_configured_goes_to_gdelt(self) -> None:
        for key in ("", "REPLACE_ME"):
            with self.subTest(key=key):
                self.env["TAVILY_API_KEY"] = key
                self.assertEqual(self.research(), self.gdelt.text)
                self.assertIn("Tavily not configured (no TAVILY_API_KEY)", self.record().notes)
        self.assertIsNone(self.bot.tavily)

    def test_run_cap_goes_to_gdelt(self) -> None:
        web = self.use_tavily(*self.ok(), *self.ok(), *self.ok())
        self.assertEqual(self.record_provider(1), "Tavily")
        self.assertEqual(self.record_provider(2), "Tavily")
        self.assertEqual(self.record_provider(3), "GDELT")  # 4/4 Tavily searches used
        self.assertEqual(len(web.paths), 4)
        self.assertIn("Tavily search cap reached (4/4 used)", self.record(3).notes)
        self.assertFalse(self.guards.budget_exceeded)

    def record_provider(self, n: int) -> str | None:
        self.research(n)
        return self.record(n).provider

    def test_tavily_crash_does_not_fail(self) -> None:
        self.use_tavily()
        with mock.patch.object(TavilyResearcher, "research", mock.AsyncMock(side_effect=KeyError("bug"))):
            self.assertEqual(self.research(), self.gdelt.text)
        self.assertIn("Tavily search failed (KeyError); GDELT tried", self.record().notes)

    def test_everything_fails_means_no_research(self) -> None:
        self.use_tavily(httpx.Response(401, json={}))
        self.bot.free_news.research.return_value = FreeNewsResult(errors=["GDELT HTTP 429 (rate limited)"])
        note = self.research()
        self.assertTrue(note.startswith(main.RESEARCH_SKIPPED_PREFIX), note)
        self.assertIn("Tavily found nothing; GDELT tried", note)
        self.assertIn("GDELT HTTP 429 (rate limited)", note)
        self.assertEqual(main.classify_run([], self.guards).exit_code, 0)

    def test_researcher_created_from_env_and_guards(self) -> None:
        with mock.patch.object(TavilyResearcher, "research", mock.AsyncMock(
                return_value=tavily_news.TavilyResult(items=[NewsItem("T", "https://t.org", "t.org", "", "latest", 0)]))):
            self.research()
        self.assertIsInstance(self.bot.tavily, TavilyResearcher)
        self.assertEqual(self.bot.tavily._api_key, "tvly-test-key")
        self.assertEqual(self.bot.tavily._try_charge, self.guards.try_charge_tavily_search)

    def test_job_summary(self) -> None:
        web_status = main.tavily_status(None)
        self.assertIn(web_status, ("not used this run", "not configured (no TAVILY_API_KEY)"))
        self.use_tavily(httpx.Response(429, json={}))
        self.research()
        outcome = main.classify_run([], self.guards)
        summary = main.run_summary_markdown(outcome, self.guards, None, None, self.bot.tavily)
        self.assertIn("**Tavily**: FAILED (Tavily HTTP 429 (rate limited))", summary)
        self.assertIn("Tavily searches: 1/4", summary)


class GdeltSingleAttemptTest(unittest.TestCase):
    def test_one_request_no_retry_no_archive(self) -> None:
        guards = RunGuards(max_llm_calls=0, max_metaculus_requests=0, max_news_requests=24,
                           max_news_requests_per_question=12)
        sent: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            sent.append(request.url.params.get("query", ""))
            return httpx.Response(429, text="Please limit requests to one every 5 seconds")

        sleep = mock.AsyncMock()
        researcher = free_news.FreeNewsResearcher(
            guards.try_charge_news_request, transport=httpx.MockTransport(handler),
            sleep=sleep, single_attempt=True,
        )
        guards.start_news_question()
        result = asyncio.run(researcher.research("Sudan famine IPC El Fasher North Darfur", "history"))
        self.assertEqual(len(sent), 1)
        sleep.assert_not_awaited()
        self.assertEqual(result.items, [])
        self.assertIn("429", researcher.gdelt_disabled_reason)

    def test_zero_results_no_shorter_query(self) -> None:
        sent: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            sent.append(request.url.params.get("query", ""))
            return httpx.Response(200, text="{}")

        guards = RunGuards(max_llm_calls=0, max_metaculus_requests=0, max_news_requests=24)
        researcher = free_news.FreeNewsResearcher(
            guards.try_charge_news_request, transport=httpx.MockTransport(handler),
            sleep=mock.AsyncMock(), single_attempt=True,
        )
        asyncio.run(researcher.research("Sudan famine IPC El Fasher North Darfur", "Sudan famine history"))
        self.assertEqual(sent, ["Sudan famine IPC Fasher North Darfur sourcelang:english"])

    def test_main_uses_single_attempt(self) -> None:
        bot = main.polypus(publish_reports_to_metaculus=False, llms={
            "default": main.ensemble_llm(main.ENSEMBLE_MODELS[0]),
            "summarizer": main.free_openrouter_llm(0.3),
            "researcher": main.NEWS_RESEARCHER,
            "parser": main.free_openrouter_llm(0.0),
        })
        bot.run_guards = RunGuards(max_llm_calls=0, max_metaculus_requests=0, max_news_requests=24)
        with mock.patch.object(main.polypus, "_write_search_queries", mock.AsyncMock(return_value=QUERIES)), \
                mock.patch.object(main.FreeNewsResearcher, "research", mock.AsyncMock(return_value=FreeNewsResult())), \
                mock.patch.dict(os.environ, {"ASKNEWS_API_KEY": "", "TAVILY_API_KEY": ""}):
            asyncio.run(bot.run_research(question()))
        self.assertTrue(bot.free_news.single_attempt)


############################## COMMENT ##############################


class CommentTest(unittest.TestCase):
    def tavily_record(self) -> main.ResearchRecord:
        items = tavily_news.parse_tavily_response(200, SAMPLE, "latest")[:2]
        return main.ResearchRecord(
            provider="Tavily", queries=QUERIES,
            tavily=tavily_news.TavilyResult(
                items=items,
                searches=[("latest", "news since 2026-10-21: `Sudan famine IPC El Fasher`"),
                          ("archive", "general: `Sudan famine declaration history`")],
            ),
            notes=["AskNews not configured (no ASKNEWS_API_KEY)"],
        )

    def test_tavily_lines_cite_sources(self) -> None:
        record = self.tavily_record()
        text = "\n".join(main.research_header_lines(record))
        for part in [
            "*News research*: Tavily web search (basic search)",
            "- Latest-news query: `Sudan famine IPC El Fasher`",
            "- Archive query: `Sudan famine declaration history`",
            "- Tavily search (latest): news since 2026-10-21: `Sudan famine IPC El Fasher`",
            "- Tavily search (archive): general: `Sudan famine declaration history`",
            "- Sources used (2; excerpts in the research section):",
            "- Note: AskNews not configured (no ASKNEWS_API_KEY)",
        ]:
            self.assertIn(part, text)
        for n, item in enumerate(record.tavily.items, 1):
            self.assertIn(f"  {n}. [{item.title}]({item.url}) ({item.domain}, {item.date or 'date unknown'})", text)

    def test_tavily_failed_then_gdelt_lines(self) -> None:
        record = main.ResearchRecord(
            provider="GDELT", queries=QUERIES,
            tavily=tavily_news.TavilyResult(searches=[("latest", "news since 2026-10-21: `q`")],
                                            errors=["Tavily HTTP 429 (rate limited)"]),
            free_news=FreeNewsResult(items=[NewsItem("H", "https://g.org/1", "g.org", "2026-11-01", "latest", 0)],
                                     searches=[("latest", "q sourcelang:english")]),
        )
        text = "\n".join(main.research_header_lines(record))
        self.assertIn("*News research*: free news search, GDELT", text)
        self.assertIn("- Tavily problems: Tavily HTTP 429 (rate limited)", text)
        self.assertIn("- GDELT search (latest): `q sourcelang:english`", text)

    def test_posted_comment(self) -> None:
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
        bot.run_guards = RunGuards(max_llm_calls=100, max_metaculus_requests=0, max_tavily_searches=4,
                                   max_tavily_searches_per_question=2)
        web = FakeTavily(httpx.Response(200, text=SAMPLE), httpx.Response(200, text=results_json("Background")))
        bot.tavily = TavilyResearcher("k", bot.run_guards.try_charge_tavily_search,
                                      transport=httpx.MockTransport(web), today=lambda: TODAY)
        first_title = tavily_news.parse_tavily_response(200, SAMPLE, "latest")[0].title

        async def fake_prediction(q, research):
            self.assertIn(first_title, research)  # forecasters get the articles
            return ReasonedPrediction(prediction_value=0.3, reasoning="because")

        with mock.patch.dict(os.environ, {"ASKNEWS_API_KEY": "", "TAVILY_API_KEY": "k"}), mock.patch.object(
            bot, "_make_prediction", side_effect=fake_prediction
        ), mock.patch.object(
            main.polypus, "_write_search_queries", mock.AsyncMock(return_value=QUERIES)
        ), mock.patch.object(
            GeneralLlm, "invoke", mock.AsyncMock(return_value="Summary of the Tavily sources.")
        ), mock.patch.object(BinaryReport, "publish_report_to_metaculus", mock.AsyncMock()):
            report = asyncio.run(bot.forecast_questions([question()], return_exceptions=True))[0]
        self.assertIsInstance(report, BinaryReport)
        comment = report.explanation
        self.assertIn("Bot version: v5.5 (multi-provider ensemble + critic, own CDF tails, repeated gpt-5-mini drafts, weekly updates, measured weather and price data, source page, news: Tavily + Exa + follow-up search + market APIs)", comment)
        self.assertIn("*News research*: Tavily web search (basic search)", comment)
        self.assertIn(f"  1. [{first_title}](", comment)  # cited in the header
        self.assertIn("(Tavily web search)", comment)  # research section
        self.assertIn("Summary of the Tavily sources.", comment)


############################## WORKFLOWS ##############################


class WorkflowTest(unittest.TestCase):
    TAVILY_FREE_CREDITS_PER_MONTH = 1000
    WORKFLOWS = ("run_bot_on_metaculus_cup.yaml", "test_bot.yaml", "run_bot_on_tournament.yaml")

    def text(self, name: str) -> str:
        return (REPO_ROOT / ".github" / "workflows" / name).read_text()

    def caps(self, name: str) -> dict[str, int]:
        return {k: int(v) for k, v in re.findall(r'^\s+(MAX_\w+): "(\d+)"', self.text(name), re.M)}

    def test_tavily_key_and_caps_passed(self) -> None:
        for name in self.WORKFLOWS:
            with self.subTest(name=name):
                self.assertIn("TAVILY_API_KEY: ${{ secrets.TAVILY_API_KEY }}", self.text(name))
        cup, test = self.caps("run_bot_on_metaculus_cup.yaml"), self.caps("test_bot.yaml")
        self.assertEqual(main.MAX_TAVILY_SEARCHES_PER_QUESTION, 3)
        self.assertEqual(cup["MAX_TAVILY_SEARCHES_PER_RUN"], 9)
        self.assertEqual(cup["MAX_TAVILY_SEARCHES_PER_RUN"],
                         cup["MAX_QUESTIONS_PER_RUN"] * main.MAX_TAVILY_SEARCHES_PER_QUESTION)
        self.assertEqual(test["MAX_TAVILY_SEARCHES_PER_RUN"], 3)
        self.assertEqual(self.caps("run_bot_on_tournament.yaml")["MAX_TAVILY_SEARCHES_PER_RUN"], 6)
        # One Cup run a day (daily guard): at most 279 credits a month.
        self.assertLessEqual(31 * cup["MAX_TAVILY_SEARCHES_PER_RUN"], 280)
        # Even with a Test Bot run every day as well (it is manual only), under 40% of the free plan.
        monthly = 31 * (cup["MAX_TAVILY_SEARCHES_PER_RUN"] + test["MAX_TAVILY_SEARCHES_PER_RUN"])
        self.assertLessEqual(monthly, 0.4 * self.TAVILY_FREE_CREDITS_PER_MONTH)

    def test_node24_actions_and_pinned_runner(self) -> None:
        for name in (*self.WORKFLOWS, "review_bot.yaml"):
            with self.subTest(name=name):
                workflow = yaml.safe_load(self.text(name))
                for job in workflow["jobs"].values():
                    self.assertEqual(job["runs-on"], "ubuntu-24.04")
                    # Step 34: pinned to commits, the release in the comment after them (test_step34 checks all).
                    for action, release in re.findall(r"uses: (\S+)@[0-9a-f]{40} # (v\d+)", self.text(name)):
                        if action in ("actions/checkout", "actions/setup-python", "actions/upload-artifact"):
                            self.assertEqual(release, "v7", action)


if __name__ == "__main__":
    unittest.main()
