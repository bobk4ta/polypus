"""
Offline tests for v4.2: the FutureEval human-in-the-loop rules in code
(ALLOW_SCORED_TOURNAMENTS only counts in the automated tournament mode;
--post-id, --research-only and --no-post are held to ALLOWED_PROJECTS), the
third Tavily search on public forecasting platforms (include_domains), the new
caps, --no-post never posting, and the summary / forecast prompts. No network:
Metaculus answers from a fake requests transport, Tavily from an httpx
MockTransport, the LLMs from stubs.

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
import tavily_news  # noqa: E402
from bot_helpers import MetaculusWriteRefused, RunGuards, ScoredTournamentRefused  # noqa: E402
from forecasting_tools import (  # noqa: E402
    BinaryQuestion,
    BinaryReport,
    ForecastBot,
    GeneralLlm,
    MultipleChoiceQuestion,
    NumericQuestion,
    ReasonedPrediction,
)
from tavily_news import TavilyResearcher  # noqa: E402
from test_tavily import SAMPLE, FakeTavily, patch_send, results_json  # noqa: E402

TODAY = date(2026, 11, 4)
QUERIES = main.SearchQueries(
    "Nvidia stock nears all-time high November 2026",
    "Nvidia historical all-time high price record",
    market="NVDA all-time high close before 2027?",
)


def market_json(*pages: tuple[str, str]) -> str:
    """Tavily results for (title, url) pairs."""
    return json.dumps({"results": [
        {"title": title, "url": url, "content": f"{title}: Yes 41%", "published_date": "2026-11-03"}
        for title, url in pages
    ]})


def question(n: int = 1, project: int = 32977, slug: str = "bot-testing-area") -> BinaryQuestion:
    return BinaryQuestion(
        question_text=f"Question {n}?",
        id_of_post=n,
        page_url=f"https://www.metaculus.com/questions/{n}",
        default_project_id=project,
        tournament_slugs=[slug],
        resolution_criteria="rc",
        fine_print="fp",
    )


SCORED = dict(project=33121, slug="fall-futureeval-2026")


def make_bot(guards: RunGuards | None = None, publish: bool = True) -> main.polypus:
    bot = main.polypus(
        publish_reports_to_metaculus=publish,
        predictions_per_research_report=3,
        required_successful_predictions=2 / 3,
        llms={
            "default": main.ensemble_llm(main.ENSEMBLE_MODELS[0]),
            "summarizer": main.free_openrouter_llm(0.3),
            "researcher": main.NEWS_RESEARCHER,
            "parser": main.free_openrouter_llm(0.0),
        },
    )
    bot.run_guards = guards
    return bot


class FakeMetaculusClient:
    """Like MetaculusClient.get_question_by_post_id: one GET to metaculus.com per post."""

    def __init__(self, *questions: BinaryQuestion) -> None:
        self.questions = {q.id_of_post: q for q in questions}

    def get_question_by_post_id(self, post_id: int) -> BinaryQuestion:
        requests.get(f"https://www.metaculus.com/api/posts/{post_id}/", timeout=5)
        return self.questions[post_id]


############################## RULES IN CODE ##############################


class AllowlistRuleTest(unittest.TestCase):
    """ALLOW_SCORED_TOURNAMENTS=1 only takes effect in the automated tournament mode."""

    def setUp(self) -> None:
        patcher = mock.patch.dict(os.environ)
        patcher.start()
        self.addCleanup(patcher.stop)
        os.environ.pop("ALLOW_SCORED_TOURNAMENTS", None)

    def test_only_tournament_mode_may_override(self) -> None:
        allowed = main.scored_override_allowed
        self.assertTrue(allowed("tournament", None, read_only=False))
        for args in [
            ("tournament", [1], False),  # --post-id
            ("tournament", [1], True),  # --research-only / --no-post
            ("tournament", None, True),
            ("metaculus_cup", None, False),
            ("metaculus_cup", None, True),
            ("test_questions", None, False),
            ("test_questions", None, True),
            ("metaculus_cup", [1], True),
        ]:
            with self.subTest(args=args):
                self.assertFalse(allowed(*args))

    def test_every_non_tournament_cli_run_refuses_scored_with_env(self) -> None:
        # The flag main.py computes for --post-id, --research-only, --no-post (any mode),
        # Cup and test-questions runs, then a scored question through the bot.
        os.environ["ALLOW_SCORED_TOURNAMENTS"] = "1"
        for mode, post_id, read_only in [
            ("tournament", [5], False),  # --post-id
            ("tournament", [5], True),  # --post-id --no-post / --research-only
            ("metaculus_cup", None, True),  # --mode metaculus_cup --no-post
            ("test_questions", None, True),  # --mode test_questions --no-post
            ("metaculus_cup", None, False),
            ("test_questions", None, False),
        ]:
            bot = make_bot()
            bot.scored_override_allowed = main.scored_override_allowed(mode, post_id, read_only)
            with self.subTest(mode=mode, post_id=post_id, read_only=read_only), mock.patch.object(
                ForecastBot, "_run_individual_question", side_effect=AssertionError("forecast ran")
            ) as parent:
                reports = asyncio.run(bot.forecast_questions([question(**SCORED)], return_exceptions=True))
                self.assertIsInstance(reports[0], ScoredTournamentRefused)
                parent.assert_not_called()

    def test_main_wires_the_flag_and_single_post_paths_ignore_it(self) -> None:
        import inspect

        source = (REPO_ROOT / "main.py").read_text()
        self.assertEqual(source.count("read_only = args.research_only or args.no_post"), 1)
        self.assertEqual(source.count(
            "template_bot.scored_override_allowed = scored_override_allowed(run_mode, args.post_id, read_only)"
        ), 1)
        self.assertNotRegex(source, r"scored_override_allowed\s*=\s*True")
        # --post-id and --research-only check the allowlist without any override.
        for function in (main.forecast_single_post, main.run_research_only):
            self.assertNotIn("allow_override", inspect.getsource(function))

    def test_bot_refuses_scored_question_by_default_even_with_env(self) -> None:
        for env in ("", "1"):
            os.environ["ALLOW_SCORED_TOURNAMENTS"] = env
            bot = make_bot()
            self.assertFalse(bot.scored_override_allowed)  # fail closed
            with self.subTest(env=env), mock.patch.object(
                ForecastBot, "_run_individual_question", side_effect=AssertionError("forecast ran")
            ) as parent:
                reports = asyncio.run(bot.forecast_questions([question(**SCORED)], return_exceptions=True))
            self.assertIsInstance(reports[0], ScoredTournamentRefused)
            parent.assert_not_called()

    def test_tournament_mode_with_env_may_forecast_scored(self) -> None:
        bot = make_bot()
        bot.scored_override_allowed = True
        sentinel = object()
        with mock.patch.object(ForecastBot, "_run_individual_question", mock.AsyncMock(return_value=sentinel)):
            os.environ["ALLOW_SCORED_TOURNAMENTS"] = "1"
            self.assertIs(asyncio.run(bot._run_individual_question(question(**SCORED))), sentinel)
            os.environ["ALLOW_SCORED_TOURNAMENTS"] = ""
            with self.assertRaises(ScoredTournamentRefused):
                asyncio.run(bot._run_individual_question(question(**SCORED)))

    def test_single_post_refused_with_and_without_env(self) -> None:
        for env in ("", "1"):
            os.environ["ALLOW_SCORED_TOURNAMENTS"] = env
            bot = make_bot()
            bot.scored_override_allowed = True  # even if it were set, --post-id checks first
            with self.subTest(env=env), mock.patch.object(requests.Session, "request"), mock.patch.object(
                main.polypus, "forecast_questions", mock.AsyncMock(side_effect=AssertionError("forecast"))
            ) as forecast, self.assertRaises(ScoredTournamentRefused):
                asyncio.run(main.forecast_single_post(bot, FakeMetaculusClient(question(5, **SCORED)), 5))
            forecast.assert_not_awaited()

    def test_single_post_allowlisted_runs(self) -> None:
        bot = make_bot()
        with mock.patch.object(requests.Session, "request"), mock.patch.object(
            main.polypus, "forecast_questions", mock.AsyncMock(return_value=["report"])
        ) as forecast:
            for project, slug in ((32977, "bot-testing-area"), (33108, "metaculus-cup-fall-2026")):
                q = question(7, project, slug)
                self.assertEqual(asyncio.run(main.forecast_single_post(bot, FakeMetaculusClient(q), 7)), ["report"])
        self.assertFalse(bot.skip_previously_forecasted_questions)
        self.assertEqual(forecast.await_count, 2)

    def test_research_only_refused_with_env(self) -> None:
        os.environ["ALLOW_SCORED_TOURNAMENTS"] = "1"
        bot = make_bot(RunGuards(max_llm_calls=5, max_metaculus_requests=5))
        with mock.patch.object(requests.Session, "request"), mock.patch.object(
            main.polypus, "run_research", mock.AsyncMock(side_effect=AssertionError("research"))
        ), self.assertRaises(ScoredTournamentRefused):
            asyncio.run(main.run_research_only(bot, FakeMetaculusClient(question(9, **SCORED)), [9]))


############################## MARKET SEARCH ##############################


class MarketRequestTest(unittest.TestCase):
    def test_market_body(self) -> None:
        body = tavily_news.search_body("NVDA all-time high close before 2027?", "market", TODAY)
        self.assertEqual(body["include_domains"], tavily_news.MARKET_DOMAINS)
        self.assertEqual(tavily_news.MARKET_DOMAINS,
                         ["polymarket.com", "kalshi.com", "manifold.markets", "metaculus.com", "gjopen.com"])
        self.assertEqual(body["exclude_domains"], ["tavily.com"])
        self.assertEqual(body["topic"], "general")
        self.assertNotIn("start_date", body)
        self.assertEqual(body["search_depth"], "basic")
        self.assertIs(body["auto_parameters"], False)
        self.assertIsNone(tavily_news.basic_search_problem("/search", body))
        self.assertEqual(tavily_news.describe_search(body),
                         "forecasting platforms: `NVDA all-time high close before 2027?`")
        # each body gets its own list
        body["include_domains"].append("example.org")
        self.assertEqual(tavily_news.search_body("q", "market", TODAY)["include_domains"],
                         tavily_news.MARKET_DOMAINS)
        for kind in ("latest", "archive"):
            self.assertNotIn("include_domains", tavily_news.search_body("q", kind, TODAY))

    def test_request_check(self) -> None:
        body = tavily_news.search_body("q", "market", TODAY)
        problem = tavily_news.basic_search_problem
        self.assertIn("include_domains", problem("/search", {**body, "include_domains": ["example.org"]}))
        self.assertIn("include_domains", problem("/search", {**body, "include_domains": []}))
        self.assertIn("include_domains",
                      problem("/search", {**body, "include_domains": [*tavily_news.MARKET_DOMAINS, "x.org"]}))
        self.assertIn("search_depth", problem("/search", {**body, "search_depth": "advanced"}))
        self.assertIn("auto_parameters", problem("/search", {**body, "auto_parameters": True}))
        self.assertIn("exclude_domains", problem("/search", {**body, "exclude_domains": []}))

    def test_market_domains(self) -> None:
        for domain in ("polymarket.com", "kalshi.com", "manifold.markets", "metaculus.com", "www.metaculus.com",
                       "gjopen.com", "www.gjopen.com"):
            self.assertTrue(tavily_news.is_market_domain(domain), domain)
        for domain in ("notpolymarket.com", "polymarket.com.evil.org", "reuters.com", ""):
            self.assertFalse(tavily_news.is_market_domain(domain), domain)


class MarketResearcherTest(unittest.TestCase):
    def setUp(self) -> None:
        patch_send(self)
        self.guards = RunGuards(max_llm_calls=0, max_metaculus_requests=0, max_tavily_searches=6,
                                max_tavily_searches_per_question=main.MAX_TAVILY_SEARCHES_PER_QUESTION).install()

    def research(self, web: FakeTavily, queries: main.SearchQueries = QUERIES) -> tavily_news.TavilyResult:
        researcher = TavilyResearcher("tvly-test-key", self.guards.try_charge_tavily_search,
                                      transport=httpx.MockTransport(web), today=lambda: TODAY)
        self.guards.start_tavily_question()
        return asyncio.run(researcher.research(queries.latest, queries.archive, queries.market))

    def test_three_searches_latest_market_archive(self) -> None:
        poly = ("Nvidia all-time high by December 31?", "https://polymarket.com/event/nvda-ath")
        web = FakeTavily(
            httpx.Response(200, text=market_json(poly, ("Nvidia news", "https://www.reuters.com/n"))),  # latest
            httpx.Response(200, text=market_json(
                poly, ("NVDA close above $250?", "https://kalshi.com/markets/nvda"),
                ("Off-platform page", "https://www.example.org/x"),  # include_domains failed: dropped
            )),
            httpx.Response(200, text=results_json("Background")),
        )
        result = self.research(web)
        self.assertEqual([b["topic"] for b in web.bodies], ["news", "general", "general"])
        self.assertEqual([b.get("include_domains") for b in web.bodies], [None, tavily_news.MARKET_DOMAINS, None])
        self.assertEqual(web.bodies[1]["query"], QUERIES.market)
        self.assertTrue(all(b["exclude_domains"] == ["tavily.com"] and b["search_depth"] == "basic"
                            for b in web.bodies))
        self.assertEqual([i.domain for i in result.market_items], ["polymarket.com", "kalshi.com"])
        self.assertTrue(all(i.kind == "market" for i in result.market_items))
        # the Polymarket page found by the news search appears once, as a market page
        self.assertNotIn(poly[1], [i.url for i in result.items])
        self.assertEqual(self.guards.tavily_searches, 3)
        text = result.text
        self.assertIn("*Public forecasts and prediction markets (Polymarket, Kalshi, Manifold, Metaculus, "
                      "Good Judgment Open):*", text)
        self.assertLess(text.index("Public forecasts"), text.index("Latest news"))
        self.assertIn("Published / updated: 2026-11-03\nSource: [kalshi.com](https://kalshi.com/markets/nvda)", text)
        self.assertIn("different event, threshold or deadline", text)

    def test_no_market_query_means_two_searches(self) -> None:
        web = FakeTavily(httpx.Response(200, text=SAMPLE), httpx.Response(200, text=results_json("B")))
        result = self.research(web, main.SearchQueries("latest q", "archive q"))
        self.assertEqual(len(web.bodies), 2)
        self.assertEqual(result.market_items, [])

    def test_per_question_cap_is_three(self) -> None:
        self.guards.max_tavily_searches_per_question = 2
        web = FakeTavily(httpx.Response(200, text=SAMPLE), httpx.Response(200, text=market_json()))
        result = self.research(web)
        self.assertEqual(len(web.bodies), 2)  # latest + market; archive refused before sending
        self.assertIn("Tavily search cap reached", result.errors)

    def test_market_error_turns_tavily_off(self) -> None:
        web = FakeTavily(httpx.Response(200, text=SAMPLE), httpx.Response(432, json={}))
        result = self.research(web)
        self.assertEqual(len(web.bodies), 2)  # archive not sent after the error
        self.assertTrue(result.items)  # latest results kept
        self.assertEqual(result.errors, ["Tavily HTTP 432 (plan usage limit reached)"])


class MarketPipelineTest(unittest.TestCase):
    """polypus._try_tavily with the market query; comment lines."""

    def setUp(self) -> None:
        patch_send(self)
        self.guards = RunGuards(
            max_llm_calls=100, max_metaculus_requests=0, max_news_requests=0,
            max_tavily_searches=6, max_tavily_searches_per_question=main.MAX_TAVILY_SEARCHES_PER_QUESTION,
        ).install()
        self.bot = make_bot(self.guards, publish=False)
        patcher = mock.patch.object(main.polypus, "_write_search_queries", mock.AsyncMock(return_value=QUERIES))
        patcher.start()
        self.addCleanup(patcher.stop)

    def run_with(self, *responses: httpx.Response) -> tuple[str, main.ResearchRecord]:
        self.bot.tavily = TavilyResearcher("k", self.guards.try_charge_tavily_search,
                                           transport=httpx.MockTransport(FakeTavily(*responses)),
                                           today=lambda: TODAY)
        with mock.patch.dict(os.environ, {"ASKNEWS_API_KEY": "", "TAVILY_API_KEY": "k"}):
            text = asyncio.run(self.bot.run_research(question()))
        return text, self.bot._research_records[question().page_url]

    def test_comment_lists_market_pages(self) -> None:
        _, record = self.run_with(
            httpx.Response(200, text=SAMPLE),
            httpx.Response(200, text=market_json(("NVDA ATH?", "https://polymarket.com/event/nvda"))),
            httpx.Response(200, text=results_json("B")),
        )
        lines = "\n".join(main.research_header_lines(record))
        for part in [
            "- Market query: `NVDA all-time high close before 2027?`",
            "- Tavily search (market): forecasting platforms: `NVDA all-time high close before 2027?`",
            "- Forecasting-platform pages found (1):",
            "  1. [NVDA ATH?](https://polymarket.com/event/nvda) (polymarket.com, 2026-11-03)",
        ]:
            self.assertIn(part, lines)

    def test_market_pages_alone_count_as_research(self) -> None:
        empty = httpx.Response(200, text='{"results": []}')
        text, record = self.run_with(
            empty, httpx.Response(200, text=market_json(("NVDA ATH?", "https://polymarket.com/e"))),
            httpx.Response(200, text='{"results": []}'),
        )
        self.assertEqual(record.provider, "Tavily")
        self.assertIn("Public forecasts and prediction markets", text)


############################## --no-post ##############################


class NoPostTest(unittest.TestCase):
    """--no-post: forecasts as usual, under the same caps, but nothing reaches Metaculus except GETs."""

    def setUp(self) -> None:
        patch_send(self)
        self.sent: list[str] = []

        def fake_request(session, method, url, *args, **kwargs):
            self.sent.append(method.upper())
            response = requests.Response()
            response.status_code = 200
            return response

        patcher = mock.patch.object(requests.Session, "request", fake_request)
        patcher.start()
        self.addCleanup(patcher.stop)
        # As main.py builds them for --no-post: read-only guards, publishing off.
        self.guards = RunGuards(
            max_llm_calls=15, max_metaculus_requests=20, min_metaculus_interval=0,
            max_tavily_searches=3, max_tavily_searches_per_question=main.MAX_TAVILY_SEARCHES_PER_QUESTION,
            metaculus_read_only=True,
        ).install()
        self.bot = make_bot(self.guards, publish=False)

    def test_forecasts_but_never_posts(self) -> None:
        publish = mock.AsyncMock(side_effect=AssertionError("posted"))
        with mock.patch.object(main.polypus, "run_research", mock.AsyncMock(return_value="research")), \
                mock.patch.object(main.polypus, "summarize_research", mock.AsyncMock(return_value="summary")), \
                mock.patch.object(main.polypus, "_make_prediction", mock.AsyncMock(
                    return_value=ReasonedPrediction(prediction_value=0.4, reasoning="r"))), \
                mock.patch.object(BinaryReport, "publish_report_to_metaculus", publish):
            reports = asyncio.run(main.forecast_single_post(self.bot, FakeMetaculusClient(question(3)), 3))
        self.assertIsInstance(reports[0], BinaryReport)
        self.assertEqual(reports[0].prediction, 0.4)
        self.assertIn("**Posted median**: 40.0%", reports[0].explanation)
        publish.assert_not_awaited()
        self.assertEqual(self.sent, ["GET"])

    def test_even_a_direct_post_is_refused(self) -> None:
        with self.assertRaises(MetaculusWriteRefused):
            requests.post("https://www.metaculus.com/api/questions/forecast/", json=[], timeout=5)
        with self.assertRaises(MetaculusWriteRefused):
            requests.post("https://www.metaculus.com/api/comments/create/", json={}, timeout=5)
        self.assertEqual(self.sent, [])
        self.assertTrue(self.guards.budget_exceeded)  # a bug: exit 1

    def test_scored_refused_with_env(self) -> None:
        with mock.patch.dict(os.environ, {"ALLOW_SCORED_TOURNAMENTS": "1"}), \
                self.assertRaises(ScoredTournamentRefused):
            asyncio.run(main.forecast_single_post(self.bot, FakeMetaculusClient(question(4, **SCORED)), 4))
        self.assertEqual(self.guards.llm_calls, 0)


class NoPostCommandLineTest(unittest.TestCase):
    """Argument checks run before any key is read or request sent."""

    def run_main(self, *args: str) -> subprocess.CompletedProcess:
        env = {**os.environ, "METACULUS_TOKEN": "", "OPENROUTER_API_KEY": "", "TAVILY_API_KEY": "",
               "ASKNEWS_API_KEY": "", "ALLOW_SCORED_TOURNAMENTS": "1"}
        return subprocess.run([sys.executable, "main.py", *args], cwd=REPO_ROOT, env=env,
                              capture_output=True, text=True, timeout=120, check=False)

    def test_no_post_refused_in_tournament_mode(self) -> None:
        for args in (("--no-post",), ("--no-post", "--mode", "tournament")):
            result = self.run_main(*args)
            self.assertEqual(result.returncode, 2)
            self.assertIn("--no-post is not allowed in tournament mode", result.stderr)

    def test_no_post_with_research_only_refused(self) -> None:
        result = self.run_main("--research-only", "--no-post", "--post-id", "1")
        self.assertEqual(result.returncode, 2)
        self.assertIn("drop --no-post", result.stderr)

    def test_workflows_never_use_no_post_or_override(self) -> None:
        for path in (REPO_ROOT / ".github" / "workflows").glob("*.yaml"):
            text = path.read_text()
            self.assertNotIn("--no-post", text, path.name)
            self.assertNotRegex(text, r"ALLOW_SCORED_TOURNAMENTS\s*:", path.name)


############################## PROMPTS ##############################


class PromptTest(unittest.TestCase):
    def setUp(self) -> None:
        self.bot = make_bot()
        self.prompts: list[str] = []

        async def capture(llm, prompt):
            self.prompts.append(prompt)
            return "Probability: 40%"

        patcher = mock.patch.object(GeneralLlm, "invoke", capture)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_summary_prompt(self) -> None:
        q = BinaryQuestion(
            question_text="Will NVDA close above its record of $239.24 before 2027?",
            id_of_post=1, page_url="https://www.metaculus.com/questions/1",
            resolution_criteria="Resolves Yes if NVDA closes above $239.24.", fine_print="",
        )
        asyncio.run(self.bot.summarize_research(q, "Polymarket: NVDA ATH by Dec 31? Yes 41%"))
        prompt = self.prompts[0]
        self.assertIn("Resolves Yes if NVDA closes above $239.24.", prompt)
        self.assertIn("use the question's value and never replace it with a different figure", prompt)
        self.assertIn("Public forecasts found:", prompt)
        for field in ("Platform", "the exact market question as written", "the probability or price",
                      "the date of that data", "same, close or different"):
            self.assertIn(field, prompt)
        self.assertIn("Never estimate or invent a price", prompt)
        self.assertIn("Polymarket: NVDA ATH by Dec 31? Yes 41%", prompt)
        self.assertNotIn("LATEST: <query>", prompt)

    def test_summary_skips_research_note(self) -> None:
        note = f"{main.RESEARCH_SKIPPED_PREFIX}: nothing. This forecast was made without news research."
        self.assertEqual(asyncio.run(self.bot.summarize_research(question(), note)), note)
        self.assertEqual(self.prompts, [])

    def test_forecast_prompts_weigh_markets(self) -> None:
        binary = question()
        mc = MultipleChoiceQuestion(question_text="Which?", id_of_post=2, page_url="u2",
                                    options=["A", "B"], resolution_criteria="rc", fine_print="")
        numeric = NumericQuestion(question_text="How many?", id_of_post=3, page_url="u3",
                                  upper_bound=100, lower_bound=0, open_upper_bound=False,
                                  open_lower_bound=False, resolution_criteria="rc", fine_print="",
                                  unit_of_measure="units")
        with mock.patch.object(main.polypus, "_binary_prompt_to_forecast", mock.AsyncMock()) as b, \
                mock.patch.object(main.polypus, "_multiple_choice_prompt_to_forecast", mock.AsyncMock()) as m, \
                mock.patch.object(main.polypus, "_numeric_prompt_to_forecast", mock.AsyncMock()) as n:
            asyncio.run(self.bot._run_forecast_on_binary(binary, "research"))
            asyncio.run(self.bot._run_forecast_on_multiple_choice(mc, "research"))
            asyncio.run(self.bot._run_forecast_on_numeric(numeric, "research"))
        for mocked in (b, m, n):
            prompt = mocked.await_args.args[1]
            with self.subTest(prompt=prompt[:40]):
                # v4.3: concrete starting-point rule (state it; move only with a stated reason).
                self.assertIn('write "Starting point: <platform>, <its value>', prompt)
                self.assertIn("Your forecast equals that value", prompt)
                self.assertIn("a community estimate is a median", prompt)
                self.assertIn("a difference in resolution criteria or timing, or news newer than that "
                              "forecast's date", prompt)
                self.assertIn("state the direction and roughly how far", prompt)
                self.assertIn("Without such a reason, do not move away from it", prompt)
                self.assertIn("treat it as weak evidence", prompt)
                self.assertIn("Never invent or guess a market price", prompt)
                self.assertIn("if the research gives a different figure, use the question's", prompt)
                self.assertLess(prompt.index("research"), prompt.index("How to use public forecasts"))

    def test_query_writer_asks_for_market_query(self) -> None:
        async def answer(llm, prompt):
            self.prompts.append(prompt)
            return "LATEST: a b\nARCHIVE: c d\nMARKET: Will e happen before 2027?"

        with mock.patch.object(GeneralLlm, "invoke", answer):
            queries = asyncio.run(self.bot._write_search_queries(question()))
        self.assertIn("MARKET: <query>", self.prompts[0])
        self.assertIn("Polymarket, Kalshi, Manifold, Metaculus, Good Judgment Open", self.prompts[0])
        self.assertEqual(queries.market, "Will e happen before 2027?")


if __name__ == "__main__":
    unittest.main()
