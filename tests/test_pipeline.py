"""
Offline tests for the v5.0 pipeline in main.py: the regex-first answer parsers,
the query plan, the research order (market APIs, Tavily, Exa, Tavily's market
search as fallback), source digests, the briefs, the multi-provider drafts
with the minimum-drafts rule, and the degradation order. No network.

Run: uv run python -m unittest discover -s tests -v
"""
import asyncio
import os
import sys
import unittest
from datetime import date, datetime, timezone
from pathlib import Path
from unittest import mock

import httpx
import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import offline_env  # noqa: E402, F401  (before main: keeps real keys out)
import forecast_parsing as fp  # noqa: E402
import main  # noqa: E402
import providers  # noqa: E402
from bot_helpers import RunGuards  # noqa: E402
from exa_news import ExaResearcher  # noqa: E402
from forecasting_tools import (  # noqa: E402
    BinaryQuestion, BinaryReport, DateQuestion, GeneralLlm, MultipleChoiceQuestion, NumericQuestion,
    ReasonedPrediction,
)
from market_apis import MarketQuote, MarketResearcher, MarketResult  # noqa: E402
from providers import (  # noqa: E402
    AZURE_GPT5_MINI, GEMINI_CRITIC, GEMINI_FLASH, GEMINI_LITE, GEMINI_LITE_FALLBACK, GROQ_QWEN, ProviderRegistry,
    ProviderUnavailable,
)
from tavily_news import TavilyResearcher  # noqa: E402

FIXTURES = REPO_ROOT / "tests" / "fixtures"
TAVILY_NEWS = (FIXTURES / "tavily_search_news.json").read_text()
TAVILY_GENERAL = (FIXTURES / "tavily_search_general.json").read_text()
EXA_NEWS = (FIXTURES / "exa_search_news.json").read_text()
EXA_GENERAL = (FIXTURES / "exa_search_general.json").read_text()
TODAY = date(2026, 11, 11)
ALL_KEYS = {
    "GEMINI_API_KEY": "g", "GROQ_API_KEY": "q", "AZURE_OPENAI_API_KEY": "a",
    "AZURE_OPENAI_ENDPOINT": "https://example-resource.services.ai.azure.com/openai/v1/",
}
ALL_MODELS = main.ENSEMBLE_MODELS + main.EXTRA_DRAFT_MODELS
QUERIES = main.SearchQueries(
    latest="Nvidia record close November 2026", archive="Nvidia all-time highs history",
    market="Will Nvidia close above $240 before 2027?", exa_news="Nvidia share price after earnings November 2026",
    exa_background="how often mega-cap stocks regain a record within two months", keywords="Nvidia stock",
)


def patch_send(test: unittest.TestCase) -> None:
    for owner, name in [(httpx.AsyncClient, "send"), (httpx.Client, "send"), (requests.Session, "request"),
                        (GeneralLlm, "_mockable_direct_call_to_model")]:
        patcher = mock.patch.object(owner, name, getattr(owner, name))
        patcher.start()
        test.addCleanup(patcher.stop)
    test.addCleanup(setattr, providers, "ACTIVE", None)


def question(n: int = 1) -> BinaryQuestion:
    return BinaryQuestion(
        question_text=f"Question {n}?", id_of_post=n, page_url=f"https://www.metaculus.com/questions/{n}",
        default_project_id=32977, tournament_slugs=["bot-testing-area"], resolution_criteria="rc", fine_print="fp",
    )


def numeric_question() -> NumericQuestion:
    return NumericQuestion(
        question_text="Highest close?", id_of_post=5, page_url="https://www.metaculus.com/questions/5",
        upper_bound=400, lower_bound=200, open_upper_bound=True, open_lower_bound=False, unit_of_measure="USD",
    )


def make_guards(env: dict | None = None, **caps: int) -> RunGuards:
    registry = ProviderRegistry(env=ALL_KEYS if env is None else env)
    settings = dict(
        max_llm_calls=100, max_metaculus_requests=0, max_news_requests=0,
        max_tavily_searches=9, max_tavily_searches_per_question=main.MAX_TAVILY_SEARCHES_PER_QUESTION,
        max_exa_searches=6, max_exa_searches_per_question=main.MAX_EXA_SEARCHES_PER_QUESTION,
        max_market_requests=24, max_market_requests_per_question=main.MAX_MARKET_REQUESTS_PER_QUESTION,
    )
    settings.update(caps)
    return RunGuards(providers=registry, **settings).install()


def make_bot(guards: RunGuards | None, models: list[str] = ALL_MODELS, utility: bool = True) -> main.polypus:
    bot = main.polypus(
        publish_reports_to_metaculus=False,
        predictions_per_research_report=len(models),
        required_successful_predictions=main.MIN_ENSEMBLE_MODELS / len(models),  # as the entry point sets it
        llms={
            "default": main.ensemble_llm(models[0]),
            "summarizer": main.utility_llm(0.3) if utility else main.free_openrouter_llm(0.3),
            "researcher": main.NEWS_RESEARCHER,
            "parser": main.utility_llm(0.0) if utility else main.free_openrouter_llm(0.0),
        },
    )
    bot.ensemble_models = list(models)
    bot.run_guards = guards
    return bot


############################## PARSERS ##############################


class ParserTest(unittest.TestCase):
    def test_binary(self) -> None:
        self.assertEqual(fp.parse_binary("Draft: Probability: 30%\n...\nFinal.\nProbability: 12%"), 0.12)
        self.assertEqual(fp.parse_binary("**Probability:** 7.5%"), 0.075)
        self.assertEqual(fp.parse_binary("probability: 100%"), 1.0)
        for text in ("I think about 40 percent.", "Probability: high", "Probability: 250%", ""):
            self.assertIsNone(fp.parse_binary(text))

    def test_options(self) -> None:
        options = ["<39", "39", "40", "41", ">41"]
        text = "Reasoning with 39: 99% inside a sentence.\n<39: 23%\n39: 24%\n40: 28%\n41: 15%\n>41: 10%"
        self.assertEqual(fp.parse_options(text, options), [("<39", 0.23), ("39", 0.24), ("40", 0.28), ("41", 0.15), (">41", 0.10)])
        named = ["Democratic Party", "Republican Party", "Other"]
        expected = [("Democratic Party", 0.65), ("Republican Party", 0.34), ("Other", 0.01)]
        for answer in ("- **Democratic Party**: 65%\n- Option Republican Party: 34%\n* Other: 1%",
                       "Democratic Party: 65\nRepublican Party: 34\nOther: 1",       # percentages without the sign
                       "Democratic Party: 0.65\nRepublican Party: 0.34\nOther: 0.01"):
            self.assertEqual(fp.parse_options(answer, named), expected)
        self.assertEqual(fp.parse_options("A: 1\nB: 0", ["A", "B"]), [("A", 1.0), ("B", 0.0)])  # decimals
        self.assertIsNone(fp.parse_options("A: 150%\nB: 0%", ["A", "B"]))
        self.assertIsNone(fp.parse_options("Democratic Party: 65%\nRepublican Party: 35%", named))  # one missing
        self.assertIsNone(fp.parse_options("A: 50%...", ["A", "B", "C"]))
        # The last list wins over an earlier draft.
        self.assertEqual(fp.parse_options("A: 10%\nB: 90%\nRevised:\nA: 30%\nB: 70%", ["A", "B"]), [("A", 0.3), ("B", 0.7)])

    def test_percentiles(self) -> None:
        text = (
            "First pass:\nPercentile 10: 100\nPercentile 90: 900\n\nFinal answer:\n"
            "Status quo value: 239.24\nChance of no change: 80%\n"
            "Percentile 10: 239.24 (lowest number value)\nPercentile 20: $239.24\n**Percentile 40:** 239.24\n"
            "Percentile 60: 239.24\nPercentile 80: 1,250.5\nPercentile 90: 1,400 (highest number value)"
        )
        self.assertEqual(fp.parse_percentiles(text),
                         [(10, 239.24), (20, 239.24), (40, 239.24), (60, 239.24), (80, 1250.5), (90, 1400.0)])
        lines = "\n".join(f"Percentile {p}: {v}" for p, v in zip(fp.PERCENTILES, (-5, -2.5, 0, 1, 2, 3)))
        self.assertEqual(fp.parse_percentiles(lines)[0], (10, -5.0))

    def test_percentiles_left_to_the_llm(self) -> None:
        def answer(**changes: str) -> str:
            values = {10: "1", 20: "2", 40: "3", 60: "4", 80: "5", 90: "6", **{int(k[1:]): v for k, v in changes.items()}}
            return "\n".join(f"Percentile {p}: {v}" for p, v in values.items())

        self.assertIsNotNone(fp.parse_percentiles(answer()))
        for changes in ({"p40": "3 million"}, {"p40": "3e6"}, {"p40": "3 x 10^6"}, {"p40": "3k"}, {"p40": "about three"},
                        {"p40": "1.5 billion"}, {"p20": "9"}, {"p90": "0"}):
            with self.subTest(changes=changes):
                self.assertIsNone(fp.parse_percentiles(answer(**changes)))
        self.assertIsNone(fp.parse_percentiles("Percentile 10: 1\nPercentile 90: 6"))  # four missing
        self.assertIsNone(fp.parse_percentiles("The 10th percentile is 5."))

    def test_date_percentiles(self) -> None:
        text = "\n".join(f"Percentile {p}: 2027-0{n}-15" for n, p in enumerate(fp.PERCENTILES, 1))
        parsed = fp.parse_date_percentiles(text + " (newest date)")
        self.assertEqual(parsed[0], (10, datetime(2027, 1, 15, tzinfo=timezone.utc)))
        self.assertEqual(parsed[-1][1], datetime(2027, 6, 15, tzinfo=timezone.utc))
        timed = text.replace("2027-01-15", "2027-01-15T12:30:00Z")
        self.assertEqual(fp.parse_date_percentiles(timed)[0][1], datetime(2027, 1, 15, 12, 30, tzinfo=timezone.utc))
        self.assertIsNone(fp.parse_date_percentiles(text.replace("2027-03-15", "March 2027")))
        self.assertIsNone(fp.parse_date_percentiles(text.replace("2027-06-15", "2026-06-15")))  # not in order
        self.assertIsNone(fp.parse_date_percentiles(text.replace("2027-02-15", "2027-02-31")))


class RegexFirstTest(unittest.TestCase):
    """The parser LLM is only called when the regex finds no final answer."""

    def setUp(self) -> None:
        self.bot = make_bot(None, utility=False)
        main._current_forecaster.set(main.ensemble_llm(GEMINI_FLASH))
        self.llm_parse = mock.AsyncMock(side_effect=AssertionError("parser LLM called"))

    def run_parse(self, coroutine_factory, answer: str):
        with mock.patch.object(GeneralLlm, "invoke", mock.AsyncMock(return_value=answer)), \
                mock.patch.object(main, "structure_output", self.llm_parse):
            return asyncio.run(coroutine_factory())

    def test_binary_without_parser_call(self) -> None:
        prediction = self.run_parse(lambda: self.bot._binary_prompt_to_forecast(question(), "p"), "Reasons.\nProbability: 99.9%")
        self.assertEqual(prediction.prediction_value, 0.99)  # still clamped to 1-99%
        self.llm_parse.assert_not_awaited()

    def test_multiple_choice_without_parser_call(self) -> None:
        q = MultipleChoiceQuestion(question_text="Which?", options=["A", "B", "C"], id_of_post=2,
                                   page_url="https://www.metaculus.com/questions/2")
        prediction = self.run_parse(lambda: self.bot._multiple_choice_prompt_to_forecast(q, "p"), "A: 50%\nB: 30%\nC: 15%")
        got = {o.option_name: o.probability for o in prediction.prediction_value.predicted_options}
        self.assertAlmostEqual(got["A"], 0.5 / 0.95)  # renormalized as before
        self.llm_parse.assert_not_awaited()

    def test_numeric_and_date_without_parser_call(self) -> None:
        values = (240, 250, 260, 270, 290, 320)
        answer = "\n".join(f"Percentile {p}: {v}" for p, v in zip(fp.PERCENTILES, values))
        prediction = self.run_parse(lambda: self.bot._numeric_prompt_to_forecast(numeric_question(), "p"), answer)
        self.assertEqual([p.value for p in prediction.prediction_value.declared_percentiles], list(values))
        self.assertEqual(prediction.prediction_value.declared_percentiles[0].percentile, 0.1)
        dates = DateQuestion(
            question_text="When?", id_of_post=6, page_url="https://www.metaculus.com/questions/6",
            upper_bound=datetime(2028, 1, 1, tzinfo=timezone.utc), lower_bound=datetime(2026, 1, 1, tzinfo=timezone.utc),
            open_upper_bound=True, open_lower_bound=False,
        )
        answer = "\n".join(f"Percentile {p}: 2027-0{n}-15" for n, p in enumerate(fp.PERCENTILES, 1))
        prediction = self.run_parse(lambda: self.bot._date_prompt_to_forecast(dates, "p"), answer)
        self.assertEqual(len(prediction.prediction_value.declared_percentiles), 6)
        self.llm_parse.assert_not_awaited()

    def test_fallbacks_to_the_parser_llm(self) -> None:
        from forecasting_tools import BinaryPrediction, Percentile

        # No "Probability:" line.
        self.llm_parse = mock.AsyncMock(return_value=BinaryPrediction(prediction_in_decimal=0.4))
        prediction = self.run_parse(lambda: self.bot._binary_prompt_to_forecast(question(), "p"), "About forty percent.")
        self.assertEqual(prediction.prediction_value, 0.4)
        self.assertEqual(self.llm_parse.await_args.kwargs["allowed_tries"], main.PARSER_TRIES)
        # Values far outside the question's range (other units): the regex result is not trusted.
        values = (240e6, 250e6, 260e6, 270e6, 290e6, 320e6)
        answer = "\n".join(f"Percentile {p}: {v:.0f}" for p, v in zip(fp.PERCENTILES, values))
        converted = [Percentile(percentile=p / 100, value=v / 1e6) for p, v in zip(fp.PERCENTILES, values)]
        self.llm_parse = mock.AsyncMock(return_value=converted)
        prediction = self.run_parse(lambda: self.bot._numeric_prompt_to_forecast(numeric_question(), "p"), answer)
        self.assertEqual(prediction.prediction_value.declared_percentiles[0].value, 240)
        self.llm_parse.assert_awaited_once()

    def test_cut_off_answer_fails_without_parser_calls(self) -> None:
        answer = f"Long reasoning that never reaches the answer\n\n{providers.TRUNCATED_MARKER}"
        for run in (lambda: self.bot._binary_prompt_to_forecast(question(), "p"),
                    lambda: self.bot._numeric_prompt_to_forecast(numeric_question(), "p")):
            with self.assertRaises(ValueError) as raised:
                self.run_parse(run, answer)
            self.assertIn("cut off", str(raised.exception))
        self.llm_parse.assert_not_awaited()


############################## QUERY PLAN ##############################


class QueryPlanTest(unittest.TestCase):
    def test_six_lines(self) -> None:
        text = ("LATEST: a\nARCHIVE: b\nMARKET: Will c?\nEXA_NEWS: d\n**EXA_BACKGROUND:** e\nKEYWORDS: Nvidia stock price record")
        queries = main.parse_search_queries(text, "fallback")
        self.assertEqual(queries, main.SearchQueries("a", "b", "", "Will c?", "d", "e", "Nvidia stock price record"))
        self.assertEqual(main.market_keywords(queries), "Nvidia stock price")  # at most three

    def test_old_three_line_answer_still_works(self) -> None:
        queries = main.parse_search_queries("LATEST: a\nARCHIVE: b\nMARKET: Will the Fed cut interest rates in December 2026?", "q")
        self.assertEqual((queries.exa_news, queries.exa_background, queries.keywords), ("", "", ""))
        self.assertEqual(main.market_keywords(queries), "Fed cut interest")

    def test_prompt(self) -> None:
        bot = make_bot(None, utility=False)
        invoke = mock.AsyncMock(return_value="LATEST: a\nARCHIVE: b\nMARKET: c\nEXA_NEWS: d\nEXA_BACKGROUND: e\nKEYWORDS: f g")
        with mock.patch.object(GeneralLlm, "invoke", invoke):
            queries = asyncio.run(bot._write_search_queries(question()))
        prompt = invoke.await_args.args[0]
        for part in ("LATEST: <query>", "MARKET: <query>", "EXA_NEWS: <query>", "EXA_BACKGROUND: <query>", "KEYWORDS: <keywords>",
                     "2 or 3 plain keywords", "exactly these six lines"):
            self.assertIn(part, prompt)
        self.assertEqual(queries.keywords, "f g")


############################## RESEARCH ORDER ##############################


class Web:
    """Tavily and Exa answers by search kind; records every body."""

    def __init__(self, tavily: dict | None = None, exa: dict | None = None) -> None:
        self.tavily = {"news": httpx.Response(200, text=TAVILY_NEWS), "general": httpx.Response(200, text=TAVILY_GENERAL),
                       "market": httpx.Response(200, text='{"results": []}'), **(tavily or {})}
        self.exa = {"news": httpx.Response(200, text=EXA_NEWS), "general": httpx.Response(200, text=EXA_GENERAL), **(exa or {})}
        self.tavily_kinds: list[str] = []
        self.exa_kinds: list[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        import json

        body = json.loads(request.content)
        if request.url.host == "api.tavily.com":
            kind = "market" if body.get("include_domains") else body["topic"]
            self.tavily_kinds.append(kind)
            return self.tavily[kind]
        kind = "news" if body.get("category") == "news" else "general"
        self.exa_kinds.append(kind)
        return self.exa[kind]


def quotes(*questions: str) -> MarketResult:
    return MarketResult(
        quotes=[MarketQuote("Manifold", q, "19% yes", "2026-11-10", "last trade", "2026-12-31", "https://manifold.markets/x/y")
                for q in questions],
        searches=[("Manifold", "Nvidia stock")], fetched="2026-11-11",
    )


class ResearchOrderTest(unittest.TestCase):
    def setUp(self) -> None:
        patch_send(self)
        self.guards = make_guards()
        self.bot = make_bot(self.guards)
        self.web = Web()
        self.markets = mock.Mock(spec=MarketResearcher)
        self.markets.research = mock.AsyncMock(return_value=quotes("Nvidia above $240 before 2027?"))
        self.bot.market_apis = self.markets
        self.env = {"ASKNEWS_API_KEY": "", "TAVILY_API_KEY": "tvly-test-key", "EXA_API_KEY": "exa-test-key"}
        patcher = mock.patch.object(main.polypus, "_write_search_queries", mock.AsyncMock(return_value=QUERIES))
        patcher.start()
        self.addCleanup(patcher.stop)

    def research(self, n: int = 1) -> tuple[str, main.ResearchRecord]:
        transport = httpx.MockTransport(self.web)
        if self.bot.tavily is None:
            self.bot.tavily = TavilyResearcher("tvly-test-key", self.guards.try_charge_tavily_search, transport=transport, today=lambda: TODAY)
        if self.bot.exa is None:
            self.bot.exa = ExaResearcher("exa-test-key", self.guards.try_charge_exa_search, transport=transport, today=lambda: TODAY)
        with mock.patch.dict(os.environ, self.env):
            text = asyncio.run(self.bot.run_research(question(n)))
        return text, self.bot._research_records[question(n).page_url]

    def test_market_apis_then_tavily_and_exa(self) -> None:
        text, record = self.research()
        self.markets.research.assert_awaited_once_with("Nvidia stock")
        # The APIs found a market: Tavily's own market search is not sent.
        self.assertEqual(self.web.tavily_kinds, ["news", "general"])
        self.assertEqual(self.web.exa_kinds, ["news", "general"])
        self.assertEqual(record.provider, "Tavily + Exa")
        self.assertEqual((self.guards.tavily_searches, self.guards.exa_searches), (2, 2))
        # Market prices first, then Tavily, then Exa.
        order = [text.index(part) for part in ("*Prediction markets (prices from the platforms' APIs",
                                               "(Tavily web search)", "(Exa search)")]
        self.assertEqual(order, sorted(order))
        self.assertIn('Manifold: "Nvidia above $240 before 2027?" | 19% yes | price date 2026-11-10 (last trade)', text)
        lines = "\n".join(main.research_header_lines(record))
        for part in ("*News research*: Tavily web search (basic search) + Exa search (lite, highlights)",
                     "- Exa search (latest): news since 2026-10-28: `Nvidia share price after earnings November 2026`",
                     "- Sources used, Exa (", "- Market APIs searched: Manifold `Nvidia stock`",
                     "- Market prices found (1; from the platforms' APIs):", "(markets-daily.example, 2026-11-10)"):
            self.assertIn(part, lines)
        self.assertNotIn("- Market query:", lines)

    def test_tavily_market_search_is_the_fallback(self) -> None:
        self.markets.research.return_value = MarketResult(errors=["Polymarket ConnectError"], searches=[("Manifold", "Nvidia stock")])
        self.web.tavily["market"] = httpx.Response(200, text='{"results": [{"title": "NVDA above 240?", "url": '
                                                             '"https://polymarket.com/event/nvda", "content": "Yes 14%"}]}')
        text, record = self.research()
        self.assertEqual(self.web.tavily_kinds, ["news", "market", "general"])
        self.assertEqual(self.web.tavily and record.tavily.market_items[0].domain, "polymarket.com")
        self.assertIn("Public forecasts and prediction markets", text)
        lines = "\n".join(main.research_header_lines(record))
        self.assertIn("- Market query: `Will Nvidia close above $240 before 2027?`", lines)
        self.assertIn("- Market API problems: Polymarket ConnectError", lines)

    def test_market_apis_crashing_or_capped_cost_nothing(self) -> None:
        self.markets.research.side_effect = RuntimeError("bug")
        text, record = self.research()
        self.assertEqual(record.provider, "Tavily + Exa")
        self.assertEqual(self.web.tavily_kinds, ["news", "market", "general"])
        self.assertIn("Market APIs failed (RuntimeError)", record.notes)
        self.guards.max_market_requests = 0  # cap used up: the APIs are skipped without a note
        self.markets.research.reset_mock()
        _, record = self.research(2)
        self.markets.research.assert_not_awaited()
        self.assertIsNone(record.markets)

    def test_exa_off_means_tavily_alone(self) -> None:
        self.web.exa["news"] = httpx.Response(402, text="{}")
        text, record = self.research()
        self.assertEqual(record.provider, "Tavily")
        self.assertEqual(self.web.exa_kinds, ["news"])  # no retry, no background search
        self.assertNotIn("(Exa search)", text)
        self.assertIn("Exa found nothing", record.notes)
        _, second = self.research(2)
        self.assertEqual(self.web.exa_kinds, ["news"])  # off for the rest of the run
        self.assertIn("Exa failed earlier in this run (Exa HTTP 402 (payment required / credits used up))", second.notes)
        self.assertEqual(second.provider, "Tavily")
        self.assertIn("FAILED (Exa HTTP 402", main.exa_status(self.bot.exa))

    def test_tavily_off_means_exa_alone(self) -> None:
        self.web.tavily["news"] = httpx.Response(432, text="{}")
        text, record = self.research()
        self.assertEqual(record.provider, "Exa")
        self.assertIn("Tavily found nothing", record.notes)
        self.assertNotIn("GDELT tried", " ".join(record.notes))
        self.assertIn("*News research*: Exa search (lite, highlights)", main.research_header_lines(record)[0])

    def test_exa_not_configured_or_capped(self) -> None:
        self.env["EXA_API_KEY"] = ""
        self.bot.exa = mock.Mock(side_effect=AssertionError("Exa used"))
        _, record = self.research()
        self.assertEqual((record.provider, record.exa), ("Tavily", None))
        self.assertEqual(self.web.exa_kinds, [])
        self.assertNotIn("Exa", " ".join(record.notes))  # not configured: nothing to report per question
        self.assertEqual(main.exa_status(None), "not configured (no EXA_API_KEY)")
        self.env["EXA_API_KEY"] = "exa-test-key"
        self.guards.max_exa_searches = 0
        _, record = self.research(2)
        self.assertIn("Exa search cap reached (0/0 used)", record.notes)

    def test_same_page_from_both_sources_is_kept_once(self) -> None:
        import json

        tavily_url = json.loads(TAVILY_NEWS)["results"][0]["url"]
        exa = json.loads(EXA_NEWS)
        exa["results"][0]["url"] = tavily_url + "/"
        self.web.exa["news"] = httpx.Response(200, text=json.dumps(exa))
        _, record = self.research()
        self.assertNotIn(tavily_url.rstrip("/"), {item.url.rstrip("/") for item in record.exa.items})
        self.assertEqual(len(record.exa.items), 7)

    def test_only_market_prices(self) -> None:
        self.web.tavily = {k: httpx.Response(200, text='{"results": []}') for k in ("news", "general", "market")}
        self.web.exa = {k: httpx.Response(200, text='{"results": []}') for k in ("news", "general")}
        text, record = self.research()
        self.assertEqual(record.provider, "market APIs")
        self.assertTrue(text.startswith("*Prediction markets"))

    def test_nothing_anywhere_falls_through_to_gdelt_then_no_research(self) -> None:
        self.markets.research.return_value = MarketResult()
        self.web.tavily = {k: httpx.Response(200, text='{"results": []}') for k in ("news", "general", "market")}
        self.web.exa = {k: httpx.Response(200, text='{"results": []}') for k in ("news", "general")}
        text, record = self.research()
        self.assertTrue(text.startswith(main.RESEARCH_SKIPPED_PREFIX))  # GDELT's cap is 0 in this test
        self.assertIsNone(record.provider)
        self.assertIn("Tavily found nothing; GDELT tried", record.notes)


############################## DIGESTS AND BRIEFS ##############################


class DigestTest(unittest.TestCase):
    def setUp(self) -> None:
        patch_send(self)
        self.guards = make_guards()
        self.bot = make_bot(self.guards)
        self.prompts: list[tuple[str, str]] = []
        self.fail_models: set[str] = set()

        async def fake_invoke(llm: GeneralLlm, prompt: str, system_prompt=None) -> str:
            if isinstance(llm, main.FallbackLlm):
                return await main.FallbackLlm.invoke(llm, prompt, system_prompt)
            self.prompts.append((llm.model, prompt))
            if llm.model in self.fail_models:
                raise TimeoutError("slow")
            if "You extract dated facts" in prompt:
                source = "Tavily" if "The search results (Tavily)" in prompt else "Exa"
                return f"Dated facts:\n- [2026-11-10] NVDA closed at $168.89 ({source})\n\nLatest values:\n- NVDA close: $168.89, 2026-11-10"
            return "As of 2026-11-10: NVDA closed at $168.89.\nPublic forecasts found: none"

        self.fallback_invoke = main.FallbackLlm.invoke
        patcher = mock.patch.object(GeneralLlm, "invoke", fake_invoke)
        patcher.start()
        self.addCleanup(patcher.stop)
        # FallbackLlm.invoke is defined on the subclass, so it is not replaced by the patch above.
        self.record = self.make_record()

    def make_record(self, n: int = 1) -> main.ResearchRecord:
        from exa_news import ExaResult, parse_exa_response
        from tavily_news import TavilyResult, parse_tavily_response

        record = main.ResearchRecord(provider="Tavily + Exa", queries=QUERIES)
        record.tavily = TavilyResult(items=parse_tavily_response(200, TAVILY_NEWS, "latest"))
        record.exa = ExaResult(items=parse_exa_response(200, EXA_NEWS, "latest")[0])
        record.markets = quotes("Nvidia above $240 before 2027?")
        self.bot._research_records[question(n).page_url] = record
        return record

    def raw(self) -> str:
        return "\n".join([self.record.markets.text, self.record.tavily.text, self.record.exa.text])

    def test_one_digest_per_source_by_the_utility_model(self) -> None:
        raw = self.raw()
        digested = asyncio.run(self.bot._digest_research(question(), raw))
        self.assertEqual([model for model, _ in self.prompts], [GEMINI_LITE, GEMINI_LITE])
        tavily_prompt, exa_prompt = (p for _, p in self.prompts)
        self.assertIn("The search results (Tavily)", tavily_prompt)
        self.assertIn("The search results (Exa)", exa_prompt)
        for part in ("Dated facts:", "Background and base rates:", "Latest values:", "Public forecasts:", "Not found:",
                     "The latest value is the one with the most recent date, never the first one mentioned",
                     "- [YYYY-MM-DD] fact (source: domain)", "Never estimate or invent a price",
                     "never replace them with a different figure from the results", "Question 1?", "rc"):
            self.assertIn(part, tavily_prompt)
        # The brief: API market prices verbatim, then each digest with its dated source list.
        self.assertTrue(digested.startswith("*Prediction markets (prices from the platforms' APIs"))
        self.assertIn("*Dated facts from the Tavily search results:*", digested)
        self.assertIn("*Dated facts from the Exa search results:*", digested)
        self.assertIn("Sources (Exa):\n1. [Acme Chips shares slip ahead of earnings]", digested)
        self.assertIn("(markets-daily.example, 2026-11-10)", digested)
        self.assertNotIn(self.record.exa.items[0].text[:80], digested)  # raw excerpts are replaced
        self.assertEqual(self.record.digests, "Tavily, Exa (gemini-3.5-flash-lite)")
        self.assertIn("- Research digests (dated facts, latest values): Tavily, Exa (gemini-3.5-flash-lite)",
                      main.research_header_lines(self.record))
        self.assertEqual(self.guards.providers.calls["gemini-3.5-flash-lite"], 0)  # invoke is faked above the guard

    def test_utility_falls_back_lite_then_older_lite_then_openrouter(self) -> None:
        chain = self.bot.get_llm("summarizer", "llm")
        self.assertEqual([llm.model for llm in chain.chain],
                         [GEMINI_LITE, GEMINI_LITE_FALLBACK, f"openrouter/{main.FREE_OPENROUTER_MODELS[0]}"])
        self.fail_models = {GEMINI_LITE}
        asyncio.run(self.bot.summarize_research(question(), "research"))
        self.assertEqual([m for m, _ in self.prompts], [GEMINI_LITE, GEMINI_LITE_FALLBACK])
        self.prompts.clear()
        self.guards.providers.off[GEMINI_LITE] = "HTTP 404 (model not found)"  # off: skipped without a call
        asyncio.run(self.bot.summarize_research(question(), "research"))
        self.assertEqual([m for m, _ in self.prompts], [GEMINI_LITE_FALLBACK])
        self.assertEqual(self.bot._digest_model(), GEMINI_LITE_FALLBACK)

    def test_without_gemini_the_flow_is_v43(self) -> None:
        self.guards.providers.off["gemini"] = "HTTP 403 (forbidden)"
        raw = self.raw()
        self.assertIsNone(self.bot._digest_model())
        self.assertIs(asyncio.run(self.bot._digest_research(question(), raw)), raw)  # raw results, no digest call
        self.assertEqual(self.prompts, [])
        self.assertEqual(self.record.digests, "")
        summary = asyncio.run(self.bot.summarize_research(question(), raw))  # one summary call, on OpenRouter
        self.assertEqual([m for m, _ in self.prompts], [f"openrouter/{main.FREE_OPENROUTER_MODELS[0]}"])
        self.assertIn("As of 2026-11-10", summary)

    def test_v43_bot_configuration_never_digests(self) -> None:
        bot = make_bot(self.guards, utility=False)  # plain OpenRouter summarizer, as before v5.0
        bot._research_records[question().page_url] = self.record
        raw = self.raw()
        self.assertIs(asyncio.run(bot._digest_research(question(), raw)), raw)
        self.assertIs(asyncio.run(make_bot(None)._digest_research(question(), raw)), raw)  # no guards: no pipeline

    def test_a_failed_digest_keeps_that_sources_raw_results(self) -> None:
        async def flaky(question_, source: str, text: str) -> str:
            if source == "Exa":
                raise ProviderUnavailable("per-run cap reached")
            return "Dated facts:\n- [2026-11-10] fact"

        with mock.patch.object(self.bot, "_digest_source", side_effect=flaky):
            digested = asyncio.run(self.bot._digest_research(question(), self.raw()))
        self.assertIn("*Dated facts from the Tavily search results:*", digested)
        self.assertIn(self.record.exa.text, digested)
        self.assertEqual(self.record.digests, "Tavily (gemini-3.5-flash-lite)")

    def test_skipped_and_other_research_is_left_alone(self) -> None:
        note = f"{main.RESEARCH_SKIPPED_PREFIX}: nothing found."
        self.assertIs(asyncio.run(self.bot._digest_research(question(), note)), note)
        self.record.provider = "GDELT"
        self.assertIs(asyncio.run(self.bot._digest_research(question(), "gdelt text")), "gdelt text")
        self.assertEqual(self.prompts, [])

    def test_summary_prompt_uses_the_latest_dated_value(self) -> None:
        asyncio.run(self.bot.summarize_research(question(), "digests"))
        prompt = self.prompts[-1][1]
        for part in ("the current value is the one with the most recent date",
                     'Begin the summary with "As of <the most recent date in the research>:"',
                     "Public forecasts found:", "Never estimate or invent a price"):
            self.assertIn(part, prompt)
        guidance = self.bot._public_forecast_guidance()
        self.assertIn("The current value of any price, index, count or total is the one with the most recent date", guidance)


############################## DRAFTS ##############################


class DraftTest(unittest.TestCase):
    """Six drafts from four providers; the median; the minimum-drafts rule. (The critic: test_critic.py.)"""

    def setUp(self) -> None:
        patch_send(self)
        self.guards = make_guards()
        self.bot = make_bot(self.guards)
        self.research_seen: dict[str, str] = {}

    def run_bot(self, forecasts: dict[str, float | Exception], research: str = "raw research"):
        async def fake_prediction(question_, research_):
            model = main._current_forecaster.get().model.removeprefix("openrouter/")
            self.research_seen[model] = research_
            outcome = forecasts[model]
            if isinstance(outcome, BaseException):
                raise outcome
            return ReasonedPrediction(prediction_value=outcome, reasoning="because")

        with mock.patch.object(self.bot, "_make_prediction", side_effect=fake_prediction), \
                mock.patch.object(self.bot, "run_research", mock.AsyncMock(return_value=research)), \
                mock.patch.object(self.bot, "summarize_research", mock.AsyncMock(return_value="As of 2026-11-10: summary")), \
                mock.patch.object(BinaryReport, "publish_report_to_metaculus", mock.AsyncMock()):
            return asyncio.run(self.bot.forecast_questions([question()], return_exceptions=True))[0]

    def test_entry_point_models(self) -> None:
        self.assertEqual(main.EXTRA_DRAFT_MODELS, [AZURE_GPT5_MINI, GEMINI_FLASH, GROQ_QWEN])  # Gemma removed in step 16
        self.assertEqual(len(ALL_MODELS), 5)
        # At least 4 draft models from 3 providers.
        self.assertGreaterEqual(len({providers.provider_of(main.registry_name(m)) for m in ALL_MODELS}), 3)
        for model in main.EXTRA_DRAFT_MODELS:
            llm = main.ensemble_llm(model)
            self.assertEqual((llm.model, llm.allowed_tries), (model, 1))  # the registry does the one retry
            self.assertNotIn("extra_body", llm.litellm_kwargs)
        self.assertEqual(main.ensemble_llm(main.ENSEMBLE_MODELS[0]).allowed_tries, 1)
        self.assertEqual(main.registry_name(main.ENSEMBLE_MODELS[0]), f"openrouter/{main.ENSEMBLE_MODELS[0]}")
        self.assertEqual(main.registry_name(GROQ_QWEN), GROQ_QWEN)
        source = (REPO_ROOT / "main.py").read_text()
        self.assertIn("template_bot.ensemble_models = draft_models", source)
        self.assertIn("if guards.providers.configured(providers.provider_of(model))", source)
        self.assertIn('"summarizer": utility_llm(temperature=0.3)', source)
        self.assertIn('"parser": utility_llm(temperature=0.0)', source)

    def test_median_of_five_and_comment(self) -> None:
        values = dict(zip(ALL_MODELS, (0.10, 0.20, 0.30, 0.40, 0.50)))
        report = self.run_bot(values)
        self.assertIsInstance(report, BinaryReport)
        self.assertAlmostEqual(report.prediction, 0.3)
        comment = report.explanation
        self.assertTrue(comment.startswith("# SUMMARY\nBot version: v5.5 (multi-provider ensemble + critic, own CDF tails, repeated gpt-5-mini drafts, weekly updates, measured weather and price data, source page, news: Tavily + Exa + follow-up search + market APIs)\n"))
        self.assertIn("median of 5 of 5 models", comment)
        self.assertNotIn("*Critic*", comment)  # no critic configured in this bot: the plain median
        for label in ("azure/gpt-5-mini: 30.0%", "gemini/gemini-3.6-flash: 40.0%", "groq/qwen/qwen3.8-27b: 50.0%",
                      "nvidia/nemotron-3-ultra-550b-a55b: 10.0%"):
            self.assertIn(f"- {label}", comment)
        self.assertIn("*Model*: azure/gpt-5-mini", comment)

    def test_failed_models_are_left_out(self) -> None:
        values: dict = dict(zip(ALL_MODELS, (0.10, 0.20, 0.30, 0.40, 0.50)))
        values[GEMINI_FLASH] = providers.ProviderHttpError("gemini", 500, "HTTP 500 (server error)")
        values[ALL_MODELS[0]] = AssertionError("Answer is not a string")
        report = self.run_bot(values)
        self.assertAlmostEqual(report.prediction, 0.3)  # median of 0.2 0.3 0.5
        self.assertIn("median of 3 of 5 models", report.explanation)
        self.assertIn("- gemini/gemini-3.6-flash: failed (ProviderHttpError)", report.explanation)

    def test_minimum_three_drafts_from_two_providers(self) -> None:
        down = TimeoutError("slow")
        or1, or2 = main.ENSEMBLE_MODELS
        cases = [
            ({or1: 0.2, or2: 0.3, AZURE_GPT5_MINI: 0.4}, None),                       # 3 drafts, 2 providers
            ({or1: 0.2, or2: 0.3}, "got 2 from 1"),                                   # one provider only
            ({or1: 0.2, AZURE_GPT5_MINI: 0.4}, "got 2 from 2"),                       # too few
            ({GEMINI_FLASH: 0.2, AZURE_GPT5_MINI: 0.3, GROQ_QWEN: 0.4}, None),        # no OpenRouter draft at all
            ({GEMINI_FLASH: 0.2, GROQ_QWEN: 0.3}, "got 2 from 2"),
        ]
        for succeeded, expected in cases:
            with self.subTest(succeeded=list(succeeded)):
                shortfall = self.bot._draft_shortfall(list(succeeded))
                if expected is None:
                    self.assertIsNone(shortfall)
                else:
                    self.assertIn(expected, shortfall)
        report = self.run_bot({m: (0.3 if m in main.ENSEMBLE_MODELS else down) for m in ALL_MODELS})
        self.assertIsInstance(report, BaseException)
        self.assertIn("minimum 3 drafts from 2 providers; got 2 from 1", str(report))
        outcome = main.classify_run([report], self.guards)
        self.assertEqual((outcome.posted, len(outcome.skipped)), ([], 1))  # skipped: retried on the next run

    def test_v43_rule_when_every_other_provider_is_out(self) -> None:
        or1, or2 = main.ENSEMBLE_MODELS
        # No key for any other provider.
        patch = make_guards(env={})
        bot = make_bot(patch)
        self.assertIsNone(bot._draft_shortfall([or1, or2]))
        self.assertIn("minimum 2", bot._draft_shortfall([or1]))
        # Keys set, but everything else was turned off or capped during the run.
        registry = self.guards.providers
        registry.off["gemini"] = "HTTP 403 (forbidden)"
        registry.off[GROQ_QWEN] = "HTTP 429 (rate limited) twice"
        self.assertIn("minimum 3 drafts", self.bot._draft_shortfall([or1, or2]))  # Azure is still in play
        registry.azure_usd = registry.azure_usd_cap
        self.assertIsNone(self.bot._draft_shortfall([or1, or2]))
        failed = ProviderUnavailable("off")
        report = self.run_bot({m: (0.3 if m in (or1, or2) else failed) for m in ALL_MODELS})
        self.assertIsInstance(report, BinaryReport)
        self.assertIn("median of 2 of 5 models", report.explanation)

    def test_groq_gets_the_compact_brief(self) -> None:
        record = main.ResearchRecord(provider="Tavily + Exa", digests="Tavily, Exa (gemini-3.5-flash-lite)")
        record.markets = quotes("Nvidia above $240 before 2027?")
        self.bot._research_records[question().page_url] = record
        long_digests = "*Dated facts from the Tavily search results:*\n" + "- [2026-11-10] fact\n" * 800

        async def digest(question_, research_):
            return long_digests

        with mock.patch.object(self.bot, "_digest_research", side_effect=digest):
            self.run_bot(dict.fromkeys(ALL_MODELS, 0.3))
        full, compact = self.research_seen[AZURE_GPT5_MINI], self.research_seen[GROQ_QWEN]
        self.assertTrue(full.startswith("*Synthesis:*\nAs of 2026-11-10: summary\n\n*Dated facts from the Tavily"))
        for model in ALL_MODELS:
            if model != GROQ_QWEN:
                self.assertEqual(self.research_seen[model], full)
        self.assertIn("As of 2026-11-10: summary", compact)
        self.assertIn('Manifold: "Nvidia above $240 before 2027?" | 19% yes', compact)  # API prices kept
        self.assertNotIn("Dated facts from the Tavily", compact)
        self.assertTrue(compact.endswith(main.COMPACT_BRIEF_NOTE))
        self.assertLessEqual(len(compact), main.MAX_COMPACT_BRIEF_CHARS + len(main.COMPACT_BRIEF_NOTE) + 20)
        self.assertEqual(main.COMPACT_BRIEF_MODELS, {GROQ_QWEN})

    def test_compact_brief_is_cut_to_fit(self) -> None:
        brief = self.bot._compact_brief(question(), "word " * 3000, "summary")
        self.assertLessEqual(len(brief), main.MAX_COMPACT_BRIEF_CHARS + len(main.COMPACT_BRIEF_NOTE) + 20)
        self.assertIn("… (cut)", brief)
        # The brief plus the longest prompt template stays inside Groq's estimated input limit.
        limit_chars = providers.MODELS[GROQ_QWEN].max_input_tokens * 3
        self.assertLess(main.MAX_COMPACT_BRIEF_CHARS + 7500, limit_chars)


############################## RUN OUTCOME ##############################


class RunOutcomeTest(unittest.TestCase):
    def setUp(self) -> None:
        patch_send(self)
        self.guards = make_guards()

    def test_billing_flag_fails_the_run(self) -> None:
        self.assertEqual(main.classify_run([], self.guards).exit_code, 0)
        self.guards.providers.billing_flags.append("groq: HTTP 402 (payment required) mentions billing or payment.")
        outcome = main.classify_run([], self.guards)
        self.assertEqual(outcome.exit_code, 1)
        self.assertIn("groq: HTTP 402", outcome.problems[0])

    def test_provider_being_off_does_not_fail_the_run(self) -> None:
        self.guards.providers.off["gemini"] = "HTTP 401 (key rejected)"
        self.guards.providers.off[GROQ_QWEN] = "HTTP 429 (rate limited) twice"
        self.assertEqual(main.classify_run([], self.guards).exit_code, 0)

    def test_job_summary(self) -> None:
        registry = self.guards.providers
        registry.off[GEMINI_CRITIC] = "HTTP 500 (server error) twice in a row"
        registry.off["groq"] = "HTTP 401 (key rejected)"
        registry.calls["openrouter"] = 9
        registry.azure_usd, registry.azure_tokens = 0.0321, [30000, 12300]
        outcome = main.classify_run([], self.guards)
        with mock.patch.dict(os.environ, {"EXA_API_KEY": "k"}):
            text = main.run_summary_markdown(outcome, self.guards, None)
        for part in (
            "**Exa**: not used this run", "**Market APIs**: not used this run",
            "**LLM providers** (calls this run / run cap; today / day cap; free limit)",
            "- openrouter: 9/30; 0/35; free limit 50/day; ok",
            "- gemini-3.6-flash: 0/4; 0/5; free limit 20/day; ok",
            "- gemini-3.8-flash: 0/4; 0/6; free limit 20/day; model off for this run (gemini-3.8-flash: HTTP 500 (server error) twice in a row)",
            "- groq-qwen3.8-27b: 0/6; 0/12; free limit 1000/day; OFF for this run (HTTP 401 (key rejected))",
            "- **Azure estimated spend**: $0.0321 this run (cap $0.15; 30000 input + 12300 output tokens at $0.25/$2 per 1M)",
            "Exa searches: 0/6, market-API requests: 0/24",
        ):
            self.assertIn(part, text)

    def test_degradation_order(self) -> None:
        """What goes first as providers drop out; nothing here fails the run."""
        bot = make_bot(self.guards)
        registry = self.guards.providers
        or1, or2 = main.ENSEMBLE_MODELS
        all_drafts = list(ALL_MODELS)
        # 1. The Gemini 3.6 Flash draft goes first (20 requests a day): the other four still post.
        registry.calls["gemini-3.6-flash"] = registry.per_run["gemini-3.6-flash"]
        self.assertIsNotNone(registry.unavailable_reason(GEMINI_FLASH))
        self.assertIsNone(bot._draft_shortfall([m for m in all_drafts if m != GEMINI_FLASH]))
        self.assertEqual(bot._digest_model(), GEMINI_LITE)  # digests and synthesis unaffected
        # 2. Flash-Lite out: the older Flash-Lite writes the digests.
        registry.off[GEMINI_LITE] = "HTTP 429 (rate limited) twice"
        self.assertEqual(bot._digest_model(), GEMINI_LITE_FALLBACK)
        # 3. All of Gemini out: no digests (raw results, one OpenRouter summary: v4.3's research flow);
        #    drafts from OpenRouter + Groq + Azure still need 3 from 2 providers.
        registry.off["gemini"] = "HTTP 403 (forbidden)"
        self.assertIsNone(bot._digest_model())
        self.assertEqual([llm.model for llm in bot.get_llm("summarizer", "llm").available()],
                         [f"openrouter/{main.FREE_OPENROUTER_MODELS[0]}"])
        self.assertIsNone(bot._draft_shortfall([or1, or2, GROQ_QWEN]))
        self.assertIsNotNone(bot._draft_shortfall([or1, or2]))
        # 4. Groq and Azure out as well: exactly v4.3 (OpenRouter models, at least two of them).
        registry.off["groq"] = "HTTP 401 (key rejected)"
        registry.off["azure"] = "HTTP 403 (forbidden)"
        self.assertIsNone(bot._draft_shortfall([or1, or2]))
        self.assertIsNotNone(bot._draft_shortfall([or1]))
        self.assertEqual(main.classify_run([], self.guards).exit_code, 0)
        # Exa out: Tavily alone (ResearchOrderTest.test_exa_off_means_tavily_alone);
        # market APIs out: Tavily's market search (test_tavily_market_search_is_the_fallback).


if __name__ == "__main__":
    unittest.main()
