"""
Offline tests for exa_news.py (lite search only, caps, errors) and
market_apis.py (Manifold, Polymarket, Kalshi parsers on saved responses, caps,
per-platform failure). No network: httpx.MockTransport everywhere.

Run: uv run python -m unittest discover -s tests -v
"""
import asyncio
import json
import os
import sys
import unittest
from datetime import date
from pathlib import Path
from unittest import mock

import httpx
import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import offline_env  # noqa: E402, F401  (before main: keeps real keys out)
import exa_news  # noqa: E402
import market_apis  # noqa: E402
from bot_helpers import ExaRequestRefused, PolymarketRequestRefused, RunGuards  # noqa: E402
from exa_news import ExaError, ExaResearcher  # noqa: E402
from forecasting_tools import GeneralLlm  # noqa: E402
from market_apis import MarketError, MarketResearcher  # noqa: E402

FIXTURES = REPO_ROOT / "tests" / "fixtures"
# Exa: made-up responses in Exa's /search shape. Manifold, Polymarket, Kalshi: real
# responses from 2026-11-11, trimmed.
EXA_NEWS = (FIXTURES / "exa_search_news.json").read_text()
EXA_GENERAL = (FIXTURES / "exa_search_general.json").read_text()
MANIFOLD_SEARCH = (FIXTURES / "manifold_search.json").read_text()
MANIFOLD_MARKET = (FIXTURES / "manifold_market.json").read_text()
POLYMARKET = (FIXTURES / "polymarket_search.json").read_text()
KALSHI = (FIXTURES / "kalshi_search.json").read_text()
TODAY = date(2026, 11, 11)


def patch_send(test: unittest.TestCase) -> None:
    for owner, name in [(httpx.AsyncClient, "send"), (httpx.Client, "send"), (requests.Session, "request"),
                        (GeneralLlm, "_mockable_direct_call_to_model")]:
        patcher = mock.patch.object(owner, name, getattr(owner, name))
        patcher.start()
        test.addCleanup(patcher.stop)


class Recorder:
    def __init__(self, *responses: httpx.Response) -> None:
        self.responses = list(responses)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self.responses.pop(0)


############################## EXA ##############################


class ExaParserTest(unittest.TestCase):
    def test_saved_news_sample(self) -> None:
        items, cost = exa_news.parse_exa_response(200, EXA_NEWS, "latest")
        self.assertEqual(cost, 0.004)  # lite search, highlights included
        self.assertEqual(len(items), 4)
        first = items[0]
        self.assertEqual(first.title, "Acme Chips shares slip ahead of earnings")
        self.assertEqual((first.domain, first.date, first.kind, first.rank), ("markets-daily.example", "2026-11-10", "latest", 0))
        self.assertTrue(first.text)
        self.assertLessEqual(max(len(i.text) for i in items), exa_news.MAX_EXCERPT_CHARS + 2)

    def test_missing_dates_and_bad_results(self) -> None:
        items, _ = exa_news.parse_exa_response(200, EXA_GENERAL, "archive")
        self.assertEqual([i.date for i in items][:3], ["", "", ""])  # no publishedDate: "date unknown" later
        self.assertEqual(items[3].date, "2026-11-10")
        body = json.dumps({"results": [{"title": "", "url": "https://a.org"}, {"title": "T", "url": "ftp://x"}, "junk",
                                       {"title": "Kept", "url": "https://www.b.org/x", "highlights": None}]})
        items, cost = exa_news.parse_exa_response(200, body, "latest")
        self.assertEqual([(i.title, i.domain, i.text) for i in items], [("Kept", "b.org", "")])
        self.assertEqual(cost, exa_news.USD_PER_SEARCH)  # no costDollars: the list price

    def test_errors_use_our_own_wording(self) -> None:
        cases = {401: "invalid or missing API key", 402: "payment required / credits used up", 429: "rate limited",
                 500: "server error", 418: "error"}
        for status, label in cases.items():
            with self.assertRaises(ExaError) as raised:
                exa_news.parse_exa_response(status, '{"error": "contact billing@exa.ai"}', "latest")
            self.assertEqual(str(raised.exception), f"Exa HTTP {status} ({label})")
        for body in ("<html>", "[]", '{"results": 3}'):
            with self.assertRaises(ExaError):
                exa_news.parse_exa_response(200, body, "latest")


class ExaRequestTest(unittest.TestCase):
    def test_bodies(self) -> None:
        news = exa_news.search_body("Nvidia earnings", "latest", TODAY)
        self.assertEqual(news, {
            "query": "Nvidia earnings", "type": "lite", "numResults": 8, "category": "news",
            "startPublishedDate": "2026-10-28T00:00:00.000Z", "contents": {"highlights": {"maxCharacters": 1200}},
        })
        general = exa_news.search_body("base rates", "archive", TODAY)
        self.assertEqual(general, {"query": "base rates", "type": "lite", "numResults": 8,
                                   "contents": {"highlights": {"maxCharacters": 1200}}})
        for body in (news, general):
            self.assertIsNone(exa_news.lite_search_problem("/search", body))
        self.assertEqual(exa_news.describe_search(news), "news since 2026-10-28: `Nvidia earnings`")

    def test_anything_costlier_is_a_problem(self) -> None:
        good = exa_news.search_body("q", "latest", TODAY)
        self.assertIsNotNone(exa_news.lite_search_problem("/answer", good))
        self.assertIsNotNone(exa_news.lite_search_problem("/research/v1", good))
        self.assertIsNotNone(exa_news.lite_search_problem("/contents", good))
        self.assertIsNotNone(exa_news.lite_search_problem("/search", None))
        for change in (
            {"type": "auto"}, {"type": "deep"}, {"type": "deep-lite"}, {"type": "fast"}, {"type": None},
            {"numResults": 11}, {"numResults": 100}, {"numResults": "8"},
            {"contents": {"highlights": True, "summary": {"query": "x"}}}, {"contents": {"text": True}},
            {"contents": {"highlights": {"maxCharacters": 1200}, "maxAgeHours": 0}}, {"contents": None},
            {"outputSchema": {"type": "text"}}, {"additionalQueries": ["a"]}, {"systemPrompt": "x"},
            {"category": "company"},
        ):
            with self.subTest(change=change):
                self.assertIsNotNone(exa_news.lite_search_problem("/search", {**good, **change}))
        without_type = {k: v for k, v in good.items() if k != "type"}  # Exa's default is "auto" ($7)
        self.assertIsNotNone(exa_news.lite_search_problem("/search", without_type))


class ExaGuardTest(unittest.TestCase):
    def setUp(self) -> None:
        patch_send(self)
        self.web = Recorder(*(httpx.Response(200, text=EXA_NEWS) for _ in range(6)))
        self.guards = RunGuards(max_llm_calls=0, max_metaculus_requests=0, max_exa_searches=3,
                                max_exa_searches_per_question=2).install()

    def post(self, path: str, body: dict) -> None:
        async def send() -> None:
            async with httpx.AsyncClient(transport=httpx.MockTransport(self.web)) as client:
                await client.post(f"https://api.exa.ai{path}", json=body)

        asyncio.run(send())

    def test_charged_lite_search_passes_once(self) -> None:
        body = exa_news.search_body("q", "latest", TODAY)
        with self.assertRaises(ExaRequestRefused):  # not charged
            self.post("/search", body)
        self.assertTrue(self.guards.try_charge_exa_search())
        self.post("/search", body)
        with self.assertRaises(ExaRequestRefused):  # one charge, one request
            self.post("/search", body)
        self.assertEqual(len(self.web.requests), 1)
        self.assertTrue(self.guards.budget_exceeded)  # a bug: exit 1

    def test_costlier_requests_refused_even_if_charged(self) -> None:
        body = exa_news.search_body("q", "latest", TODAY)
        for path, change in (("/answer", {}), ("/search", {"type": "deep"}), ("/search", {"contents": {"text": True}})):
            self.assertTrue(self.guards.try_charge_exa_search() or True)
            with self.subTest(path=path, change=change), self.assertRaises(ExaRequestRefused):
                self.post(path, {**body, **change})
        self.assertEqual(self.web.requests, [])

    def test_caps(self) -> None:
        self.guards.start_exa_question()
        self.assertEqual([self.guards.try_charge_exa_search() for _ in range(3)], [True, True, False])  # 2 per question
        self.guards.start_exa_question()
        self.assertEqual([self.guards.try_charge_exa_search() for _ in range(2)], [True, False])  # 3 per run
        self.assertEqual(self.guards.exa_searches, 3)
        self.assertEqual(RunGuards(max_llm_calls=0, max_metaculus_requests=0).try_charge_exa_search(), False)  # default 0


class ExaResearcherTest(unittest.TestCase):
    def researcher(self, web: Recorder, charge=lambda: True) -> ExaResearcher:
        return ExaResearcher("exa-test-key", charge, transport=httpx.MockTransport(web), today=lambda: TODAY)

    def test_two_lite_searches(self) -> None:
        web = Recorder(httpx.Response(200, text=EXA_NEWS), httpx.Response(200, text=EXA_GENERAL))
        researcher = self.researcher(web)
        result = asyncio.run(researcher.research("news query", "background query"))
        bodies = [json.loads(r.content) for r in web.requests]
        self.assertEqual([b["query"] for b in bodies], ["news query", "background query"])
        self.assertEqual([b["type"] for b in bodies], ["lite", "lite"])
        self.assertEqual([r.url.path for r in web.requests], ["/search", "/search"])
        self.assertEqual(web.requests[0].headers["x-api-key"], "exa-test-key")
        self.assertEqual([k for k, _ in result.searches], ["latest", "archive"])
        self.assertEqual(len(result.items), 8)
        self.assertAlmostEqual(researcher.cost_usd, 0.008)
        self.assertIn("Published: 2026-11-10", result.text)
        self.assertIn("Published: unknown", result.text)
        self.assertIn("WORKING (2 of 2 search(es) returned results); reported cost $0.008", researcher.status())

    def test_any_error_turns_exa_off_without_retry(self) -> None:
        for response in (httpx.Response(402, text="{}"), httpx.Response(429, text="{}"), httpx.Response(500, text="x"),
                         httpx.Response(200, text="not json")):
            web = Recorder(response)
            researcher = self.researcher(web)
            result = asyncio.run(researcher.research("a", "b"))
            self.assertEqual(len(web.requests), 1)  # the background search is not sent
            self.assertEqual(result.items, [])
            self.assertIsNotNone(researcher.disabled_reason)
            self.assertIn("FAILED", researcher.status())
            self.assertEqual(asyncio.run(researcher.research("a", "b")).searches, [])  # next question: nothing sent

        def broken(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectTimeout("slow")

        researcher = ExaResearcher("k", lambda: True, transport=httpx.MockTransport(broken))
        self.assertEqual(asyncio.run(researcher.research("a", "b")).errors, ["Exa ConnectTimeout"])

    def test_cap_stops_before_sending(self) -> None:
        web = Recorder(httpx.Response(200, text=EXA_NEWS))
        charges = iter([True, False])
        result = asyncio.run(self.researcher(web, lambda: next(charges)).research("a", "b"))
        self.assertEqual(len(web.requests), 1)
        self.assertIn("Exa search cap reached", result.errors)
        self.assertEqual(len(result.items), 4)


############################## MARKET APIS ##############################


class MarketParserTest(unittest.TestCase):
    def test_manifold_search(self) -> None:
        found = market_apis.parse_manifold_search(200, MANIFOLD_SEARCH)
        self.assertEqual(len(found), 4)
        quote, market_id = found[0]
        self.assertEqual(quote.question, "Nvidia stock at 200$ anytime by the end of 2028")
        self.assertEqual((quote.prices, quote.price_date, quote.price_note), ("61% yes", "2026-11-11", "last trade"))
        self.assertEqual((quote.closes, quote.detail, market_id), ("2029-01-01", "3 traders", ""))
        self.assertEqual(found[1][0].prices, "4.6% yes")
        # Multiple choice: no price in the search result; its id is returned for the lookup.
        multiple_choice, market_id = found[2]
        self.assertEqual((multiple_choice.prices, bool(market_id)), ("", True))
        self.assertIn("price date 2026-11-11 (last trade)", quote.line())

    def test_manifold_answers(self) -> None:
        text = market_apis.manifold_answers(json.loads(MANIFOLD_MARKET))
        self.assertTrue(text.startswith("$240 (USD): 19%; $260 (USD): 4.4%; $280 (USD): 5.7%"))
        self.assertEqual(market_apis.manifold_answers({"answers": "x"}), "")
        many = {"answers": [{"text": f"A{n}", "probability": 0.05} for n in range(11)]}
        self.assertTrue(market_apis.manifold_answers(many).endswith("(+3 more answers)"))

    def test_resolved_and_broken_manifold_markets_skipped(self) -> None:
        body = json.dumps([
            {"question": "Resolved", "url": "https://manifold.markets/a/b", "isResolved": True, "probability": 0.5, "outcomeType": "BINARY"},
            {"question": "", "url": "https://manifold.markets/a/c", "outcomeType": "BINARY"},
            {"question": "Odd probability", "url": "https://manifold.markets/a/d", "probability": 7, "outcomeType": "BINARY"},
            "junk",
        ])
        found = market_apis.parse_manifold_search(200, body)
        self.assertEqual([(q.question, q.prices) for q, _ in found], [("Odd probability", "")])  # never an invented price

    def test_polymarket_groups_an_event_and_reads_json_text_prices(self) -> None:
        quotes = market_apis.parse_polymarket_search(200, POLYMARKET, "2026-11-11")
        self.assertEqual(len(quotes), 3)
        week = quotes[0]
        self.assertEqual(week.question, "NVIDIA (NVDA) closes week of Nov 9 at ___?")
        self.assertTrue(week.prices.startswith("<$165: 18%; $165-$170: 15%; $170-$175: 18%"))
        self.assertEqual((week.price_date, week.price_note, week.closes), ("2026-11-11", "last update", "2026-11-13"))
        self.assertTrue(week.url.startswith("https://polymarket.com/event/"))
        self.assertIn("<$4.00T: 29%", quotes[2].prices)

    def test_polymarket_single_market_placeholders_and_closed(self) -> None:
        def market(**fields) -> dict:
            return {"question": "Will X happen?", "outcomes": '["Yes", "No"]', "outcomePrices": '["0.125", "0.875"]',
                    "closed": False, "volumeNum": 10, "updatedAt": "2026-11-09T10:00:00Z", **fields}

        body = json.dumps({"events": [
            {"title": "X?", "slug": "x", "closed": False, "markets": [market()]},
            {"title": "Closed", "slug": "c", "closed": True, "markets": [market()]},
            {"title": "Winner", "slug": "w", "closed": False, "endDate": "2028-11-08T00:00:00Z", "markets": [
                market(groupItemTitle="Alice", outcomePrices='["0.6", "0.4"]'),
                market(groupItemTitle="Person A", outcomePrices='["0.5", "0.5"]', volumeNum=None, lastTradePrice=None),
                market(groupItemTitle="Bob", outcomePrices=["0.3", "0.7"], closed=True),
                market(groupItemTitle="Carol", outcomes=["Yes", "No"], outcomePrices=["0.07", "0.93"]),
            ]},
            {"title": "Only placeholders", "slug": "p", "markets": [
                market(groupItemTitle="Person B", outcomePrices='["0.5", "0.5"]', volumeNum=0, lastTradePrice=None)]},
        ]})
        quotes = market_apis.parse_polymarket_search(200, body, "2026-11-11")
        self.assertEqual([(q.question, q.prices) for q in quotes],
                         [("Will X happen?", "12% yes"), ("Winner", "Alice: 60%; Carol: 7.0%")])
        self.assertEqual(quotes[0].price_date, "2026-11-09")
        self.assertEqual(market_apis.parse_polymarket_search(200, '{"events": null}', "d"), [])
        self.assertEqual(market_apis.polymarket_prices({"outcomes": "not json", "outcomePrices": "[]"}), "")

    def test_kalshi(self) -> None:
        quotes = market_apis.parse_kalshi_search(200, KALSHI, "2026-11-11")
        self.assertEqual(len(quotes), 2)
        first = quotes[0]
        self.assertEqual(first.question, "When will Jensen Huang leave as Nvidia CEO? (Before Jan 1, 2033)")
        self.assertEqual(first.prices, "Before Jan 1, 2028: 48%; Before Jan 1, 2029: 53%; Before Jul 1, 2027: 40%")
        self.assertEqual((first.price_date, first.price_note, first.closes), ("2026-11-11", "live quote", "2028-01-01"))
        self.assertEqual(first.url, "https://kalshi.com/markets/kxceonvda")

    def test_kalshi_untraded_and_settled_markets_skipped(self) -> None:
        body = json.dumps({"current_page": [
            {"event_title": "Gold after earnings", "series_ticker": "KXGOLD", "markets": [
                {"yes_subtitle": "Above $3600", "last_price_dollars": "0.0000", "yes_bid_dollars": "0.0000", "yes_ask_dollars": "1.0000", "result": ""}]},
            {"event_title": "Rate cut?", "series_ticker": "KXFED", "markets": [
                {"yes_subtitle": "December", "last_price_dollars": "0.0000", "yes_bid_dollars": "0.3000", "yes_ask_dollars": "0.3400", "result": "", "close_ts": "2026-12-10T19:00:00Z"},
                {"yes_subtitle": "October", "last_price_dollars": "0.9900", "result": "yes"}]},
        ]})
        quotes = market_apis.parse_kalshi_search(200, body, "2026-11-11")
        self.assertEqual([(q.question, q.prices, q.closes) for q in quotes],
                         [("Rate cut?", "December: bid 30% / ask 34%", "2026-12-10")])

    def test_errors(self) -> None:
        for parse, args in ((market_apis.parse_manifold_search, ()), (market_apis.parse_polymarket_search, ("d",)),
                            (market_apis.parse_kalshi_search, ("d",))):
            for status, body in ((429, "{}"), (403, "<html>"), (200, "<html>blocked</html>")):
                with self.assertRaises(MarketError):
                    parse(status, body, *args)
        with self.assertRaises(MarketError):
            market_apis.parse_manifold_search(200, '{"not": "a list"}')
        with self.assertRaises(MarketError):
            market_apis.parse_kalshi_search(200, '{"current_page": 3}', "d")

    def test_keywords(self) -> None:
        self.assertEqual(market_apis.shorter_keywords("Nvidia stock price"), "Nvidia stock")
        self.assertEqual(market_apis.shorter_keywords("Nvidia stock"), "")


class MarketResearcherTest(unittest.TestCase):
    def setUp(self) -> None:
        self.charged: list[str] = []

    def charge(self, url: str) -> bool:
        self.charged.append(url)
        return True

    def researcher(self, handler) -> MarketResearcher:
        return MarketResearcher(self.charge, transport=httpx.MockTransport(handler), today=lambda: TODAY, polymarket=True)

    def ok_handler(self, request: httpx.Request) -> httpx.Response:
        host, path = request.url.host, request.url.path
        if host == "api.manifold.markets" and path == "/v0/search-markets":
            return httpx.Response(200, text=MANIFOLD_SEARCH)
        if host == "api.manifold.markets":
            return httpx.Response(200, text=MANIFOLD_MARKET)
        if host == "gamma-api.polymarket.com":
            return httpx.Response(200, text=POLYMARKET)
        return httpx.Response(200, text=KALSHI)

    def test_three_platforms_with_real_prices_and_dates(self) -> None:
        requests_seen: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests_seen.append(request)
            return self.ok_handler(request)

        researcher = self.researcher(handler)
        result = asyncio.run(researcher.research("Nvidia  stock"))
        self.assertEqual(result.searches, [("Manifold", "Nvidia stock"), ("Polymarket", "Nvidia stock"), ("Kalshi", "Nvidia stock")])
        # 3 searches + 1 lookup of the multiple-choice Manifold market; all GETs, all charged first.
        self.assertEqual([r.method for r in requests_seen], ["GET"] * 4)
        self.assertEqual(len(self.charged), 4)
        self.assertEqual(dict(requests_seen[0].url.params), {"term": "Nvidia stock", "limit": "8", "filter": "open", "sort": "score"})
        self.assertEqual(requests_seen[1].url.path, "/v0/market/id-which-of-the")
        self.assertEqual(dict(requests_seen[2].url.params), {"q": "Nvidia stock", "limit_per_type": "5", "events_status": "active"})
        self.assertEqual(requests_seen[3].url.path, "/v1/search/series")
        self.assertIn("polypus-metaculus-bot", requests_seen[0].headers["user-agent"])
        self.assertEqual([q.platform for q in result.quotes], ["Manifold"] * 4 + ["Polymarket"] * 3 + ["Kalshi"] * 2)
        text = result.text
        self.assertIn("fetched 2026-11-11", text)
        self.assertIn('Manifold: "Which of these prices will NVIDIA stock close above before January 1, 2027?" | $240 (USD): 19%', text)
        self.assertIn("price date 2026-11-10 (last trade)", text)
        self.assertIn("may ask about a different event, threshold or deadline", text)
        self.assertIn("Manifold 1 of 1 search(es) found markets", researcher.status())

    def test_one_platform_failing_only_costs_that_platform(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.host == "gamma-api.polymarket.com":
                raise httpx.ConnectError("blocked")
            if request.url.host == "api.elections.kalshi.com":
                return httpx.Response(429, text="{}")
            return self.ok_handler(request)

        researcher = self.researcher(handler)
        result = asyncio.run(researcher.research("Nvidia stock"))
        self.assertEqual({q.platform for q in result.quotes}, {"Manifold"})
        self.assertEqual(result.errors, ["Polymarket ConnectError", "Kalshi HTTP 429"])
        self.assertEqual(researcher.disabled, {"Polymarket": "Polymarket ConnectError", "Kalshi": "Kalshi HTTP 429"})
        self.charged.clear()
        again = asyncio.run(researcher.research("Fed rate"))  # next question: only Manifold is asked
        self.assertEqual({url.split("/")[2] for url in self.charged}, {"api.manifold.markets"})
        self.assertIn("Polymarket failed earlier in this run (Polymarket ConnectError)", again.errors)
        self.assertIn("Polymarket FAILED", researcher.status())

    def test_no_results_retries_once_with_two_keywords(self) -> None:
        terms: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            params = dict(request.url.params)
            terms.append(params.get("term") or params.get("q") or params.get("query"))
            if request.url.host == "api.manifold.markets":
                return httpx.Response(200, text="[]" if params["term"] == "Nvidia record close" else MANIFOLD_SEARCH.replace("MULTIPLE_CHOICE", "BINARY"))
            if request.url.host == "gamma-api.polymarket.com":
                return httpx.Response(200, text='{"events": []}')
            return httpx.Response(200, text=KALSHI)

        result = asyncio.run(self.researcher(handler).research("Nvidia record close"))
        self.assertEqual(terms, ["Nvidia record close", "Nvidia record", "Nvidia record close", "Nvidia record", "Nvidia record close"])
        self.assertEqual({q.platform for q in result.quotes}, {"Manifold", "Kalshi"})

    def test_refused_charge_sends_nothing(self) -> None:
        sent: list[httpx.Request] = []
        researcher = MarketResearcher(lambda url: False, transport=httpx.MockTransport(lambda r: sent.append(r)))
        result = asyncio.run(researcher.research("Nvidia stock"))
        self.assertEqual((sent, result.quotes, result.text), ([], [], ""))
        self.assertEqual(asyncio.run(researcher.research("  ")).searches, [])  # no keywords: nothing to search


class MarketCapTest(unittest.TestCase):
    def test_hosts_and_caps(self) -> None:
        guards = RunGuards(max_llm_calls=0, max_metaculus_requests=0, max_market_requests=5, max_market_requests_per_question=3)
        self.assertFalse(guards.try_charge_market_request("https://example.com/v0/search-markets"))
        guards.start_market_question()
        urls = [market_apis.MANIFOLD_SEARCH_URL, market_apis.POLYMARKET_SEARCH_URL, market_apis.KALSHI_SEARCH_URL]
        with mock.patch.dict(os.environ, {"GITHUB_ACTIONS": "true"}):  # where Polymarket is requested
            self.assertEqual([guards.try_charge_market_request(u) for u in urls + urls[:1]], [True, True, True, False])
            guards.start_market_question()
            self.assertEqual([guards.try_charge_market_request(u) for u in urls], [True, True, False])  # 5 per run
        self.assertEqual(guards.market_requests, 5)
        self.assertIn("market-API requests: 5/5", guards.summary())
        default = RunGuards(max_llm_calls=0, max_metaculus_requests=0)
        self.assertFalse(default.try_charge_market_request(market_apis.MANIFOLD_SEARCH_URL))


class PolymarketRuleTest(unittest.TestCase):
    """Polymarket (court-blocked in Bulgaria) is requested only on GitHub Actions; no workaround anywhere else."""

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.hosts.append(request.url.host)
        if request.url.host == "api.manifold.markets" and request.url.path == "/v0/search-markets":
            return httpx.Response(200, text=MANIFOLD_SEARCH)
        if request.url.host == "api.manifold.markets":
            return httpx.Response(200, text=MANIFOLD_MARKET)
        if request.url.host == "gamma-api.polymarket.com":
            return httpx.Response(200, text=POLYMARKET)
        return httpx.Response(200, text=KALSHI)

    def setUp(self) -> None:
        self.hosts: list[str] = []
        self.charged: list[str] = []

    def research(self, env: dict[str, str]) -> tuple[MarketResearcher, "market_apis.MarketResult"]:
        def charge(url: str) -> bool:
            self.charged.append(url)
            return True

        with mock.patch.dict(os.environ, env):
            researcher = MarketResearcher(charge, transport=httpx.MockTransport(self.handler), today=lambda: TODAY)
            return researcher, asyncio.run(researcher.research("Nvidia stock"))

    def test_only_github_actions_true_allows_it(self) -> None:
        self.assertTrue(market_apis.polymarket_allowed({"GITHUB_ACTIONS": "true"}))
        for env in ({}, {"GITHUB_ACTIONS": ""}, {"GITHUB_ACTIONS": "false"}, {"GITHUB_ACTIONS": "1"},
                    {"GITHUB_ACTIONS": "True"}, {"CI": "true"}, {"POLYMARKET": "true"}):
            self.assertFalse(market_apis.polymarket_allowed(env), env)
        self.assertNotIn("GITHUB_ACTIONS", os.environ)  # offline_env: the tests decide
        self.assertFalse(market_apis.polymarket_allowed())

    def test_local_run_sends_nothing_to_polymarket(self) -> None:
        researcher, result = self.research({})
        self.assertFalse(researcher.polymarket)
        self.assertEqual(set(self.hosts), {"api.manifold.markets", "api.elections.kalshi.com"})
        self.assertFalse(any("polymarket" in url for url in self.charged))  # not even charged
        self.assertEqual({q.platform for q in result.quotes}, {"Manifold", "Kalshi"})
        self.assertEqual([platform for platform, _ in result.searches], ["Manifold", "Kalshi"])
        self.assertEqual(result.errors, [])  # skipped, not failed
        self.assertNotIn("Polymarket", researcher.disabled)
        self.assertIn("Polymarket skipped (local run; used only on GitHub Actions)", researcher.status())
        self.assertNotIn("polymarket", result.text.lower().replace("prediction markets", ""))

    def test_github_actions_run_uses_it(self) -> None:
        researcher, result = self.research({"GITHUB_ACTIONS": "true"})
        self.assertTrue(researcher.polymarket)
        self.assertIn("gamma-api.polymarket.com", self.hosts)
        self.assertEqual({q.platform for q in result.quotes}, {"Manifold", "Polymarket", "Kalshi"})
        self.assertIn("Polymarket 1 of 1 search(es) found markets", researcher.status())

    def test_no_other_route_to_polymarket(self) -> None:
        # One Polymarket host, and nothing in the module that could reach it another way.
        self.assertEqual([h for h in market_apis.MARKET_API_HOSTS if "polymarket" in h], ["gamma-api.polymarket.com"])
        for host, expected in (("gamma-api.polymarket.com", True), ("polymarket.com", True), ("clob.polymarket.com", True),
                               ("notpolymarket.com", False), ("polymarket.com.example.org", False), (None, False)):
            self.assertEqual(market_apis.is_polymarket_host(host), expected, host)
        # The code (docstrings aside) has no proxy, DNS or mirror setting.
        source = (REPO_ROOT / "market_apis.py").read_text().split('"""', 2)[2]
        for word in ("proxies=", "proxy=", "mounts=", "resolve", "verify=False"):
            self.assertNotIn(word, source)

    def test_guards_refuse_the_charge_and_any_request_locally(self) -> None:
        patch_send(self)
        guards = RunGuards(max_llm_calls=0, max_metaculus_requests=0, max_market_requests=9,
                           max_market_requests_per_question=9).install()
        self.assertFalse(guards.try_charge_market_request(market_apis.POLYMARKET_SEARCH_URL))
        self.assertEqual(guards.market_requests, 0)
        self.assertTrue(guards.try_charge_market_request(market_apis.KALSHI_SEARCH_URL))

        async def get(url: str) -> int:
            async with httpx.AsyncClient(transport=httpx.MockTransport(self.handler)) as client:
                return (await client.get(url)).status_code

        for url in (market_apis.POLYMARKET_SEARCH_URL, "https://clob.polymarket.com/markets", "https://polymarket.com/event/x"):
            with self.assertRaises(PolymarketRequestRefused):
                asyncio.run(get(url))
            with self.assertRaises(PolymarketRequestRefused):
                httpx.Client(transport=httpx.MockTransport(self.handler)).get(url)
            with self.assertRaises(PolymarketRequestRefused):
                requests.get(url, timeout=1)
        self.assertEqual(self.hosts, [])  # refused before anything was sent
        with mock.patch.dict(os.environ, {"GITHUB_ACTIONS": "true"}):
            self.assertEqual(asyncio.run(get(market_apis.POLYMARKET_SEARCH_URL)), 200)
            self.assertTrue(guards.try_charge_market_request(market_apis.POLYMARKET_SEARCH_URL))
        self.assertEqual(self.hosts, ["gamma-api.polymarket.com"])


if __name__ == "__main__":
    unittest.main()
