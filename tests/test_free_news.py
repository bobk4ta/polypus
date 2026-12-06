"""
Offline tests for free_news.py: the GDELT parser, keyword queries,
deduplication and selection, robots.txt rules, readable-text extraction, the
request caps, GDELT spacing / retries, and redirects and size limits. No
network: requests go to an httpx MockTransport and waits to a fake sleep.

Fixtures (tests/fixtures): gdelt_artlist.json, gdelt_429.txt and
google_news_robots.txt are real responses saved on 2026-11-02 (a contact
address removed);
gdelt_query_error.txt (GDELT's plain-text answer to a bad query) and
article.html are hand-written samples.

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

import offline_env  # noqa: E402, F401  (no test may reach the network)
import free_news  # noqa: E402
from bot_helpers import RunGuards  # noqa: E402
from free_news import (  # noqa: E402
    FreeNewsResearcher,
    NewsItem,
    NewsSourceError,
    dedupe,
    extract_readable_text,
    gdelt_keywords,
    parse_gdelt_response,
    robots_allows,
    select_items,
)

FIXTURES = REPO_ROOT / "tests" / "fixtures"
GDELT_JSON = (FIXTURES / "gdelt_artlist.json").read_text()
GDELT_429 = (FIXTURES / "gdelt_429.txt").read_text()
GDELT_QUERY_ERROR = (FIXTURES / "gdelt_query_error.txt").read_text()
GOOGLE_NEWS_ROBOTS = (FIXTURES / "google_news_robots.txt").read_text()
ARTICLE_HTML = (FIXTURES / "article.html").read_text()


def item(title: str, kind: str = "latest", rank: int = 0, url: str | None = None) -> NewsItem:
    url = url or f"https://example.com/{title.replace(' ', '-').lower()}"
    return NewsItem(title, url, "example.com", "2026-10-30", kind, rank)


class GdeltParserTest(unittest.TestCase):
    def test_real_artlist(self) -> None:
        items = parse_gdelt_response(200, GDELT_JSON, "latest")
        self.assertEqual(len(items), 5)
        first = items[0]
        self.assertEqual(first.domain, "nzherald.co.nz")
        self.assertEqual(first.date, "2026-10-21")
        self.assertEqual(first.kind, "latest")
        self.assertTrue(first.url.startswith("https://www.nzherald.co.nz/"))
        self.assertEqual(
            first.title, "Mood of the Boardroom: CEOs deliver mixed verdict on Christopher Luxon"
        )
        # GDELT's spacing before punctuation is cleaned up.
        self.assertIn("election chances, right?", items[2].title)
        self.assertEqual([i.rank for i in items], [0, 1, 2, 3, 4])

    def test_rate_limited_is_transient(self) -> None:
        with self.assertRaises(NewsSourceError) as raised:
            parse_gdelt_response(429, GDELT_429, "latest")
        self.assertTrue(raised.exception.transient)
        self.assertIn("429", str(raised.exception))
        with self.assertRaises(NewsSourceError) as raised:
            parse_gdelt_response(503, "busy", "latest")
        self.assertTrue(raised.exception.transient)

    def test_query_error_text(self) -> None:
        with self.assertRaises(NewsSourceError) as raised:
            parse_gdelt_response(200, GDELT_QUERY_ERROR, "latest")
        self.assertFalse(raised.exception.transient)
        self.assertIn("too short", str(raised.exception))
        with self.assertRaises(NewsSourceError):
            parse_gdelt_response(404, "not found", "latest")

    def test_no_results(self) -> None:
        self.assertEqual(parse_gdelt_response(200, "", "latest"), [])
        self.assertEqual(parse_gdelt_response(200, "{}", "latest"), [])
        self.assertEqual(parse_gdelt_response(200, '{"articles": []}', "latest"), [])

    def test_bad_articles_skipped(self) -> None:
        body = (
            '{"articles": [{"url": "ftp://x/y", "title": "ftp"}, {"url": "https://a.com/1", "title": ""},'
            ' {"url": "https://a.com/2", "title": "Spanish", "language": "Spanish"},'
            ' {"url": "https://a.com/3", "title": "Kept", "seendate": "bad"}]}'
        )
        items = parse_gdelt_response(200, body, "archive")
        self.assertEqual([(i.title, i.domain, i.date) for i in items], [("Kept", "a.com", "")])


class KeywordTest(unittest.TestCase):
    def test_keywords(self) -> None:
        self.assertEqual(
            gdelt_keywords("Latest news on the U.S. and EU: Russia's Article 50 talks, Article 50"),
            ["Russia", "Article", "talks"],
        )
        self.assertEqual(
            free_news.gdelt_query(["Sudan", "famine"]), "Sudan famine sourcelang:english"
        )
        self.assertEqual(gdelt_keywords("of the a an"), [])


class DedupeAndSelectTest(unittest.TestCase):
    def test_dedupe_by_url_and_title(self) -> None:
        items = parse_gdelt_response(200, GDELT_JSON, "latest")
        unique = dedupe(items)
        # The three nzcity copies differ only by query string; same title.
        self.assertEqual(len(unique), 3)
        self.assertEqual(
            len(dedupe([item("A", url="https://www.x.com/a/?utm_source=t"), item("B", url="http://x.com/a")])),
            1,
        )
        self.assertEqual(len(dedupe([item("Same title!"), item("same  title", url="https://o.com/2")])), 1)

    def test_select_limits_and_order(self) -> None:
        latest = [item(f"latest story {n}", "latest", n) for n in range(9)]
        archive = [item(f"background story {n}", "archive", n) for n in range(9)]
        picked = select_items(latest, archive, terms=[])
        self.assertEqual(len(picked), free_news.MAX_ITEMS)
        self.assertEqual(sum(i.kind == "latest" for i in picked), free_news.MAX_LATEST_ITEMS)
        self.assertEqual([i.kind for i in picked], ["latest"] * 6 + ["archive"] * 4)
        # Fewer background items: latest ones fill up the rest.
        picked = select_items(latest, archive[:1], terms=[])
        self.assertEqual(len(picked), 10)
        self.assertEqual(sum(i.kind == "archive" for i in picked), 1)

    def test_select_prefers_keyword_titles_and_latest_on_duplicates(self) -> None:
        latest = [item("weather today", "latest", 0), item("Sudan famine declared", "latest", 1)]
        archive = [item("Sudan famine declared", "archive", 0, url="https://other.org/x")]
        picked = select_items(latest, archive, terms=["Sudan", "famine"])
        self.assertEqual([i.title for i in picked], ["Sudan famine declared", "weather today"])
        self.assertTrue(all(i.kind == "latest" for i in picked))


class RobotsTest(unittest.TestCase):
    def test_google_news_rss_disallowed(self) -> None:
        # Why Google News RSS was dropped.
        self.assertFalse(
            robots_allows(GOOGLE_NEWS_ROBOTS, "https://news.google.com/rss/search?q=eu&hl=en-US")
        )
        self.assertTrue(robots_allows(GOOGLE_NEWS_ROBOTS, "https://news.google.com/"))
        self.assertTrue(robots_allows(GOOGLE_NEWS_ROBOTS, "https://news.google.com/topics/abc"))

    def test_longest_match_wins(self) -> None:
        robots = "User-agent: *\nAllow: /\nDisallow: /private\nAllow: /private/ok$\n"
        self.assertTrue(robots_allows(robots, "https://s.com/news/1"))
        self.assertFalse(robots_allows(robots, "https://s.com/private/x"))
        self.assertTrue(robots_allows(robots, "https://s.com/private/ok"))
        self.assertFalse(robots_allows(robots, "https://s.com/private/ok/more"))

    def test_our_group_and_wildcards(self) -> None:
        robots = (
            "User-agent: GPTBot\nDisallow: /\n\n"
            "User-agent: polypus-metaculus-bot\nDisallow: /*.pdf$\n\n"
            "User-agent: *\nDisallow: /\n"
        )
        self.assertTrue(robots_allows(robots, "https://s.com/article"))
        self.assertFalse(robots_allows(robots, "https://s.com/files/a.pdf"))
        self.assertFalse(robots_allows("User-agent: *\nDisallow: /\n", "https://s.com/a"))
        self.assertTrue(robots_allows("", "https://s.com/a"))
        self.assertTrue(robots_allows("User-agent: *\nDisallow:\n", "https://s.com/a"))


class ReadableTextTest(unittest.TestCase):
    def test_article_paragraphs(self) -> None:
        text = extract_readable_text(ARTICLE_HTML)
        self.assertIn("Negotiations between the parties resumed on Monday", text)
        self.assertIn('"nothing is agreed until everything is agreed"', text)
        self.assertIn("23 days to form in 2017", text)  # unclosed <p> still read
        for skipped in ("Subscribe", "Home | Politics", "not text", "Copyright", "Short line"):
            self.assertNotIn(skipped, text)

    def test_cap_and_too_little_text(self) -> None:
        self.assertLessEqual(len(extract_readable_text(ARTICLE_HTML, max_chars=200)), 202)
        self.assertEqual(extract_readable_text("<p>Subscribe to read this article.</p>"), "")
        self.assertEqual(extract_readable_text("not html at all"), "")


class FakeWeb:
    """MockTransport handler: GDELT answers from a queue; other URLs from a dict."""

    def __init__(self, gdelt: list[httpx.Response], pages: dict[str, httpx.Response]) -> None:
        self.gdelt = gdelt
        self.pages = pages
        self.sent: list[str] = []
        self.user_agents: set[str] = set()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.sent.append(str(request.url))
        self.user_agents.add(request.headers.get("user-agent", ""))
        if request.url.host == "api.gdeltproject.org":
            return self.gdelt.pop(0)
        url = str(request.url).split("?")[0]
        return self.pages.get(url) or httpx.Response(404, text="missing")


def html_page(body: str = ARTICLE_HTML) -> httpx.Response:
    return httpx.Response(200, text=body, headers={"content-type": "text/html; charset=utf-8"})


class ResearcherTest(unittest.TestCase):
    def setUp(self) -> None:
        self.guards = RunGuards(
            max_llm_calls=0, max_metaculus_requests=0, max_news_requests=100,
            max_news_requests_per_question=100,
        )
        self.now = 0.0
        self.sleeps: list[float] = []

    async def fake_sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds

    def researcher(self, web: FakeWeb) -> FreeNewsResearcher:
        return FreeNewsResearcher(
            self.guards.try_charge_news_request,
            transport=httpx.MockTransport(web),
            sleep=self.fake_sleep,
            clock=lambda: self.now,
        )

    def run_research(self, researcher: FreeNewsResearcher, latest="NZ coalition Luxon talks",
                     archive="New Zealand government formation history"):
        self.guards.start_news_question()
        return asyncio.run(researcher.research(latest, archive))

    def test_happy_path(self) -> None:
        archive = '{"articles": [{"url": "https://bg.org/a", "title": "Coalition history", "seendate": "20260901T000000Z", "domain": "bg.org"}]}'
        web = FakeWeb(
            [httpx.Response(200, text=GDELT_JSON), httpx.Response(200, text=archive)],
            {
                "https://www.nzherald.co.nz/robots.txt": httpx.Response(200, text="User-agent: *\nDisallow: /business/\n"),
                "https://www.abc.net.au/robots.txt": httpx.Response(404),
                "https://www.abc.net.au/listen/programs/am/living-costs-overshadows-nz-election-/107299366": html_page(),
                "https://home.nzcity.co.nz/robots.txt": httpx.Response(200, text="User-agent: *\nAllow: /\n"),
                "https://home.nzcity.co.nz/news/article.aspx": html_page(),
            },
        )
        result = self.run_research(self.researcher(web))
        self.assertEqual(result.errors, [])
        self.assertEqual(len(result.items), 4)  # 3 unique latest + 1 background
        self.assertEqual([i.kind for i in result.items], ["latest"] * 3 + ["archive"])
        self.assertEqual(
            result.searches,
            [("latest", "coalition Luxon talks sourcelang:english"),  # "NZ": too short for GDELT
             ("archive", "New Zealand government formation history sourcelang:english")],
        )
        # nzherald disallows /business/ -> headline only, page never fetched.
        self.assertFalse(any("nzherald.co.nz/business" in u for u in web.sent))
        texts = {i.domain: i.text for i in result.items}
        self.assertEqual(texts["nzherald.co.nz"], "")
        self.assertIn("Negotiations between the parties", texts["abc.net.au"])
        self.assertIn("Negotiations between the parties", texts["home.nzcity.co.nz"])
        self.assertEqual(result.articles_with_text, 2)
        # 2 GDELT + 3 robots.txt + 2 pages; every request was charged.
        self.assertEqual(len(web.sent), 7)
        self.assertEqual(result.requests, 7)
        self.assertEqual(self.guards.news_requests, 7)
        # GDELT spacing: the second search waited for the minimum interval.
        self.assertEqual(self.sleeps, [free_news.GDELT_MIN_INTERVAL])
        self.assertEqual(web.user_agents, {free_news.USER_AGENT})
        text = result.text
        self.assertIn("www.gdeltproject.org", text)
        self.assertIn("**Living costs overshadows NZ election**", text)
        self.assertIn("Source: [bg.org](https://bg.org/a)", text)
        self.assertIn("Background (last 3 months)", text)

    def test_per_question_cap(self) -> None:
        self.guards.max_news_requests_per_question = 3
        web = FakeWeb(
            [httpx.Response(200, text=GDELT_JSON), httpx.Response(200, text=GDELT_JSON)],
            {"https://www.nzherald.co.nz/robots.txt": httpx.Response(200, text="")},
        )
        result = self.run_research(self.researcher(web))
        self.assertEqual(len(web.sent), 3)  # 2 searches + 1 robots.txt, then refused
        self.assertEqual(self.guards.news_requests, 3)
        self.assertEqual(len(result.items), 3)  # headlines still used
        self.assertEqual(result.articles_with_text, 0)
        # Next question: the per-question count starts again.
        web.gdelt += [httpx.Response(200, text="{}")] * 4
        self.run_research(self.researcher(web))
        self.assertEqual(self.guards.news_requests, 6)

    def test_per_run_cap(self) -> None:
        self.guards.max_news_requests = 1
        web = FakeWeb([httpx.Response(200, text=GDELT_JSON)], {})
        result = self.run_research(self.researcher(web))
        self.assertEqual(len(web.sent), 1)
        self.assertIn("free-news request cap reached", result.errors)
        self.assertEqual(len(result.items), 3)

    def test_rate_limited_retries_then_turns_gdelt_off(self) -> None:
        web = FakeWeb([httpx.Response(429, text=GDELT_429) for _ in range(3)], {})
        researcher = self.researcher(web)
        result = self.run_research(researcher)
        self.assertEqual(len(web.sent), 3)  # 1 try + 2 retries, archive search not sent
        self.assertEqual(self.sleeps, list(free_news.RETRY_DELAYS))
        self.assertEqual(result.items, [])
        self.assertIn("429", researcher.gdelt_disabled_reason)
        self.assertTrue(any("GDELT off for this run" in e for e in result.errors))
        # Later questions send nothing to GDELT.
        self.run_research(researcher)
        self.assertEqual(len(web.sent), 3)

    def test_job_summary_says_429_or_results(self) -> None:
        import main

        web = FakeWeb([httpx.Response(429, text=GDELT_429) for _ in range(3)], {})
        researcher = self.researcher(web)
        self.assertEqual(main.gdelt_status(researcher), "not used this run")
        self.run_research(researcher)
        status = main.gdelt_status(researcher)
        self.assertTrue(status.startswith("RATE LIMITED (HTTP 429), no articles"), status)
        self.assertIn("3 request(s): 3 HTTP 429 (rate limited)", status)
        self.assertIn("turned off", status)
        summary = main.run_summary_markdown(
            main.RunOutcome([], [], False, []), self.guards, None, researcher
        )
        self.assertIn("**Free news (GDELT, last resort)**: RATE LIMITED (HTTP 429)", summary)

        web = FakeWeb(
            [httpx.Response(429, text=GDELT_429), httpx.Response(200, text=GDELT_JSON),
             httpx.Response(200, text="{}"), httpx.Response(200, text="{}")],
            {},
        )
        researcher = self.researcher(web)
        self.run_research(researcher)
        status = main.gdelt_status(researcher)
        self.assertTrue(status.startswith("WORKING (returned articles)"), status)
        self.assertIn("4 request(s)", status)
        self.assertIn("1 HTTP 429 (rate limited)", status)
        self.assertIn("2 no results", status)

    def test_retry_succeeds(self) -> None:
        web = FakeWeb(
            [httpx.Response(502, text="bad gateway"), httpx.Response(200, text=GDELT_JSON),
             httpx.Response(200, text="{}"), httpx.Response(200, text="{}")],
            {},
        )
        researcher = self.researcher(web)
        result = self.run_research(researcher)
        self.assertIsNone(researcher.gdelt_disabled_reason)
        self.assertEqual(len(result.items), 3)

    def test_network_error_is_transient(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("unreachable", request=request)

        researcher = FreeNewsResearcher(
            self.guards.try_charge_news_request, transport=httpx.MockTransport(handler),
            sleep=self.fake_sleep, clock=lambda: self.now,
        )
        result = self.run_research(researcher)
        self.assertEqual(result.items, [])
        self.assertIn("ConnectError", researcher.gdelt_disabled_reason)

    def test_no_results_and_query_error_try_shorter_query(self) -> None:
        web = FakeWeb(
            [httpx.Response(200, text="{}"), httpx.Response(200, text=GDELT_JSON),
             httpx.Response(200, text=GDELT_QUERY_ERROR), httpx.Response(200, text="{}")],
            {},
        )
        researcher = self.researcher(web)
        result = self.run_research(
            researcher,
            latest="Luxon coalition talks Winston Peters",
            archive="Peters coalition deal history talks",
        )
        self.assertEqual(
            [s for _, s in result.searches],
            [
                "Luxon coalition talks Winston Peters sourcelang:english",
                "Luxon coalition talks sourcelang:english",
                "Peters coalition deal history talks sourcelang:english",
                "Peters coalition deal sourcelang:english",
            ],
        )
        self.assertIn("GDELT error: The specified phrase is too short.", result.errors)
        self.assertIn("no archive results for `Peters coalition deal sourcelang:english`", result.errors)
        self.assertIsNone(researcher.gdelt_disabled_reason)  # a query problem isn't a GDELT outage
        self.assertEqual(len(result.items), 3)
        # A query with no usable keywords sends nothing.
        sent = len(web.sent)
        result = self.run_research(researcher, latest="of the EU", archive="UK US")
        self.assertEqual(len(web.sent), sent)
        self.assertIn("latest query has no usable keywords", result.errors)

    def test_redirects_and_size_limit(self) -> None:
        body = (
            '{"articles": ['
            '{"url": "https://a.com/moved", "title": "Moved within site"},'
            '{"url": "https://b.com/away", "title": "Moved to other site"},'
            '{"url": "https://c.com/huge", "title": "Huge page"}]}'
        )
        big = "<p>" + "x " * free_news.MAX_ARTICLE_BYTES + "</p>"
        web = FakeWeb(
            [httpx.Response(200, text=body), httpx.Response(200, text="{}"), httpx.Response(200, text="{}")],
            {
                "https://a.com/robots.txt": httpx.Response(404),
                "https://a.com/moved": httpx.Response(301, headers={"location": "/new"}),
                "https://a.com/new": html_page(),
                "https://b.com/robots.txt": httpx.Response(404),
                "https://b.com/away": httpx.Response(302, headers={"location": "https://paywall.example/x"}),
                "https://c.com/robots.txt": httpx.Response(404),
                "https://c.com/huge": html_page(big),
            },
        )
        result = self.run_research(self.researcher(web), latest="moved site page", archive="moved site page")
        texts = {i.title: i.text for i in result.items}
        self.assertIn("Negotiations", texts["Moved within site"])
        self.assertEqual(texts["Moved to other site"], "")
        self.assertEqual(texts["Huge page"], "")
        self.assertFalse(any("paywall.example" in u for u in web.sent))

    def test_robots_unavailable_means_no_fetch(self) -> None:
        body = '{"articles": [{"url": "https://d.com/a", "title": "Story"}, {"url": "https://e.com/a", "title": "Other"}]}'
        web = FakeWeb(
            [httpx.Response(200, text=body), httpx.Response(200, text="{}"), httpx.Response(200, text="{}")],
            {
                "https://d.com/robots.txt": httpx.Response(503),
                "https://d.com/a": html_page(),
                "https://e.com/robots.txt": httpx.Response(403),
                "https://e.com/a": html_page(),
            },
        )
        result = self.run_research(self.researcher(web), latest="story other", archive="story other")
        self.assertEqual(result.articles_with_text, 0)
        self.assertNotIn("https://d.com/a", web.sent)
        self.assertNotIn("https://e.com/a", web.sent)


class NewsCapTest(unittest.TestCase):
    def test_try_charge(self) -> None:
        guards = RunGuards(
            max_llm_calls=0, max_metaculus_requests=0, max_news_requests=5,
            max_news_requests_per_question=3,
        )
        guards.start_news_question()
        self.assertEqual([guards.try_charge_news_request("https://x.org") for _ in range(4)],
                         [True, True, True, False])
        guards.start_news_question()
        self.assertEqual([guards.try_charge_news_request("https://x.org") for _ in range(3)],
                         [True, True, False])
        self.assertEqual(guards.news_requests, 5)
        self.assertFalse(guards.budget_exceeded)  # a refused news request never fails the run
        self.assertIn("news requests: 5/5", guards.summary())

    def test_news_requests_are_not_metaculus_or_asknews(self) -> None:
        # The free-news client (httpx) passes through the installed guards uncharged
        # for AskNews and Metaculus; only try_charge_news_request counts it.
        for owner, name in [(httpx.AsyncClient, "send"), (httpx.Client, "send"), (requests.Session, "request")]:
            patcher = mock.patch.object(owner, name, getattr(owner, name))
            patcher.start()
            self.addCleanup(patcher.stop)
        guards = RunGuards(max_llm_calls=0, max_metaculus_requests=0, max_news_requests=10).install()
        web = FakeWeb([httpx.Response(200, text="{}")] * 4, {})
        researcher = FreeNewsResearcher(
            guards.try_charge_news_request, transport=httpx.MockTransport(web), sleep=mock.AsyncMock()
        )
        asyncio.run(researcher.research("Sudan famine", "Sudan famine history declaration"))
        self.assertEqual(guards.news_requests, 3)  # latest + archive + shorter archive fallback
        self.assertEqual(guards.asknews_calls, 0)
        self.assertEqual(guards.metaculus_requests, 0)


if __name__ == "__main__":
    unittest.main()
