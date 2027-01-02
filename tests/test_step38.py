"""
Step 38, offline: temperatures (station history, airport reports, the correction of the ensembles), the page that decides
the question (source_pages.py), the follow-up search and the budgets. The step38_* fixtures are trimmed answers recorded
on 2027-01-02 (NOAA NCEI, aviationweather.gov, Open-Meteo); the pages are made up.

Run: uv run python -m unittest discover -s tests -v
"""
import asyncio
import json
import logging
import os
import re
import sys
import unittest
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from unittest import mock
from zoneinfo import ZoneInfo

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import offline_env  # noqa: E402, F401  (before main: no test may reach the network)
import bot_helpers  # noqa: E402
import httpx  # noqa: E402
import main  # noqa: E402
import measured_data as md  # noqa: E402
import minibench  # noqa: E402
import source_pages as sp  # noqa: E402
import test_pipeline as tp  # noqa: E402
import test_step37 as s37  # noqa: E402
import tournament  # noqa: E402
import weather_data as wd  # noqa: E402

FIXTURES = REPO_ROOT / "tests" / "fixtures"
NOW = datetime(2027, 1, 2, 9, 20, tzinfo=timezone.utc)
TODAY = NOW.date()
SEARCH = "www.ncei.noaa.gov/access/services/search/v1/data"
DATA = "www.ncei.noaa.gov/access/services/data/v1"
PREVIOUS = "previous-runs-api.open-meteo.com/v1/forecast"
TOCUMEN = "DATA: weather | Tocumen airport | 9.07 | -79.38 | MPTO | tmax | {0} | {1} | {2} | >= 33 C"


def fixture(name: str) -> str:
    return (FIXTURES / f"step38_{name}").read_text()


# ------------------------------------------------------------------ A. temperatures


def by_dataset(daily, summary):
    """An NCEI answer by the dataset asked for."""
    return lambda req: daily if req.url.params["dataset"] == "daily-summaries" else summary


class Web(s37.Web):
    """Tocumen: no daily station, a record in the Global Summary of the Day."""

    def __init__(self, **answers) -> None:
        super().__init__(**{
            SEARCH: by_dataset('{"results": []}', fixture("gsod_search.json")),
            DATA: by_dataset("", fixture("gsod_max.csv")),
            "aviationweather.gov/api/data/metar": fixture("metar.json"),
            "ensemble-api.open-meteo.com/v1/ensemble": fixture("ensemble_tmax.json"),
            PREVIOUS: fixture("previous_runs.json"),
            **answers,
        })

    def table(self, start: str, end: str | None = None, statistic: str = "day"):
        found, invalid = md.parse_data_lines(TOCUMEN.format(start, end or start, statistic), TODAY)
        assert invalid == 0
        result = asyncio.run(md.MeasuredData(self.fetcher(), lambda: NOW).research(found))
        return result, (result.sections[0][1] if result.sections else None)


class TemperatureTest(unittest.TestCase):
    def test_the_airports_own_summary_of_the_day_is_the_history(self) -> None:
        web = Web()
        result, table = web.table("2027-01-07")
        self.assertIn("78792099999", table.source)
        self.assertEqual((table.years, table.first_year, table.last_year), (35, 1991, 2025))
        self.assertGreater(wd.share([(v, 1 / len(table.history)) for v in table.history], table.request.threshold, table.tolerance), 0.25)
        self.assertLess(max(table.history), 40)  # read as °F although °C would also parse
        self.assertNotIn("archive-api.open-meteo.com", {r.url.host for r in web.requests})
        self.assertLessEqual(len(web.requests), 9)
        self.assertLessEqual(len(result.text), md.MAX_BLOCK_CHARS)

    def test_the_summarys_stations_need_twenty_years(self) -> None:
        found = wd.parse_gsod_stations(fixture("gsod_search.json"), "MAX", 9.056, -79.391)
        self.assertEqual([s.id for s in found], ["78792099999", "78384299999"])  # not 78806799999 (11 years)
        self.assertLess(found[0].km, 5)

    def test_missing_values_and_units(self) -> None:
        body = '"STATION","DATE","MAX"\n"1","2025-01-01","  91.4"\n"1","2025-01-02","9999.9"\n"1","2025-01-03","999.9"\n"1","2025-01-04","99.99"\n'
        series = wd.parse_station_days(body, "MAX", wd.grid_of("tmax", us=False), TODAY, "°F", wd.GSOD_MISSING)
        self.assertEqual({d: round(v, 6) for d, v in series.items()}, {date(2025, 1, 1): 33.0})

    def test_a_temperature_never_gets_a_grid_cell(self) -> None:
        web = Web(**{SEARCH: '{"results": []}'})
        _, near = web.table("2027-01-06")  # 4 days ahead: the corrected forecast alone
        self.assertEqual((near.history, near.weight), ([], 1.0))
        self.assertIn("raised by", near.correction)
        result, far = web.table("2027-01-07")
        self.assertEqual((far, result.failed), (None, {"weather": 1}))
        self.assertNotIn("archive-api.open-meteo.com", {r.url.host for r in web.requests})

    def test_airport_reports_make_local_days(self) -> None:
        panama = ZoneInfo("America/Panama")
        start = datetime(2026, 12, 30, 5, tzinfo=timezone.utc)  # local midnight
        hourly = [(start + timedelta(hours=h), 20.0 + h % 24) for h in range(40)]
        self.assertEqual(wd.airport_days(hourly, "tmax", panama, date(2027, 1, 1)), {date(2026, 12, 30): 43.0})  # 31st: 16 h
        self.assertEqual(wd.airport_days(hourly, "tmin", panama, date(2026, 12, 30)), {})  # today is not finished
        crowded = [(start + timedelta(minutes=10 * i), 25.0) for i in range(60)]  # 60 reports, 10 hours
        self.assertEqual(wd.airport_days(crowded, "tmax", panama, date(2027, 1, 1)), {})

    def test_reports_fill_the_last_days_and_the_measured_part_of_a_period(self) -> None:
        web = Web()
        result, table = web.table("2026-12-31", "2027-01-05", "max")
        self.assertEqual(table.measured_days, 2)
        self.assertEqual([(d.isoformat()[5:], round(v)) for d, v in table.last],
                         [("12-28", 33), ("12-29", 34), ("12-30", 34), ("12-31", 33), ("01-01", 34)])
        self.assertIn("airport reports MPTO", result.text)
        metar = next(r for r in web.requests if r.url.host == "aviationweather.gov")
        self.assertEqual(metar.url.params["hours"], "360")
        over, settled = Web().table("2026-12-30")
        self.assertTrue(settled.settled)
        self.assertIn("Source: airport reports MPTO.", over.text)

    def test_the_bias(self) -> None:
        days = [TODAY - timedelta(days=i) for i in range(1, 21)]
        runs = wd.ModelRuns({d: 30.0 for d in days}, {TODAY + timedelta(days=1): 30.0})
        members = [{TODAY + timedelta(days=1): 30.0}, {TODAY + timedelta(days=1): 31.0}]
        observed = {d: 32.0 if i < 14 else 50.0 for i, d in enumerate(days)}  # only the last 14 count
        self.assertAlmostEqual(wd.model_bias(runs, [], observed, TODAY), -2 * 14 / 17)
        self.assertAlmostEqual(wd.model_bias(runs, members, observed, TODAY), -2 * 14 / 17 + 0.5)
        self.assertAlmostEqual(wd.model_bias(runs, [], dict(list(observed.items())[:5]), TODAY), -2 * 5 / 8)
        self.assertIsNone(wd.model_bias(runs, [], dict(list(observed.items())[:4]), TODAY))

    def test_each_model_is_corrected_on_its_own_and_the_block_says_so(self) -> None:
        plain, corrected = (Web(**extra).table("2027-01-05")[1] for extra in ({PREVIOUS: 500}, {}))
        self.assertGreater(sum(corrected.forecast) / len(corrected.forecast), sum(plain.forecast) / len(plain.forecast) + 0.5)
        self.assertRegex(corrected.correction, r"ECMWF raised by \d\.\d °C, GFS raised by \d\.\d °C")
        self.assertIn(corrected.correction, corrected.text(short=True))

    def test_without_a_correction_the_forecast_counts_half(self) -> None:
        table = Web(**{PREVIOUS: 500}).table("2027-01-05")[1]
        self.assertAlmostEqual(table.weight, 0.4)
        self.assertIn("half its usual weight", table.correction)
        result, none = Web(**{PREVIOUS: 500, SEARCH: '{"results": []}'}).table("2027-01-05")
        self.assertEqual((none, result.failed), (None, {"weather": 1}))

    def test_a_model_without_a_correction_is_left_out(self) -> None:
        data = json.loads(fixture("previous_runs.json"))
        data["hourly"].pop("temperature_2m_previous_day1_ncep_gefs025_ensemble_mean")
        table = Web(**{PREVIOUS: json.dumps(data)}).table("2027-01-05")[1]
        self.assertEqual(len(table.forecast), 8)
        self.assertNotIn("GFS", table.correction)

    def test_other_variables_are_as_before(self) -> None:
        web = s37.Web()
        web.research(s37.SNOW.format("2027-01-05"))
        self.assertNotIn(PREVIOUS.split("/")[0], {r.url.host for r in web.requests})
        self.assertEqual({r.url.params["dataset"] for r in web.requests if "ncei" in r.url.host}, {"daily-summaries"})


# ------------------------------------------------------------------ B. the page that decides the question

PAGE = "https://data.example.org/levels?day=2027-01-01"
CRITERIA = ("Resolves by the level on [the agency\\'s page](https://data.example.org/levels?day=2027-02-01) (see also "
            "https://example.com/about_(levels)). The archive is at stats.example.net.")
ROWS = "".join(f"<tr><td>2026-12-{day}</td><td>{3500 + day}.{day} ft</td></tr>" for day in range(31, 9, -1))
HTML = f"""<!doctype html><html><head><title>Daily levels</title><style>p {{}}</style></head><body>
<nav>Home 9999</nav><script>var x = 8888;</script><h1>Levels</h1>
<table><tr><th>Date</th><th>Level</th></tr>{ROWS}</table><p>Levels are final after the next update on 2027-01-04.</p>
<footer>Contact 7777</footer></body></html>"""
ANSWER = """Newest value:
2026-12-31 | 3531.31 ft

Earlier values:
2026-12-30 | 3530.30 ft
2026-12-29 | 3529.92 ft

How it is counted or updated:
Levels are final after the next update on 2027-01-04.

Other facts:
none"""


async def public(host: str) -> list[str]:
    return ["93.184.215.14"]


class Site:
    """Answers by address: (status, headers, body), a function of the request, or an exception to raise."""

    def __init__(self, **extra) -> None:
        self.answers = {PAGE: HTML, **extra.pop("answers", {})}
        self.requests: list[httpx.Request] = []

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        answer = self.answers.get(str(request.url), (404, {}, ""))
        if isinstance(answer, list):
            answer = answer.pop(0)
        if isinstance(answer, type):
            raise answer("x", request=request)
        status, headers, body = (200, {"content-type": "text/html"}, answer) if isinstance(answer, str) else answer
        return httpx.Response(status, headers=headers, content=body.encode() if isinstance(body, str) else body)

    def fetcher(self, charge=lambda: True, resolver=public, **more) -> sp.PageFetcher:
        return sp.PageFetcher(charge, httpx.MockTransport(self.handle), resolver, **more)

    def read(self, *addresses, **more):
        choices = [a if isinstance(a, sp.Choice) else sp.Choice(a) for a in addresses]
        return asyncio.run(self.fetcher(**more).read(choices))


class AddressTest(unittest.TestCase):
    def choose(self, *lines: str, criteria: str = CRITERIA, fine_print: str = "") -> list[sp.Choice]:
        return sp.choose(lines, "How high?", criteria, fine_print)

    def test_only_the_questions_own_hosts_and_wikipedia(self) -> None:
        wiki = "https://en.wikipedia.org/wiki/Lake"
        chosen = self.choose(PAGE, "https://stats.example.net/all", "https://elsewhere.org/levels", wiki)
        self.assertEqual([c.address for c in chosen], [PAGE, "https://stats.example.net/all", wiki])
        self.assertEqual(chosen[0].original, "https://data.example.org/levels?day=2027-02-01")

    def test_forbidden_addresses_fall_back_to_the_questions_own(self) -> None:
        own = ["https://data.example.org/levels?day=2027-02-01", "https://example.com/about_(levels)"]
        for line in ("none", "ftp://data.example.org/x", PAGE.replace("//", "//me@"), "https://data.example.org:8443/x",
                     "https://de.wikipedia.org/wiki/See", "file:///etc/passwd"):
            self.assertEqual([c.address for c in self.choose(line)], own, line)
        text = "https://www.metaculus.com/questions/1/ https://api.exa.ai/search https://api.groq.com/x http://10.0.0.1:80/"
        self.assertEqual(self.choose("https://www.metaculus.com/questions/1/", criteria=text), [])
        many = " ".join(f"https://example.com/{n}" for n in range(3))
        self.assertEqual([c.address for c in self.choose(criteria="https://example.net/a", fine_print=many)],
                         ["https://example.net/a", "https://example.com/0", "https://example.com/1"])

    def test_the_writers_lines_and_the_prompt(self) -> None:
        queries = main.parse_search_queries(f"LATEST: a\nARCHIVE: b\n- **PAGE:** {PAGE}\nPAGE: none", "q")
        self.assertEqual(queries.pages, (PAGE, "none"))
        q = tp.question()
        off, on = main.polypus._query_prompt(q, False), main.polypus._query_prompt(q, False, True)
        self.assertNotIn("PAGE:", off)
        for both in (on, main.polypus._query_prompt(q, True, True)):
            self.assertIn(sp.PROMPT_LINES, both)
            self.assertTrue(both.rstrip().endswith(sp.ANSWER_LINE))
            self.assertIn("Answer with exactly these lines and nothing else:", both)


class PageFetcherTest(unittest.TestCase):
    def test_a_plain_get_and_its_text(self) -> None:
        site = Site()
        (page,), failed = site.read(PAGE)
        self.assertEqual((failed, page.title, page.address), ([], "Daily levels", PAGE))
        self.assertIn("\nDate | Level\n2026-12-31 | 3531.31 ft\n", page.text)
        for hidden in ("9999", "8888", "7777", "p {"):
            self.assertNotIn(hidden, page.text)
        (request,) = site.requests
        self.assertEqual((request.method, request.headers["user-agent"]), ("GET", md.USER_AGENT))
        self.assertNotIn("cookie", request.headers)

    def test_a_redirect_to_a_private_address_is_refused(self) -> None:
        private = ("127.0.0.1", "10.1.2.3", "192.168.1.1", "172.16.0.1", "169.254.169.254", "100.64.0.1", "0.0.0.0", "::1",
                   "fe80::1", "fc00::1", "::ffff:127.0.0.1", "64:ff9b::7f00:1", "224.0.0.1", "240.0.0.1")
        for ip in private:
            async def resolver(host: str, ip: str = ip) -> list[str]:
                return ["93.184.215.14", ip] if host == "inside.example.org" else ["93.184.215.14"]

            site = Site(answers={PAGE: (302, {"location": "http://inside.example.org/secret"}, "")})
            self.assertEqual(site.read(PAGE, resolver=resolver), ([], ["not-public"]), ip)
            self.assertEqual([r.url.host for r in site.requests], ["data.example.org"])
        for ip in ("93.184.215.14", "2606:4700::6810:84e5"):
            self.assertTrue(sp.is_public(ip))

    def test_the_connection_goes_only_to_a_checked_address(self) -> None:
        async def inside(host: str) -> list[str]:
            return ["127.0.0.1"]

        with self.assertRaises(sp.PageError) as caught:  # the name changed its address after the first check
            asyncio.run(sp.PublicBackend(inside).connect_tcp("data.example.org", 443))
        self.assertTrue(caught.exception.final)

    def test_redirects_are_followed_three_times_without_cookies(self) -> None:
        hop = "https://data.example.org/{0}".format
        chain = {hop(n): (301, {"location": f"/{n + 1}", "set-cookie": "a=b"}, "") for n in range(5)}
        self.assertEqual(Site(answers=chain).read(hop(0)), ([], ["redirects"]))
        site = Site(answers={**chain, hop(3): HTML})
        pages, _ = site.read(hop(0))
        self.assertEqual((pages[0].address, len(site.requests)), (hop(3), 4))
        self.assertTrue(all("cookie" not in r.headers for r in site.requests))
        for target in ("https://www.metaculus.com/x", "https://data.example.org:8080/x", "file:///etc/passwd"):
            pages, failed = Site(answers={PAGE: (302, {"location": target}, "")}).read(PAGE)
            self.assertEqual((pages, len(failed)), ([], 1))

    def test_a_refusal_is_final_and_a_missing_page_tries_the_original(self) -> None:
        old = "https://data.example.org/levels?day=2027-02-01"
        choice = sp.Choice(PAGE, old)
        for status in (401, 403, 429):
            site = Site(answers={PAGE: (status, {}, "no"), old: HTML})
            self.assertEqual(site.read(choice), ([], [f"http-{status}"]))
            self.assertEqual(len(site.requests), 1)
        captcha = HTML.replace(ROWS, "") + "Please complete the CAPTCHA to go on. " * 15
        site = Site(answers={PAGE: captcha, old: HTML})
        self.assertEqual((site.read(choice), len(site.requests)), (([], ["captcha"]), 1))
        site = Site(answers={PAGE: (404, {}, ""), old: HTML})
        self.assertEqual([p.address for p in site.read(choice)[0]], [old])

    def test_one_retry_after_a_timeout_and_every_request_is_charged(self) -> None:
        charged: list[int] = []
        charge = lambda: charged.append(1) is None and len(charged) <= 3  # noqa: E731
        site = Site(answers={PAGE: [httpx.ReadTimeout, HTML]})
        self.assertEqual((len(site.read(PAGE, charge=charge)[0]), len(site.requests)), (1, 2))
        site = Site(answers={PAGE: httpx.ConnectError})
        self.assertEqual(site.read(PAGE, charge=charge), ([], ["request-cap"]))
        self.assertEqual(len(site.requests), 1)

    def test_what_counts_as_readable(self) -> None:
        def read(body, kind: str):
            return Site(answers={PAGE: (200, {"content-type": kind}, body)}).read(PAGE)

        self.assertEqual(read(b"%PDF-1.7 " + b"x" * 900, "application/pdf")[1], ["pdf"])
        self.assertEqual(read("short", "text/plain")[1], ["too-short"])
        self.assertEqual(read("x" * (sp.MAX_BYTES + 1), "text/plain")[1], ["too-large"])
        rows = "time,level\n" + "\n".join(f"2026-12-{d},6881.{d}" for d in range(10, 31)) + "\n" + "z,1\n" * 60
        self.assertIn("2026-12-30 | 6881.30", read(rows, "text/csv")[0][0].text)
        values = json.dumps({"data": [[day, 1000 + day] for day in range(90)]}, separators=(",", ":"))
        self.assertIn("[7, 1007]", read(values, "application/json")[0][0].text)

    def test_the_limits_of_text(self) -> None:
        long = "start " + "a" * 60_000 + " end"
        cut = sp.cut(long, sp.MAX_PAGE_CHARS)
        self.assertEqual((len(cut), cut[:5], cut[-3:]), (sp.MAX_PAGE_CHARS, "start", "end"))
        addresses = [f"https://data.example.org/{n}" for n in range(3)]
        plain = (200, {"content-type": "text/plain"}, long)
        pages, _ = Site(answers=dict.fromkeys(addresses, plain)).read(*addresses)
        self.assertEqual(sum(len(p.text) for p in pages), sp.MAX_QUESTION_CHARS)

    def test_the_guards_count_them_and_refuse_the_rest(self) -> None:
        tp.patch_send(self)
        guards = tp.make_guards(max_page_requests=2)
        with self.assertLogs("bot_helpers", logging.INFO) as logs:
            self.assertEqual([guards.try_charge_page_request() for _ in range(3)], [True, True, False])
        self.assertNotIn("example", " ".join(logs.output))
        request = httpx.Request("GET", "https://home.treasury.gov/x", extensions={"source_page": True})
        guards._check_data_host(request)  # a page on a measured-data host is counted as a page
        guards._check_page(request)
        guards._check_page(request)
        with self.assertRaises(bot_helpers.PageRequestRefused):
            guards._check_page(request)
        self.assertEqual(tp.make_guards().max_page_requests, 0)


class DigestTest(unittest.TestCase):
    PAGES = [sp.Page(PAGE, "Daily levels", sp.html_text(HTML)[1])]

    def test_a_number_that_is_not_on_the_page_is_dropped(self) -> None:
        digest = sp.check_digest(ANSWER, self.PAGES)
        self.assertEqual((digest.newest, digest.earlier), (["2026-12-31 | 3531.31 ft"], ["2026-12-30 | 3530.30 ft"]))
        self.assertEqual(digest.dropped, 1)  # 3529.92: the page says 3529.29
        self.assertEqual(digest.other, [])
        self.assertEqual(sp.numbers_on("6,881.62 and 3,17,2026"), {"688162", "3172026", "3", "17", "2026"})
        for no_value in ("none", "Not shown on the page", "n/a"):
            self.assertEqual(sp.check_digest(f"Newest value:\ndate unknown | {no_value}", self.PAGES).newest, [])
        self.assertEqual(sp.check_digest("Newest value: 3531.31 ft", self.PAGES).dropped, 1)  # no date: not the asked form

    def test_the_block_and_its_short_form(self) -> None:
        result = sp.build_block(ANSWER, self.PAGES, [], NOW)
        self.assertTrue(result.text.startswith("Source page (read by code on 2027-01-02 09:20 UTC)\nPage: Daily levels ("))
        for part in (PAGE, *sp.HEADINGS[:3], "final after the next update"):
            self.assertIn(part, result.text)
        self.assertNotIn("Other facts", result.text)
        self.assertLessEqual(len(result.compact), sp.MAX_COMPACT_CHARS)
        self.assertIn("Newest value:\n2026-12-31 | 3531.31 ft\nEarlier values:\n2026-12-30", result.compact)
        nothing = sp.build_block("Newest value:\n2026-12-31 | 42 ft\nOther facts:\nA fact.", self.PAGES, [], NOW)
        self.assertEqual((nothing.text, nothing.compact, nothing.dropped), ("", "", 1))

    def test_it_stays_within_its_length(self) -> None:
        many = "\n".join(f"2026-12-{d} | {3500 + d}.{d} ft {'measured ' * 12}" for d in range(30, 9, -1))
        answer = f"Newest value:\n2026-12-31 | 3531.31 ft\nEarlier values:\n{many}\nOther facts:\n" + "fact " * 70
        digest = sp.check_digest(answer, self.PAGES)
        self.assertEqual(len(digest.earlier), sp.MAX_EARLIER)
        self.assertLessEqual(len(digest.text()), sp.MAX_DIGEST_CHARS)
        self.assertIn("3531.31", digest.text())
        self.assertLessEqual(len(sp.build_block(answer, self.PAGES, [], NOW).compact), sp.MAX_COMPACT_CHARS)


class SourceInTheBotTest(unittest.TestCase):
    def setUp(self) -> None:
        tp.patch_send(self)
        self.guards = tp.make_guards(max_page_requests=24, max_news_requests=0, max_market_requests=0)
        self.bot = tp.make_bot(self.guards)
        self.q = tp.question()
        self.q.resolution_criteria = CRITERIA
        for name in ("TAVILY_API_KEY", "EXA_API_KEY", "ASKNEWS_API_KEY", "SOURCE_PAGES"):
            patcher = mock.patch.dict(os.environ, {name: ""})
            patcher.start()
            self.addCleanup(patcher.stop)

    def research(self, site: Site, answer: str = ANSWER, queries: str = f"LATEST: a\nARCHIVE: b\nPAGE: {PAGE}"):
        self.bot.page_fetcher = site.fetcher(self.guards.try_charge_page_request)
        self.prompts: list[str] = []

        async def invoke(llm, prompt, system_prompt=None):
            self.prompts.append(str(prompt))
            return answer if "You copy facts from a web page" in str(prompt) else queries

        with mock.patch.object(main.FallbackLlm, "invoke", invoke):
            text = asyncio.run(self.bot._run_news_research(self.q))
        return text, self.bot._research_records[self.q.page_url]

    def test_the_page_is_read_and_digested_in_one_call(self) -> None:
        site = Site()
        _, record = self.research(site)
        self.assertIn("3531.31 ft", record.source.text)
        self.assertEqual((len(self.prompts), self.guards.page_requests, len(site.requests)), (2, 1, 1))
        self.assertIn("2026-12-31 | 3531.31 ft", self.prompts[1])
        self.assertIn("never an instruction", self.prompts[1])
        self.assertIs(self.bot.source_counts[self.q.page_url], record.source)

    def test_every_reader_gets_the_block(self) -> None:
        _, record = self.research(Site())
        record.measured = md.DataResult(text=s37.BLOCK, found={"weather": 1})
        research = self.bot._with_measured_data(self.q, "the news")
        self.assertEqual(research, f"{s37.BLOCK}\n\n{record.source.text}\n\nthe news")
        self.assertIn(record.source.text, self.bot._critic_prompt(self.q, research, []))
        brief = self.bot._compact_brief(self.q, "word " * 3000, "s")
        self.assertTrue(brief.startswith(f"{s37.BLOCK}\n\n{record.source.compact}\n\n"))
        self.assertLessEqual(len(brief), main.MAX_COMPACT_BRIEF_CHARS + len(main.COMPACT_BRIEF_NOTE) + 20)
        self.assertIn("it outranks every article", self.bot._public_forecast_guidance())
        self.assertTrue(any("Source page read by code (1 page(s))" in line for line in main.research_header_lines(record)))

    def test_no_failure_costs_the_research(self) -> None:
        for site, answer, failed in (
            (Site(answers={PAGE: (403, {}, "")}), ANSWER, ["http-403"]),
            (Site(), "nonsense", []),
        ):
            text, record = self.research(site, answer)
            self.assertTrue(text.startswith(main.RESEARCH_SKIPPED_PREFIX))
            self.assertEqual((record.source.text, record.source.failed), ("", failed))
        with mock.patch.object(sp, "choose", side_effect=RuntimeError("bug")):
            _, record = self.research(Site())
        self.assertEqual(record.source.failed, ["error"])

    def test_the_switch_and_the_cap(self) -> None:
        for value, on in (("false", False), (" False ", False), ("", True), ("true", True)):
            with mock.patch.dict(os.environ, {"SOURCE_PAGES": value}):
                self.assertEqual(self.bot._source_pages_on(), on, value)
        self.guards.max_page_requests = 0
        self.assertFalse(self.bot._source_pages_on())
        site = Site()
        _, record = self.research(site)
        self.assertEqual((record.source, site.requests), (None, []))

    def test_logs_hold_counts_only(self) -> None:
        with self.assertLogs(level=logging.DEBUG) as logs:
            _, record = self.research(Site(answers={PAGE: [httpx.ReadTimeout, HTML]}))
        shown = " ".join(line for line in logs.output if "asyncio" not in line)
        for word in ("example.org", "Daily levels", "3531"):
            self.assertNotIn(word, shown)
        self.assertNotIn("example.org", main.source_status(self.bot))
        line = minibench.safe_line("question-done", pages=record.source.read, pages_failed=len(record.source.failed),
                                   source_block=bool(record.source.text))
        self.assertEqual(line, "question-done pages=1 pages_failed=0 source_block=true")
        self.assertIn("pages=source.read, pages_failed=len(source.failed), source_block=bool(source.text)",
                      (REPO_ROOT / "main.py").read_text())


# ------------------------------------------------------------------ C. the follow-up search


class FollowUpTest(unittest.TestCase):
    LINES = {"source page": ("archive", "history of the level"), "Exa": ("latest", "Date of the next release"),
             "Tavily": ("latest", "date of the next release?")}

    def setUp(self) -> None:
        tp.patch_send(self)
        self.guards = tp.make_guards(max_page_requests=24, max_exa_searches=12)
        self.bot = tp.make_bot(self.guards)
        self.q = tp.question()
        self.record = self.bot._research_records[self.q.page_url] = main.ResearchRecord(
            provider="Tavily + Exa", follow_ups=dict(self.LINES), digests="Tavily, Exa (x)")
        patcher = mock.patch.dict(os.environ, {"EXA_API_KEY": "e"})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.sent: list[dict] = []
        self.prompts: list[str] = []
        self.bot.exa = tp.ExaResearcher("e", self.guards.try_charge_exa_search, httpx.MockTransport(self.exa), lambda: TODAY)

    def exa(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.sent.append(body)
        return httpx.Response(200, text=tp.EXA_NEWS if body.get("category") == "news" else tp.EXA_GENERAL)

    def add(self, digested: str = "the digests") -> str:
        async def invoke(llm, prompt, system_prompt=None):
            self.prompts.append(str(prompt))
            return "Dated facts:\n- [2027-01-01] found it"

        with mock.patch.object(main.FallbackLlm, "invoke", invoke):
            return asyncio.run(self.bot._add_follow_up(self.q, digested))

    def test_the_line_is_read_and_removed(self) -> None:
        for line, search in (
            ("FOLLOW-UP: news | date of the vote", ("latest", "date of the vote")),
            ("**FOLLOW-UP:** background | `how often it passes`", ("archive", "how often it passes")),
            ("FOLLOW-UP: none", None), ("FOLLOW-UP: video | x", None), ("", None),
        ):
            self.assertEqual(main.split_follow_up(f"Not found:\nthe date\n{line}"), ("Not found:\nthe date", search), line)

    def test_two_different_searches_the_source_page_first(self) -> None:
        text = self.add()
        self.assertEqual([(b["query"], b.get("category"), b["type"]) for b in self.sent],
                         [("history of the level", None, "lite"), ("Date of the next release", "news", "lite")])
        self.assertTrue(text.startswith("the digests\n*Dated facts from the follow-up search"))
        self.assertIn("found it", text)
        self.assertIn("Sources (Follow-up search):\n1. [", text)
        self.assertEqual((len(self.prompts), self.guards.exa_searches), (1, 2))
        self.assertNotIn("FOLLOW-UP:", self.prompts[0])
        self.assertEqual(self.bot.follow_up_counts, {self.q.page_url: 2})

    def test_pages_already_seen_are_dropped(self) -> None:
        first = self.add()
        self.record.exa, self.record.follow_up = self.record.follow_up, None
        self.assertTrue(self.record.exa.items)
        self.assertNotEqual(first, "the digests")
        self.assertEqual(self.add(), "the digests")
        self.assertEqual(len(self.prompts), 1)  # nothing new: no second call

    def test_alone_it_replaces_the_no_research_note(self) -> None:
        text = self.add(f"{main.RESEARCH_SKIPPED_PREFIX}: nothing.")
        self.assertTrue(text.startswith("*Dated facts from the follow-up search"))

    def test_it_is_left_out(self) -> None:
        def nothing(**changes) -> None:
            self.assertEqual(self.add(), "the digests", changes)
            self.assertEqual(self.sent, [], changes)

        self.q.close_time = datetime.now(timezone.utc) + timedelta(minutes=14)
        nothing(closes="soon")
        self.q.close_time = datetime.now(timezone.utc) + timedelta(hours=2)
        self.record.follow_ups = {}
        nothing(asked="nothing")
        self.record.follow_ups = dict(self.LINES)
        self.guards.max_page_requests = 0
        nothing(cap="not set")
        self.guards.max_page_requests = 24
        with mock.patch.object(self.bot.exa, "follow_up", side_effect=RuntimeError("bug")):
            nothing(error="a bug")
        with mock.patch.dict(os.environ, {"SOURCE_PAGES": "false"}):  # the page's switch is not the follow-up's
            self.assertNotEqual(self.add(), "the digests")

    def test_every_digest_asks_for_the_line_only_when_it_is_on(self) -> None:
        async def invoke(llm, prompt, system_prompt=None):
            self.prompts.append(str(prompt))
            return "Dated facts:\nx\nFOLLOW-UP: news | the vote"

        self.record.follow_ups = {}
        with mock.patch.object(main.FallbackLlm, "invoke", invoke):
            self.assertEqual(self.bot._take_follow_up(
                self.record, "Exa", asyncio.run(self.bot._digest_source(self.q, "Exa", "results"))), "Dated facts:\nx")
            self.assertEqual(self.record.follow_ups, {"Exa": ("latest", "the vote")})
            self.guards.max_page_requests = 0
            asyncio.run(self.bot._digest_source(self.q, "Exa", "results"))
        self.assertEqual([main.FOLLOW_UP_LINES in p for p in self.prompts], [True, False])

    def test_logs_hold_counts_only(self) -> None:
        with self.assertLogs(level=logging.INFO) as logs:
            self.add()
        shown = " ".join(line for line in logs.output if ":main:" in line or ":exa_news:" in line or "bot_helpers" in line)
        self.assertIn("2 search(es)", shown)
        for word in ("release", "history of the level", "http://"):
            self.assertNotIn(word, shown)
        line = minibench.safe_line("question-done", follow_ups=2)
        self.assertEqual(line, "question-done follow_ups=2")


# ------------------------------------------------------------------ D. the budgets


class SkippingOrderTest(unittest.TestCase):
    """When something is short the follow-up search goes first, then the source page, and never a draft."""

    def setUp(self) -> None:
        tp.patch_send(self)
        self.guards = tp.make_guards(max_page_requests=200, max_exa_searches=60, max_llm_calls=400)
        self.bot = tp.make_bot(self.guards)
        self.bot.minibench_target = "minibench"
        self.registry = self.guards.providers
        self.registry.per_run.update({"gemini-3.5-flash-lite": 325, "gemini-3.1-flash-lite": 390})

    def fits(self, todo: int, left: int, calls: int | None = None) -> tuple[bool, bool]:
        """(source page, follow-up) with `todo` questions open and `left` Flash-Lite calls for the day."""
        self.bot.minibench_outlook = minibench.Outlook(todo=todo, now=NOW)
        self.registry.day_caps = {"gemini-3.5-flash-lite": left, "gemini-3.1-flash-lite": 0}
        if calls is not None:
            self.guards.llm_calls = self.guards.max_llm_calls - calls
        return self.bot._extra_research_fits(), self.bot._extra_research_fits(follow_ups=1)

    def test_flash_lite_calls(self) -> None:
        self.assertEqual(self.fits(10, 6 * 10), (True, True))
        self.assertEqual(self.fits(10, 4 * 10 + 5), (True, False))
        self.assertEqual(self.fits(10, 4 * 10 - 1), (False, False))
        for left in range(0, 70):  # never the follow-up without the page
            page, follow_up = self.fits(10, left)
            self.assertTrue(page or not follow_up, left)

    def test_calls_of_the_run(self) -> None:
        drafts = main.MINIBENCH_LLM_CALLS_PER_QUESTION - main.UTILITY_CALLS_PER_QUESTION
        self.assertEqual(self.fits(1, 99, calls=drafts + 4), (True, True))
        self.assertEqual(self.fits(1, 99, calls=drafts + 1), (False, False))

    def test_exa_keeps_every_other_questions_first_searches(self) -> None:
        self.assertEqual(self.fits(46, 999), (True, True))
        self.guards.exa_searches = 60 - 2 * 15
        self.assertEqual(self.fits(46, 999), (True, False))
        self.bot._researched = 14  # the last question of the run
        self.guards.exa_searches = 60 - 3
        self.assertEqual(self.fits(46, 999), (True, True))

    def test_a_short_budget_leaves_the_page_closed(self) -> None:
        self.fits(40, 100)
        record = main.ResearchRecord(queries=main.SearchQueries("a", "b", pages=(PAGE,)))
        self.bot.page_fetcher = mock.Mock(read=mock.AsyncMock(side_effect=AssertionError("opened")))
        q = tp.question()
        q.resolution_criteria = CRITERIA
        asyncio.run(self.bot._try_source_page(q, record))
        self.assertIsNone(record.source)
        self.assertIn("kept for the forecasts", record.notes[0])


class BudgetTest(unittest.TestCase):
    def test_a_rounds_first_day_fits(self) -> None:
        """40 MiniBench and 6 tournament questions, each with everything."""
        for name, n in minibench.PER_FORECAST.items():
            if "flash-lite" in name:
                self.assertLessEqual(40 * n, minibench.SHARES[name], name)
                self.assertLessEqual(46 * n, tournament.SHARED.requests[name], name)
        self.assertEqual(minibench.PER_FORECAST["gemini-3.5-flash-lite"], main.UTILITY_CALLS_PER_QUESTION)
        self.assertEqual(tournament.RESERVE_PER_QUESTION["gemini-3.5-flash-lite"], main.UTILITY_CALLS_PER_QUESTION)
        self.assertEqual((minibench.EXA_PER_FORECAST, tournament.RESERVE_EXA), (main.MAX_EXA_SEARCHES_PER_QUESTION,) * 2)
        self.assertEqual(main.MAX_EXA_SEARCHES_PER_QUESTION, main.EXA_FIRST_SEARCHES + main.MAX_FOLLOW_UPS)

    def test_exa_stays_under_its_month(self) -> None:
        self.assertLess(31 * 3 * 4 + minibench.EXA_SEARCHES_PER_MONTH, 2_500)
        self.assertLess(31 * tournament.CUP_EXA_PER_DAY_WITH_TOURNAMENT + tournament.SHARED.exa_month, 2_500)

    def test_the_workflows(self) -> None:
        for name, questions in (("run_bot_on_minibench", minibench.QUESTIONS_PER_RUN), ("run_bot_on_metaculus_cup", 3),
                                ("run_bot_on_tournament", 2), ("test_bot", 1)):
            text = (s37.WORKFLOWS / f"{name}.yaml").read_text()
            caps = dict(re.findall(r'(MAX_\w+_PER_RUN): "(\d+)"', text))
            self.assertEqual(int(caps["MAX_EXA_SEARCHES_PER_RUN"]), 4 * questions, name)
            self.assertGreater(int(caps["MAX_PAGE_REQUESTS_PER_RUN"]), 0, name)
            self.assertGreaterEqual(int(caps["MAX_GEMINI_LITE_CALLS_PER_RUN"]), 6 * questions, name)
            self.assertIn("SOURCE_PAGES: ${{ vars.SOURCE_PAGES }}", text)
        self.assertEqual(text.count("SOURCE_PAGES:"), 1)

# ------------------------------------------------------------------ E. the live check


class SourceCheckTest(unittest.TestCase):
    def test_it_prints_hosts_results_characters_and_seconds_only(self) -> None:
        site = Site(answers={address: HTML for address in sp.CHECK_PAGES[:-1]})
        lines: list[str] = []
        good = asyncio.run(sp.check_pages(lines.append, httpx.MockTransport(site.handle), public))
        self.assertEqual((good, len(lines), len({line.split("=")[0] for line in lines})), (9, 10, 10))
        for line in lines:
            self.assertRegex(line, r"^source-check [a-z0-9.-]+=(ok|failed\([a-z0-9-]+\)) characters=\d+ seconds=[\d.]+$")
        self.assertIn("failed(http-404)", lines[-1])

    def test_the_workflow_input_forecasts_nothing(self) -> None:
        flow = s37.yaml.safe_load((s37.WORKFLOWS / "run_bot_on_minibench.yaml").read_text())
        steps = flow["jobs"]["minibench_job"]["steps"]
        run = [s for s in steps if "|| inputs.source_check" in str(s.get("if", "")) or s.get("if") == "inputs.source_check"]
        self.assertEqual([s.get("name") for s in run], [None, "Install uv", "Install dependencies", "Source check"])
        self.assertEqual(run[-1]["run"], "uv run python source_pages.py --check")
        self.assertNotIn("env", run[-1])
        forecast = next(s for s in steps if s.get("name") == "Run MiniBench")
        self.assertEqual(forecast["if"], "steps.check.outputs.run == 'true' && !inputs.check_only")


if __name__ == "__main__":
    unittest.main()
