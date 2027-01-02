"""
Step 37, offline: measured weather and price data (measured_data.py, weather_data.py, price_data.py) and how main.py
uses them, AskNews's one-off credit, the status-quo value on a grid line. The step37_* fixtures are trimmed answers
recorded on 2027-01-01 (NOAA NCEI, aviationweather.gov, Open-Meteo, frankfurter.dev, US Treasury); Coinbase and Alpha
Vantage answers are made up in their shape.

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

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import offline_env  # noqa: E402, F401  (before main: no test may reach the network)
import asknews_budget  # noqa: E402
import bot_helpers  # noqa: E402
import httpx  # noqa: E402
import main  # noqa: E402
import measured_data as md  # noqa: E402
import minibench  # noqa: E402
import numpy as np  # noqa: E402
import price_data as pd  # noqa: E402
import test_pipeline as tp  # noqa: E402
import test_step36 as s36  # noqa: E402
import weather_data as wd  # noqa: E402
import yaml  # noqa: E402
from bot_helpers import RunGuards  # noqa: E402
from numeric_floor import StatusQuo, status_quo_distribution, status_quo_share  # noqa: E402

FIXTURES = REPO_ROOT / "tests" / "fixtures"
WORKFLOWS = REPO_ROOT / ".github" / "workflows"
NOW = datetime(2027, 1, 1, 22, 0, tzinfo=timezone.utc)
TODAY = NOW.date()
SNOW = "DATA: weather | Minneapolis airport | 44.885 | -93.231 | KMSP | snow_depth | {0} | {0} | day | >= 1 inch"


def fixture(name: str) -> str:
    return (FIXTURES / f"step37_{name}").read_text()


def request(line: str, today: date = TODAY):
    found, invalid = md.parse_data_lines(line, today)
    assert len(found) == 1 and invalid == 0, (found, invalid)
    return found[0]


def coinbase(last: float, days: int = 320, end: date = TODAY, step: float = 0.02, seed: int = 1) -> str:
    rng = np.random.default_rng(seed)
    closes = last * np.exp(np.cumsum(rng.normal(0, step, days))[::-1])
    closes[-1] = last
    start = datetime(end.year, end.month, end.day, tzinfo=timezone.utc) - timedelta(days=days - 1)
    rows = [[int((start + timedelta(days=i)).timestamp()), 1, 1, 1, float(c), 5.0] for i, c in enumerate(closes)]
    return json.dumps(rows[::-1])  # newest first, as Coinbase sends them


class Web:
    """Answers by host; records every request."""

    def __init__(self, **answers) -> None:
        self.answers = {
            "www.ncei.noaa.gov/access/services/search/v1/data": fixture("ncei_search.json"),
            "www.ncei.noaa.gov/access/services/data/v1": fixture("ncei_snwd.csv"),
            "aviationweather.gov/api/data/metar": fixture("metar.json"),
            "ensemble-api.open-meteo.com/v1/ensemble": fixture("ensemble_snow_depth.json"),
            "api.exchange.coinbase.com/products/BTC-USD/candles": coinbase(50_000),
            "api.exchange.coinbase.com/products/ETH-USD/candles": coinbase(2_000, seed=2),
        }
        self.answers.update({k.replace("__", "/"): v for k, v in answers.items()})
        self.requests: list[httpx.Request] = []

    def handle(self, req: httpx.Request) -> httpx.Response:
        self.requests.append(req)
        answer = self.answers.get(f"{req.url.host}{req.url.path}", self.answers.get(req.url.host, 404))
        if callable(answer):
            answer = answer(req)
        if isinstance(answer, Exception):
            raise answer
        return httpx.Response(answer) if isinstance(answer, int) else httpx.Response(200, text=answer)

    def fetcher(self, charge=lambda url: True, widen=lambda: None) -> md.DataFetcher:
        return md.DataFetcher(charge, widen, transport=httpx.MockTransport(self.handle))

    def research(self, text: str, as_of: date | None = None, unit: str | None = None) -> md.DataResult:
        found, invalid = md.parse_data_lines(text, as_of or TODAY)
        return asyncio.run(md.MeasuredData(self.fetcher(), lambda: NOW, as_of).research(found, unit, invalid))


# ------------------------------------------------------------------ A. the request


class DataLineTest(unittest.TestCase):
    def test_valid_lines(self) -> None:
        text = f"LATEST: x\n- **DATA:** {SNOW.format('2027-01-05').removeprefix('DATA: ')}\nDATA: price | crypto | eth-btc | 2027-01-20 | Highest | none"
        found, invalid = md.parse_data_lines(text, TODAY)
        self.assertEqual(invalid, 0)
        snow, price = found
        self.assertEqual((snow.variable, snow.icao, snow.start, snow.statistic), ("snow_depth", "KMSP", date(2027, 1, 5), "day"))
        self.assertEqual(snow.threshold, md.Threshold(">=", 1.0, "in"))
        self.assertEqual((price.asset, price.symbol, price.statistic, price.threshold), ("crypto", "ETH/BTC", "highest", None))

    def test_none_is_neither_data_nor_invalid(self) -> None:
        self.assertEqual(md.parse_data_lines("DATA: none", TODAY), ([], 0))
        self.assertEqual(md.parse_data_lines("LATEST: a\nARCHIVE: b", TODAY), ([], 0))

    def test_every_field_is_checked(self) -> None:
        good = SNOW.format("2027-01-05")
        bad = [
            good.replace("44.885", "144.9"), good.replace("44.885", "north"), good.replace("KMSP", "MSP1234"),
            good.replace("snow_depth", "sunshine"), good.replace("| day |", "| median |"), good.replace("1 inch", "1 mph"),
            good.replace(">= 1 inch", "a lot"), good.replace("1 inch", "900 inch in a row").replace("900", "90000"),
            good.replace("2027-01-05", "2029-01-05"), good.replace("2027-01-05", "5 January"), good + " | extra",
            good.replace("| day |", "| sum |").replace("2027-01-05 | 2027-01-05", "2027-01-05 | 2027-01-09"),
            "DATA: weather | X | 1 | 2 | none | tmax | 2027-01-09 | 2027-01-05 | max | none",
            "DATA: weather | X | 1 | 2 | none | tmax | 2027-01-05 | 2027-01-09 | day | none",
            "DATA: price | crypto | NOCOIN | 2027-01-05 | close | none", "DATA: price | fx | EUR/EUR | 2027-01-05 | close | none",
            "DATA: price | treasury | 9Y | 2027-01-05 | close | none", "DATA: price | stock | ../x | 2027-01-05 | close | none",
            "DATA: price | crypto | BTC | 2027-01-05 | average | none", "DATA: price | crypto | BTC | 2028-06-05 | close | none",
            "DATA: price | crypto | BTC | 2027-01-05 | close | 100k", "DATA: horoscope | x",
        ]
        for line in bad:
            self.assertEqual(md.parse_data_lines(line, TODAY), ([], 1), line)

    def test_a_third_line_is_ignored(self) -> None:
        text = "\n".join(f"DATA: price | crypto | {c} | 2027-01-05 | close | none" for c in ("BTC", "ETH", "SOL"))
        self.assertEqual([r.symbol for r in md.parse_data_lines(text, TODAY)[0]], ["BTC", "ETH"])

    def test_symbols(self) -> None:
        for asset, text, expected in (
            ("crypto", "BTC-USD", "BTC"), ("metal", "gold", "XAU"), ("metal", "XAU/USD", "XAU"), ("fx", "usdrub", "USD/RUB"),
            ("treasury", "10-year", "10Y"), ("treasury", "3M", "3M"), ("stock", "^GSPC", "GSPC"), ("stock", "BRK.B", "BRK.B"),
            ("stock", "S&P 500", "SP500"),
        ):
            self.assertEqual(pd.canonical_symbol(asset, text), expected)

    def test_the_other_query_lines_work_with_and_without_data(self) -> None:
        lines = "LATEST: a\nARCHIVE: b\nMARKET: c\nEXA_NEWS: d\nEXA_BACKGROUND: e\nKEYWORDS: f"
        without = main.parse_search_queries(lines, "q")
        self.assertEqual(without, main.SearchQueries("a", "b", "", "c", "d", "e", "f"))
        line = SNOW.format("2027-01-05")
        self.assertEqual(main.parse_search_queries(f"{lines}\n{line}", "q"), without._replace(data=(line,)))

    def test_the_prompt_asks_for_data_only_when_it_is_on(self) -> None:
        q = tp.question()
        off, on = (main.polypus._query_prompt(q, with_data=flag) for flag in (False, True))
        self.assertNotIn("DATA", off)
        self.assertIn("Answer with exactly these six lines", off)
        self.assertIn(md.PROMPT_LINES, on)
        self.assertTrue(on.rstrip().endswith("DATA: <weather, price or none>"))
        for word in (*md.VARIABLES, *md.STATISTICS, *md.PRICE_STATISTICS, *md.PRICE_CLASSES):
            self.assertIn(word, md.PROMPT_LINES)
        example = md.PROMPT_LINES.split("Example: ")[1]
        self.assertEqual(md.parse_data_lines(example, date(2026, 1, 30))[1], 0)


class ThresholdTest(unittest.TestCase):
    def test_at_least_gets_half_a_recording_unit(self) -> None:
        grid = wd.grid_of("snow_depth", us=True)
        one_inch = md.Threshold(">=", 1, "in")
        self.assertTrue(one_inch.met(grid.snap(25.0), 25.4, grid.half))  # NOAA stores 1 inch as 25 mm
        self.assertFalse(one_inch.met(0.0, 25.4, grid.half))
        self.assertFalse(md.Threshold(">", 1, "in").met(grid.snap(25.0), 25.4, grid.half))
        self.assertTrue(md.Threshold(">", 1, "in").met(grid.snap(51.0), 25.4, grid.half))

    def test_whole_degrees_fahrenheit(self) -> None:
        grid = wd.grid_of("tmax", us=True)
        for threshold, recorded_c, expected in ((90, 32.2, True), (90, 31.7, False), (90.5, 32.2, False), (90.5, 32.8, True)):
            limit = md.to_canonical(threshold, "°F")
            self.assertEqual(md.Threshold(">=", threshold, "°F").met(grid.snap(recorded_c), limit, grid.half), expected)

    def test_units(self) -> None:
        self.assertEqual(md.parse_unit("degrees Fahrenheit"), "°F")
        self.assertEqual(md.parse_unit("Inches of snow"), "in")
        self.assertIsNone(md.parse_unit("USD"))
        self.assertAlmostEqual(md.to_canonical(50, "°F"), 10)
        self.assertAlmostEqual(md.from_canonical(md.to_canonical(7, "mph"), "mph"), 7)


# ------------------------------------------------------------------ B. weather


class WeatherTest(unittest.TestCase):
    def test_history_alone_as_on_the_day_of_a_forecast(self) -> None:
        web = Web()
        result = web.research(SNOW.format("2026-12-25"), as_of=date(2026, 12, 22))
        table = result.sections[0][1]
        self.assertEqual((table.years, table.first_year, table.last_year), (35, 1991, 2025))
        self.assertAlmostEqual(table.combined_share(), 0.77, delta=0.005)  # the owner's own count: 77%
        self.assertEqual(table.forecast, [])
        self.assertLess(max(d for d, _ in table.last), date(2026, 12, 22))  # nothing from the forecast's day on
        self.assertNotIn("ensemble-api.open-meteo.com", [r.url.host for r in web.requests])
        self.assertIn("Combined share at or above 1 in: 77%", result.text)

    def test_forecast_and_history_are_mixed_by_days_ahead(self) -> None:
        result = Web().research(SNOW.format("2027-01-05"))
        table = result.sections[0][1]
        self.assertEqual(table.weight, 0.8)  # 4 days ahead
        self.assertEqual(len(table.forecast), 10)  # the fixture's members of both models
        one = md.Threshold(">=", 1, "in")
        history = wd.share([(v, 1 / len(table.history)) for v in table.history], one, table.tolerance)
        ahead = wd.share([(v, 0.1) for v in table.forecast], one, table.tolerance)
        self.assertAlmostEqual(table.combined_share(), 0.2 * history + 0.8 * ahead, places=9)
        for part in (md.BLOCK_PREFIX + " (computed by code on 2027-01-01 22:00 UTC)", "USW00014922", "Combined table: P5 ",
                     "P95", "12-27 4", "Unit: in."):
            self.assertIn(part, result.text)
        self.assertLessEqual(len(result.text), 1_200)

    def test_the_weights(self) -> None:
        expected = {-1: .9, 0: .9, 2: .9, 3: .8, 4: .8, 5: .65, 6: .65, 7: .5, 8: .5, 9: .35, 10: .35, 11: .2, 13: .2, 14: .1, 15: .1, 16: 0, 40: 0}
        self.assertEqual({d: wd.forecast_weight(d) for d in expected}, expected)

    def test_weighted_percentiles(self) -> None:
        pairs = wd.weighted([0.0] * 50, [10.0] * 10, 0.3)
        self.assertAlmostEqual(sum(w for _, w in pairs), 1)
        found = wd.percentiles(pairs)
        self.assertEqual((found[60], found[80]), (0, 10))
        self.assertAlmostEqual(wd.percentiles([(float(i), 0.01) for i in range(100)])[50], 49.5)

    def test_a_period_gives_one_value_a_year_and_keeps_the_measured_days(self) -> None:
        line = "DATA: weather | X | 10 | 20 | none | precipitation | 2027-01-01 | 2027-01-04 | sum | >= 20 mm"
        req = request(line, date(2027, 1, 3))
        series = {date(y, 1, d): 1.0 for y in range(1991, 2027) for d in range(1, 5)}
        rest = [date(2027, 1, 3), date(2027, 1, 4)]
        sample, years = wd.history_sample(series, req, rest, [10.0, 5.0], date(2027, 1, 3))
        self.assertEqual((sample, len(years)), ([17.0] * 36, 36))
        # a member that ends after one day takes the other one from a past year
        ahead = wd.forecast_sample([{rest[0]: 4.0}, {rest[0]: 4.0, rest[1]: 6.0}, {}], req, rest, [10.0, 5.0], years)
        self.assertEqual(ahead, [20.0, 25.0])

    def test_any_day_follows_the_direction(self) -> None:
        self.assertEqual(wd.statistic_of([1, 5, 3], "any_day", md.Threshold("<", 2, "°C")), 1)
        self.assertEqual(wd.statistic_of([1, 5, 3], "any_day", md.Threshold(">=", 2, "°C")), 5)

    def test_29_february(self) -> None:
        self.assertEqual(wd.in_year(date(2028, 2, 29), 1), date(2027, 2, 28))

    def test_stations_need_twenty_years_and_are_sorted_by_distance(self) -> None:
        found = wd.parse_stations(fixture("ncei_search.json"), "SNWD", 44.885, -93.231, TODAY)
        self.assertEqual([s.id for s in found], ["USW00014922", "USC00218450"])  # not Crystal (to 2004), not Eagan (from 2024)
        self.assertLess(found[0].km, 1)

    def test_archive_fallback_sends_one_request_a_year(self) -> None:
        def archive(req: httpx.Request) -> str:
            first, last = (date.fromisoformat(req.url.params[k]) for k in ("start_date", "end_date"))
            self.assertLess((last - first).days, 15)
            days = [first + timedelta(days=i) for i in range((last - first).days + 1)]
            return json.dumps({"utc_offset_seconds": 0, "daily": {"time": [d.isoformat() for d in days],
                                                                  "precipitation_sum": [float(d.year - 1990) for d in days]}})

        web = Web(**{"www.ncei.noaa.gov__access__services__search__v1__data": '{"results": []}',
                     "ensemble-api.open-meteo.com__v1__ensemble": 500, "archive-api.open-meteo.com__v1__archive": archive})
        widened = []
        fetcher = web.fetcher(widen=lambda: widened.append(1))
        req = request("DATA: weather | X | 10 | 20 | none | precipitation | 2027-01-05 | 2027-01-05 | day | none")  # step 38: no longer for tmax and tmin
        result = asyncio.run(md.MeasuredData(fetcher, lambda: NOW).research([req]))
        asked = [r for r in web.requests if r.url.host == "archive-api.open-meteo.com"]
        self.assertEqual((len(asked), widened), (37, [1]))  # 1991-2026 and the last days
        self.assertIn("Open-Meteo reanalysis archive", result.text)
        self.assertEqual(result.sections[0][1].years, 36)

    def test_without_history_the_forecast_stands_alone_only_near_the_date(self) -> None:
        web = Web(**{"www.ncei.noaa.gov__access__services__search__v1__data": 500, "archive-api.open-meteo.com__v1__archive": 429})
        near = web.research(SNOW.format("2027-01-05"))  # 4 days ahead
        self.assertIn("History: not available; the forecast alone.", near.text)
        self.assertEqual(web.research(SNOW.format("2027-01-07")).failed, {"weather": 1})

    def test_the_archive_reads_every_unit(self) -> None:
        members, offset = wd.parse_meteo(fixture("archive_daily.json"), "snowfall", us=False)
        self.assertEqual(offset, -21600)
        self.assertAlmostEqual(members[0][date(2020, 12, 23)], 138.6)  # 13.86 cm
        gust, _ = wd.parse_meteo(fixture("archive_daily.json"), "wind_gust", us=False)
        self.assertAlmostEqual(gust[0][date(2020, 12, 23)], 80.3 / 3.6)

    def test_an_icao_code_far_from_the_coordinates_is_no_data(self) -> None:
        result = Web().research(SNOW.format("2027-01-05").replace("44.885", "24.885"))
        self.assertEqual((result.text, result.failed), ("", {"weather": 1}))

    def test_only_coordinates_dates_and_variables_leave(self) -> None:
        web = Web()
        web.research(SNOW.format("2027-01-05").replace("Minneapolis airport", "Sekrit Place"))
        self.assertTrue(web.requests)
        for req in web.requests:
            self.assertNotIn("sekrit", str(req.url).lower())
            self.assertNotIn("inch", str(req.url).lower())


# ------------------------------------------------------------------ C. prices


class PriceTest(unittest.TestCase):
    def test_crypto_and_a_pair(self) -> None:
        result = Web().research("DATA: price | crypto | BTC | 2027-01-11 | close | >= 50000\nDATA: price | crypto | ETH/BTC | 2027-01-11 | close | none")
        btc, pair = (table for _, table in result.sections)
        self.assertEqual(btc.steps, 10)  # calendar days
        self.assertAlmostEqual(btc.combined_share(), 0.5, delta=0.03)
        self.assertAlmostEqual(pair.series[-1][1], 0.04)
        self.assertIn("Last value 50,000 (2027-01-01 22:00 UTC, live)", result.text)
        self.assertLessEqual(len(result.text), md.MAX_BLOCK_CHARS)
        self.assertEqual(result.found, {"price": 2})

    def test_same_seed_same_numbers_and_the_width_of_the_moves(self) -> None:
        returns = np.random.default_rng(3).normal(0.01, 0.02, 250)
        a, b = (pd.simulate(100, returns, 10, "close", False) for _ in range(2))
        self.assertTrue((a == b).all())
        self.assertAlmostEqual(float(np.median(a)), 100, delta=1)  # the mean is removed: no trend
        expected = 0.02 * 10**0.5 * pd.volatility_scale(returns)
        self.assertAlmostEqual(float(np.std(np.log(a))), expected, delta=0.005)

    def test_the_volatility_scale_and_its_limits(self) -> None:
        quiet = np.tile([0.01, -0.01], 125)
        self.assertAlmostEqual(pd.volatility_scale(quiet), 1)
        wild = quiet.copy()
        wild[-30:] *= 50
        self.assertEqual(pd.volatility_scale(wild), 1.6)
        calm = quiet.copy()
        calm[-30:] = 0
        self.assertAlmostEqual(pd.volatility_scale(calm), 0.5**0.5)

    def test_highest_and_lowest(self) -> None:
        returns = np.random.default_rng(3).normal(0, 0.02, 250)
        self.assertGreaterEqual(pd.simulate(100, returns, 10, "highest", False).min(), 100)
        self.assertLessEqual(pd.simulate(100, returns, 10, "lowest", False).max(), 100)
        text = Web().research("DATA: price | crypto | BTC | 2027-01-11 | highest | > 55000").text
        self.assertIn("highest by 2027-01-11", text)
        self.assertIn("intraday extremes go a little further", text)

    def test_frankfurter_without_weekends(self) -> None:
        euro = pd.parse_frankfurter(fixture("frankfurter.json"), "EUR")
        self.assertTrue(all(d.weekday() < 5 for d, _ in euro))
        self.assertEqual(euro[-1], (date(2027, 1, 1), 0.94311))

    def test_gold_and_pairs_are_the_right_way_round(self) -> None:
        days = [date(2026, 1, 5) + timedelta(days=i) for i in range(300)]
        rows = [{"date": d.isoformat(), "base": "USD", "quote": q, "rate": rate} for d in days
                for q, rate in (("XAU", 0.00025 + (d.day % 3) * 1e-7), ("EUR", 0.8 + (d.day % 5) / 1000), ("JPY", 160 + d.day % 4))]
        web = Web(**{"api.frankfurter.dev__v2__rates": json.dumps(rows)})
        for line, expected in (("metal | gold", 4000), ("fx | EUR/USD", 1.25), ("fx | USD/JPY", 160), ("fx | EUR/JPY", 200)):
            table = web.research(f"DATA: price | {line} | 2027-01-15 | close | none").sections[0][1]
            self.assertAlmostEqual(table.series[-1][1] / expected, 1, delta=0.03)

    def test_treasury_survives_a_missing_file_for_the_new_year(self) -> None:
        web = Web(**{"home.treasury.gov": lambda req: fixture("treasury.csv") if "/2026/" in req.url.path else 404})
        table = web.research("DATA: price | treasury | 10Y | 2027-01-15 | close | > 5.25").sections[0][1]
        self.assertEqual(table.series[-1], (date(2026, 12, 31), 5.21))
        self.assertEqual(table.steps, 10)  # weekdays without 1 January
        self.assertTrue(0.2 < table.combined_share() < 0.6)
        self.assertEqual(str(web.requests[0].url).count("field_tdr_date_value=2026&page&_format=csv"), 1)

    def test_as_of_hides_later_prices(self) -> None:
        table = Web().research("DATA: price | crypto | BTC | 2026-12-20 | close | none", as_of=date(2026, 12, 10)).sections[0][1]
        self.assertEqual(table.series[-1][0], date(2026, 12, 9))
        self.assertEqual(table.steps, 11)

    def test_stocks_only_with_a_key_which_is_never_logged(self) -> None:
        line = "DATA: price | stock | SPX | 2027-01-15 | close | >= 7000"
        web = Web()
        with mock.patch.dict(os.environ, {"ALPHAVANTAGE_API_KEY": ""}):
            self.assertEqual(web.research(line).failed, {"price": 1})
        self.assertEqual(web.requests, [])
        days = {(date(2026, 12, 31) - timedelta(days=i)).isoformat(): {"4. close": str(600 + i % 7)} for i in range(100)}
        web = Web(**{"www.alphavantage.co": json.dumps({"Time Series (Daily)": days})})
        with mock.patch.dict(os.environ, {"ALPHAVANTAGE_API_KEY": "sekrit-key"}):
            text = web.research(line).text
            self.assertIn("SPY is an ETF standing in for it: apply only these percentage moves", text)
            self.assertIn("No share for the threshold", text)
            self.assertRegex(text, r"P5 -\d+\.\d%")
            limited = Web(**{"www.alphavantage.co": '{"Information": "your key sekrit-key is limited"}'})
            with self.assertLogs("measured_data", logging.WARNING) as logs:
                self.assertEqual(limited.research(line).text, "")
        self.assertNotIn("sekrit-key", "".join(logs.output) + text)


# ------------------------------------------------------------------ D. requests, caps, failures


class FetcherTest(unittest.TestCase):
    def get(self, fetcher: md.DataFetcher, url: str = "https://api.frankfurter.dev/v2/rates") -> str:
        return asyncio.run(fetcher.get(url))

    def test_fixed_hosts_only(self) -> None:
        for url in ("https://example.com/x", "http://api.frankfurter.dev/v2/rates", "https://query1.finance.yahoo.com/x",
                    "https://stooq.com/q", "https://fred.stlouisfed.org/x"):
            web = Web()
            with self.assertRaises(md.DataError):
                self.get(web.fetcher(), url)
            self.assertEqual(web.requests, [])

    def test_a_host_is_off_after_429(self) -> None:
        web = Web(**{"api.frankfurter.dev__v2__rates": 429})
        fetcher = web.fetcher()
        for _ in range(3):
            with self.assertRaises(md.DataError):
                self.get(fetcher)
        self.assertEqual(len(web.requests), 1)
        self.assertEqual(fetcher.off, {"api.frankfurter.dev": "HTTP 429"})

    def test_one_retry_after_a_timeout_each_charged(self) -> None:
        charged: list[str] = []
        answers = mock.Mock(side_effect=[httpx.ReadTimeout("slow"), httpx.Response(200, text="ok")])
        fetcher = md.DataFetcher(lambda url: charged.append(url) or True, transport=httpx.MockTransport(answers))
        self.assertEqual(self.get(fetcher), "ok")
        self.assertEqual(len(charged), 2)
        always = md.DataFetcher(lambda url: True, transport=httpx.MockTransport(mock.Mock(side_effect=httpx.ReadTimeout("slow"))))
        with self.assertRaises(md.DataError):
            self.get(always)

    def test_the_question_has_45_seconds(self) -> None:
        clock = iter([0.0, 0.0, 44.5]).__next__
        fetcher = md.DataFetcher(lambda url: True, transport=httpx.MockTransport(lambda r: httpx.Response(200)), clock=clock)
        with self.assertRaisesRegex(md.DataError, "no time left"):
            fetcher.start_question()
            self.get(fetcher)

    def test_guards_count_every_request(self) -> None:
        url = "https://api.frankfurter.dev/v2/rates"
        self.assertFalse(RunGuards(0, 0).try_charge_data_request(url))  # off by default
        guards = RunGuards(0, 0, max_data_requests=300)
        self.assertFalse(guards.try_charge_data_request("https://example.com/"))
        self.assertEqual(sum(guards.try_charge_data_request(url) for _ in range(50)), 20)  # step 38: was 10
        guards.start_data_question()
        guards.widen_data_question()
        self.assertEqual(sum(guards.try_charge_data_request(url) for _ in range(50)), 45)
        for _ in range(10):
            guards.start_data_question()
            guards.widen_data_question()
            for _ in range(50):
                guards.try_charge_data_request(url)
        self.assertEqual(guards.data_requests, 300)

    def test_an_uncharged_request_is_refused(self) -> None:
        tp.patch_send(self)
        guards = RunGuards(0, 0, max_data_requests=5).install()
        url = "https://api.frankfurter.dev/v2/rates"

        async def send():
            async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200))) as client:
                await client.get(url)

        with self.assertRaises(bot_helpers.DataRequestRefused):
            asyncio.run(send())
        self.assertTrue(guards.try_charge_data_request(url))
        asyncio.run(send())

    def test_alpha_vantage_has_a_daily_cap_in_the_ledger(self) -> None:
        self.assertEqual(md.ALPHAVANTAGE_PER_DAY, {"workflow": 18, "cup": 4})
        guards = RunGuards(0, 0, max_data_requests=300, max_alphavantage_per_day=4)
        sent = 0
        for _ in range(3):
            guards.start_data_question()
            sent += sum(guards.try_charge_data_request("https://www.alphavantage.co/query") for _ in range(3))
        self.assertEqual((sent, guards.providers.ledger.named_day_count("alphavantage")), (4, 4))


# ------------------------------------------------------------------ D. in the bot

BLOCK = "Measured data (computed by code on 2027-01-01 22:00 UTC)\nWeather: snow depth, a table.\nCombined share at or above 1 in: 77%."


class InTheBotTest(unittest.TestCase):
    def setUp(self) -> None:
        tp.patch_send(self)
        self.guards = tp.make_guards()
        self.guards.max_data_requests = 300
        self.bot = tp.make_bot(self.guards)
        self.seen: dict[str, str] = {}

    def record(self, text: str = BLOCK) -> main.ResearchRecord:
        return main.ResearchRecord(measured=md.DataResult(text=text, found={"weather": 1}))

    def forecast(self, research: str = "raw research"):
        async def fake_prediction(question_, research_):
            self.seen[main._current_forecaster.get().model.removeprefix("openrouter/")] = research_
            return main.ReasonedPrediction(prediction_value=0.4, reasoning="because")

        async def run_research(question_):
            self.bot._research_records[question_.page_url] = self.record()
            return research

        digest = mock.AsyncMock(side_effect=lambda q, r: r)
        summary = mock.AsyncMock(return_value="a summary")
        with mock.patch.object(self.bot, "_make_prediction", side_effect=fake_prediction), \
                mock.patch.object(self.bot, "run_research", side_effect=run_research), \
                mock.patch.object(self.bot, "_digest_research", digest), \
                mock.patch.object(self.bot, "summarize_research", summary), \
                mock.patch.object(tp.BinaryReport, "publish_report_to_metaculus", mock.AsyncMock()):
            report = asyncio.run(self.bot.forecast_questions([tp.question()], return_exceptions=True))[0]
        self.assertIsInstance(report, tp.BinaryReport)
        for call in (digest, summary):  # neither may rewrite the block: they never see it
            self.assertNotIn(md.BLOCK_PREFIX, str(call.await_args))
        return report

    def test_every_model_and_the_comment_get_the_block_word_for_word(self) -> None:
        report = self.forecast("word " * 3000)
        self.assertEqual(set(self.seen), set(tp.ALL_MODELS))
        for model, research in self.seen.items():
            self.assertTrue(research.startswith(BLOCK + "\n\n"), model)
        compact = self.seen[tp.GROQ_QWEN]
        self.assertLessEqual(len(compact), main.MAX_COMPACT_BRIEF_CHARS + len(main.COMPACT_BRIEF_NOTE) + 20)
        self.assertIn(main.COMPACT_BRIEF_CUT, compact)
        self.assertIn(BLOCK, report.explanation)
        self.assertIn("- Measured data, computed by code from official records (weather 1)", report.explanation)

    def test_the_block_alone_counts_as_research(self) -> None:
        note = f"{main.RESEARCH_SKIPPED_PREFIX}: nothing found. This forecast was made without news research."
        self.forecast(note)
        for research in self.seen.values():
            self.assertTrue(research.startswith(BLOCK))

    def test_groqs_fitted_brief_cuts_the_synthesis_never_the_block(self) -> None:
        q = tp.question()
        block = BLOCK + "\n" + "x" * 900
        self.bot._research_records[q.page_url] = self.record(block)
        for question_chars, left in ((6_000, True), (11_000, False)):
            async def chars(question_, research_):
                return question_chars + len(research_)

            with mock.patch.object(self.bot, "_prompt_chars", side_effect=chars):
                brief = asyncio.run(self.bot._fitted_compact_brief(q, self.bot._compact_brief(q, "word " * 3000, "s")))
            limit = 3 * main.providers.MODELS[tp.GROQ_QWEN].max_input_tokens
            if question_chars + len(block) + 200 < limit:
                self.assertTrue(brief.startswith(block + "\n\n"))
                self.assertLess(question_chars + len(brief), limit)
            else:
                self.assertEqual(brief is not None, left and question_chars < limit)

    def test_the_critic_gets_the_block_and_the_guidance(self) -> None:
        prompt = self.bot._critic_prompt(tp.question(), self.bot._with_measured_data(tp.question(), "x"), [])
        sentence = ("If the research starts with Measured data, code computed it from official records. For a weather or "
                    "market-price question start from its combined share or table. Move away from it only for a specific dated "
                    "reason you can name, such as a newer observation, an official forecast or a scheduled announcement. "
                    "Without such a reason keep your probability within 10 points of it, and your Percentile 10 and 90 close "
                    "to its P10 and P90.")
        self.assertIn(sentence, self.bot._public_forecast_guidance())
        self.assertIn(sentence, prompt)

    def news(self, answer: str, web: Web):
        """_run_news_research with the query writer's answer and no news source."""
        self.bot.measured = md.MeasuredData(
            md.DataFetcher(self.guards.try_charge_data_request, self.guards.widen_data_question,
                           transport=httpx.MockTransport(web.handle)), lambda: NOW)
        self.guards.max_news_requests = 0
        self.guards.max_market_requests = 0
        llm = mock.AsyncMock(return_value=answer)
        q = tp.question()
        with mock.patch.object(main.FallbackLlm, "invoke", llm), mock.patch.object(main.GeneralLlm, "invoke", llm), \
                mock.patch.dict(os.environ, {"TAVILY_API_KEY": "", "EXA_API_KEY": "", "ASKNEWS_API_KEY": ""}):
            research = asyncio.run(self.bot._run_news_research(q))
        self.assertLessEqual(llm.await_count, 1)  # still one call
        return research, self.bot._research_records[q.page_url], self.bot.data_counts.get(q.page_url), llm

    def test_the_data_is_fetched_from_the_writers_line(self) -> None:
        day = (datetime.now(timezone.utc).date() + timedelta(days=5)).isoformat()
        web = Web()
        _, record, counts, _ = self.news(f"LATEST: a\nARCHIVE: b\nDATA: price | crypto | BTC | {day} | close | none", web)
        self.assertEqual((counts.found, counts.failed, counts.invalid), ({"price": 1}, {}, 0))
        self.assertTrue(record.measured.text.startswith(md.BLOCK_PREFIX))
        self.assertEqual(self.guards.data_requests, len(web.requests))

    def test_invalid_lines_and_failures_only_leave_it_out(self) -> None:
        day = (datetime.now(timezone.utc).date() + timedelta(days=5)).isoformat()
        research, record, counts, _ = self.news(
            f"LATEST: a\nARCHIVE: b\nDATA: price | crypto | SOL | {day} | close | none\nDATA: weather | nonsense", Web())
        self.assertEqual((record.measured.text, counts.failed, counts.invalid), ("", {"price": 1}, 1))
        self.assertTrue(research.startswith(main.RESEARCH_SKIPPED_PREFIX))
        with mock.patch.object(md, "parse_data_lines", side_effect=RuntimeError("bug")):
            _, _, counts, _ = self.news("LATEST: a\nARCHIVE: b", Web())
        self.assertEqual(counts.failed, {"error": 1})

    def test_the_variable_switches_it_off(self) -> None:
        for value, on in (("false", False), (" FALSE ", False), ("", True), ("true", True)):
            with mock.patch.dict(os.environ, {"MEASURED_DATA": value}):
                self.assertEqual(self.bot._measured_data_on(), on, value)
        with mock.patch.dict(os.environ, {"MEASURED_DATA": "false"}):
            web = Web()
            _, record, counts, llm = self.news("LATEST: a\nARCHIVE: b\nDATA: price | crypto | BTC | 2027-01-05 | close | none", web)
            self.assertIsNone(counts)
            self.assertEqual(web.requests, [])
        self.guards.max_data_requests = 0
        self.assertFalse(self.bot._measured_data_on())


class SafeLogTest(unittest.TestCase):
    def test_the_safe_log_takes_only_kinds_and_counts(self) -> None:
        result = Web().research(SNOW.format("2027-01-05"))
        line = minibench.safe_line("question-done", data=result.found, data_failed=result.failed, data_invalid=result.invalid)
        self.assertEqual(line, "question-done data=weather:1 data_failed=- data_invalid=0")
        source = (REPO_ROOT / "main.py").read_text()
        self.assertIn("data=data.found, data_failed=data.failed, data_invalid=data.invalid", source)


class DataCheckTest(unittest.TestCase):
    def test_it_prints_names_results_and_seconds_only(self) -> None:
        days = [date(2026, 1, 5) + timedelta(days=i) for i in range(360)]
        rates = json.dumps([{"date": d.isoformat(), "quote": "EUR", "rate": 0.9 + d.day / 1000} for d in days])
        web = Web(**{"home.treasury.gov": 500, "api.frankfurter.dev__v2__rates": rates})
        lines: list[str] = []
        self.assertFalse(asyncio.run(md.check_sources(lines.append, httpx.MockTransport(web.handle), lambda: datetime(2026, 12, 26, tzinfo=timezone.utc))))
        self.assertEqual([line.split()[1] for line in lines], ["snow_depth=ok", "bitcoin=ok", "euro=ok", "treasury=failed"])
        for line in lines:
            self.assertRegex(line, r"^data-check \w+=(ok|failed) seconds=[\d.]+ hosts=([a-z.-]+:[\d.]+,?)+$")

    def test_the_workflow_input_forecasts_nothing(self) -> None:
        flow = yaml.safe_load((WORKFLOWS / "run_bot_on_minibench.yaml").read_text())
        steps = flow["jobs"]["minibench_job"]["steps"]
        check = next(s for s in steps if s.get("id") == "check")
        self.assertEqual(check["if"], "${{ !inputs.data_check && !inputs.source_check }}")  # step 38
        run = [s for s in steps if "inputs.data_check" in str(s.get("if", "")) and s is not check]
        self.assertEqual([s.get("name") for s in run], [None, "Install uv", "Install dependencies", "Data check"])
        self.assertEqual(run[-1]["run"], "uv run python measured_data.py --check")
        self.assertNotIn("env", run[-1])
        forecast = next(s for s in steps if s.get("name") == "Run MiniBench")
        self.assertEqual(forecast["if"], "steps.check.outputs.run == 'true' && !inputs.check_only")

    def test_every_forecasting_workflow_has_the_switch(self) -> None:
        for name in ("run_bot_on_minibench", "run_bot_on_metaculus_cup", "run_bot_on_tournament"):
            text = (WORKFLOWS / f"{name}.yaml").read_text()
            self.assertIn("MEASURED_DATA: ${{ vars.MEASURED_DATA }}", text)
            cap = int(re.search(r'MAX_DATA_REQUESTS_PER_RUN: "(\d+)"', text).group(1))
            self.assertTrue(0 < cap <= 300)


# ------------------------------------------------------------------ F


class AskNewsCreditTest(unittest.TestCase):
    def test_the_numbers(self) -> None:
        a = asknews_budget
        self.assertEqual((a.STOP_CALLS_PER_SEASON, a.STOP_CALLS_PER_MONTH), (560, 200))
        self.assertEqual(a.PER_QUESTION, {"tournament": 1, "minibench": 1, "cup": 0})
        self.assertLess(a.STOP_CALLS_PER_SEASON, a.CREDIT_CALLS)
        self.assertIn("DOES NOT RENEW", a.__doc__)

    def test_an_archive_search_is_refused(self) -> None:
        guards = RunGuards(0, 0, max_asknews_calls=16, max_asknews_calls_per_question=main.MAX_ASKNEWS_CALLS_PER_QUESTION)
        url = httpx.URL("https://api.asknews.app/v1/news/search", params={"strategy": "news knowledge"})
        with self.assertRaises(bot_helpers.AskNewsBudgetExceeded):
            guards._charge_asknews(url)
        self.assertNotIn('strategy="news knowledge"', (REPO_ROOT / "main.py").read_text())


class GridLineTest(unittest.TestCase):
    """Metaculus counts a value exactly on a grid line in the bin below the line."""

    def test_a_floor_on_a_grid_line_starts_in_the_bin_below(self) -> None:
        q, sq = s36.question(), StatusQuo(50, 0.15)  # grid line 100 of 200
        cdf = s36.raw(status_quo_distribution(s36.levels(50, 55, 60, 65, 70, 75), q, sq))
        self.assertAlmostEqual(cdf[99], 0.10, delta=1e-3)
        self.assertAlmostEqual(cdf[100] - cdf[99], 0.9 * 0.15, delta=3e-3)
        inside = s36.raw(status_quo_distribution(s36.levels(49.8, 55, 60, 65, 70, 75), q, StatusQuo(49.8, 0.15)))
        self.assertAlmostEqual(inside[100] - inside[99], cdf[100] - cdf[99], delta=1e-3)  # the same bin

    def test_a_ceiling_on_a_grid_line_stays_in_the_bin_below(self) -> None:
        cdf = s36.raw(status_quo_distribution(s36.levels(25, 30, 35, 40, 45, 50), s36.question(), StatusQuo(50, 0.15)))
        self.assertAlmostEqual(cdf[100] - cdf[99], 0.9 * 0.15, delta=3e-3)
        self.assertAlmostEqual(1 - cdf[100], 0.10, delta=1e-3)

    def test_a_floor_at_the_lower_bound_and_the_comments_share(self) -> None:
        q = s36.question(open_lower=False)
        zero = status_quo_distribution(s36.levels(0, 5, 10, 20, 30, 40), q, StatusQuo(0, 0.15))
        self.assertAlmostEqual(s36.raw(zero)[1], 0.15, delta=3e-3)
        sq = StatusQuo(50, 0.15)
        at, below = status_quo_share(status_quo_distribution(s36.levels(50, 55, 60, 65, 70, 75), s36.question(), sq), sq, "floor")
        self.assertAlmostEqual(at, 0.135, delta=0.01)
        self.assertAlmostEqual(below, 0.11, delta=0.01)


if __name__ == "__main__":
    unittest.main()
