"""
Step 37: market prices for the measured-data block (measured_data.py).

Sources: crypto from Coinbase's public candles (a pair of two coins is the ratio of their USD series); currencies,
gold and silver from frankfurter.dev; US Treasury par yields from home.treasury.gov; US stocks and ETFs from Alpha
Vantage, only when ALPHAVANTAGE_API_KEY is set. A stock index or oil is read from its US ETF, and only the ETF's
percentage moves are given, because its level is not the index's. Not used: Yahoo (unofficial endpoint), Stooq (bot
check), FRED (its terms forbid storing content).

Method: daily log returns (plain changes for yields) of the last 250 observations, mean removed; 10,000 bootstrap
paths to the target date with a fixed seed, scaled by how the last 30 days' volatility compares with the 250 days'.
"""
from __future__ import annotations

import asyncio
import csv
import io
import json
import math
import os
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

import numpy as np

from measured_data import LEVELS, DataError, DataFetcher, PriceRequest, fmt_percentiles

COINBASE = "https://api.exchange.coinbase.com/products/{}-USD/candles"
FRANKFURTER = "https://api.frankfurter.dev/v2/rates"
TREASURY = ("https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rates.csv/{0}/all"
            "?type=daily_treasury_yield_curve&field_tdr_date_value={0}&page&_format=csv")
ALPHAVANTAGE = "https://www.alphavantage.co/query"

OBSERVATIONS = 250
RECENT = 30
MIN_RETURNS = 60
PATHS = 10_000
SEED = 37
SCALE_RANGE = (0.6, 1.6)

COINS = ("BTC", "ETH", "SOL", "XRP", "DOGE", "ADA", "LTC", "BCH", "AVAX", "LINK", "DOT", "XLM", "UNI", "SHIB", "BNB",
         "HYPE", "SUI", "ZEC")
METALS = {"XAU": "gold", "XAG": "silver"}
CURRENCIES = ("USD", "EUR", "GBP", "JPY", "CHF", "CAD", "AUD", "NZD", "CNY", "HKD", "SGD", "INR", "KRW", "TWD", "IDR", "MYR",
              "THB", "PHP", "VND", "PKR", "BDT", "LKR", "ILS", "TRY", "RUB", "UAH", "PLN", "CZK", "HUF", "RON", "BGN", "SEK",
              "NOK", "DKK", "ISK", "ZAR", "NGN", "EGP", "KES", "GHS", "MAD", "BRL", "MXN", "ARS", "CLP", "COP", "PEN", "SAR",
              "AED", "KZT", "GEL", "IRR")
TENORS = {"1M": "1 Mo", "2M": "2 Mo", "3M": "3 Mo", "4M": "4 Mo", "6M": "6 Mo", "1Y": "1 Yr", "2Y": "2 Yr", "3Y": "3 Yr",
          "5Y": "5 Yr", "7Y": "7 Yr", "10Y": "10 Yr", "20Y": "20 Yr", "30Y": "30 Yr"}
# Index or commodity -> the US ETF whose percentage moves stand in for it.
PROXIES = {"SPX": "SPY", "SP500": "SPY", "GSPC": "SPY", "NDX": "QQQ", "NASDAQ100": "QQQ", "IXIC": "QQQ", "COMP": "QQQ",
           "DJI": "DIA", "DJIA": "DIA", "RUT": "IWM", "BRENT": "BNO", "WTI": "USO", "OIL": "USO"}
# An ETF named by itself whose level is never the one in the news.
OIL_ETFS = ("BNO", "USO")


def canonical_symbol(asset: str, text: str) -> str:
    """The symbol as this module uses it; ValueError unless it is on the fixed lists (a stock: a plain US ticker)."""
    symbol = text.strip().upper().replace("&", "").lstrip("^$")
    parts = [p for p in re.split(r"[/\- ]+", symbol) if p]
    if asset == "crypto":
        if len(parts) == 2 and parts[1] in ("USD", "USDT", "USDC"):
            parts = parts[:1]
        if not 1 <= len(parts) <= 2 or len(set(parts)) != len(parts) or any(p not in COINS for p in parts):
            raise ValueError("coin")
        return "/".join(parts)
    if asset == "metal":
        names = {"GOLD": "XAU", "SILVER": "XAG"}
        metal = names.get(parts[0], parts[0]) if parts else ""
        if metal.endswith("USD") and len(metal) == 6:
            metal = metal[:3]
        if metal not in METALS or (len(parts) == 2 and parts[1] != "USD") or len(parts) > 2:
            raise ValueError("metal")
        return metal
    if asset == "fx":
        if len(parts) == 1 and len(parts[0]) == 6:
            parts = [parts[0][:3], parts[0][3:]]
        if len(parts) != 2 or parts[0] == parts[1] or any(p not in CURRENCIES for p in parts):
            raise ValueError("currency pair")
        return "/".join(parts)
    if asset == "treasury":
        match = re.fullmatch(r"(?:US|UST|DGS)?(\d{1,2})(?:[- ]?)(Y|YR|YEAR|M|MO|MONTH)?", symbol.replace(" ", ""))
        tenor = f"{int(match.group(1))}{(match.group(2) or 'Y')[0]}" if match else ""
        if tenor not in TENORS:
            raise ValueError("tenor")
        return tenor
    compact = "".join(parts)
    if compact in PROXIES:
        return compact
    if not re.fullmatch(r"[A-Z]{1,5}(\.[AB])?", symbol):
        raise ValueError("ticker")
    return symbol


Series = list[tuple[date, float]]


# ---------------------------------------------------------------- parsers


def parse_coinbase(body: str) -> Series:
    try:
        rows = sorted((int(r[0]), float(r[4])) for r in json.loads(body))
    except (ValueError, TypeError, IndexError, KeyError):
        raise DataError("api.exchange.coinbase.com: unexpected answer") from None
    return [(datetime.fromtimestamp(t, tz=timezone.utc).date(), close) for t, close in rows if close > 0]


def parse_frankfurter(body: str, quote: str) -> Series:
    """Units of `quote` for one USD, weekends (repeated values) left out."""
    try:
        rows = {date.fromisoformat(r["date"]): float(r["rate"]) for r in json.loads(body) if r["quote"] == quote}
    except (ValueError, TypeError, KeyError):
        raise DataError("api.frankfurter.dev: unexpected answer") from None
    return [(d, rate) for d, rate in sorted(rows.items()) if d.weekday() < 5 and rate > 0]


def parse_treasury(body: str, tenor: str) -> Series:
    series = []
    try:
        for row in csv.DictReader(io.StringIO(body)):
            value = (row.get(TENORS[tenor]) or "").strip()
            if value:
                series.append((datetime.strptime(row["Date"], "%m/%d/%Y").date(), float(value)))
    except (KeyError, ValueError, TypeError):
        raise DataError("home.treasury.gov: unexpected answer") from None
    return sorted(series)


def parse_alphavantage(body: str) -> Series:
    try:
        days = json.loads(body)["Time Series (Daily)"]
        return sorted((date.fromisoformat(d), float(v["4. close"])) for d, v in days.items())
    except (ValueError, KeyError, TypeError, AttributeError):
        raise DataError("www.alphavantage.co: no prices in the answer") from None  # its message may repeat the key


# ---------------------------------------------------------------- the bootstrap


def returns_of(values: np.ndarray, plain: bool) -> np.ndarray:
    changes = np.diff(values) if plain else np.diff(np.log(values))
    return changes[-OBSERVATIONS:]


def volatility_scale(returns: np.ndarray) -> float:
    """sqrt(half of the recent variance ratio and half of 1), kept inside SCALE_RANGE."""
    whole = float(np.std(returns))
    if whole <= 0:
        return 1.0
    ratio = float(np.std(returns[-RECENT:])) / whole
    return min(SCALE_RANGE[1], max(SCALE_RANGE[0], math.sqrt(0.5 * ratio**2 + 0.5)))


def simulate(last: float, returns: np.ndarray, steps: int, statistic: str, plain: bool) -> np.ndarray:
    """PATHS outcomes: the last day's value, or the highest / lowest daily value from the last observation on."""
    rng = np.random.default_rng(SEED)
    centred = (returns - returns.mean()) * volatility_scale(returns)
    total = np.zeros(PATHS)
    extreme = np.zeros(PATHS)
    for _ in range(steps):
        total += centred[rng.integers(0, len(centred), PATHS)]
        if statistic == "highest":
            np.maximum(extreme, total, out=extreme)
        elif statistic == "lowest":
            np.minimum(extreme, total, out=extreme)
    change = total if statistic == "close" else extreme
    return last + change if plain else last * np.exp(change)


def steps_to(last: date, target: date, every_day: bool) -> int:
    """Observations from the last one to the target: calendar days, or weekdays without 1 January and 25 December."""
    days = [last + timedelta(days=i) for i in range(1, (target - last).days + 1)]
    if every_day:
        return len(days)
    return sum(d.weekday() < 5 and (d.month, d.day) not in ((1, 1), (12, 25)) for d in days)


# ---------------------------------------------------------------- the result


@dataclass
class PriceTable:
    request: PriceRequest
    name: str
    source: str
    series: Series
    last_time: str
    steps: int
    outcomes: np.ndarray  # levels; for a proxy, percentage moves from the last value
    proxy: str = ""

    def percentiles(self) -> dict[int, float]:
        return {level: float(np.percentile(self.outcomes, level)) for level in LEVELS}

    def combined_share(self) -> float | None:
        threshold = self.request.threshold
        if threshold is None or self.proxy:
            return None
        return float(np.mean([threshold.met(v, threshold.value) for v in self.outcomes]))

    def _show(self, value: float) -> str:
        if self.proxy:
            return f"{value:+.1f}%"
        if self.request.asset == "treasury":
            return f"{value:.2f}"
        size = abs(value)
        return f"{value:,.0f}" if size >= 10_000 else f"{value:,.2f}" if size >= 10 else f"{value:.4g}"

    def text(self, short: bool = False) -> str:
        r = self.request
        unit = {"treasury": "percent", "metal": "USD per troy ounce"}.get(r.asset, "")
        if r.asset == "crypto":
            unit = "USD" if "/" not in r.symbol else ""
        lines = [f"Price: {self.name}{f' ({unit})' if unit else ''}, {r.statistic} by {r.day}." if r.statistic != "close"
                 else f"Price: {self.name}{f' ({unit})' if unit else ''}, value on {r.day}."]
        level = (lambda v: f"{v:,.2f}") if self.proxy else self._show
        recent = ", ".join(f"{d:%m-%d} {level(v)}" for d, v in self.series[-4 if short else -6:-1])
        lines.append(f"Source: {self.source}, {self.series[0][0]} to {self.series[-1][0]}, {len(self.series)} daily values. "
                     f"Last value {level(self.series[-1][1])} ({self.last_time}); before it {recent}.")
        if self.proxy:
            lines.append(f"{self.proxy} is an ETF standing in for it: apply only these percentage moves to the level in the news.")
        if self.steps == 0:
            lines.append("The target date is already in the data.")
        else:
            lines.append(f"Method: {PATHS:,} random paths of {self.steps} steps drawn from the last "
                         f"{min(OBSERVATIONS, len(self.series) - 1)} daily moves, no trend, scaled by recent volatility.")
        if r.threshold is not None:
            found = self.combined_share()
            lines.append(f"Share {r.threshold.words()}: {found:.0%}." if found is not None
                         else "No share for the threshold: the ETF's level is not the index's.")
        lines.append(f"Table: {fmt_percentiles(self.percentiles(), self._show)}.")
        if r.statistic != "close":
            lines.append("Extremes of daily closes from the last value on: intraday extremes go a little further.")
        return "\n".join(lines)


# ---------------------------------------------------------------- the sources


async def _usd_rates(fetcher: DataFetcher, codes: list[str], today: date) -> dict[str, Series]:
    quotes = [c for c in codes if c != "USD"]
    body = await fetcher.get(FRANKFURTER, {"base": "USD", "quotes": ",".join(quotes),
                                           "from": (today - timedelta(days=380)).isoformat()})
    return {code: parse_frankfurter(body, code) for code in quotes}


def ratio(top: Series, bottom: Series) -> Series:
    """top / bottom on the days both have."""
    below = dict(bottom)
    return [(d, v / below[d]) for d, v in top if d in below]


async def _load(request: PriceRequest, fetcher: DataFetcher, today: date) -> tuple[str, str, Series, str]:
    """(name, source, series, proxy ticker)."""
    if request.asset == "crypto":
        coins = request.symbol.split("/")
        bodies = await asyncio.gather(*(fetcher.get(COINBASE.format(c), {"granularity": "86400"}) for c in coins))
        parsed = [parse_coinbase(b) for b in bodies]
        return (request.symbol if len(coins) == 2 else f"{coins[0]}-USD"), "Coinbase daily closes", (
            ratio(parsed[0], parsed[1]) if len(coins) == 2 else parsed[0]), ""
    if request.asset == "metal":
        rates = (await _usd_rates(fetcher, [request.symbol], today))[request.symbol]
        return METALS[request.symbol], "frankfurter.dev daily rates", [(d, 1 / v) for d, v in rates], ""
    if request.asset == "fx":
        base, quote = request.symbol.split("/")
        found = await _usd_rates(fetcher, [base, quote], today)
        if base == "USD":
            series = found[quote]
        elif quote == "USD":
            series = [(d, 1 / v) for d, v in found[base]]
        else:
            series = ratio(found[quote], found[base])
        return f"{base}/{quote} ({quote} for one {base})", "frankfurter.dev daily reference rates", series, ""
    if request.asset == "treasury":
        answers = await asyncio.gather(*(fetcher.get(TREASURY.format(y)) for y in (today.year - 1, today.year)),
                                       return_exceptions=True)
        for answer in answers:
            if isinstance(answer, BaseException) and not isinstance(answer, DataError):
                raise answer
        bodies = [a for a in answers if isinstance(a, str)]  # this year's file appears with its first trading day
        if isinstance(answers[0], BaseException):
            raise answers[0]
        series = sorted(point for body in bodies for point in parse_treasury(body, request.symbol))
        return f"US Treasury {request.symbol} par yield", "US Treasury daily par yield curve", series, ""
    key = os.environ.get("ALPHAVANTAGE_API_KEY", "").strip()
    if not key:
        raise DataError("no Alpha Vantage key")
    ticker = PROXIES.get(request.symbol, request.symbol)
    proxy = ticker if request.symbol in PROXIES or ticker in OIL_ETFS else ""
    body = await fetcher.get(ALPHAVANTAGE, {"function": "TIME_SERIES_DAILY", "symbol": ticker, "outputsize": "compact",
                                            "apikey": key})
    return request.symbol, f"Alpha Vantage daily closes of {ticker}", parse_alphavantage(body), proxy


async def measure(
    request: PriceRequest, fetcher: DataFetcher, now: datetime, unit: str | None = None, as_of: date | None = None
) -> PriceTable:
    """`as_of` (the replay): only values from before that day. `unit` is not needed: prices have their own."""
    now = now.astimezone(timezone.utc)
    today = as_of or now.date()
    name, source, series, proxy = await _load(request, fetcher, today)
    if as_of is not None:
        series = [(d, v) for d, v in series if d < as_of]
    series = series[-(OBSERVATIONS + 2):]
    if len(series) < MIN_RETURNS + 1:
        raise DataError("too few daily values")
    plain = request.asset == "treasury"
    every_day = request.asset == "crypto"
    last_day, last = series[-1]
    # Coinbase's last candle is today's, still open: its close is the price now, its move is not a whole day's.
    live = every_day and as_of is None and last_day >= now.date()
    values = np.array([v for _, v in (series[:-1] if live else series)])
    settled = [v for d, v in series if d <= request.day] if last_day >= request.day and not live else []
    last_time = f"{now:%Y-%m-%d %H:%M} UTC, live" if live else f"{last_day}"
    if settled and request.statistic == "close":
        steps, outcomes = 0, np.array([settled[-1]])
    else:
        steps = max(1, steps_to(last_day, request.day, every_day))
        outcomes = simulate(last, returns_of(values, plain), steps, request.statistic, plain)
    if proxy:
        outcomes = (outcomes / last - 1) * 100
    return PriceTable(request, name, source, series, last_time, steps, outcomes, proxy)
