"""
Step 37: numbers that code computes from official data for questions about weather and market prices, so the
models do not have to guess them from news. This module holds what both kinds share:

- the DATA lines of the query writer, checked field by field (parse_data_lines);
- the only HTTP client for these sources (DataFetcher): fixed hosts, every request charged before it is sent
  (RunGuards.try_charge_data_request), 20 s a request, 45 s a question, one retry after a timeout, a host off for
  the rest of the run after HTTP 429;
- the block "Measured data (computed by code on ...)" (MeasuredData.research).

weather_data.py and price_data.py compute the tables. Only coordinates, station ids, dates, variables and symbols
ever leave the bot. Any failure leaves the block out; nothing here fails a forecast.

    python measured_data.py --check     # four fixed examples, prints ok / failed and seconds per source only
"""
from __future__ import annotations

import asyncio
import logging
import os
import re
import sys
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable, Mapping
from urllib.parse import urlparse

import httpx

logger = logging.getLogger(__name__)

USER_AGENT = "polypus-metaculus-bot/5.5 (Metaculus forecasting bot 'polypus'; low-volume research)"
BLOCK_PREFIX = "Measured data"
REQUEST_SECONDS = 20.0
QUESTION_SECONDS = 45.0
MAX_REQUESTS_PER_QUESTION = 20  # step 38: 10 -> 20, a temperature can need 9 and a question may name two places
# Only for the one-request-per-year fallback of weather_data (Open-Meteo's archive).
MAX_REQUESTS_PER_QUESTION_WIDE = 45
MAX_DATA_LINES = 2
MAX_BLOCK_CHARS = 1_300
# Alpha Vantage's free key: 25 requests a day, shared by the two workflows (counted in each one's provider ledger).
ALPHAVANTAGE_HOST = "www.alphavantage.co"
ALPHAVANTAGE_PER_DAY = {"workflow": 18, "cup": 4}

DATA_HOSTS = (
    "www.ncei.noaa.gov",
    "aviationweather.gov",
    "ensemble-api.open-meteo.com",
    "archive-api.open-meteo.com",
    "previous-runs-api.open-meteo.com",  # step 38
    "api.exchange.coinbase.com",
    "api.frankfurter.dev",
    "home.treasury.gov",
    ALPHAVANTAGE_HOST,
)
LEVELS = (5, 10, 20, 40, 50, 60, 80, 90, 95)


def enabled(env: Mapping[str, str] | None = None) -> bool:
    """The repository variable MEASURED_DATA: on unless it is "false"."""
    return (os.environ if env is None else env).get("MEASURED_DATA", "").strip().lower() != "false"


class DataError(Exception):
    """One source gave nothing usable (its message never holds a URL or a key)."""


# ---------------------------------------------------------------- units and thresholds

# unit -> (dimension, factor, offset): canonical = value * factor + offset (°C, mm, m/s)
UNITS: dict[str, tuple[str, float, float]] = {
    "°C": ("temperature", 1.0, 0.0),
    "°F": ("temperature", 5 / 9, -160 / 9),
    "mm": ("length", 1.0, 0.0),
    "cm": ("length", 10.0, 0.0),
    "in": ("length", 25.4, 0.0),
    "ft": ("length", 304.8, 0.0),
    "m/s": ("speed", 1.0, 0.0),
    "km/h": ("speed", 1 / 3.6, 0.0),
    "mph": ("speed", 0.44704, 0.0),
    "kt": ("speed", 0.514444, 0.0),
}
_UNIT_NAMES = {
    "c": "°C", "celsius": "°C", "degc": "°C", "f": "°F", "fahrenheit": "°F", "degf": "°F",
    "mm": "mm", "millimeter": "mm", "millimeters": "mm", "millimetre": "mm", "millimetres": "mm",
    "cm": "cm", "centimeter": "cm", "centimeters": "cm", "centimetre": "cm", "centimetres": "cm",
    "in": "in", "inch": "in", "inches": "in", '"': "in", "ft": "ft", "foot": "ft", "feet": "ft",
    "m/s": "m/s", "mps": "m/s", "km/h": "km/h", "kmh": "km/h", "kph": "km/h",
    "mph": "mph", "kt": "kt", "kts": "kt", "knot": "kt", "knots": "kt",
}
DIMENSIONS = {
    "tmax": "temperature", "tmin": "temperature", "precipitation": "length", "snowfall": "length",
    "snow_depth": "length", "wind_gust": "speed",
}


def parse_unit(text: str | None, dimension: str | None = None) -> str | None:
    """A unit named in a few words ("degrees Fahrenheit", "inches"), or None."""
    words = (text or "").lower().replace("°", " ").replace("º", " ").strip()
    for word in re.findall(r'[a-z/]+|"', words):
        unit = _UNIT_NAMES.get(word)
        if unit is not None and (dimension is None or UNITS[unit][0] == dimension):
            return unit
    return None


def to_canonical(value: float, unit: str) -> float:
    _, factor, offset = UNITS[unit]
    return value * factor + offset


def from_canonical(value: float, unit: str) -> float:
    _, factor, offset = UNITS[unit]
    return (value - offset) / factor


@dataclass(frozen=True)
class Threshold:
    op: str  # ">=", ">", "<=" or "<"
    value: float
    unit: str = ""  # a key of UNITS; "" for prices

    def words(self) -> str:
        name = {">=": "at or above", ">": "above", "<=": "at or below", "<": "below"}[self.op]
        return f"{name} {self.value:,g}{' ' + self.unit if self.unit else ''}"

    def met(self, value: float, limit: float, tolerance: float = 0.0) -> bool:
        """Whether `value` meets the threshold at `limit`, both in one unit; an "or equal" gets the tolerance."""
        small = 1e-9 * max(1.0, abs(limit))
        if self.op == ">=":
            return value >= limit - small if tolerance == 0 else value > limit - tolerance + small
        if self.op == "<=":
            return value <= limit + small if tolerance == 0 else value < limit + tolerance - small
        return value > limit + small if self.op == ">" else value < limit - small


_THRESHOLD = re.compile(r"^(>=|<=|=>|=<|≥|≤|>|<)?\s*([$€£]?)\s*(-?\d[\d,]*(?:\.\d+)?|-?\.\d+)\s*(.*)$")


def parse_threshold(text: str, dimension: str | None) -> Threshold | None:
    """`dimension` None: a price (any unit word is ignored). Raises ValueError unless it is a threshold or "none"."""
    text = text.strip().strip("`'").strip()
    if text.lower() in ("", "none", "n/a", "-"):
        return None
    match = _THRESHOLD.match(text)
    if match is None:
        raise ValueError("threshold")
    op = {"≥": ">=", "=>": ">=", "≤": "<=", "=<": "<=", None: ">="}.get(match.group(1), match.group(1))
    value = float(match.group(3).replace(",", ""))
    if dimension is None:
        if re.match(r"^(k|m|bn|b|million|billion|thousand)\b", match.group(4).strip().lower()):
            raise ValueError("threshold written with a multiplier")
        return Threshold(op, value)
    unit = parse_unit(match.group(4), dimension)
    if unit is None:
        raise ValueError("threshold without a unit of this variable")
    return Threshold(op, value, unit)


# ---------------------------------------------------------------- the DATA lines

VARIABLES = tuple(DIMENSIONS)
STATISTICS = ("day", "sum", "mean", "max", "min", "any_day")
PRICE_STATISTICS = ("close", "highest", "lowest")
PRICE_CLASSES = ("crypto", "metal", "fx", "treasury", "stock")
# What a threshold may be, in canonical units (°C, mm, m/s).
_THRESHOLD_RANGE = {
    "tmax": (-90, 65), "tmin": (-95, 55), "precipitation": (0, 15_000), "snowfall": (0, 30_000),
    "snow_depth": (0, 12_000), "wind_gust": (0, 120),
}


@dataclass(frozen=True)
class WeatherRequest:
    place: str
    latitude: float
    longitude: float
    icao: str
    variable: str
    start: date
    end: date
    statistic: str
    threshold: Threshold | None
    kind: str = "weather"


@dataclass(frozen=True)
class PriceRequest:
    asset: str
    symbol: str
    day: date
    statistic: str
    threshold: Threshold | None
    kind: str = "price"


def _day(text: str) -> date:
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        raise ValueError("date")
    return date.fromisoformat(text)


def _weather_request(fields: list[str], today: date) -> WeatherRequest:
    if len(fields) != 9:
        raise ValueError("fields")
    place, lat, lon, icao, variable, start, end, statistic, threshold = fields
    latitude, longitude = float(lat), float(lon)
    if not (-90 <= latitude <= 90 and -180 <= longitude <= 180) or (latitude == 0 and longitude == 0):
        raise ValueError("coordinates")
    icao = "" if icao.lower() in ("none", "") else icao.upper()
    if icao and not re.fullmatch(r"[A-Z][A-Z0-9]{3}", icao):
        raise ValueError("ICAO code")
    variable, statistic = variable.lower(), statistic.lower()
    if variable not in VARIABLES or statistic not in STATISTICS:
        raise ValueError("variable or statistic")
    if statistic == "sum" and variable not in ("precipitation", "snowfall"):
        raise ValueError("sum of a variable that does not add up")
    first, last = _day(start), _day(end)
    if last < first or (last - first).days > 366 or (statistic == "day") != (first == last):
        # A one-day period is always "day", whatever the line calls it; several days never are.
        if first != last or last < first:
            raise ValueError("period")
        statistic = "day"
    if last < today - timedelta(days=10) or first < today - timedelta(days=370) or last > today + timedelta(days=400):
        raise ValueError("period too far from today")
    limit = parse_threshold(threshold, DIMENSIONS[variable])
    if limit is not None:
        low, high = _THRESHOLD_RANGE[variable]
        if not low <= to_canonical(limit.value, limit.unit) <= high:
            raise ValueError("threshold out of range")
    return WeatherRequest(" ".join(re.sub(r"[^\w ,.'-]", " ", place).split())[:60], latitude, longitude, icao, variable,
                          first, last, statistic, limit)


def _price_request(fields: list[str], today: date) -> PriceRequest:
    from price_data import canonical_symbol

    if len(fields) != 5:
        raise ValueError("fields")
    asset, symbol, day, statistic, threshold = fields
    asset, statistic = asset.lower(), statistic.lower()
    if asset not in PRICE_CLASSES or statistic not in PRICE_STATISTICS:
        raise ValueError("class or statistic")
    target = _day(day)
    if not today - timedelta(days=5) <= target <= today + timedelta(days=366):
        raise ValueError("date too far from today")
    limit = parse_threshold(threshold, None)
    if limit is not None and not (-5 <= limit.value <= 25 if asset == "treasury" else 0 < limit.value < 1e9):
        raise ValueError("threshold out of range")
    return PriceRequest(asset, canonical_symbol(asset, symbol), target, statistic, limit)


PROMPT_LINES = """\
- DATA: only for a question that resolves by a weather measurement at one or two places, or by a market price itself; for anything else (fund flows, more than two places, a price only as background) write "DATA: none". Code then fetches official records for it. Write the fields in this order, separated by |, and copy dates and numbers from the question; write a second DATA line only if the question needs two places or two prices.
  DATA: weather | place | latitude | longitude | ICAO code of the airport or none | variable | start date | end date | statistic | threshold with unit or none
  variable: tmax, tmin, precipitation, snowfall, snow_depth (snow on the ground) or wind_gust. Statistic: day (one single day), sum, mean, max, min or any_day (at least one day of the period).
  DATA: price | class | symbol | date | close, highest or lowest | threshold or none
  class and symbol: crypto (BTC, or ETH/BTC), metal (XAU or XAG), fx (EUR/USD: dollars for one euro), treasury (10Y), stock (a US ticker; SPX, NDX, DJI, RUT, BRENT or WTI for an index or oil). The date is the day that decides the question, for a period its last day. Use highest or lowest when the question asks about the extreme value up to that date.
  Dates as YYYY-MM-DD. The threshold is the question's own number, with >=, >, <= or < in front as the question words it (">= 1 inch", "< 0 C", "> 100000"); none if there is no single threshold.
  Example: DATA: weather | Oslo Airport | 60.19 | 11.10 | ENGM | tmin | 2026-02-03 | 2026-02-03 | day | < -10 C"""

_DATA_LINE = re.compile(r"^[\s*#>`-]*DATA\s*\**\s*:\s*\**\s*(.+)$", re.I | re.M)


def data_lines(text: str) -> tuple[str, ...]:
    """The query writer's "DATA: ..." lines as written (at most MAX_DATA_LINES)."""
    return tuple(m.group(0).strip()[:400] for m in _DATA_LINE.finditer(text))[:MAX_DATA_LINES]


def parse_data_lines(text: str, today: date) -> tuple[list[WeatherRequest | PriceRequest], int]:
    """The valid requests of the "DATA: ..." lines (at most MAX_DATA_LINES) and how many lines were invalid."""
    requests: list[WeatherRequest | PriceRequest] = []
    invalid = 0
    for match in list(_DATA_LINE.finditer(text))[:MAX_DATA_LINES]:
        line = match.group(1).strip().strip("*`").strip()
        fields = [part.strip().strip("*`").strip() for part in line.strip("|").split("|")]
        if fields[0].lower().rstrip(".") == "none":
            continue
        try:
            parser = {"weather": _weather_request, "price": _price_request}[fields[0].lower()]
            request = parser(fields[1:], today)
        except (KeyError, ValueError, OverflowError):
            invalid += 1
            continue
        if request not in requests:
            requests.append(request)
    return requests, invalid


# ---------------------------------------------------------------- HTTP


class DataFetcher:
    """GETs of the fixed hosts only. One per run: remembers the hosts that answered HTTP 429."""

    def __init__(
        self,
        try_charge: Callable[[str], bool],
        widen: Callable[[], None] = lambda: None,
        transport: httpx.AsyncBaseTransport | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._try_charge = try_charge
        self.widen = widen  # raises the question's request cap for the one-request-per-year fallback
        self._transport = transport
        self._clock = clock
        self._deadline = clock() + QUESTION_SECONDS
        self.off: dict[str, str] = {}
        self.seconds: dict[str, float] = {}  # per host, the longest request (the data check)

    def start_question(self) -> None:
        self._deadline = self._clock() + QUESTION_SECONDS

    async def get(self, url: str, params: Mapping[str, str] | None = None) -> str:
        """The body of a 200 answer, else DataError. `url` must be on a host of DATA_HOSTS."""
        host = urlparse(url).hostname or ""
        if host not in DATA_HOSTS or not url.startswith("https://"):
            raise DataError("host not allowed")
        for attempt in (1, 2):
            if host in self.off:
                raise DataError(f"{host} is off for this run ({self.off[host]})")
            left = self._deadline - self._clock()
            if left < 1:
                raise DataError(f"{host}: no time left for this question")
            if not self._try_charge(url):
                raise DataError(f"{host}: request cap reached")
            started = self._clock()
            try:
                async with asyncio.timeout(min(REQUEST_SECONDS, left)):
                    status, body = await self._send(url, params)
            except (TimeoutError, httpx.TimeoutException):
                if attempt == 2:
                    raise DataError(f"{host}: timeout") from None
                continue
            except httpx.HTTPError as e:
                raise DataError(f"{host}: {e.__class__.__name__}") from None
            finally:
                self.seconds[host] = max(self.seconds.get(host, 0.0), self._clock() - started)
            if status == 429:
                self.off[host] = "HTTP 429"
            if status != 200:
                raise DataError(f"{host}: HTTP {status}")
            return body
        raise DataError(f"{host}: timeout")

    async def _send(self, url: str, params: Mapping[str, str] | None) -> tuple[int, str]:
        async with httpx.AsyncClient(
            transport=self._transport, headers={"User-Agent": USER_AGENT, "Accept": "*/*"},
            follow_redirects=False, timeout=REQUEST_SECONDS,
        ) as client:
            response = await client.get(url, params=dict(params) if params else None)
            return response.status_code, response.text


# ---------------------------------------------------------------- the block


@dataclass
class DataResult:
    text: str = ""  # the whole block, or ""
    found: dict[str, int] = field(default_factory=dict)  # kind -> sections in the block
    failed: dict[str, int] = field(default_factory=dict)
    invalid: int = 0
    # Per section, for the replay: (request, its table as weather_data / price_data computed it).
    sections: list[tuple[Any, Any]] = field(default_factory=list)


def block_header(now: datetime) -> str:
    return f"{BLOCK_PREFIX} (computed by code on {now.astimezone(timezone.utc):%Y-%m-%d %H:%M} UTC)"


class MeasuredData:
    """One per run. `as_of` (only the replay sets it): the data as it was before that day, and no forecast."""

    def __init__(self, fetcher: DataFetcher, now: Callable[[], datetime] | None = None, as_of: date | None = None) -> None:
        self.fetcher = fetcher
        self._now = now or (lambda: datetime.now(timezone.utc))
        self.as_of = as_of

    async def research(
        self, requests: list[WeatherRequest | PriceRequest], unit: str | None = None, invalid: int = 0
    ) -> DataResult:
        """`unit`: the question's own unit, used when the request has no threshold."""
        import price_data
        import weather_data

        result = DataResult(invalid=invalid)
        if not requests:
            return result
        self.fetcher.start_question()
        now = self._now()

        async def one(request: WeatherRequest | PriceRequest) -> Any:
            module = weather_data if request.kind == "weather" else price_data
            return await module.measure(request, self.fetcher, now, unit=unit, as_of=self.as_of)

        outcomes = await asyncio.gather(*(one(r) for r in requests), return_exceptions=True)
        texts = []
        for request, outcome in zip(requests, outcomes, strict=True):
            if isinstance(outcome, BaseException) and not isinstance(outcome, Exception):
                raise outcome
            if isinstance(outcome, Exception):
                why = str(outcome) if isinstance(outcome, DataError) else outcome.__class__.__name__
                logger.warning(f"Measured data ({request.kind}) left out: {why}")
                result.failed[request.kind] = result.failed.get(request.kind, 0) + 1
                continue
            result.found[request.kind] = result.found.get(request.kind, 0) + 1
            result.sections.append((request, outcome))
            texts.append(outcome.text(short=len(requests) > 1))
        if texts:
            text = "\n".join([block_header(now), *texts])
            result.text = text if len(text) <= MAX_BLOCK_CHARS else text[:MAX_BLOCK_CHARS].rsplit("\n", 1)[0]
        return result


def fmt_percentiles(values: Mapping[int, float], show: Callable[[float], str]) -> str:
    return ", ".join(f"P{level} {show(values[level])}" for level in LEVELS)


# ---------------------------------------------------------------- the live check of the sources


CHECK_LINES = (
    ("snow_depth", "DATA: weather | Minneapolis airport | 44.885 | -93.231 | KMSP | snow_depth | {day} | {day} | day | >= 1 inch"),
    ("bitcoin", "DATA: price | crypto | BTC | {day} | close | none"),
    ("euro", "DATA: price | fx | EUR/USD | {day} | close | none"),
    ("treasury", "DATA: price | treasury | 10Y | {day} | close | none"),
)


async def check_sources(print_line: Callable[[str], Any] = print, transport: httpx.AsyncBaseTransport | None = None,
                        now: Callable[[], datetime] = lambda: datetime.now(timezone.utc)) -> bool:
    """The four fixed examples; prints only ok / failed and seconds per example and per host."""
    today = now().date()
    day = (today + timedelta(days=5)).isoformat()
    good = True
    for name, line in CHECK_LINES:
        fetcher = DataFetcher(lambda url: True, transport=transport)
        requests, invalid = parse_data_lines(line.format(day=day), today)
        started = time.monotonic()
        result = await MeasuredData(fetcher, now).research(requests, invalid=invalid)
        ok = bool(result.text)
        good = good and ok
        hosts = ",".join(f"{host}:{seconds:.1f}" for host, seconds in sorted(fetcher.seconds.items()))
        print_line(f"data-check {name}={'ok' if ok else 'failed'} seconds={time.monotonic() - started:.1f} hosts={hosts or '-'}")
    return good


if __name__ == "__main__":
    if sys.argv[1:] != ["--check"]:
        sys.exit("usage: python measured_data.py --check")
    logging.disable(logging.CRITICAL)  # a public log: only the lines above
    import measured_data  # the copy weather_data and price_data use, so DataError is one class

    sys.exit(0 if asyncio.run(measured_data.check_sources()) else 1)
