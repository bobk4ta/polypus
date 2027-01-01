"""
Step 37: weather for the measured-data block (measured_data.py), from sources without a key.

- History: NOAA NCEI daily station records since 1991 (the nearest station within 30 km with the variable in at least
  20 years), else Open-Meteo's reanalysis archive, one small request per year. A single day uses every value within
  5 days of the same calendar date; a period gives one value per year.
- Forecast: Open-Meteo's ensemble API, 51 ECMWF members (15 days) and 31 GFS members (10 days), the same statistic for
  each member in local days.
- Combined: a weighted mixture of the two samples (FORECAST_WEIGHTS by days ahead; starting values, not tuned).
- A period that has begun: the days already measured are fixed in both samples, and only the rest varies.

Everything is computed in °C, mm and m/s and shown in the question's unit. US stations record whole inches of snow
depth, tenths of snowfall, hundredths of rain, whole degrees Fahrenheit: their values (and the members compared with
them) are put back on that grid, and an "at least" threshold gets a tolerance of half a recording unit.
"""
from __future__ import annotations

import asyncio
import csv
import io
import json
import math
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Iterable, Mapping, Sequence

from measured_data import (
    DIMENSIONS,
    LEVELS,
    DataError,
    DataFetcher,
    Threshold,
    WeatherRequest,
    fmt_percentiles,
    from_canonical,
    parse_unit,
    to_canonical,
)

NCEI_SEARCH = "https://www.ncei.noaa.gov/access/services/search/v1/data"
NCEI_DATA = "https://www.ncei.noaa.gov/access/services/data/v1"
METAR = "https://aviationweather.gov/api/data/metar"
ENSEMBLE = "https://ensemble-api.open-meteo.com/v1/ensemble"
ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"

FIRST_YEAR = 1991
MIN_YEARS = 20
MAX_STATION_KM = 30.0
MAX_ICAO_MISMATCH_KM = 50.0
WINDOW_DAYS = 5  # around a single day's calendar date
MAX_STATIONS_READ = 2
ARCHIVE_PARALLEL = 3  # at 6 it answers HTTP 429 "Too many concurrent requests" (measured 2027-01-02)
MIN_WEIGHT_ALONE = 0.8  # without any history the forecast stands alone only this close to the date
MIN_PERIOD_COVERAGE = 0.9  # of a past year's days, or the year is left out
PAST_DAYS = 3  # the ensemble API keeps no older ones
RECENT_DAYS = 30  # a record that ended earlier than this shows no "last daily values"

# Weight of the forecast by days ahead: (up to this many days, weight); 0 beyond. Starting values: do not tune them.
FORECAST_WEIGHTS = ((2, 0.9), (4, 0.8), (6, 0.65), (8, 0.5), (10, 0.35), (13, 0.2), (15, 0.1))

NCEI_TYPES = {"tmax": "TMAX", "tmin": "TMIN", "precipitation": "PRCP", "snowfall": "SNOW", "snow_depth": "SNWD",
              "wind_gust": "WSF5"}
# Open-Meteo's daily variable (snow depth is hourly only) and its factor to °C, mm, m/s.
METEO_TYPES = {"tmax": ("temperature_2m_max", 1.0), "tmin": ("temperature_2m_min", 1.0),
               "precipitation": ("precipitation_sum", 1.0), "snowfall": ("snowfall_sum", 10.0),
               "snow_depth": ("snow_depth", 1000.0), "wind_gust": ("wind_gusts_10m_max", 1 / 3.6)}
# Recording units: (unit, step) of US stations and of everything else.
US_GRID = {"tmax": ("°F", 1.0), "tmin": ("°F", 1.0), "precipitation": ("in", 0.01), "snowfall": ("in", 0.1),
           "snow_depth": ("in", 1.0), "wind_gust": ("mph", 1.0)}
METRIC_GRID = {"tmax": ("°C", 0.1), "tmin": ("°C", 0.1), "precipitation": ("mm", 0.1), "snowfall": ("cm", 1.0),
               "snow_depth": ("cm", 1.0), "wind_gust": ("m/s", 0.1)}
METRIC_DISPLAY = {"tmax": "°C", "tmin": "°C", "precipitation": "mm", "snowfall": "cm", "snow_depth": "cm",
                  "wind_gust": "km/h"}
NAMES = {"tmax": "daily maximum temperature", "tmin": "daily minimum temperature", "precipitation": "precipitation",
         "snowfall": "snowfall", "snow_depth": "snow depth", "wind_gust": "peak wind gust"}


def forecast_weight(days_ahead: int) -> float:
    return next((weight for upto, weight in FORECAST_WEIGHTS if days_ahead <= upto), 0.0)


def distance_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    a, b = math.radians(lat1), math.radians(lat2)
    h = math.sin((b - a) / 2) ** 2 + math.cos(a) * math.cos(b) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * math.asin(min(1.0, math.sqrt(h)))


def in_year(day: date, shift: int) -> date:
    """The same calendar date `shift` years earlier (29 February becomes the 28th)."""
    try:
        return day.replace(year=day.year - shift)
    except ValueError:
        return day.replace(year=day.year - shift, day=28)


def days_between(first: date, last: date) -> list[date]:
    return [first + timedelta(days=i) for i in range((last - first).days + 1)]


@dataclass(frozen=True)
class Grid:
    """What the source records: values are whole multiples of `step` `unit`s."""

    unit: str
    step: float

    def snap(self, value: float) -> float:
        return to_canonical(round(from_canonical(value, self.unit) / self.step) * self.step, self.unit)

    @property
    def half(self) -> float:
        return (to_canonical(self.step, self.unit) - to_canonical(0.0, self.unit)) / 2


def grid_of(variable: str, us: bool) -> Grid:
    return Grid(*(US_GRID if us else METRIC_GRID)[variable])


# ---------------------------------------------------------------- the statistic, samples and the mixture


def statistic_of(values: Sequence[float], statistic: str, threshold: Threshold | None) -> float:
    if statistic == "sum":
        return sum(values)
    if statistic == "mean":
        return sum(values) / len(values)
    if statistic == "min" or (statistic == "any_day" and threshold is not None and threshold.op.startswith("<")):
        return min(values)
    return max(values)  # "max", "any_day" and a single day


def history_sample(
    series: Mapping[date, float], request: WeatherRequest, rest: Sequence[date], fixed: Sequence[float], before: date
) -> tuple[list[float], dict[int, dict[date, float]]]:
    """
    (sample, per past year its values on the days of `rest`). A single day: every value within WINDOW_DAYS of the
    date in each past year. A period: one value a year, the days already measured this year fixed.
    """
    sample: list[float] = []
    years: dict[int, dict[date, float]] = {}
    for year in range(FIRST_YEAR, request.start.year):
        shift = request.start.year - year
        if request.statistic == "day":
            centre = in_year(request.start, shift)
            near = [centre + timedelta(days=i) for i in range(-WINDOW_DAYS, WINDOW_DAYS + 1)]
            found = [series[d] for d in near if d in series and d < before]
            if found:
                sample += found
                years[year] = {request.start: series.get(centre, found[len(found) // 2])}
            continue
        by_day = {d: series[in_year(d, shift)] for d in rest if in_year(d, shift) in series and in_year(d, shift) < before}
        if rest and len(by_day) >= MIN_PERIOD_COVERAGE * len(rest):
            sample.append(statistic_of([*fixed, *by_day.values()], request.statistic, request.threshold))
            years[year] = by_day
    return sample, years


def forecast_sample(
    members: Sequence[Mapping[date, float]], request: WeatherRequest, rest: Sequence[date], fixed: Sequence[float],
    years: Mapping[int, Mapping[date, float]],
) -> list[float]:
    """The statistic of each member; days beyond a member's end are taken from a past year (each year in turn)."""
    sample = []
    past = [years[y] for y in sorted(years)]
    for i, member in enumerate(members):
        if not any(d in member for d in rest):
            continue
        fill = past[i % len(past)] if past else {}
        values = [member.get(d, fill.get(d)) for d in rest]
        if any(v is None for v in values):
            continue
        sample.append(statistic_of([*fixed, *values], request.statistic, request.threshold))  # type: ignore[list-item]
    return sample


def weighted(history: Sequence[float], forecast: Sequence[float], weight: float) -> list[tuple[float, float]]:
    """(value, weight) of the mixture, sorted, weights adding up to 1."""
    if not history or not forecast:
        weight = 1.0 if forecast else 0.0
    pairs = [(v, (1 - weight) / len(history)) for v in history] if weight < 1 else []
    pairs += [(v, weight / len(forecast)) for v in forecast] if weight > 0 else []
    return sorted(pairs)


def percentiles(pairs: Sequence[tuple[float, float]]) -> dict[int, float]:
    """Weighted percentiles: linear between the middles of the values' weights."""
    middles, total = [], 0.0
    for value, weight in pairs:
        middles.append((total + weight / 2, value))
        total += weight
    out = {}
    for level in LEVELS:
        goal = level / 100
        below = [m for m in middles if m[0] <= goal]
        above = [m for m in middles if m[0] > goal]
        if not below or not above:
            out[level] = middles[0][1] if not below else middles[-1][1]
            continue
        (p0, v0), (p1, v1) = below[-1], above[0]
        out[level] = v0 + (v1 - v0) * (goal - p0) / (p1 - p0)
    return out


def share(pairs: Iterable[tuple[float, float]], threshold: Threshold, tolerance: float) -> float:
    limit = to_canonical(threshold.value, threshold.unit)
    return sum(weight for value, weight in pairs if threshold.met(value, limit, tolerance))


# ---------------------------------------------------------------- the result


@dataclass
class WeatherTable:
    request: WeatherRequest
    unit: str
    source: str
    history: list[float]
    years: int
    first_year: int
    last_year: int
    forecast: list[float]
    weight: float
    tolerance: float
    last: list[tuple[date, float]]
    measured_days: int = 0
    notes: list[str] = field(default_factory=list)
    settled: bool = False  # every day of the period is already measured

    @property
    def combined(self) -> list[tuple[float, float]]:
        return weighted(self.history, self.forecast, self.weight)

    def combined_share(self) -> float | None:
        return None if self.request.threshold is None else share(self.combined, self.request.threshold, self.tolerance)

    def percentiles(self) -> dict[int, float]:
        return {k: from_canonical(v, self.unit) for k, v in percentiles(self.combined).items()}

    def _show(self, value: float) -> str:
        digits = 2 if self.unit == "in" and self.request.variable == "precipitation" else 1
        text = f"{value:.{digits}f}".rstrip("0").rstrip(".") if digits else f"{value:.0f}"
        return "0" if text in ("-0", "") else text

    def text(self, short: bool = False) -> str:
        r = self.request
        period = f"on {r.start}" if r.start == r.end else f"{r.start} to {r.end}"
        what = {"day": "", "any_day": "any day, ", "sum": "total, "}.get(r.statistic, f"{r.statistic} of the days, ")
        lines = [f"Weather: {NAMES[r.variable]}, {what}{period}, {r.place} (local days). Unit: {self.unit}."]
        shown = ", ".join(f"{d:%m-%d} {self._show(from_canonical(v, self.unit))}" for d, v in self.last[-3 if short else -5:])
        if self.settled:
            lines.append(f"Source: {self.source}. All days of the period are already measured: "
                         f"{self._show(from_canonical(self.history[0], self.unit))}.")
            return "\n".join([*lines, *([f"Last daily values: {shown}."] if shown else [])])
        window = f", within {WINDOW_DAYS} days of the date" if r.statistic == "day" else ", one value a year"
        if self.history:
            lines.append(f"History: {self.source}, {self.first_year}-{self.last_year}{window}: {len(self.history)} values.")
        else:
            lines.append("History: not available; the forecast alone.")
        if self.forecast:
            lines.append(f"Forecast: {len(self.forecast)} ECMWF and GFS ensemble members (Open-Meteo), weight {self.weight:.2f}.")
        else:
            lines.append("Forecast: none (too far ahead or not available); history only.")
        if self.measured_days:
            lines.append(f"{self.measured_days} day(s) of the period are already measured and fixed in both.")
        if r.threshold is not None:
            one = [(v, 1 / len(s)) for s in (self.history,) for v in s]
            parts = [f"history {share(one, r.threshold, self.tolerance):.0%}"] if self.history else []
            if self.forecast:
                own = [(v, 1 / len(self.forecast)) for v in self.forecast]
                parts.append(f"forecast {share(own, r.threshold, self.tolerance):.0%}")
            lines.append(f"Combined share {r.threshold.words()}: {self.combined_share():.0%} ({', '.join(parts)}).")
        lines.append(f"Combined table: {fmt_percentiles(self.percentiles(), self._show)}.")
        if shown:
            lines.append(f"Last daily values: {shown}.")
        return "\n".join([*lines, *([] if short else self.notes)])


# ---------------------------------------------------------------- the sources


@dataclass(frozen=True)
class Station:
    id: str
    name: str
    km: float


def parse_stations(body: str, data_type: str, latitude: float, longitude: float, before: date) -> list[Station]:
    """Stations of an NCEI search within MAX_STATION_KM whose record can cover MIN_YEARS years since 1991, nearest first."""
    try:
        results = json.loads(body)["results"]
    except (ValueError, KeyError, TypeError):
        raise DataError("www.ncei.noaa.gov: unexpected answer") from None
    found = []
    for result in results:
        try:
            lon, lat = result["boundingPoints"][0]["coordinates"]
            station = result["stations"][0]
            span = next(t for t in station["dataTypes"] if t["id"] == data_type)
            first = max(date.fromisoformat(span["startDate"][:10]), date(FIRST_YEAR, 1, 1))
            last = min(date.fromisoformat(span["endDate"][:10]), before)
        except (KeyError, IndexError, TypeError, ValueError, StopIteration):
            continue
        km = distance_km(latitude, longitude, float(lat), float(lon))
        if km <= MAX_STATION_KM and (last - first).days >= MIN_YEARS * 365 - 200:
            found.append(Station(str(station["id"]), " ".join(str(station.get("name") or "").split())[:60], km))
    return sorted(found, key=lambda s: (s.km, s.id))


def parse_station_days(body: str, data_type: str, grid: Grid, before: date) -> dict[date, float]:
    series = {}
    try:
        for row in csv.DictReader(io.StringIO(body)):
            value = (row.get(data_type) or "").strip()
            if value:
                day = date.fromisoformat(row["DATE"])
                if day < before:
                    series[day] = grid.snap(float(value))
    except (KeyError, ValueError):
        raise DataError("www.ncei.noaa.gov: unexpected answer") from None
    return series


@dataclass
class Airport:
    latitude: float
    longitude: float
    temperatures: list[float]  # °C, the last two days


def parse_metar(body: str, icao: str) -> Airport:
    try:
        reports = [r for r in json.loads(body) if r.get("icaoId") == icao]
        return Airport(float(reports[0]["lat"]), float(reports[0]["lon"]),
                       [float(r["temp"]) for r in reports if isinstance(r.get("temp"), (int, float))])
    except (ValueError, KeyError, IndexError, TypeError, AttributeError):
        raise DataError("aviationweather.gov: no reports") from None


async def _station_history(
    request: WeatherRequest, fetcher: DataFetcher, latitude: float, longitude: float, at_airport: bool, before: date
) -> tuple[Station, dict[date, float]]:
    data_type = NCEI_TYPES[request.variable]

    async def search(km: float) -> list[Station]:
        lat = km / 111.0
        lon = min(180.0, km / (111.0 * max(0.05, math.cos(math.radians(latitude)))))
        box = f"{min(90, latitude + lat):.3f},{max(-180, longitude - lon):.3f},{max(-90, latitude - lat):.3f},{min(180, longitude + lon):.3f}"
        body = await fetcher.get(NCEI_SEARCH, {
            "dataset": "daily-summaries", "bbox": box, "startDate": f"{FIRST_YEAR}-01-01", "endDate": before.isoformat(),
            "dataTypes": data_type, "limit": "60"})
        return parse_stations(body, data_type, latitude, longitude, before)

    read: set[str] = set()
    for km in ((5.0, MAX_STATION_KM) if at_airport else (MAX_STATION_KM,)):  # an airport's own station first
        for station in await search(km):
            if station.id in read:
                continue
            if len(read) >= MAX_STATIONS_READ:
                break
            read.add(station.id)
            body = await fetcher.get(NCEI_DATA, {
                "dataset": "daily-summaries", "stations": station.id, "startDate": f"{FIRST_YEAR}-01-01",
                "endDate": before.isoformat(), "dataTypes": data_type, "format": "csv", "units": "metric"})
            series = parse_station_days(body, data_type, grid_of(request.variable, station.id.startswith("US")), before)
            _, years = history_sample(series, request, days_between(request.start, request.end), [], before)
            if len(years) >= MIN_YEARS:
                return station, series
    raise DataError("www.ncei.noaa.gov: no station with enough years")


def _observation_hour(offset_seconds: int, us: bool) -> int:
    """The local hour of the daily snow-depth reading: 12 UTC at US stations, 06 UTC elsewhere."""
    return int(((12 if us else 6) * 3600 + offset_seconds) // 3600) % 24


def parse_meteo(body: str, variable: str, us: bool) -> tuple[list[dict[date, float]], int]:
    """(one series per member, UTC offset in seconds) of an Open-Meteo answer (the archive has one member)."""
    name, factor = METEO_TYPES[variable]
    try:
        data = json.loads(body)
        offset = int(data["utc_offset_seconds"])
        table = data["hourly" if variable == "snow_depth" else "daily"]
        times = table["time"]
        columns = [values for key, values in table.items() if key == name or key.startswith(f"{name}_")]
    except (ValueError, KeyError, TypeError):
        raise DataError("open-meteo.com: unexpected answer") from None
    hour = f"T{_observation_hour(offset, us):02d}:00"
    keep = [(i, date.fromisoformat(t[:10])) for i, t in enumerate(times) if variable != "snow_depth" or t.endswith(hour)]
    members = []
    for values in columns:
        series = {d: values[i] * factor for i, d in keep if values[i] is not None}
        if variable in ("precipitation", "snowfall", "snow_depth"):
            series = {d: max(0.0, v) for d, v in series.items()}
        members.append(series)
    return members, offset


def _meteo_params(request: WeatherRequest, latitude: float, longitude: float) -> dict[str, str]:
    return {"latitude": f"{latitude:.4f}", "longitude": f"{longitude:.4f}", "timezone": "auto",
            "hourly" if request.variable == "snow_depth" else "daily": METEO_TYPES[request.variable][0]}


async def _ensemble(
    request: WeatherRequest, fetcher: DataFetcher, latitude: float, longitude: float, us: bool
) -> tuple[list[dict[date, float]], int]:
    body = await fetcher.get(ENSEMBLE, {
        **_meteo_params(request, latitude, longitude), "models": "ecmwf_ifs025,gfs025", "forecast_days": "16",
        "past_days": str(PAST_DAYS)})
    return parse_meteo(body, request.variable, us)


async def _archive_history(
    request: WeatherRequest, fetcher: DataFetcher, latitude: float, longitude: float, us: bool, before: date
) -> dict[date, float]:
    """Open-Meteo's archive: one small request per past year, and one for this year's days."""
    fetcher.widen()
    gate = asyncio.Semaphore(ARCHIVE_PARALLEL)
    margin = timedelta(days=WINDOW_DAYS if request.statistic == "day" else 0)
    ranges = [(in_year(request.start, request.start.year - y) - margin, in_year(request.end, request.start.year - y) + margin)
              for y in range(FIRST_YEAR, request.start.year)]
    ranges = [(a, min(b, before - timedelta(days=1))) for a, b in ranges if a < before]
    ranges.append((min(max(request.start, before - timedelta(days=370)), before - timedelta(days=10)), before - timedelta(days=1)))

    async def one(first: date, last: date) -> dict[date, float]:
        async with gate:
            body = await fetcher.get(ARCHIVE, {
                **_meteo_params(request, latitude, longitude), "start_date": first.isoformat(), "end_date": last.isoformat()})
        members, _ = parse_meteo(body, request.variable, us)
        grid = grid_of(request.variable, us)
        return {d: grid.snap(v) for d, v in (members[0] if members else {}).items() if d < before}

    series: dict[date, float] = {}
    for answer in await asyncio.gather(*(one(a, b) for a, b in reversed(ranges)), return_exceptions=True):
        if isinstance(answer, dict):
            series.update(answer)
        elif not isinstance(answer, DataError):
            raise answer
    _, years = history_sample(series, request, days_between(request.start, request.end), [], before)
    if len(years) < MIN_YEARS:
        raise DataError("archive-api.open-meteo.com: too few years")
    return series


# ---------------------------------------------------------------- all together


async def measure(
    request: WeatherRequest, fetcher: DataFetcher, now: datetime, unit: str | None = None, as_of: date | None = None
) -> WeatherTable:
    """`as_of` (the replay): only records from before that day, no ensemble (old ones are not available)."""
    before = as_of or now.astimezone(timezone.utc).date() + timedelta(days=1)
    latitude, longitude = request.latitude, request.longitude
    airport: Airport | None = None
    if request.icao and as_of is None:
        try:
            airport = parse_metar(await fetcher.get(METAR, {"ids": request.icao, "format": "json", "hours": "48"}), request.icao)
        except DataError:
            airport = None
        if airport is not None:
            if distance_km(latitude, longitude, airport.latitude, airport.longitude) > MAX_ICAO_MISMATCH_KM:
                raise DataError("the ICAO code and the coordinates are two different places")
            latitude, longitude = airport.latitude, airport.longitude
    dimension = DIMENSIONS[request.variable]
    wanted = request.threshold.unit if request.threshold is not None else parse_unit(unit, dimension)
    imperial = wanted in ("°F", "in", "ft", "mph")

    async def history() -> tuple[str, bool, dict[date, float]]:
        try:
            station, series = await _station_history(request, fetcher, latitude, longitude, bool(request.icao), before)
        except DataError:
            series = await _archive_history(request, fetcher, latitude, longitude, imperial, before)
            return "Open-Meteo reanalysis archive (a grid cell, not a station)", imperial, series
        return f"NOAA station {station.id} {station.name} ({station.km:.0f} km away)", station.id.startswith("US"), series

    async def ensemble() -> tuple[list[dict[date, float]], int]:
        today = now.astimezone(timezone.utc).date()
        if as_of is not None or request.start > today + timedelta(days=16) or request.end < today - timedelta(days=PAST_DAYS):
            return [], 0
        return await _ensemble(request, fetcher, latitude, longitude, imperial)

    past, ahead = await asyncio.gather(history(), ensemble(), return_exceptions=True)
    for outcome in (past, ahead):
        if isinstance(outcome, BaseException) and not isinstance(outcome, DataError):
            raise outcome
    if isinstance(past, BaseException) and (isinstance(ahead, BaseException) or not ahead[0]):
        raise past
    source, us, series = ("", imperial, {}) if isinstance(past, BaseException) else past
    members, offset = ([], 0) if isinstance(ahead, BaseException) else ahead
    grid = grid_of(request.variable, us)
    if request.statistic != "mean":
        members = [{d: grid.snap(v) for d, v in member.items()} for member in members]

    days = days_between(request.start, request.end)
    known = {d: series[d] for d in days if d in series}
    rest = [d for d in days if d not in known]
    fixed = list(known.values())
    display = wanted or (US_GRID if us else {k: (v, 0) for k, v in METRIC_DISPLAY.items()})[request.variable][0]
    last = [(d, series[d]) for d in sorted(series)[-5:] if (before - d).days <= RECENT_DAYS]
    tolerance = 0.0 if request.statistic == "mean" else grid.half
    if not rest:
        value = statistic_of(fixed, request.statistic, request.threshold)
        return WeatherTable(request, display, source, [value], 0, 0, 0, [], 0.0, tolerance, last, len(known), settled=True)
    sample, years = history_sample(series, request, rest, fixed, before)
    forecast = forecast_sample(members, request, rest, fixed, years)
    today = (now.astimezone(timezone.utc) + timedelta(seconds=offset)).date()
    covered = {d for member in members for d in member}
    weight = sum(forecast_weight((d - today).days) for d in rest if d in covered) / len(rest) if forecast else 0.0
    if weight == 0 and sample:
        forecast = []
    if not sample and not forecast:
        raise DataError("no usable values")
    if not sample and weight < MIN_WEIGHT_ALONE:
        raise DataError("no history, and the date is too far ahead for the forecast alone")
    table = WeatherTable(request, display, source, sample, len(years), min(years, default=0), max(years, default=0),
                         forecast, weight if sample else 1.0, tolerance, last, len(known))
    if airport is not None and airport.temperatures and dimension == "temperature":
        high, low = (table._show(from_canonical(t, display)) for t in (max(airport.temperatures), min(airport.temperatures)))
        table.notes.append(f"Airport reports {request.icao}, last 48 hours: highest {high}, lowest {low} {display}.")
    return table
