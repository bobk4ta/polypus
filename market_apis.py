"""
Prediction-market prices from the platforms' public, keyless read APIs
(FutureEval rules: a bot may use "publicly available forecasts on questions
found on other platforms"). Used before Tavily's market search, which is now
only the fallback when these return nothing (polypus._run_news_research).

- Manifold: GET api.manifold.markets/v0/search-markets (open markets), plus
  GET /v0/market/<id> for up to MAX_MANIFOLD_DETAILS multiple-choice markets
  (the search result has no answer probabilities).
- Polymarket: GET gamma-api.polymarket.com/public-search (active events).
  Only on GitHub Actions (GITHUB_ACTIONS=true): Polymarket is blocked by court
  order in Bulgaria, so a local run never requests it and nothing works around
  that (no other host, proxy or DNS); see polymarket_allowed.
- Kalshi: GET api.elections.kalshi.com/v1/search/series, the search endpoint
  of kalshi.com's own site (undocumented, so it may change without notice).

One keyword query per question ("Nvidia stock"); a platform that finds nothing
for more than two keywords gets one retry with the first two. Prices are real
API values with the date they are from (Manifold: last trade; Polymarket: last
update; Kalshi: the live quote fetched today), so nothing is parsed out of
search snippets. Any error turns that platform off for the rest of the run;
nothing is retried and nothing here fails the run.

Every request is charged first (RunGuards.try_charge_market_request); a
refused charge means no request.
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from typing import Any, Callable, Mapping

import httpx

logger = logging.getLogger(__name__)

USER_AGENT = "polypus-metaculus-bot/5.0 (Metaculus forecasting bot 'polypus'; low-volume research)"
MARKET_TIMEOUT = 20.0
MANIFOLD_SEARCH_URL = "https://api.manifold.markets/v0/search-markets"
MANIFOLD_MARKET_URL = "https://api.manifold.markets/v0/market/"
POLYMARKET_SEARCH_URL = "https://gamma-api.polymarket.com/public-search"
KALSHI_SEARCH_URL = "https://api.elections.kalshi.com/v1/search/series"
MARKET_API_HOSTS = ("api.manifold.markets", "gamma-api.polymarket.com", "api.elections.kalshi.com")
PLATFORMS = ("Manifold", "Polymarket", "Kalshi")
POLYMARKET_SKIPPED = "skipped (local run; used only on GitHub Actions)"


def polymarket_allowed(env: Mapping[str, str] | None = None) -> bool:
    """
    True only on GitHub's runners (they set GITHUB_ACTIONS=true). Polymarket is
    blocked by court order in Bulgaria, where local runs happen, so everywhere
    else its API is skipped. Deliberately no override and no fallback route.
    """
    return (os.environ if env is None else env).get("GITHUB_ACTIONS", "") == "true"


def is_polymarket_host(host: str | None) -> bool:
    return bool(host) and (host == "polymarket.com" or host.endswith(".polymarket.com"))

MAX_MANIFOLD_MARKETS = 5
MAX_MANIFOLD_DETAILS = 2
MAX_POLYMARKET_EVENTS = 5
MAX_KALSHI_EVENTS = 3
# Markets shown per event, in the platform's order (price ladders and candidate lists stay readable).
MAX_MARKETS_PER_EVENT = 12
MAX_ANSWERS = 8
MAX_KEYWORD_CHARS = 80


class MarketError(Exception):
    """A market API request failed; that platform is off for the rest of the run."""


@dataclass
class MarketQuote:
    platform: str
    question: str
    prices: str  # "61% yes" or "$240: 19%; $260: 4%"
    price_date: str  # YYYY-MM-DD the price is from
    price_note: str  # "last trade", "last update" or "live quote"
    closes: str  # YYYY-MM-DD or ""
    url: str
    detail: str = ""  # traders / volume

    def line(self) -> str:
        parts = [
            f'{self.platform}: "{self.question}"',
            self.prices or "no price shown",
            f"price date {self.price_date or 'unknown'} ({self.price_note})",
        ]
        if self.closes:
            parts.append(f"closes {self.closes}")
        if self.detail:
            parts.append(self.detail)
        parts.append(self.url)
        return "- " + " | ".join(parts)


@dataclass
class MarketResult:
    quotes: list[MarketQuote] = field(default_factory=list)
    searches: list[tuple[str, str]] = field(default_factory=list)  # (platform, keywords)
    errors: list[str] = field(default_factory=list)
    fetched: str = ""  # YYYY-MM-DD

    @property
    def text(self) -> str:
        if not self.quotes:
            return ""
        lines = [
            f"*Prediction markets (prices from the platforms' APIs, fetched {self.fetched}):*",
            "A market here may ask about a different event, threshold or deadline than the question "
            "being forecast; each price is from the date shown. Manifold is play money and often has "
            "few traders.",
        ]
        lines += [quote.line() for quote in self.quotes]
        return "\n".join(lines) + "\n"


def _percent(value: Any) -> str | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not 0 <= number <= 1:
        return None
    percent = number * 100
    return f"{percent:.1f}%" if percent < 10 or percent > 90 else f"{percent:.0f}%"


def _traded(value: Any) -> bool:
    try:
        return float(value) > 0
    except (TypeError, ValueError):
        return False


def _day_from_ms(value: Any) -> str:
    try:
        return datetime.fromtimestamp(float(value) / 1000, tz=timezone.utc).strftime("%Y-%m-%d")
    except (TypeError, ValueError, OverflowError, OSError):
        return ""


def _day_from_iso(value: Any) -> str:
    text = str(value or "")
    return text[:10] if len(text) >= 10 and text[4] == "-" and text[7] == "-" else ""


def _clean(value: Any) -> str:
    return " ".join(str(value or "").split())


def _load(status: int, body: str, platform: str) -> Any:
    if status != 200:
        raise MarketError(f"{platform} HTTP {status}")
    try:
        return json.loads(body)
    except ValueError:
        raise MarketError(f"{platform} returned invalid JSON") from None


def manifold_answers(market: Any) -> str:
    """Answer probabilities of a multiple-choice market from GET /v0/market/<id>."""
    answers = market.get("answers") if isinstance(market, dict) else None
    if not isinstance(answers, list):
        return ""
    parts = []
    for answer in answers[:MAX_ANSWERS]:
        if isinstance(answer, dict) and _percent(answer.get("probability")) and _clean(answer.get("text")):
            parts.append(f"{_clean(answer['text'])}: {_percent(answer['probability'])}")
    if len(answers) > MAX_ANSWERS:
        parts.append(f"(+{len(answers) - MAX_ANSWERS} more answers)")
    return "; ".join(parts)


def parse_manifold_search(status: int, body: str) -> list[tuple[MarketQuote, str]]:
    """Open markets as (quote, market id); multiple-choice quotes have no prices yet."""
    data = _load(status, body, "Manifold")
    if not isinstance(data, list):
        raise MarketError("Manifold returned unexpected JSON")
    found = []
    for market in data:
        if not isinstance(market, dict) or market.get("isResolved"):
            continue
        question, url = _clean(market.get("question")), str(market.get("url") or "")
        if not question or not url.startswith("https://"):
            continue
        probability = _percent(market.get("probability"))
        detail = []
        if isinstance(market.get("uniqueBettorCount"), int):
            detail.append(f"{market['uniqueBettorCount']} traders")
        if market.get("outcomeType") not in ("BINARY", "MULTIPLE_CHOICE"):
            detail.append(f"type {market.get('outcomeType')}")
        quote = MarketQuote(
            platform="Manifold",
            question=question,
            prices=f"{probability} yes" if probability and market.get("outcomeType") == "BINARY" else "",
            price_date=_day_from_ms(market.get("lastBetTime")),
            price_note="last trade",
            closes=_day_from_ms(market.get("closeTime")),
            url=url,
            detail=", ".join(detail),
        )
        multiple_choice = market.get("outcomeType") == "MULTIPLE_CHOICE"
        found.append((quote, str(market.get("id") or "") if multiple_choice else ""))
        if len(found) >= MAX_MANIFOLD_MARKETS:
            break
    return found


def _json_list(value: Any) -> list[Any]:
    """Polymarket sends outcomes and outcomePrices as JSON text ('["Yes", "No"]')."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return []
    return value if isinstance(value, list) else []


def polymarket_prices(market: dict[str, Any]) -> str:
    """One market's prices: "17% yes" for a Yes/No market, else "Outcome: 40%; ..."."""
    outcomes, prices = _json_list(market.get("outcomes")), _json_list(market.get("outcomePrices"))
    pairs = [(str(o), _percent(p)) for o, p in zip(outcomes, prices) if _percent(p)]
    if not pairs:
        return ""
    if [o.lower() for o, _ in pairs] == ["yes", "no"]:
        return f"{pairs[0][1]} yes"
    return "; ".join(f"{o}: {p}" for o, p in pairs[:MAX_ANSWERS])


def _is_placeholder(market: dict[str, Any]) -> bool:
    """Polymarket's unnamed slots in a candidate list ("Person A" at 50%, never traded)."""
    label = _clean(market.get("groupItemTitle"))
    never_traded = not market.get("volumeNum") and market.get("lastTradePrice") is None
    return never_traded and (label.lower().startswith("person ") or polymarket_prices(market) == "50% yes")


def parse_polymarket_search(status: int, body: str, today: str) -> list[MarketQuote]:
    """One quote per open event; an event with several markets lists each market's Yes price."""
    data = _load(status, body, "Polymarket")
    events = data.get("events") if isinstance(data, dict) else None
    if events is None:
        events = []
    if not isinstance(events, list):
        raise MarketError("Polymarket returned unexpected JSON")
    quotes = []
    for event in [e for e in events if isinstance(e, dict) and not e.get("closed")][:MAX_POLYMARKET_EVENTS]:
        title, slug = _clean(event.get("title")), str(event.get("slug") or "")
        markets = [
            m for m in event.get("markets") or []
            if isinstance(m, dict) and not m.get("closed") and not _is_placeholder(m)
        ]
        if not markets:
            continue
        if len(markets) == 1:
            question = _clean(markets[0].get("question")) or title
            prices = polymarket_prices(markets[0])
        else:
            question = title or _clean(markets[0].get("question"))
            parts = []
            for market in markets[:MAX_MARKETS_PER_EVENT]:
                label = _clean(market.get("groupItemTitle")) or _clean(market.get("question"))
                price = polymarket_prices(market)
                if label and price:
                    parts.append(f"{label}: {price.removesuffix(' yes')}")
            if len(markets) > MAX_MARKETS_PER_EVENT:
                parts.append(f"(+{len(markets) - MAX_MARKETS_PER_EVENT} more markets)")
            prices = "; ".join(parts)
        if not question:
            continue
        updated = max((_day_from_iso(m.get("updatedAt")) for m in markets), default="")
        quotes.append(
            MarketQuote(
                platform="Polymarket",
                question=question,
                prices=prices,
                price_date=updated or today,
                price_note="last update" if updated else "live quote",
                closes=_day_from_iso(markets[0].get("endDate") or event.get("endDate")),
                url=f"https://polymarket.com/event/{slug}" if slug else "https://polymarket.com",
                detail="chance of Yes for each market" if len(markets) > 1 else "",
            )
        )
    return quotes


def parse_kalshi_search(status: int, body: str, today: str) -> list[MarketQuote]:
    """One quote per event: each open market's last traded Yes price (bid / ask if it never traded)."""
    data = _load(status, body, "Kalshi")
    page = data.get("current_page") if isinstance(data, dict) else None
    if page is None:
        page = []
    if not isinstance(page, list):
        raise MarketError("Kalshi returned unexpected JSON")
    quotes = []
    for event in [e for e in page if isinstance(e, dict)][:MAX_KALSHI_EVENTS]:
        title = _clean(event.get("event_title")) or _clean(event.get("series_title"))
        ticker = str(event.get("series_ticker") or "")
        markets = [m for m in event.get("markets") or [] if isinstance(m, dict) and not m.get("result")]
        prices, closes = [], ""
        # Never traded and no bid (listed at 0): not a price.
        markets = [m for m in markets if _traded(m.get("last_price_dollars")) or _traded(m.get("yes_bid_dollars"))]
        for market in markets[:MAX_MARKETS_PER_EVENT]:
            price = _percent(market.get("last_price_dollars")) if _traded(market.get("last_price_dollars")) else None
            bid, ask = _percent(market.get("yes_bid_dollars")), _percent(market.get("yes_ask_dollars"))
            if price is None and (bid is None or ask is None):
                continue
            label = _clean(market.get("yes_subtitle")) or "Yes"
            prices.append(f"{label}: {price}" if price is not None else f"{label}: bid {bid} / ask {ask}")
            closes = closes or _day_from_iso(market.get("close_ts"))
        if not title or not prices:
            continue
        if len(markets) > MAX_MARKETS_PER_EVENT:
            prices.append(f"(+{len(markets) - MAX_MARKETS_PER_EVENT} more markets)")
        subtitle = _clean(event.get("event_subtitle"))
        quotes.append(
            MarketQuote(
                platform="Kalshi",
                question=f"{title} ({subtitle})" if subtitle else title,
                prices="; ".join(prices),
                price_date=today,
                price_note="live quote",
                closes=closes,
                url=f"https://kalshi.com/markets/{ticker.lower()}" if ticker else "https://kalshi.com",
                detail="last traded chance of Yes for each market",
            )
        )
    return quotes


def shorter_keywords(keywords: str) -> str:
    """The first two keywords, or "" if there are no more than two."""
    words = keywords.split()
    return " ".join(words[:2]) if len(words) > 2 else ""


class MarketResearcher:
    """One per run: remembers which platforms were turned off, and each request's outcome."""

    def __init__(
        self,
        try_charge: Callable[[str], bool],
        transport: httpx.AsyncBaseTransport | None = None,
        today: Callable[[], date] = date.today,
        polymarket: bool | None = None,
    ) -> None:
        self._try_charge = try_charge
        self._transport = transport
        self._today = today
        # None: decided by where the run is (polymarket_allowed). Tests pass True or False.
        self.polymarket = polymarket_allowed() if polymarket is None else polymarket
        self.disabled: dict[str, str] = {}
        self.outcomes: dict[str, list[int]] = {p: [0, 0] for p in PLATFORMS}  # [with results, without]

    async def research(self, keywords: str) -> MarketResult:
        keywords = " ".join(keywords.split())[:MAX_KEYWORD_CHARS]
        result = MarketResult(fetched=self._today().isoformat())
        if not keywords:
            return result
        async with httpx.AsyncClient(
            transport=self._transport,
            headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
            follow_redirects=False,
            timeout=MARKET_TIMEOUT,
        ) as client:
            for platform in PLATFORMS:
                if platform == "Polymarket" and not self.polymarket:
                    continue  # no request, no retry, no substitute
                if platform in self.disabled:
                    result.errors.append(f"{platform} failed earlier in this run ({self.disabled[platform]})")
                    continue
                try:
                    quotes = await self._search(client, platform, keywords, result)
                    if not quotes and shorter_keywords(keywords):
                        quotes = await self._search(client, platform, shorter_keywords(keywords), result)
                except (httpx.HTTPError, MarketError) as e:
                    reason = str(e) if isinstance(e, MarketError) else f"{platform} {e.__class__.__name__}"
                    self.disabled[platform] = reason
                    result.errors.append(reason)
                    logger.warning(f"{platform} market API is off for the rest of this run: {reason}")
                    continue
                self.outcomes[platform][0 if quotes else 1] += 1
                result.quotes += quotes
        logger.info(
            f"Market APIs: {len(result.quotes)} quote(s) from {len(result.searches)} search(es), "
            f"errors: {result.errors}"
        )
        return result

    async def _get(self, client: httpx.AsyncClient, url: str, params: dict[str, str] | None = None) -> httpx.Response | None:
        if not self._try_charge(url):
            return None
        return await client.get(url, params=params)

    async def _search(
        self, client: httpx.AsyncClient, platform: str, keywords: str, result: MarketResult
    ) -> list[MarketQuote]:
        today = self._today().isoformat()
        if platform == "Manifold":
            response = await self._get(
                client, MANIFOLD_SEARCH_URL,
                {"term": keywords, "limit": str(MAX_MANIFOLD_MARKETS + 3), "filter": "open", "sort": "score"},
            )
            if response is None:
                return []
            result.searches.append((platform, keywords))
            quotes, details = [], 0
            for quote, market_id in parse_manifold_search(response.status_code, response.text):
                if market_id and details < MAX_MANIFOLD_DETAILS:
                    details += 1
                    detail = await self._get(client, MANIFOLD_MARKET_URL + market_id)
                    if detail is not None and detail.status_code == 200:
                        try:
                            quote.prices = manifold_answers(detail.json())
                        except ValueError:
                            pass
                if quote.prices:  # a market without a readable price adds nothing
                    quotes.append(quote)
            return quotes
        if platform == "Polymarket":
            response = await self._get(
                client, POLYMARKET_SEARCH_URL,
                {"q": keywords, "limit_per_type": str(MAX_POLYMARKET_EVENTS), "events_status": "active"},
            )
            if response is None:
                return []
            result.searches.append((platform, keywords))
            return parse_polymarket_search(response.status_code, response.text, today)
        response = await self._get(
            client, KALSHI_SEARCH_URL, {"query": keywords, "page_size": str(MAX_KALSHI_EVENTS + 2)}
        )
        if response is None:
            return []
        result.searches.append((platform, keywords))
        return parse_kalshi_search(response.status_code, response.text, today)

    def status(self) -> str:
        """For the job summary and log."""
        parts = []
        for platform in PLATFORMS:
            with_results, without = self.outcomes[platform]
            if platform == "Polymarket" and not self.polymarket:
                parts.append(f"Polymarket {POLYMARKET_SKIPPED}")
            elif platform in self.disabled:
                parts.append(f"{platform} FAILED ({self.disabled[platform]})")
            elif with_results or without:
                parts.append(f"{platform} {with_results} of {with_results + without} search(es) found markets")
            else:
                parts.append(f"{platform} not used")
        return "; ".join(parts)
