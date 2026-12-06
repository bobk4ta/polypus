"""
News research with the Tavily Search API (https://docs.tavily.com), used when
AskNews isn't configured or fails (see polypus._run_news_research in main.py).

- Free "Researcher" plan: 1,000 API credits a month, no card; pay-as-you-go
  must stay off. Only basic search is used (1 credit per request): every
  request body is built here with search_depth="basic" and auto_parameters
  off (auto_parameters may switch to advanced search, 2 credits), and no
  extract, crawl, map, research, answer, raw content or images. RunGuards
  also checks every request to api.tavily.com before it is sent.
- Per question: one news search over the last LATEST_DAYS days (latest-news
  query), one general web search restricted with include_domains to public
  forecasting platforms (MARKET_DOMAINS; market query, worded like a market
  title) and one general web search (archive query). Tavily's own snippets
  (`content`, up to 3 chunks of ~500 characters per result) are the article
  text, so no article pages are fetched.
- Any error (auth, 429, plan or pay-as-you-go limit 432/433, 4xx, 5xx,
  network, malformed JSON) turns Tavily off for the rest of the run; nothing
  is retried. Nothing here raises to the caller for a source problem: errors
  end up in TavilyResult.errors.

Every request is charged to the run's budget (RunGuards.try_charge_tavily_search)
before it is sent; a refused charge means no request.
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from email.utils import parsedate_to_datetime
from typing import Any, Callable
from urllib.parse import urlsplit

import httpx

from free_news import MAX_EXCERPT_CHARS, NewsItem, select_items

logger = logging.getLogger(__name__)

TAVILY_URL = "https://api.tavily.com/search"
TAVILY_TIMEOUT = 30.0
LATEST_DAYS = 14
MAX_RESULTS_PER_SEARCH = 6
MAX_ITEMS = 10
MAX_LATEST_ITEMS = 6
MAX_MARKET_ITEMS = 5
# Left out of every search: tavily.com/knowledge/company/... are Tavily's own
# company-profile pages, matched by name only (on 2026-11-04 "European Council"
# for an Article 50 query and a Toronto building firm called Blackwell for an
# Nvidia Blackwell query). exclude_domains has no credit cost (docs, 2026-11-04).
EXCLUDE_DOMAINS = ["tavily.com"]
# The market search only returns pages from these public forecasting platforms
# (FutureEval rules: a bot may use "publicly available forecasts on questions
# found on other platforms or on Metaculus itself"). Tavily matches
# subdomains (www.metaculus.com); include_domains has no credit cost.
MARKET_DOMAINS = ["polymarket.com", "kalshi.com", "manifold.markets", "metaculus.com", "gjopen.com"]
MARKET_PLATFORMS = "Polymarket, Kalshi, Manifold, Metaculus, Good Judgment Open"

# Our own wording for Tavily's documented error codes (the response text is
# not used: it can name support addresses and ends up in the posted comment).
_ERROR_LABELS = {
    400: "bad request",
    401: "invalid or missing API key",
    422: "request rejected",
    429: "rate limited",
    432: "plan usage limit reached",
    433: "pay-as-you-go limit reached",
    434: "flex tier capacity exceeded",
}

# Body keys a basic search may send, and values that must never change.
ALLOWED_BODY_KEYS = {
    "query", "search_depth", "topic", "max_results", "start_date",
    "include_published_date", "auto_parameters", "include_answer",
    "include_raw_content", "include_images", "exclude_domains", "include_domains",
}
REQUIRED_BODY_VALUES = {
    "search_depth": "basic",
    "auto_parameters": False,
    "include_answer": False,
    "include_raw_content": False,
    "include_images": False,
    "exclude_domains": EXCLUDE_DOMAINS,
}


class TavilyError(Exception):
    """A Tavily request failed; Tavily is off for the rest of the run."""


def basic_search_problem(path: str, body: Any) -> str | None:
    """Why a request to api.tavily.com isn't an allowed basic search, or None."""
    if path != "/search":
        return f"only /search is allowed, not {path}"
    if not isinstance(body, dict):
        return "body is not a JSON object"
    extra = set(body) - ALLOWED_BODY_KEYS
    if extra:
        return f"unexpected parameters {sorted(extra)}"
    for key, value in REQUIRED_BODY_VALUES.items():
        if type(body.get(key)) is not type(value) or body[key] != value:
            return f"{key} must be {value!r}"
    if "include_domains" in body and body["include_domains"] != MARKET_DOMAINS:
        return f"include_domains must be {MARKET_DOMAINS!r}"
    return None


def is_market_domain(domain: str) -> bool:
    return any(domain == d or domain.endswith(f".{d}") for d in MARKET_DOMAINS)


def search_body(query: str, kind: str, today: date) -> dict[str, Any]:
    """
    Request body for the latest-news (news, last LATEST_DAYS days), market
    (general, MARKET_DOMAINS only) or archive (general) search.
    """
    body: dict[str, Any] = {
        "query": query,
        "search_depth": "basic",
        "max_results": MAX_RESULTS_PER_SEARCH,
        "include_published_date": True,
        "auto_parameters": False,
        "include_answer": False,
        "include_raw_content": False,
        "include_images": False,
        "exclude_domains": list(EXCLUDE_DOMAINS),
    }
    if kind == "latest":
        body["topic"] = "news"
        body["start_date"] = (today - timedelta(days=LATEST_DAYS)).isoformat()
    elif kind == "market":
        body["topic"] = "general"
        body["include_domains"] = list(MARKET_DOMAINS)
    else:
        body["topic"] = "general"
    return body


def describe_search(body: dict[str, Any]) -> str:
    """E.g. "news since 2026-10-21: `query`", for the comment."""
    scope = body["topic"]
    if body.get("include_domains"):
        scope = "forecasting platforms"
    if body.get("start_date"):
        scope += f" since {body['start_date']}"
    return f"{scope}: `{body['query']}`"


def parse_published_date(value: Any) -> str:
    """Tavily's published_date ("Tue, 11 Mar 2025 17:00:00 GMT" or ISO) -> YYYY-MM-DD, else ""."""
    text = str(value or "").strip()
    if not text:
        return ""
    try:
        return parsedate_to_datetime(text).strftime("%Y-%m-%d")
    except (TypeError, ValueError, IndexError):
        pass
    try:
        return datetime.fromisoformat(text).strftime("%Y-%m-%d")
    except ValueError:
        pass
    match = re.match(r"\d{4}-\d{2}-\d{2}", text)
    return match.group(0) if match else ""


def _excerpt(content: str) -> str:
    text = " ".join(content.split())
    if len(text) > MAX_EXCERPT_CHARS:
        text = text[:MAX_EXCERPT_CHARS].rsplit(" ", 1)[0] + " …"
    return text


def parse_tavily_response(status: int, body: str, kind: str) -> list[NewsItem]:
    """Tavily search JSON -> items, in Tavily's relevance order. Raises TavilyError."""
    if status != 200:
        label = _ERROR_LABELS.get(status, "server error" if status >= 500 else "error")
        raise TavilyError(f"Tavily HTTP {status} ({label})")
    try:
        data = json.loads(body)
    except ValueError:
        raise TavilyError("Tavily returned invalid JSON") from None
    if not isinstance(data, dict) or not isinstance(data.get("results"), list):
        raise TavilyError("Tavily returned unexpected JSON")
    items = []
    for result in data["results"]:
        if not isinstance(result, dict):
            continue
        url = str(result.get("url") or "").strip()
        title = " ".join(str(result.get("title") or "").split())
        if not title or not url.startswith(("https://", "http://")):
            continue
        domain = (urlsplit(url).hostname or "").lower().removeprefix("www.")
        items.append(
            NewsItem(
                title=title,
                url=url,
                domain=domain,
                date=parse_published_date(result.get("published_date")),
                kind=kind,
                rank=len(items),
                text=_excerpt(str(result.get("content") or "")),
            )
        )
    return items


def format_research(items: list[NewsItem], market_items: list[NewsItem] | None = None) -> str:
    lines = ["Here are the relevant news articles and web pages (Tavily web search):", ""]
    if market_items:
        lines += [
            f"*Public forecasts and prediction markets ({MARKET_PLATFORMS}):*",
            "These are search snippets of forecasting-platform pages. A market or question here may "
            "ask about a different event, threshold or deadline than the question being forecast, and "
            "its price or community forecast is from the date shown, not today.",
            "",
        ]
        for item in market_items:
            lines.append(f"**{item.title}**")
            if item.text:
                lines.append(item.text)
            lines.append(f"Published / updated: {item.date or 'unknown'}")
            lines.append(f"Source: [{item.domain}]({item.url})")
            lines.append("")
    for kind, heading in (
        ("latest", f"Latest news (last {LATEST_DAYS} days)"),
        ("archive", "Background (general web search)"),
    ):
        group = [item for item in items if item.kind == kind]
        if not group:
            continue
        lines += [f"*{heading}:*", ""]
        for item in group:
            lines.append(f"**{item.title}**")
            if item.text:
                lines.append(item.text)
            lines.append(f"Published: {item.date or 'unknown'}")
            lines.append(f"Source: [{item.domain}]({item.url})")
            lines.append("")
    return "\n".join(lines)


@dataclass
class TavilyResult:
    items: list[NewsItem] = field(default_factory=list)
    # From the market search (MARKET_DOMAINS only); not in `items`.
    market_items: list[NewsItem] = field(default_factory=list)
    # (kind, description) for every search sent
    searches: list[tuple[str, str]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        if not self.items and not self.market_items:
            return ""
        return format_research(self.items, self.market_items)


class TavilyResearcher:
    """
    One instance per run: it remembers whether Tavily was turned off after an
    error, and counts each search's outcome for the job summary.
    """

    def __init__(
        self,
        api_key: str,
        try_charge: Callable[[], bool],
        transport: httpx.AsyncBaseTransport | None = None,
        today: Callable[[], date] = date.today,
    ) -> None:
        self._api_key = api_key
        self._try_charge = try_charge
        self._transport = transport
        self._today = today
        self.disabled_reason: str | None = None
        self.searches_with_results = 0
        self.searches_without_results = 0

    async def research(self, latest_query: str, archive_query: str, market_query: str = "") -> TavilyResult:
        """Latest news, then the market search (if a market query is given), then background."""
        result = TavilyResult()
        found: dict[str, list[NewsItem]] = {"latest": [], "market": [], "archive": []}
        searches = [("latest", latest_query), ("market", market_query), ("archive", archive_query)]
        async with httpx.AsyncClient(
            transport=self._transport,
            headers={"Authorization": f"Bearer {self._api_key}"},
            follow_redirects=False,
            timeout=TAVILY_TIMEOUT,
        ) as client:
            for kind, query in searches:
                if not query:
                    continue
                if self.disabled_reason is not None:  # an earlier search failed
                    break
                if not self._try_charge():
                    result.errors.append("Tavily search cap reached")
                    break
                found[kind] = await self._search(client, search_body(query, kind, self._today()), kind, result)
        # Tavily already ranks by relevance; no keyword re-ranking. include_domains
        # should already restrict the market search; anything else is dropped.
        result.market_items = [i for i in found["market"] if is_market_domain(i.domain)][:MAX_MARKET_ITEMS]
        market_urls = {i.url for i in result.market_items}
        result.items = select_items(
            [i for i in found["latest"] if i.url not in market_urls],
            [i for i in found["archive"] if i.url not in market_urls],
            terms=[], limit=MAX_ITEMS, max_latest=MAX_LATEST_ITEMS,
        )
        logger.info(
            f"Tavily: {len(result.items)} items + {len(result.market_items)} market pages from "
            f"{len(result.searches)} search(es), "
            f"errors: {result.errors}"
        )
        return result

    async def _search(
        self, client: httpx.AsyncClient, body: dict[str, Any], kind: str, result: TavilyResult
    ) -> list[NewsItem]:
        result.searches.append((kind, describe_search(body)))
        try:
            response = await client.post(TAVILY_URL, json=body)
            items = parse_tavily_response(response.status_code, response.text, kind)
        except (httpx.HTTPError, TavilyError) as e:
            reason = str(e) if isinstance(e, TavilyError) else f"Tavily {e.__class__.__name__}"
            result.errors.append(reason)
            self.disabled_reason = reason
            logger.warning(f"Tavily is off for the rest of this run: {reason}")
            return []
        if items:
            self.searches_with_results += 1
        else:
            self.searches_without_results += 1
            result.errors.append(f"no {kind} results for `{body['query']}`")
        return items

    def status(self) -> str:
        """For the job summary and log."""
        total = self.searches_with_results + self.searches_without_results
        if self.disabled_reason is not None:
            return (
                f"FAILED ({self.disabled_reason}); turned off for the rest of the run after "
                f"{total} successful search(es)"
            )
        if self.searches_with_results:
            return f"WORKING ({self.searches_with_results} of {total} search(es) returned results)"
        return f"NO RESULTS ({total} search(es))" if total else "no searches"
