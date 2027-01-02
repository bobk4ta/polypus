"""
Second research source: Exa search (https://docs.exa.ai/reference/search), next
to Tavily (see polypus._run_news_research in main.py).

- Free plan: $10 of credits a month, no card. Only "lite" search with
  highlights is used: $4 per 1,000 requests for up to 10 results, highlights
  included (two requests on 2026-11-11 each reported costDollars.total 0.004).
  Never Answer, deep search, research, monitors, summaries or page text: every
  request body is built here, and RunGuards checks every request to api.exa.ai
  before it is sent (lite_search_problem).
- Per question: one news search over the last LATEST_DAYS days (category
  "news") and one general search for background.
- Any error (auth, 402, 429, other 4xx, 5xx, network, malformed JSON) turns Exa
  off for the rest of the run; nothing is retried. Errors end up in
  ExaResult.errors with our own wording, never Exa's response text.

Every request is charged to the run's budget (RunGuards.try_charge_exa_search)
before it is sent; a refused charge means no request.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any, Callable
from urllib.parse import urlsplit

import httpx

from free_news import MAX_EXCERPT_CHARS, NewsItem, select_items
from tavily_news import parse_published_date

logger = logging.getLogger(__name__)

EXA_URL = "https://api.exa.ai/search"
EXA_TIMEOUT = 30.0
LATEST_DAYS = 14
MAX_RESULTS_PER_SEARCH = 8  # the lite price covers up to 10
HIGHLIGHT_CHARS = 1200
MAX_ITEMS = 10
MAX_LATEST_ITEMS = 6
# Dashboard price on 2026-11-11: lite search $4 per 1,000 requests.
USD_PER_SEARCH = 0.004

_ERROR_LABELS = {
    400: "bad request",
    401: "invalid or missing API key",
    402: "payment required / credits used up",
    403: "forbidden",
    429: "rate limited",
}

ALLOWED_BODY_KEYS = {"query", "type", "numResults", "category", "startPublishedDate", "contents"}
REQUIRED_CONTENTS = {"highlights": {"maxCharacters": HIGHLIGHT_CHARS}}


class ExaError(Exception):
    """An Exa request failed; Exa is off for the rest of the run."""


def lite_search_problem(path: str, body: Any) -> str | None:
    """Why a request to api.exa.ai isn't an allowed lite search with highlights, or None."""
    if path != "/search":
        return f"only /search is allowed, not {path}"
    if not isinstance(body, dict):
        return "body is not a JSON object"
    extra = set(body) - ALLOWED_BODY_KEYS
    if extra:
        return f"unexpected parameters {sorted(extra)}"
    if body.get("type") != "lite":
        return "type must be 'lite'"
    results = body.get("numResults")
    if type(results) is not int or not 1 <= results <= 10:
        return "numResults must be 1-10 (more costs extra)"
    if body.get("contents") != REQUIRED_CONTENTS:
        return f"contents must be {REQUIRED_CONTENTS!r} (no text, summary or live crawl)"
    if "category" in body and body["category"] != "news":
        return "category must be 'news'"
    return None


def search_body(query: str, kind: str, today: date) -> dict[str, Any]:
    """Request body for the news (last LATEST_DAYS days) or background search."""
    body: dict[str, Any] = {
        "query": query,
        "type": "lite",
        "numResults": MAX_RESULTS_PER_SEARCH,
        "contents": {"highlights": {"maxCharacters": HIGHLIGHT_CHARS}},
    }
    if kind == "latest":
        body["category"] = "news"
        body["startPublishedDate"] = f"{(today - timedelta(days=LATEST_DAYS)).isoformat()}T00:00:00.000Z"
    return body


def describe_search(body: dict[str, Any]) -> str:
    scope = "news" if body.get("category") == "news" else "general"
    if body.get("startPublishedDate"):
        scope += f" since {body['startPublishedDate'][:10]}"
    return f"{scope}: `{body['query']}`"


def _excerpt(highlights: Any) -> str:
    parts = [str(h) for h in highlights] if isinstance(highlights, list) else []
    text = " ".join(" … ".join(parts).split())
    if len(text) > MAX_EXCERPT_CHARS:
        text = text[:MAX_EXCERPT_CHARS].rsplit(" ", 1)[0] + " …"
    return text


def parse_exa_response(status: int, body: str, kind: str) -> tuple[list[NewsItem], float]:
    """Exa search JSON -> (items in Exa's order, reported cost in dollars). Raises ExaError."""
    if status != 200:
        label = _ERROR_LABELS.get(status, "server error" if status >= 500 else "error")
        raise ExaError(f"Exa HTTP {status} ({label})")
    try:
        data = json.loads(body)
    except ValueError:
        raise ExaError("Exa returned invalid JSON") from None
    if not isinstance(data, dict) or not isinstance(data.get("results"), list):
        raise ExaError("Exa returned unexpected JSON")
    items = []
    for result in data["results"]:
        if not isinstance(result, dict):
            continue
        url = str(result.get("url") or "").strip()
        title = " ".join(str(result.get("title") or "").split())
        if not title or not url.startswith(("https://", "http://")):
            continue
        items.append(
            NewsItem(
                title=title,
                url=url,
                domain=(urlsplit(url).hostname or "").lower().removeprefix("www."),
                date=parse_published_date(result.get("publishedDate")),
                kind=kind,
                rank=len(items),
                text=_excerpt(result.get("highlights")),
            )
        )
    cost = data.get("costDollars")
    try:
        reported = float(cost.get("total")) if isinstance(cost, dict) else USD_PER_SEARCH
    except (TypeError, ValueError):
        reported = USD_PER_SEARCH
    return items, reported


def format_research(items: list[NewsItem]) -> str:
    lines = ["Here are the relevant news articles and web pages (Exa search):", ""]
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
class ExaResult:
    items: list[NewsItem] = field(default_factory=list)
    searches: list[tuple[str, str]] = field(default_factory=list)  # (kind, description)
    errors: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return format_research(self.items) if self.items else ""


class ExaResearcher:
    """One per run: remembers whether Exa was turned off, and what the run's searches cost."""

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
        self.cost_usd = 0.0

    async def research(self, news_query: str, background_query: str) -> ExaResult:
        result = ExaResult()
        found: dict[str, list[NewsItem]] = {"latest": [], "archive": []}
        async with httpx.AsyncClient(
            transport=self._transport,
            headers={"x-api-key": self._api_key},
            follow_redirects=False,
            timeout=EXA_TIMEOUT,
        ) as client:
            for kind, query in (("latest", news_query), ("archive", background_query)):
                if not query:
                    continue
                if self.disabled_reason is not None:
                    break
                if not self._try_charge():
                    result.errors.append("Exa search cap reached")
                    break
                found[kind] = await self._search(client, search_body(query, kind, self._today()), kind, result)
        result.items = select_items(
            found["latest"], found["archive"], terms=[], limit=MAX_ITEMS, max_latest=MAX_LATEST_ITEMS
        )
        logger.info(
            f"Exa: {len(result.items)} items from {len(result.searches)} search(es), errors: {result.errors}"
        )
        return result

    async def follow_up(self, searches: list[tuple[str, str]], seen: set[str]) -> ExaResult:
        """
        Step 38: the one or two searches the digests asked for, as (kind, query) with kind "latest" or "archive".
        Pages already `seen` (addresses without a final "/") are left out.
        """
        result = ExaResult()
        found: dict[str, list[NewsItem]] = {"latest": [], "archive": []}
        async with httpx.AsyncClient(
            transport=self._transport, headers={"x-api-key": self._api_key}, follow_redirects=False, timeout=EXA_TIMEOUT,
        ) as client:
            for kind, query in searches:
                if self.disabled_reason is not None or not self._try_charge():
                    break
                found[kind] += await self._search(client, search_body(query, kind, self._today()), kind, result)
        fresh = {kind: [item for item in items if item.url.rstrip("/") not in seen] for kind, items in found.items()}
        result.items = select_items(
            fresh["latest"], fresh["archive"], terms=[], limit=MAX_ITEMS, max_latest=MAX_LATEST_ITEMS
        )
        return result

    async def _search(
        self, client: httpx.AsyncClient, body: dict[str, Any], kind: str, result: ExaResult
    ) -> list[NewsItem]:
        result.searches.append((kind, describe_search(body)))
        try:
            response = await client.post(EXA_URL, json=body)
            items, cost = parse_exa_response(response.status_code, response.text, kind)
        except (httpx.HTTPError, ExaError) as e:
            reason = str(e) if isinstance(e, ExaError) else f"Exa {e.__class__.__name__}"
            result.errors.append(reason)
            self.disabled_reason = reason
            logger.warning(f"Exa is off for the rest of this run: {reason}")
            return []
        self.cost_usd += cost
        if items:
            self.searches_with_results += 1
        else:
            self.searches_without_results += 1
            result.errors.append(f"no {kind} results for `{body['query']}`")
        return items

    def status(self) -> str:
        """For the job summary and log."""
        total = self.searches_with_results + self.searches_without_results
        cost = f"; reported cost ${self.cost_usd:.3f}"
        if self.disabled_reason is not None:
            return (
                f"FAILED ({self.disabled_reason}); turned off for the rest of the run after "
                f"{total} successful search(es){cost}"
            )
        if self.searches_with_results:
            return f"WORKING ({self.searches_with_results} of {total} search(es) returned results){cost}"
        return f"NO RESULTS ({total} search(es)){cost}" if total else "no searches"
