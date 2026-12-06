"""
Free news research without API keys or accounts, the last resort when neither
AskNews nor Tavily produced research (see polypus._run_news_research in main.py).

- Article search: the GDELT DOC 2.0 API (mode=ArtList, JSON), English sources,
  a recent window for the latest-news query and GDELT's full rolling 3-month
  window for the archive query. GDELT's terms allow "unlimited and
  unrestricted use ... without fee" with a citation and link to
  https://www.gdeltproject.org/; the API answers 429 "Please limit requests to
  one every 5 seconds", so requests are spaced GDELT_MIN_INTERVAL apart.
- Readable text of the top ARTICLE_TEXT_ITEMS articles, only where the site's
  robots.txt (RFC 9309 longest match) allows our user agent, with a strict
  timeout and size cap; any problem just leaves that article as a headline.
  No paywall workarounds: one plain GET, and a redirect to another host is
  not followed.

Google News RSS (news.google.com/rss/search) was evaluated on 2026-11-02 and
dropped: news.google.com/robots.txt disallows everything except the home,
topics, stories and publications pages for all user agents.

With single_attempt (how main.py uses it since v4, because GDELT answered 429
to every request from both this Mac and GitHub's network), each question gets
one GDELT request: the latest-news query, no retry, no shorter-query fallback
and no archive search.

Every HTTP request is charged to the run's budget (RunGuards.try_charge_news_request)
before it is sent; a refused charge means no request. Nothing here raises to
the caller for a source problem: errors end up in FreeNewsResult.errors.
"""
from __future__ import annotations

import asyncio
import collections
import html
import json
import logging
import re
import time
from dataclasses import dataclass, field
from datetime import datetime
from html.parser import HTMLParser
from typing import Any, Callable
from urllib.parse import parse_qsl, unquote, urlencode, urljoin, urlsplit, urlunsplit

import httpx

logger = logging.getLogger(__name__)

USER_AGENT = "polypus-metaculus-bot/3.0 (Metaculus forecasting bot 'polypus'; low-volume news research)"
# Product token matched against robots.txt user-agent lines.
ROBOTS_AGENT = "polypus-metaculus-bot"

GDELT_URL = "https://api.gdeltproject.org/api/v2/doc/doc"
GDELT_CITATION = "The GDELT Project, https://www.gdeltproject.org/"
GDELT_MIN_INTERVAL = 6.0  # seconds between GDELT requests (GDELT asks for >= 5)
GDELT_TIMEOUT = 20.0
GDELT_MAX_RECORDS = 25
LATEST_DAYS = 14
LATEST_TIMESPAN = f"{LATEST_DAYS}d"
ARCHIVE_TIMESPAN = "3months"  # the DOC API only searches the last 3 months
ARCHIVE_LABEL = "last 3 months"
# Retry 429 / 5xx / network errors after these waits; then GDELT is off for the run.
RETRY_DELAYS = (15.0, 45.0)
# Keywords ANDed per GDELT query; with no results, one retry with the first few.
MAX_QUERY_TERMS = 6
FALLBACK_QUERY_TERMS = 3

MAX_ITEMS = 10
MAX_LATEST_ITEMS = 6
ARTICLE_TEXT_ITEMS = 3
ARTICLE_TIMEOUT = 10.0
ARTICLE_TOTAL_TIMEOUT = 20.0
MAX_ARTICLE_BYTES = 2_000_000
MAX_ROBOTS_BYTES = 500_000
MAX_EXCERPT_CHARS = 1500
MIN_ARTICLE_TEXT_CHARS = 300

_STOPWORDS = {
    "a", "about", "after", "against", "all", "an", "and", "any", "are", "as", "at", "be",
    "before", "between", "by", "can", "could", "did", "does", "for", "from", "has", "have",
    "how", "if", "in", "into", "is", "it", "its", "latest", "near", "news", "not",
    "of", "on", "or", "over", "recent", "since", "than", "that", "the", "their", "this",
    "to", "under", "update", "updates", "was", "were", "what", "when", "whether", "which",
    "who", "will", "with", "would", "within", "without",
}


class NewsSourceError(Exception):
    """A source failed. `transient` (429, 5xx, network) turns the source off for the run."""

    def __init__(self, message: str, transient: bool = False) -> None:
        super().__init__(message)
        self.transient = transient


class _BudgetReached(Exception):
    pass


@dataclass
class NewsItem:
    title: str
    url: str
    domain: str
    date: str  # YYYY-MM-DD (GDELT "seendate": when GDELT first saw it; Tavily: published date)
    kind: str  # "latest" or "archive"
    rank: int  # position in the source's relevance-sorted results
    text: str = ""  # readable-text excerpt (fetched page, or Tavily's snippets)


@dataclass
class FreeNewsResult:
    items: list[NewsItem] = field(default_factory=list)
    # (kind, GDELT query string) for every search sent
    searches: list[tuple[str, str]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    requests: int = 0

    @property
    def text(self) -> str:
        return format_research(self.items) if self.items else ""

    @property
    def articles_with_text(self) -> int:
        return sum(1 for item in self.items if item.text)


############################## GDELT ##############################


def gdelt_keywords(query: str) -> list[str]:
    """Distinctive words of an LLM-written query, in order (GDELT ANDs them)."""
    keywords: list[str] = []
    seen: set[str] = set()
    for word in re.findall(r"[A-Za-z0-9]+(?:[.'’][A-Za-z0-9]+)*", query):
        word = re.sub(r"['’]s$", "", word).replace(".", "").replace("'", "").replace("’", "")
        lower = word.lower()
        # GDELT rejects keywords shorter than 3 characters.
        if len(word) < 3 or lower in _STOPWORDS or lower in seen:
            continue
        seen.add(lower)
        keywords.append(word)
    return keywords


def gdelt_query(keywords: list[str]) -> str:
    return " ".join(keywords) + " sourcelang:english"


def _clean_title(title: str) -> str:
    title = html.unescape(re.sub(r"\s+", " ", title)).strip()
    # GDELT titles often have a space before punctuation ("simple , right ?").
    return re.sub(r"\s+([,.;:?!%])", r"\1", title)


def parse_gdelt_response(status: int, body: str, kind: str) -> list[NewsItem]:
    """GDELT ArtList JSON -> items. Raises NewsSourceError for errors."""
    # Not the response text: GDELT's 429 text has a contact address, and
    # errors end up in the posted comment.
    if status == 429:
        raise NewsSourceError("GDELT HTTP 429 (rate limited)", transient=True)
    if status >= 500:
        raise NewsSourceError(f"GDELT HTTP {status}", transient=True)
    if status != 200:
        raise NewsSourceError(f"GDELT HTTP {status}: {body.strip()[:120]}")
    stripped = body.strip()
    if not stripped:
        return []
    try:
        data = json.loads(stripped, strict=False)
    except ValueError:
        # Query problems come back as 200 with a plain-text message.
        raise NewsSourceError(f"GDELT error: {stripped[:200]}") from None
    if not isinstance(data, dict):
        raise NewsSourceError("GDELT returned unexpected JSON")
    items = []
    for article in data.get("articles") or []:
        if not isinstance(article, dict):
            continue
        url = str(article.get("url") or "").strip()
        title = _clean_title(str(article.get("title") or ""))
        if not title or not url.startswith(("https://", "http://")):
            continue
        language = str(article.get("language") or "English")
        if language.lower() != "english":
            continue
        date = ""
        seen = str(article.get("seendate") or "")
        try:
            date = datetime.strptime(seen, "%Y%m%dT%H%M%SZ").strftime("%Y-%m-%d")
        except ValueError:
            pass
        domain = str(article.get("domain") or "") or (urlsplit(url).hostname or "")
        items.append(NewsItem(title, url, domain, date, kind, rank=len(items)))
    return items


############################## DEDUPLICATION AND SELECTION ##############################


def normalize_url(url: str) -> str:
    parts = urlsplit(url.strip())
    host = (parts.hostname or "").lower().removeprefix("www.")
    query = urlencode(
        [(k, v) for k, v in parse_qsl(parts.query) if not k.lower().startswith("utm_")]
    )
    return urlunsplit(("", host, parts.path.rstrip("/"), query, ""))


def normalize_title(title: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", title.lower()).split())


def dedupe(items: list[NewsItem]) -> list[NewsItem]:
    """Keep the first item for each URL and each title."""
    seen_urls: set[str] = set()
    seen_titles: set[str] = set()
    unique = []
    for item in items:
        url, title = normalize_url(item.url), normalize_title(item.title)
        if url in seen_urls or (title and title in seen_titles):
            continue
        seen_urls.add(url)
        seen_titles.add(title)
        unique.append(item)
    return unique


def select_items(
    latest: list[NewsItem],
    archive: list[NewsItem],
    terms: list[str],
    limit: int = MAX_ITEMS,
    max_latest: int = MAX_LATEST_ITEMS,
) -> list[NewsItem]:
    """
    Deduplicate (latest news wins), then rank each list by how many query
    keywords the title contains, ties by GDELT's relevance order. Up to
    `max_latest` latest items, the rest background, filled from either list.
    """
    unique = dedupe(latest + archive)
    wanted = {t.lower() for t in terms}

    def key(item: NewsItem) -> tuple[int, int]:
        words = set(normalize_title(item.title).split())
        return (-len(wanted & words), item.rank)

    ranked_latest = sorted((i for i in unique if i.kind == "latest"), key=key)
    ranked_archive = sorted((i for i in unique if i.kind == "archive"), key=key)
    picked = ranked_latest[:max_latest]
    picked += ranked_archive[: limit - len(picked)]
    picked += ranked_latest[max_latest:][: limit - len(picked)]
    return sorted(picked, key=lambda i: (i.kind != "latest", key(i)))


def format_research(items: list[NewsItem]) -> str:
    lines = [
        f"Here are the relevant news articles (free news search; data: {GDELT_CITATION}):",
        "",
    ]
    for kind, heading in (
        ("latest", f"Latest news (last {LATEST_DAYS} days)"),
        ("archive", f"Background ({ARCHIVE_LABEL})"),
    ):
        group = [item for item in items if item.kind == kind]
        if not group:
            continue
        lines += [f"*{heading}:*", ""]
        for item in group:
            lines.append(f"**{item.title}**")
            if item.text:
                lines.append(item.text)
            lines.append(f"Date (first seen by GDELT): {item.date or 'unknown'}")
            lines.append(f"Source: [{item.domain}]({item.url})")
            lines.append("")
    return "\n".join(lines)


############################## ROBOTS.TXT AND ARTICLE TEXT ##############################


def _robots_pattern_matches(pattern: str, path: str) -> bool:
    anchored = pattern.endswith("$")
    body = pattern[:-1] if anchored else pattern
    regex = "^" + ".*".join(re.escape(part) for part in body.split("*")) + ("$" if anchored else "")
    return re.match(regex, path) is not None


def robots_allows(robots_txt: str, url: str, agent: str = ROBOTS_AGENT) -> bool:
    """
    RFC 9309: the groups naming our product token (else the "*" groups),
    longest matching rule wins, Allow wins a tie, no matching rule = allowed.
    """
    groups: list[tuple[list[str], list[tuple[bool, str]]]] = []
    agents: list[str] = []
    rules: list[tuple[bool, str]] = []
    in_rules = False
    for raw in robots_txt.splitlines():
        line = raw.split("#", 1)[0].strip()
        if ":" not in line:
            continue
        key, value = (part.strip() for part in line.split(":", 1))
        key = key.lower()
        if key == "user-agent":
            if in_rules:
                groups.append((agents, rules))
                agents, rules, in_rules = [], [], False
            agents.append(value.lower())
        elif key in ("allow", "disallow") and agents:
            in_rules = True
            if value:
                rules.append((key == "allow", unquote(value)))
    if agents:
        groups.append((agents, rules))

    agent = agent.lower()
    applicable = [rule for names, group in groups if agent in names for rule in group]
    if not any(agent in names for names, _ in groups):
        applicable = [rule for names, group in groups if "*" in names for rule in group]

    parts = urlsplit(url)
    path = unquote(parts.path or "/") + (f"?{parts.query}" if parts.query else "")
    if path == "/robots.txt":
        return True
    best, allowed = -1, True
    for allow, pattern in applicable:
        if _robots_pattern_matches(pattern, path) and (
            len(pattern) > best or (len(pattern) == best and allow)
        ):
            best, allowed = len(pattern), allow
    return allowed


class _ParagraphExtractor(HTMLParser):
    _SKIP = {
        "script", "style", "noscript", "nav", "header", "footer", "aside", "form",
        "figcaption", "button", "svg", "template",
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.paragraphs: list[str] = []
        self._skip_depth = 0
        self._buffer: list[str] | None = None

    def _flush(self) -> None:
        if self._buffer is not None:
            text = " ".join("".join(self._buffer).split())
            if text:
                self.paragraphs.append(text)
        self._buffer = None

    def handle_starttag(self, tag: str, attrs: Any) -> None:
        if tag in self._SKIP:
            self._skip_depth += 1
        elif tag == "p":
            self._flush()
            self._buffer = []

    def handle_endtag(self, tag: str) -> None:
        if tag in self._SKIP and self._skip_depth:
            self._skip_depth -= 1
        elif tag == "p":
            self._flush()

    def handle_data(self, data: str) -> None:
        if self._buffer is not None and not self._skip_depth:
            self._buffer.append(data)


def extract_readable_text(page: str, max_chars: int = MAX_EXCERPT_CHARS) -> str:
    """The article's paragraphs (<p>), or "" if there is too little text (paywall, JS page)."""
    parser = _ParagraphExtractor()
    try:
        parser.feed(page)
        parser.close()
    except Exception:
        return ""
    parser._flush()
    paragraphs = [p for p in parser.paragraphs if len(p) >= 40]
    text = "\n".join(paragraphs)
    if len(text) < MIN_ARTICLE_TEXT_CHARS:
        return ""
    if len(text) > max_chars:
        text = text[:max_chars].rsplit(" ", 1)[0] + " …"
    return text


def _same_site(a: str, b: str) -> bool:
    host = lambda u: (urlsplit(u).hostname or "").lower().removeprefix("www.")  # noqa: E731
    return host(a) == host(b)


############################## RESEARCHER ##############################


class FreeNewsResearcher:
    """
    One instance per run: it keeps GDELT's request spacing, a robots.txt
    cache, and whether GDELT has been turned off after a persistent error.
    """

    def __init__(
        self,
        try_charge: Callable[[str], bool],
        transport: httpx.AsyncBaseTransport | None = None,
        sleep: Callable[[float], Any] = asyncio.sleep,
        clock: Callable[[], float] = time.monotonic,
        single_attempt: bool = False,
    ) -> None:
        self._try_charge = try_charge
        self.single_attempt = single_attempt
        self._transport = transport
        self._sleep = sleep
        self._clock = clock
        self._last_gdelt_request: float | None = None
        self._robots: dict[str, str | None] = {}
        self.gdelt_disabled_reason: str | None = None
        # Outcome of every GDELT request this run, for the job summary.
        self.gdelt_outcomes: collections.Counter[str] = collections.Counter()

    async def research(self, latest_query: str, archive_query: str) -> FreeNewsResult:
        result = FreeNewsResult()
        async with httpx.AsyncClient(
            transport=self._transport,
            headers={"User-Agent": USER_AGENT},
            follow_redirects=False,
            timeout=GDELT_TIMEOUT,
        ) as client:
            latest = await self._search(client, latest_query, LATEST_TIMESPAN, "latest", result)
            archive = []
            if not self.single_attempt:
                archive = await self._search(client, archive_query, ARCHIVE_TIMESPAN, "archive", result)
            terms = gdelt_keywords(f"{latest_query} {archive_query}")
            result.items = select_items(latest, archive, terms)
            for item in result.items[:ARTICLE_TEXT_ITEMS]:
                try:
                    item.text = await asyncio.wait_for(
                        self._article_text(client, item.url, result), ARTICLE_TOTAL_TIMEOUT
                    )
                except Exception as e:  # any problem: headline only
                    logger.info(f"No article text for {item.url}: {e!r}")
        logger.info(
            f"Free news: {len(result.items)} items ({result.articles_with_text} with text), "
            f"{result.requests} requests, errors: {result.errors}"
        )
        return result

    def _charge(self, url: str, result: FreeNewsResult) -> None:
        if not self._try_charge(url):
            raise _BudgetReached()
        result.requests += 1

    async def _search(
        self, client: httpx.AsyncClient, query: str, timespan: str, kind: str, result: FreeNewsResult
    ) -> list[NewsItem]:
        keywords = gdelt_keywords(query)
        if not keywords:
            result.errors.append(f"{kind} query has no usable keywords")
            return []
        attempts = [keywords[:MAX_QUERY_TERMS]]
        if len(keywords) > FALLBACK_QUERY_TERMS and not self.single_attempt:
            attempts.append(keywords[:FALLBACK_QUERY_TERMS])
        for terms in attempts:
            if self.gdelt_disabled_reason is not None:
                result.errors.append(f"GDELT off for this run ({self.gdelt_disabled_reason})")
                return []
            search = gdelt_query(terms)
            try:
                items = await self._gdelt(client, search, timespan, kind, result)
            except _BudgetReached:
                result.errors.append("free-news request cap reached")
                return []
            except NewsSourceError as e:
                result.errors.append(str(e))
                if e.transient:
                    self.gdelt_disabled_reason = str(e)[:120]
                    logger.warning(f"GDELT is off for the rest of this run: {e}")
                    return []
                continue  # query problem: try the shorter query
            if items:
                return items
            result.errors.append(f"no {kind} results for `{search}`")
        return []

    async def _gdelt(
        self, client: httpx.AsyncClient, search: str, timespan: str, kind: str, result: FreeNewsResult
    ) -> list[NewsItem]:
        result.searches.append((kind, search))
        params = {
            "query": search,
            "mode": "ArtList",
            "format": "json",
            "maxrecords": str(GDELT_MAX_RECORDS),
            "timespan": timespan,
        }
        last_error: NewsSourceError | None = None
        for delay in (0.0,) if self.single_attempt else (0.0, *RETRY_DELAYS):
            if delay:
                logger.info(f"GDELT retry in {delay:.0f} s after: {last_error}")
                await self._sleep(delay)
            if self._last_gdelt_request is not None:
                wait = self._last_gdelt_request + GDELT_MIN_INTERVAL - self._clock()
                if wait > 0:
                    await self._sleep(wait)
            self._charge(GDELT_URL, result)
            self._last_gdelt_request = self._clock()
            try:
                response = await client.get(GDELT_URL, params=params, timeout=GDELT_TIMEOUT)
            except httpx.HTTPError as e:
                self.gdelt_outcomes[f"network error ({e.__class__.__name__})"] += 1
                last_error = NewsSourceError(f"GDELT {e.__class__.__name__}", transient=True)
                continue
            try:
                items = parse_gdelt_response(response.status_code, response.text, kind)
            except NewsSourceError as e:
                status = response.status_code
                self.gdelt_outcomes[
                    "HTTP 429 (rate limited)" if status == 429
                    else f"HTTP {status}" if status != 200 else "query error"
                ] += 1
                if not e.transient:
                    raise
                last_error = e
                continue
            self.gdelt_outcomes["returned articles" if items else "no results"] += 1
            return items
        assert last_error is not None
        raise last_error

    def gdelt_summary(self) -> str:
        """E.g. "4 requests: 2 returned articles, 2 HTTP 429 (rate limited)"."""
        total = sum(self.gdelt_outcomes.values())
        if not total:
            return "no requests"
        parts = ", ".join(f"{n} {outcome}" for outcome, n in self.gdelt_outcomes.most_common())
        return f"{total} request(s): {parts}"

    async def _get_capped(
        self, client: httpx.AsyncClient, url: str, max_bytes: int, result: FreeNewsResult
    ) -> tuple[int, str, str]:
        """
        (status, content type, text), or for a redirect (status, Location, "").
        Raises if the body exceeds max_bytes.
        """
        self._charge(url, result)
        async with client.stream("GET", url, timeout=ARTICLE_TIMEOUT) as response:
            if response.is_redirect:
                return response.status_code, response.headers.get("location", ""), ""
            body = bytearray()
            async for chunk in response.aiter_bytes():
                body += chunk
                if len(body) > max_bytes:
                    raise ValueError(f"larger than {max_bytes} bytes")
            encoding = response.encoding or "utf-8"
            return (
                response.status_code,
                response.headers.get("content-type", ""),
                body.decode(encoding, errors="replace"),
            )

    async def _robots_txt(self, client: httpx.AsyncClient, url: str, result: FreeNewsResult) -> str | None:
        """The site's robots.txt ("" = no file, allow all); None = don't fetch from this site."""
        parts = urlsplit(url)
        origin = f"{parts.scheme}://{parts.netloc}"
        if origin in self._robots:
            return self._robots[origin]
        robots: str | None = None
        target = f"{origin}/robots.txt"
        try:
            for _ in range(3):  # RFC 9309: follow a few redirects
                status, type_or_location, text = await self._get_capped(
                    client, target, MAX_ROBOTS_BYTES, result
                )
                if 300 <= status < 400 and type_or_location:
                    target = urljoin(target, type_or_location)
                    continue
                if status == 200:
                    robots = text
                elif 400 <= status < 500 and status not in (401, 403, 429):
                    robots = ""  # no robots.txt: everything allowed
                break
        except _BudgetReached:
            raise
        except Exception as e:
            logger.info(f"robots.txt for {origin} unavailable: {e!r}")
        self._robots[origin] = robots
        return robots

    async def _article_text(self, client: httpx.AsyncClient, url: str, result: FreeNewsResult) -> str:
        try:
            for _ in range(2):  # one same-site redirect (e.g. http -> https)
                robots = await self._robots_txt(client, url, result)
                if robots is None or not robots_allows(robots, url):
                    logger.info(f"robots.txt does not allow {url}; headline only")
                    return ""
                status, type_or_location, text = await self._get_capped(
                    client, url, MAX_ARTICLE_BYTES, result
                )
                if 300 <= status < 400:
                    target = urljoin(url, type_or_location)
                    if not _same_site(url, target):
                        return ""
                    url = target
                    continue
                if status != 200 or "html" not in type_or_location.lower():
                    return ""
                return extract_readable_text(text)
        except _BudgetReached:
            return ""
        return ""
