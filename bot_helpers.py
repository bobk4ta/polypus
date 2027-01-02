"""
Runtime helpers for the template bot: environment validation, startup/result
banners, and suppression of noisy upstream warnings.

Kept separate from main.py so that file can focus on the bot's forecasting
logic.
"""
from __future__ import annotations

import logging
import os
import sys
import warnings
from typing import Any, Mapping, Sequence

import tournament
from providers import ProviderRegistry, provider_of


# Placeholder values shipped in .env.template. If a real env var still equals
# one of these the user forgot to replace it; we'd rather fail loudly here than
# inside the SDK three layers down.
_PLACEHOLDER_ENV_VALUES = {
    "1234567890",
    "REPLACE_ME",
    "your-token-here",
    "your-api-key-here",
}


def _is_real_env(name: str) -> bool:
    val = os.getenv(name)
    return bool(val and val.strip() and val.strip() not in _PLACEHOLDER_ENV_VALUES)


def silence_noisy_dependencies() -> None:
    """
    Quiet warnings from transitive deps that fire on import and confuse new
    users. Must be called *before* importing forecasting_tools.
    """
    warnings.filterwarnings(
        "ignore", message=r".*does not support cost tracking.*"
    )
    logging.getLogger("forecasting_tools.ai_models.model_tracker").setLevel(
        logging.ERROR
    )
    # Streamlit installs its own logger hierarchy; suppress via its own API.
    try:
        from streamlit.logger import set_log_level

        set_log_level("error")
    except ImportError:
        pass
    # LiteLLM is verbose at INFO; its WARNING level is enough for us.
    litellm_logger = logging.getLogger("LiteLLM")
    litellm_logger.setLevel(logging.WARNING)
    litellm_logger.propagate = False


def check_environment(strict: bool = True) -> None:
    """
    Verify METACULUS_TOKEN is set; warn if no LLM key is configured. On
    failure with strict=True, exits the process with a non-zero status.
    """
    problems: list[str] = []

    if not _is_real_env("METACULUS_TOKEN"):
        problems.append(
            "METACULUS_TOKEN is missing or still a placeholder. "
            "Get one at https://www.metaculus.com/futureeval/participate/"
        )

    # main.py pins every model to a free OpenRouter model, so the key is
    # required. (The Metaculus LLM proxy, llm-proxy.metaculus.com, no longer
    # resolves in DNS as of 2026-10-27.)
    if not _is_real_env("OPENROUTER_API_KEY"):
        problems.append(
            "OPENROUTER_API_KEY is missing or still a placeholder. "
            "Create a free key at https://openrouter.ai/settings/keys"
        )

    if problems:
        print("❌  Setup problems:")
        for p in problems:
            print(f"    • {p}")
        if strict:
            sys.exit(1)


class LlmCallBudgetExceeded(BaseException):
    """
    BaseException (not Exception) so the retry and error-collecting layers in
    forecasting-tools, which catch Exception, don't swallow or retry it.
    """


class NonFreeModelRefused(BaseException):
    """Raised before any call to a model that isn't a free OpenRouter model."""


class MetaculusRateLimited(BaseException):
    """Raised on any 429 from Metaculus. BaseException so nothing retries it."""


class MetaculusWriteRefused(BaseException):
    """Raised before any non-GET Metaculus request in a read-only run (--research-only, --no-post)."""


class ScoredTournamentRefused(BaseException):
    """Raised before forecasting on a project outside ALLOWED_PROJECTS."""


class AskNewsBudgetExceeded(BaseException):
    """Raised before an AskNews request that would exceed the per-run cap or isn't a news search."""


class TavilyRequestRefused(BaseException):
    """
    Raised before a request to api.tavily.com that wasn't charged with
    try_charge_tavily_search or isn't a basic search (1 credit). Only a bug
    can trigger it, so it fails the run.
    """


class DataRequestRefused(Exception):
    """Raised before a request to a measured-data host that try_charge_data_request did not count."""


class PageRequestRefused(Exception):
    """Raised before a source-page request (source_pages.py) that try_charge_page_request did not count."""


class PolymarketRequestRefused(Exception):
    """
    Raised before any request to a polymarket.com host outside GitHub Actions
    (market_apis.polymarket_allowed): Polymarket is court-blocked in Bulgaria
    and local runs never request it. An ordinary Exception: the caller treats
    it like any failed request; market_apis.py never gets this far.
    """


class ExaRequestRefused(BaseException):
    """
    Raised before a request to api.exa.ai that wasn't charged with
    try_charge_exa_search or isn't a lite search with highlights ($0.004).
    Only a bug can trigger it, so it fails the run.
    """


# AskNews bills news searches in "calls": 1 for the last 48 hours ("latest
# news"), 5 for anything that reaches the archive (historical=true or any
# other strategy, e.g. "news knowledge"). Other endpoints (deep research,
# chat) are refused outright.
ASKNEWS_LATEST_NEWS_COST = 1
ASKNEWS_ARCHIVE_COST = 5


def asknews_request_cost(path: str, params: dict[str, str]) -> int:
    if path != "/v1/news/search":
        raise AskNewsBudgetExceeded(
            f"Refusing AskNews request to {path}: only /v1/news/search is allowed"
        )
    historical = params.get("historical", "false").lower() == "true"
    if params.get("strategy") == "latest news" and not historical:
        return ASKNEWS_LATEST_NEWS_COST
    return ASKNEWS_ARCHIVE_COST


# The only projects the bot may forecast on unless ALLOW_SCORED_TOURNAMENTS=1.
# Keeps it out of the scored bot tournaments (FutureEval, MiniBench, Market
# Pulse). Step 33: the Cup entry follows the CUP_PROJECT setting (set_cup_project,
# after tournament.check_cup_project); 33108 until it is set.
ALLOWED_PROJECTS: dict[int, str] = {
    32977: "bot-testing-area",
    33108: "metaculus-cup-fall-2026",
}


# Step 26 (owner's decision of 2026-12-01): the lock is lifted for MiniBench only, and
# only through the MiniBench path (`main.py --mode minibench`, require_minibench_question
# below). ALLOWED_PROJECTS does not change, so --post-id, --research-only, --no-post, the
# Cup and test-question runs still refuse MiniBench, and the FutureEval seasonal
# tournaments stay refused everywhere, including on the MiniBench path.
MINIBENCH_SLUG = "minibench"  # always the active two-week round
# The MiniBench path's only other target: one live check of the same code on the unscored
# bot-testing-area.
MINIBENCH_TEST_TARGET = "bot-testing-area"
MINIBENCH_TARGETS = (MINIBENCH_SLUG, MINIBENCH_TEST_TARGET)
# Step 33: the targets of `--mode minibench` (the combined MiniBench and tournament run): the scheduled one
# ("minibench": MiniBench and, when enabled, the seasonal tournament) and the two live checks.
MINIBENCH_RUN_TARGETS = (*MINIBENCH_TARGETS, tournament.TEST_TARGET)
# Every FutureEval seasonal tournament (the earlier AIB seasons included): never a MiniBench project.
FUTUREEVAL_PROJECT_IDS = frozenset({32506, 32627, 32721, 32813, 32916, 33022, 33121})
_SCORED_SLUG_WORDS = ("futureeval", "aib", "market-pulse", "q1-ai", "q2-ai", "q3-ai", "q4-ai")


class MiniBenchProjectRefused(BaseException):
    """The project that the slug "minibench" names does not look like a MiniBench round."""


def minibench_project_id(default_project: Mapping[str, Any] | None) -> int:
    """
    The active MiniBench round's project id, from a post's `projects.default_project`
    as the posts listing for the slug "minibench" returns it. Fails closed unless it
    really is a MiniBench round: slug "minibench", a name starting "MiniBench", a
    question series or tournament, and never a FutureEval or allowlisted project.
    """
    project = default_project or {}
    project_id = project.get("id")
    if (
        not isinstance(project_id, int)
        or project.get("slug") != MINIBENCH_SLUG
        or not str(project.get("name") or "").startswith("MiniBench")
        or project.get("type") not in ("question_series", "tournament")
        or project_id in FUTUREEVAL_PROJECT_IDS
        or project_id in ALLOWED_PROJECTS
    ):
        raise MiniBenchProjectRefused(
            f"Refusing MiniBench: project {project_id!r} (slug {project.get('slug')!r}, type "
            f"{project.get('type')!r}) is not a MiniBench round"
        )
    return project_id


def require_minibench_question(
    page_url: str,
    default_project_id: int | None,
    tournament_slugs: Sequence[str],
    target: str,
    minibench_project: int | None,
) -> None:
    """
    The MiniBench path's lock. Target "minibench": the question's default project must
    be the active round (`minibench_project`, from minibench_project_id) and every
    tournament it is listed in must be "minibench". Target "bot-testing-area": project
    32977 only. Anything in a FutureEval tournament or with a scored-looking slug is
    refused either way. ALLOW_SCORED_TOURNAMENTS plays no part here.
    """
    if target == MINIBENCH_SLUG:
        allowed_id, allowed_slugs = minibench_project, {MINIBENCH_SLUG}
    elif target == MINIBENCH_TEST_TARGET:
        allowed_id, allowed_slugs = 32977, {MINIBENCH_TEST_TARGET}
    else:
        raise ScoredTournamentRefused(f"Refusing the MiniBench path for target {target!r}")
    scored = [s for s in tournament_slugs if any(word in s for word in _SCORED_SLUG_WORDS)]
    outside = [s for s in tournament_slugs if s not in allowed_slugs]
    if (
        allowed_id is None
        or default_project_id != allowed_id
        or default_project_id in FUTUREEVAL_PROJECT_IDS
        or scored
        or outside
    ):
        raise ScoredTournamentRefused(
            f"Refusing to forecast on {page_url} on the MiniBench path ({target}): default project "
            f"{default_project_id}, tournaments {list(tournament_slugs)}"
        )


# Step 33: the FutureEval seasonal tournament path (`main.py --mode minibench`, when TOURNAMENT_ENABLED is
# "true"), locked to the one project that tournament.check_tournament_project accepted from the
# TOURNAMENT_PROJECT setting, or to bot-testing-area for its live check (tournament.TEST_STAND_IN).
TOURNAMENT_TEST_TARGET = tournament.TEST_TARGET


def require_tournament_question(
    page_url: str,
    default_project_id: int | None,
    tournament_slugs: Sequence[str],
    project: "tournament.Project | None",
) -> None:
    """
    The seasonal tournament path's lock. `project` is what tournament.check_tournament_project returned
    (checked again here: slug and name patterns, never an allowlisted, test or MiniBench project), or the
    bot-testing-area stand-in. The question's default project must be that project and every tournament
    it is listed in must be that project's slug (a forecast counts in all of them). ALLOW_SCORED_TOURNAMENTS
    plays no part.
    """
    if project is None:
        raise ScoredTournamentRefused(f"Refusing {page_url}: no checked tournament project")
    if project.test:
        ok = project.id == tournament.TEST_PROJECT and project.slug == tournament.TEST_SLUG
    else:
        slug_m = tournament.SEASON_SLUG.fullmatch(project.slug)
        name_m = tournament.SEASON_NAME.fullmatch(project.name)
        ok = (
            slug_m is not None
            and name_m is not None
            and slug_m.group(1) == name_m.group(1).lower()
            and slug_m.group(2) == name_m.group(2)
            and project.id not in ALLOWED_PROJECTS
            and project.id not in tournament.NEVER
            and project.slug != MINIBENCH_SLUG
        )
    outside = [s for s in tournament_slugs if s != project.slug]
    if not ok or default_project_id is None or default_project_id != project.id or outside:
        raise ScoredTournamentRefused(
            f"Refusing to forecast on {page_url} on the tournament path: default project {default_project_id}, "
            f"tournaments {list(tournament_slugs)}, allowed project {project.id}"
        )


def set_cup_project(project: "tournament.Project") -> None:
    """
    Step 33: the Cup's project from the CUP_PROJECT setting, once tournament.check_cup_project accepted it:
    it replaces the Fall 2026 Cup in ALLOWED_PROJECTS (bot-testing-area stays). Checked again here.
    """
    slug_m = tournament.CUP_SLUG.fullmatch(project.slug)
    name_m = tournament.CUP_NAME.fullmatch(project.name)
    if (
        project.test
        or slug_m is None
        or name_m is None
        or slug_m.group(1) != name_m.group(1).lower()
        or slug_m.group(2) != name_m.group(2)
        or project.id in tournament.NEVER
        or project.id in FUTUREEVAL_PROJECT_IDS
    ):
        raise ScoredTournamentRefused(f"Refusing Cup project {project.id}: it does not check out as a Metaculus Cup")
    for project_id, slug in list(ALLOWED_PROJECTS.items()):
        if tournament.CUP_SLUG.fullmatch(slug):
            del ALLOWED_PROJECTS[project_id]
    ALLOWED_PROJECTS[project.id] = project.slug


def tavily_configured() -> bool:
    return _is_real_env("TAVILY_API_KEY")


def exa_configured() -> bool:
    return _is_real_env("EXA_API_KEY")


def asknews_configured() -> bool:
    """AskNews credentials are set (API key, or OAuth client ID + secret)."""
    return _is_real_env("ASKNEWS_API_KEY") or (
        _is_real_env("ASKNEWS_CLIENT_ID") and _is_real_env("ASKNEWS_SECRET")
    )


def scored_tournaments_allowed() -> bool:
    return os.getenv("ALLOW_SCORED_TOURNAMENTS", "").strip() == "1"


def require_allowed_project(project: int | str) -> None:
    """Refuse a forecast target (tournament ID or slug) outside the allowlist."""
    if scored_tournaments_allowed():
        return
    if project in ALLOWED_PROJECTS or project in ALLOWED_PROJECTS.values():
        return
    raise ScoredTournamentRefused(
        f"Refusing to forecast on project '{project}': only "
        f"{sorted(ALLOWED_PROJECTS.values())} are allowed "
        "(set ALLOW_SCORED_TOURNAMENTS=1 to override)"
    )


def require_allowed_question(
    page_url: str,
    default_project_id: int | None,
    tournament_slugs: Sequence[str],
    allow_override: bool = False,
) -> None:
    """
    Refuse a question unless its default project is allowlisted and every
    tournament it belongs to is too (a forecast counts in all of them).
    Fails closed when the project is unknown. ALLOW_SCORED_TOURNAMENTS=1 only
    counts with allow_override, which only the automated tournament mode
    passes: FutureEval forbids previewing or rerunning a bot on open scored
    questions, so --post-id, --research-only and --no-post never get it.
    """
    if allow_override and scored_tournaments_allowed():
        return
    outside = [s for s in tournament_slugs if s not in ALLOWED_PROJECTS.values()]
    if default_project_id in ALLOWED_PROJECTS and not outside:
        return
    override = (
        "set ALLOW_SCORED_TOURNAMENTS=1 to override"
        if allow_override
        else "only the automated tournament mode may forecast other projects"
    )
    raise ScoredTournamentRefused(
        f"Refusing to forecast on {page_url}: default project "
        f"{default_project_id}, tournaments {list(tournament_slugs)} are not all in "
        f"{sorted(ALLOWED_PROJECTS.values())} ({override})"
    )


class RunGuards:
    """
    Per-run safety limits, installed process-wide by monkeypatching:
    - every GeneralLlm call is counted (retries included) and refused once
      `max_llm_calls` is reached, and refused outright unless the model and
      every OpenRouter fallback in `extra_body["models"]` is an
      `openrouter/...:free` model, so nothing can reach a paid model;
    - every request to metaculus.com is counted, spaced at least
      `min_metaculus_interval` seconds apart, refused once
      `max_metaculus_requests` is reached, and a 429 aborts the run (every
      later Metaculus request is refused too); with `metaculus_read_only`
      (--research-only, --no-post) anything but a GET raises MetaculusWriteRefused
      before it is sent, so nothing can be posted;
    - every request to api.asknews.app is costed in AskNews calls (see
      `asknews_request_cost`) and refused if it would take the run past
      `max_asknews_calls`, or the current question (see
      `start_asknews_question`) past `max_asknews_calls_per_question`;
    - every free-news request (free_news.py: GDELT, robots.txt, article pages)
      is counted with `try_charge_news_request` before it is sent and refused
      past `max_news_requests` per run or, for the current question (see
      `start_news_question`), `max_news_requests_per_question`. A refusal
      only means less research; it never fails the run;
    - every Tavily search (tavily_news.py) is counted the same way with
      `try_charge_tavily_search`, capped by `max_tavily_searches` per run and
      `max_tavily_searches_per_question` (see `start_tavily_question`); a
      request to api.tavily.com that wasn't charged, or isn't a basic /search
      (1 credit), raises TavilyRequestRefused before it is sent;
    - every Exa search (exa_news.py) likewise: `try_charge_exa_search`,
      `max_exa_searches` per run and `max_exa_searches_per_question`; a request
      to api.exa.ai that wasn't charged or isn't a lite /search with highlights
      raises ExaRequestRefused;
    - every market-API request (market_apis.py: Manifold, Polymarket, Kalshi)
      is counted with `try_charge_market_request`, capped by
      `max_market_requests` per run and `max_market_requests_per_question`;
      Polymarket only on GitHub Actions: elsewhere the charge is refused and
      any httpx request to a polymarket.com host raises PolymarketRequestRefused;
    - every measured-data request (measured_data.py, step 37: weather and price
      sources) is counted with `try_charge_data_request`: its fixed hosts only,
      `max_data_requests` per run (default 0: off; only
      the workflows set a cap), 20 per question, or 45 once `widen_data_question` is called
      (the one-request-per-year fallback); any httpx request to one of those hosts
      that was not charged raises DataRequestRefused;
    - every request for a page a question names (source_pages.py, step 38) is counted
      with `try_charge_page_request`: `max_page_requests` per run (default 0: off, and the
      follow-up search with it; only the workflows set a cap), 24 per question; one that
      was not charged raises PageRequestRefused. Its log lines hold counts only;
    - every LLM call also goes through `providers` (providers.py): exact model
      allowlist, per-provider per-run and per-day caps, pacing, the Azure cost
      cap; and every httpx request is checked by
      `providers.check_http_request` (LLM hosts: allowlisted chat requests
      without tools only).
    """

    def __init__(
        self,
        max_llm_calls: int,
        max_metaculus_requests: int,
        max_asknews_calls: int = 0,
        min_metaculus_interval: float = 3.0,
        max_asknews_calls_per_question: int | None = None,
        max_news_requests: int = 0,
        max_news_requests_per_question: int | None = None,
        max_tavily_searches: int = 0,
        max_tavily_searches_per_question: int | None = None,
        metaculus_read_only: bool = False,
        providers: ProviderRegistry | None = None,
        max_exa_searches: int = 0,
        max_exa_searches_per_question: int | None = None,
        max_market_requests: int = 0,
        max_market_requests_per_question: int | None = None,
        max_data_requests: int = 0,
        max_alphavantage_per_day: int = 0,
        max_page_requests: int = 0,
    ) -> None:
        # Default: in-memory ledger, default per-run caps (tests; main.py passes one with the ledger file).
        self.providers = providers or ProviderRegistry()
        self.max_exa_searches = max_exa_searches
        self.max_exa_searches_per_question = max_exa_searches_per_question
        self.exa_searches = 0  # charged
        self.exa_requests_sent = 0
        self._exa_searches_at_question_start = 0
        self.max_market_requests = max_market_requests
        self.max_market_requests_per_question = max_market_requests_per_question
        self.market_requests = 0
        self._market_requests_at_question_start = 0
        self.max_data_requests = max_data_requests
        self.max_alphavantage_per_day = max_alphavantage_per_day
        self.data_requests = 0  # charged
        self.data_requests_sent = 0
        self._data_requests_at_question_start = 0
        self._data_question_wide = False
        self.max_page_requests = max_page_requests
        self.page_requests = 0  # charged
        self.page_requests_sent = 0
        self._page_requests_at_question_start = 0
        self.max_llm_calls = max_llm_calls
        self.max_metaculus_requests = max_metaculus_requests
        self.max_asknews_calls = max_asknews_calls
        self.min_metaculus_interval = min_metaculus_interval
        self.max_asknews_calls_per_question = max_asknews_calls_per_question
        self.max_news_requests = max_news_requests
        self.max_news_requests_per_question = max_news_requests_per_question
        self.news_requests = 0
        self._news_requests_at_question_start = 0
        self.max_tavily_searches = max_tavily_searches
        self.max_tavily_searches_per_question = max_tavily_searches_per_question
        self.metaculus_read_only = metaculus_read_only
        self.tavily_searches = 0  # charged
        self.tavily_requests_sent = 0
        self._tavily_searches_at_question_start = 0
        self.llm_calls = 0
        self.metaculus_requests = 0
        self.asknews_calls = 0
        self.budget_exceeded = False
        # Set on a Metaculus 429: the planned stop, not a cap breach.
        self.metaculus_rate_limited = False
        self._last_metaculus_request = 0.0
        self._asknews_calls_at_question_start = 0
        # Step 33: asknews_budget.Account (monthly and seasonal allotments), set by main.py; None: per-run caps only.
        self.asknews_account: Any = None

    def asknews_calls_remaining(self) -> int:
        return self.max_asknews_calls - self.asknews_calls

    def start_asknews_question(self) -> None:
        """Start counting toward max_asknews_calls_per_question (questions run one at a time)."""
        self._asknews_calls_at_question_start = self.asknews_calls

    def news_requests_remaining(self) -> int:
        return self.max_news_requests - self.news_requests

    def start_news_question(self) -> None:
        """Start counting toward max_news_requests_per_question (questions run one at a time)."""
        self._news_requests_at_question_start = self.news_requests

    def try_charge_news_request(self, url: str) -> bool:
        """Count a free-news request before it is sent; False = don't send it."""
        from urllib.parse import urlparse

        log = logging.getLogger(__name__)
        if self.news_requests >= self.max_news_requests:
            log.warning(f"Free-news request cap of {self.max_news_requests} per run reached; not sending {url}")
            return False
        question_requests = self.news_requests - self._news_requests_at_question_start
        per_question = self.max_news_requests_per_question
        if per_question is not None and question_requests >= per_question:
            log.warning(f"Free-news request cap of {per_question} per question reached; not sending {url}")
            return False
        self.news_requests += 1
        log.info(
            f"News request {self.news_requests}/{self.max_news_requests} ({urlparse(url).hostname})"
        )
        return True

    def tavily_searches_remaining(self) -> int:
        return self.max_tavily_searches - self.tavily_searches

    def start_tavily_question(self) -> None:
        """Start counting toward max_tavily_searches_per_question (questions run one at a time)."""
        self._tavily_searches_at_question_start = self.tavily_searches

    def try_charge_tavily_search(self) -> bool:
        """Count a Tavily search before it is sent; False = don't send it."""
        log = logging.getLogger(__name__)
        if self.tavily_searches >= self.max_tavily_searches:
            log.warning(f"Tavily search cap of {self.max_tavily_searches} per run reached")
            return False
        question_searches = self.tavily_searches - self._tavily_searches_at_question_start
        per_question = self.max_tavily_searches_per_question
        if per_question is not None and question_searches >= per_question:
            log.warning(f"Tavily search cap of {per_question} per question reached")
            return False
        self.tavily_searches += 1
        log.info(f"Tavily search {self.tavily_searches}/{self.max_tavily_searches}")
        return True

    def _check_tavily(self, request: Any) -> None:
        """Refuse a request to api.tavily.com unless it is a charged basic search."""
        if request.url.host != "api.tavily.com":
            return
        import json

        from tavily_news import basic_search_problem

        try:
            body = json.loads(request.content or b"null")
        except Exception:  # not JSON, or a streamed body that can't be read here
            body = None
        problem = basic_search_problem(request.url.path, body)
        if problem is None and self.tavily_requests_sent >= self.tavily_searches:
            problem = "not charged with try_charge_tavily_search"
        if problem is not None:
            self.budget_exceeded = True
            raise TavilyRequestRefused(f"Refusing Tavily request: {problem}")
        self.tavily_requests_sent += 1

    def exa_searches_remaining(self) -> int:
        return self.max_exa_searches - self.exa_searches

    def start_exa_question(self) -> None:
        self._exa_searches_at_question_start = self.exa_searches

    def try_charge_exa_search(self) -> bool:
        """Count an Exa search before it is sent; False = don't send it."""
        log = logging.getLogger(__name__)
        if self.exa_searches >= self.max_exa_searches:
            log.warning(f"Exa search cap of {self.max_exa_searches} per run reached")
            return False
        per_question = self.max_exa_searches_per_question
        if per_question is not None and self.exa_searches - self._exa_searches_at_question_start >= per_question:
            log.warning(f"Exa search cap of {per_question} per question reached")
            return False
        self.exa_searches += 1
        log.info(f"Exa search {self.exa_searches}/{self.max_exa_searches}")
        return True

    def _check_exa(self, request: Any) -> None:
        """Refuse a request to api.exa.ai unless it is a charged lite search with highlights."""
        if request.url.host != "api.exa.ai":
            return
        import json

        from exa_news import lite_search_problem

        try:
            body = json.loads(request.content or b"null")
        except Exception:
            body = None
        problem = lite_search_problem(request.url.path, body)
        if problem is None and request.method != "POST":
            problem = "only POST /search is allowed"
        if problem is None and self.exa_requests_sent >= self.exa_searches:
            problem = "not charged with try_charge_exa_search"
        if problem is not None:
            self.budget_exceeded = True
            raise ExaRequestRefused(f"Refusing Exa request: {problem}")
        self.exa_requests_sent += 1

    def market_requests_remaining(self) -> int:
        return self.max_market_requests - self.market_requests

    def start_market_question(self) -> None:
        self._market_requests_at_question_start = self.market_requests

    def try_charge_market_request(self, url: str) -> bool:
        """Count a market-API request before it is sent; False = don't send it."""
        from urllib.parse import urlparse

        from market_apis import MARKET_API_HOSTS, is_polymarket_host, polymarket_allowed

        log = logging.getLogger(__name__)
        host = urlparse(url).hostname
        if host not in MARKET_API_HOSTS:
            log.warning(f"Not a market API host: {host}")
            return False
        if is_polymarket_host(host) and not polymarket_allowed():
            log.warning("Polymarket is only requested on GitHub Actions; not sending")
            return False
        if self.market_requests >= self.max_market_requests:
            log.warning(f"Market-API request cap of {self.max_market_requests} per run reached")
            return False
        per_question = self.max_market_requests_per_question
        if per_question is not None and self.market_requests - self._market_requests_at_question_start >= per_question:
            log.warning(f"Market-API request cap of {per_question} per question reached")
            return False
        self.market_requests += 1
        log.info(f"Market-API request {self.market_requests}/{self.max_market_requests} ({host})")
        return True

    def data_requests_remaining(self) -> int:
        return self.max_data_requests - self.data_requests

    def start_data_question(self) -> None:
        self._data_requests_at_question_start = self.data_requests
        self._data_question_wide = False

    def widen_data_question(self) -> None:
        """This question needs one request per past year (weather_data's fallback)."""
        self._data_question_wide = True

    def try_charge_data_request(self, url: str) -> bool:
        """Count a measured-data request before it is sent; False = don't send it. Logs no URL: counts and host only."""
        from urllib.parse import urlparse

        import measured_data

        log = logging.getLogger(__name__)
        host = urlparse(url).hostname
        if host not in measured_data.DATA_HOSTS:
            log.warning(f"Not a measured-data host: {host}")
            return False
        if self.data_requests >= self.max_data_requests:
            log.warning(f"Measured-data request cap of {self.max_data_requests} per run reached")
            return False
        per_question = (
            measured_data.MAX_REQUESTS_PER_QUESTION_WIDE if self._data_question_wide
            else measured_data.MAX_REQUESTS_PER_QUESTION
        )
        if self.data_requests - self._data_requests_at_question_start >= per_question:
            log.warning(f"Measured-data request cap of {per_question} per question reached")
            return False
        if host == measured_data.ALPHAVANTAGE_HOST:
            ledger = self.providers.ledger
            if ledger.named_day_count("alphavantage") >= self.max_alphavantage_per_day:
                log.warning(f"Alpha Vantage cap of {self.max_alphavantage_per_day} requests a day reached")
                return False
            ledger.add_named_call("alphavantage")
        self.data_requests += 1
        log.info(f"Measured-data request {self.data_requests}/{self.max_data_requests} ({host})")
        return True

    def _check_data_host(self, request: Any) -> None:
        """Second layer: a request to a measured-data host that was not charged is never sent."""
        import measured_data

        if request.url.host not in measured_data.DATA_HOSTS or request.extensions.get("source_page"):
            return  # a page a question names may be on one of those hosts; _check_page counts it
        if self.data_requests_sent >= self.data_requests:
            self.budget_exceeded = True
            raise DataRequestRefused(f"Refusing a request to {request.url.host}: not charged")
        self.data_requests_sent += 1

    def page_requests_remaining(self) -> int:
        return self.max_page_requests - self.page_requests

    def start_page_question(self) -> None:
        self._page_requests_at_question_start = self.page_requests

    def try_charge_page_request(self) -> bool:
        """Count a source-page request before it is sent; False = don't send it. Logs counts only, never a host."""
        import source_pages

        log = logging.getLogger(__name__)
        if self.page_requests >= self.max_page_requests:
            log.warning(f"Source-page request cap of {self.max_page_requests} per run reached")
            return False
        if self.page_requests - self._page_requests_at_question_start >= source_pages.MAX_REQUESTS_PER_QUESTION:
            log.warning(f"Source-page request cap of {source_pages.MAX_REQUESTS_PER_QUESTION} per question reached")
            return False
        self.page_requests += 1
        log.info(f"Source-page request {self.page_requests}/{self.max_page_requests}")
        return True

    def _check_page(self, request: Any) -> None:
        """Second layer: a source-page request that was not charged, or is not a GET, is never sent."""
        if not request.extensions.get("source_page"):
            return
        if request.method != "GET" or self.page_requests_sent >= self.page_requests:
            self.budget_exceeded = True
            raise PageRequestRefused("Refusing a source-page request: not a GET, or not charged")
        self.page_requests_sent += 1

    @staticmethod
    def _check_polymarket(request: Any) -> None:
        """Second layer: no request of this process reaches a polymarket.com host outside GitHub Actions."""
        from market_apis import is_polymarket_host, polymarket_allowed

        if is_polymarket_host(request.url.host) and not polymarket_allowed():
            raise PolymarketRequestRefused(
                f"Refusing a request to {request.url.host}: Polymarket is only requested on GitHub Actions"
            )

    def _charge_asknews(self, url: Any) -> None:
        """Count an AskNews request before it is sent; raise if it isn't allowed."""
        if url.host != "api.asknews.app":
            return
        cost = asknews_request_cost(url.path, dict(url.params))
        if self.asknews_calls + cost > self.max_asknews_calls:
            raise AskNewsBudgetExceeded(
                f"AskNews call cap of {self.max_asknews_calls} per run reached "
                f"({self.asknews_calls} used, request costs {cost})"
            )
        question_calls = self.asknews_calls - self._asknews_calls_at_question_start
        per_question = self.max_asknews_calls_per_question
        if per_question is not None and question_calls + cost > per_question:
            raise AskNewsBudgetExceeded(
                f"AskNews call cap of {per_question} per question reached "
                f"({question_calls} used, request costs {cost})"
            )
        # Step 33: the monthly / seasonal ledger (asknews_budget.Account) has the last word: it refuses a
        # request that would pass the workflow's allotment, so the plan can never bill.
        if self.asknews_account is not None:
            reason = self.asknews_account.refusal(cost)
            if reason is not None:
                raise AskNewsBudgetExceeded(reason)
            self.asknews_account.spend(cost)
        self.asknews_calls += cost
        logging.getLogger(__name__).info(
            f"AskNews calls {self.asknews_calls}/{self.max_asknews_calls} (+{cost} for {url.path})"
        )

    @staticmethod
    def _check_free_model(model: str, litellm_kwargs: dict) -> None:
        fallbacks = (litellm_kwargs.get("extra_body") or {}).get("models") or []
        for name in [model, *fallbacks]:
            bare = name.removeprefix("openrouter/")
            if not (model.startswith("openrouter/") and bare.endswith(":free")):
                raise NonFreeModelRefused(
                    f"Refusing LLM call: '{name}' is not a free OpenRouter model"
                )

    def install(self) -> "RunGuards":
        import time
        from urllib.parse import urlparse

        import requests
        from forecasting_tools import GeneralLlm

        import providers

        guards = self
        providers.ACTIVE = self.providers

        original_llm_call = GeneralLlm._mockable_direct_call_to_model

        def charge_total(model: str) -> None:
            # Every attempt (retries included) counts toward the run's total.
            if guards.llm_calls >= guards.max_llm_calls:
                guards.budget_exceeded = True
                raise LlmCallBudgetExceeded(
                    f"LLM call cap of {guards.max_llm_calls} per run reached; aborting"
                )
            guards.llm_calls += 1
            logging.getLogger(__name__).info(
                f"LLM call {guards.llm_calls}/{guards.max_llm_calls} ({model})"
            )

        async def guarded_llm_call(llm: Any, prompt: Any) -> Any:
            # OpenRouter (and anything unknown): free models only, as before.
            # Then the provider registry: exact allowlist, caps, pacing, cost.
            if provider_of(llm.model) in ("", "openrouter"):
                guards._check_free_model(llm.model, llm.litellm_kwargs)
            return await guards.providers.call(
                llm, prompt, original_llm_call, lambda: charge_total(llm.model)
            )

        GeneralLlm._mockable_direct_call_to_model = guarded_llm_call  # type: ignore[method-assign]

        original_request = requests.Session.request

        def guarded_request(session: Any, method: str, url: str, *args: Any, **kwargs: Any) -> Any:
            host = urlparse(url).hostname or ""
            from market_apis import is_polymarket_host, polymarket_allowed

            if is_polymarket_host(host) and not polymarket_allowed():
                raise PolymarketRequestRefused(
                    f"Refusing a request to {host}: Polymarket is only requested on GitHub Actions"
                )
            if not (host == "metaculus.com" or host.endswith(".metaculus.com")):
                return original_request(session, method, url, *args, **kwargs)
            if guards.metaculus_read_only and method.upper() != "GET":
                guards.budget_exceeded = True
                raise MetaculusWriteRefused(
                    f"Refusing Metaculus {method} {urlparse(url).path}: this run is read-only"
                )
            if guards.metaculus_rate_limited:
                raise MetaculusRateLimited(
                    "Metaculus returned 429 earlier in this run; not sending more requests"
                )
            if guards.metaculus_requests >= guards.max_metaculus_requests:
                guards.budget_exceeded = True
                raise MetaculusRateLimited(
                    f"Metaculus request cap of {guards.max_metaculus_requests} per run reached"
                )
            wait = guards._last_metaculus_request + guards.min_metaculus_interval - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            guards.metaculus_requests += 1
            guards._last_metaculus_request = time.monotonic()
            response = original_request(session, method, url, *args, **kwargs)
            logging.getLogger(__name__).info(
                f"Metaculus request {guards.metaculus_requests}: {method} {urlparse(url).path} -> {response.status_code}"
            )
            if response.status_code == 429:
                guards.metaculus_rate_limited = True
                raise MetaculusRateLimited(
                    f"Metaculus returned 429 for {method} {url}; stopping without retry"
                )
            return response

        requests.Session.request = guarded_request  # type: ignore[method-assign]

        # The AskNews SDK and tavily_news.py use httpx. AskNews's OAuth token
        # endpoint (auth.asknews.app) is free and passes through uncounted.
        import httpx

        original_async_send = httpx.AsyncClient.send
        original_sync_send = httpx.Client.send

        async def guarded_async_send(client: Any, request: Any, *args: Any, **kwargs: Any) -> Any:
            guards._charge_asknews(request.url)
            guards._check_tavily(request)
            guards._check_exa(request)
            guards._check_polymarket(request)
            guards._check_data_host(request)
            guards._check_page(request)
            guards.providers.check_http_request(request)
            return await original_async_send(client, request, *args, **kwargs)

        def guarded_sync_send(client: Any, request: Any, *args: Any, **kwargs: Any) -> Any:
            guards._charge_asknews(request.url)
            guards._check_tavily(request)
            guards._check_exa(request)
            guards._check_polymarket(request)
            guards._check_data_host(request)
            guards._check_page(request)
            guards.providers.check_http_request(request)
            return original_sync_send(client, request, *args, **kwargs)

        httpx.AsyncClient.send = guarded_async_send  # type: ignore[method-assign]
        httpx.Client.send = guarded_sync_send  # type: ignore[method-assign]
        return self

    def summary(self) -> str:
        return (
            f"LLM calls: {self.llm_calls}/{self.max_llm_calls}, "
            f"Metaculus requests: {self.metaculus_requests}/{self.max_metaculus_requests}, "
            f"AskNews calls: {self.asknews_calls}/{self.max_asknews_calls}, "
            f"Tavily searches: {self.tavily_searches}/{self.max_tavily_searches}, "
            f"news requests: {self.news_requests}/{self.max_news_requests}, "
            f"Exa searches: {self.exa_searches}/{self.max_exa_searches}, "
            f"market-API requests: {self.market_requests}/{self.max_market_requests}, "
            f"measured-data requests: {self.data_requests}/{self.max_data_requests}, "
            f"source-page requests: {self.page_requests}/{self.max_page_requests}; "
            f"{self.providers.summary()}"
        )


def print_startup_banner(run_mode: str, will_publish: bool) -> None:
    publish = "publish=yes" if will_publish else "publish=no (dry run)"
    print(f"🤖  Running mode={run_mode}, {publish}\n")


def print_run_summary_banner(
    forecast_reports: Sequence[Any],
    will_publish: bool,
    tournament_url: str | None = None,
) -> None:
    """
    End-of-run summary printed via print() (not logger) so it survives log
    filtering. Shows count, per-question URLs, and any failure tracebacks.
    If tournament_url is given, it's included as a footer link.
    """
    # Lazy import so this module is usable in contexts where forecasting_tools
    # isn't installed (e.g. unit tests of the banner format).
    from forecasting_tools import ForecastReport

    valid = [r for r in forecast_reports if isinstance(r, ForecastReport)]
    exceptions = [r for r in forecast_reports if isinstance(r, BaseException)]
    banner = "=" * 80

    print()
    print(banner)

    if not forecast_reports:
        print("ℹ️   No new questions to forecast on this run.")
        print(banner)
        print()
        return

    if valid and not exceptions:
        verb = "submitted" if will_publish else "produced (dry run)"
        print(f"🎉  Bot {verb} {len(valid)} forecast(s).")
    elif valid and exceptions:
        print(
            f"⚠️   Partial — {len(valid)} succeeded, {len(exceptions)} failed."
        )
    else:
        print(f"❌  All {len(exceptions)} attempt(s) failed.")

    if valid:
        print()
        for r in valid:
            note = f"  (with {len(r.errors)} minor error(s))" if r.errors else ""
            print(f"  ✅ {r.question.page_url}{note}")
        if will_publish and tournament_url:
            print(f"\n  Tournament: {tournament_url}")

    if exceptions:
        print()
        for exc in exceptions:
            msg = str(exc)
            if len(msg) > 200:
                msg = msg[:200] + "..."
            print(f"  ❌ {type(exc).__name__}: {msg}")

    print(banner)
    print()
