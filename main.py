import argparse
import asyncio
import logging
import math
import os
import re
import statistics
import sys
import time
from contextvars import ContextVar
from datetime import datetime, timedelta, timezone
from dataclasses import dataclass, field
from typing import Any, Iterable, Literal, NamedTuple

import dotenv
from pydantic import BaseModel, Field

# Runtime helpers (env validation, banners, dependency-warning suppression).
from bot_helpers import (
    ASKNEWS_LATEST_NEWS_COST,
    AskNewsBudgetExceeded,
    MINIBENCH_SLUG,
    MINIBENCH_TEST_TARGET as MINIBENCH_TEST_TARGET_NAME,
    MINIBENCH_RUN_TARGETS,
    MetaculusRateLimited,
    RunGuards,
    asknews_configured,
    check_environment,
    exa_configured,
    print_run_summary_banner,
    print_startup_banner,
    minibench_project_id,
    require_allowed_project,
    require_allowed_question,
    require_minibench_question,
    require_tournament_question,
    set_cup_project,
    silence_noisy_dependencies,
    tavily_configured,
)

silence_noisy_dependencies()

from forecasting_tools import (
    AskNewsSearcher,
    BinaryQuestion,
    ForecastBot,
    ForecastReport,
    GeneralLlm,
    MetaculusClient,
    MetaculusQuestion,
    MultipleChoiceQuestion,
    NumericDistribution,
    NumericQuestion,
    DateQuestion,
    DatePercentile,
    Percentile,
    ConditionalQuestion,
    ConditionalPrediction,
    PredictionTypes,
    PredictionAffirmed,
    BinaryPrediction,
    PredictedOption,
    PredictedOptionList,
    ReasonedPrediction,
    SmartSearcher,
    clean_indents,
    structure_output,
)
from asknews_sdk import AsyncAskNewsSDK
from forecasting_tools.data_models.forecast_report import ResearchWithPredictions

import asknews_budget
import critic
import free_news
import measured_data
import source_pages
import minibench
import providers
import tournament
from critic import CritiqueRecord, Verdict
from exa_news import ExaResearcher, ExaResult
from forecast_parsing import parse_binary, parse_date_percentiles, parse_options, parse_percentiles
from free_news import FreeNewsResearcher, FreeNewsResult
from market_apis import MarketResearcher, MarketResult
from numeric_floor import (
    ExactBoundsDistribution,
    StatusQuo,
    parse_status_quo,
    status_quo_direction,
    status_quo_distribution,
    status_quo_share,
    tailed_distribution,
)
from tavily_news import TavilyResearcher, TavilyResult

dotenv.load_dotenv()
logger = logging.getLogger(__name__)

# Posted as the first line of every forecast comment, to compare results by version.
BOT_VERSION = "v5.5 (multi-provider ensemble + critic, own CDF tails, repeated gpt-5-mini drafts, weekly updates, measured weather and price data, source page, news: Tavily + Exa + follow-up search + market APIs)"
# The per-question forecasting pipeline (prompts, models, research, critic, CDFs). v5.2
# changed only which Cup questions a run picks; v5.3 (step 36) changed the CDFs of numeric
# and date forecasts; v5.4 (step 37) added the measured data and its prompt lines; v5.5 (step 38) the source page and the
# follow-up search. Change it, not only BOT_VERSION, after any change to a prompt or to the pipeline.
PIPELINE_VERSION = "v5.5"

# Forecasting ensemble: every question is forecast once by each model and the
# median is posted. Free OpenRouter models only (IDs ending in ":free"; cost
# $0); accounts that never bought credits get 20 requests/min and 50/day across
# all free models. RunGuards refuses any call whose model or fallbacks aren't
# free OpenRouter models. Chosen 2026-10-28: the
# strongest general-purpose reasoning models on the free list that accept
# plain API calls (thinkingmachines/inkling*:free answer 403 "only available
# on agentic harnesses"). On 2026-10-29 Dots3-Note (AtlasCloud) replaced
# google/gemma-4-31b-it:free, whose shared Google AI Studio pool answered 429
# "rate-limited upstream" to every forecast call on 2026-10-28 and -29.
# On 2026-12-22 (step 35) Dots3-Note, no longer listed, was removed. GLM 5.3 was
# tried in its place and removed the same day (HTTP 429; unclear host terms).
ENSEMBLE_MODELS = [
    "nvidia/nemotron-3-ultra-550b-a55b:free",
    "nvidia/nemotron-3.5-super-vl:free",
]
# v5.0: drafts from the other providers (exact ids and limits in providers.py),
# added to the ensemble by the entry point when their keys are set: Azure
# gpt-5-mini (student credit, capped in dollars per run), Gemini 3.6 Flash and
# Groq qwen3.8-27b. Gemma 4 31B (Gemini API) was removed on 2026-11-12: HTTP 500
# on most requests for two days.
EXTRA_DRAFT_MODELS = [
    providers.AZURE_GPT5_MINI,
    providers.GEMINI_FLASH,
    providers.GROQ_QWEN,
]
# v5.1: the critic reviews every draft and adds its own forecast (critic.py and
# polypus._critique_and_revise). The first model that can be called and gives a
# verdict for every draft is used: Gemini 3.8 Flash (20 requests a day; capped
# at 4 per run and 6 per day), else Azure gpt-5-mini inside its cost cap.
CRITIC_MODELS = [providers.GEMINI_CRITIC, providers.AZURE_GPT5_MINI]
# The critic and each revision are skipped when the run has fewer LLM calls
# left than this (a call, its one retry, a parser call), so they can never be
# what takes the run to MAX_LLM_CALLS_PER_RUN.
CRITIC_MIN_CALLS_LEFT = 3
CRITIC_LABEL = "critic"
# Each draft's reasoning as shown to the critic and, in a revision request, to its own model.
MAX_DRAFT_CHARS_FOR_CRITIC = 6000
MAX_DRAFT_CHARS_FOR_REVISION = 3000
# The parser LLM is only the fallback after the regex parsers (forecast_parsing.py);
# an answer it can't find the first time is rarely there the third time.
PARSER_TRIES = 2
# Models whose tokens-per-minute limit only fits the short brief (synthesis +
# market prices) instead of the full one (synthesis + source digests).
COMPACT_BRIEF_MODELS = {providers.GROQ_QWEN}
MAX_COMPACT_BRIEF_CHARS = 3800
COMPACT_BRIEF_CUT = " … (cut)"
# Step 36, MiniBench: a long question leaves less room; with less than this of the brief the model is not asked.
MIN_COMPACT_BRIEF_CHARS = 1000
COMPACT_BRIEF_NOTE = (
    "(Your answer has a strict length limit: write at most 350 words of reasoning in total, "
    "then the final answer in the required format.)"
)
# With fewer successful drafts the question is skipped (not posted), so the
# Cup run retries it the next day: at least MIN_DRAFTS drafts from at least
# MIN_DRAFT_PROVIDERS providers. If every provider other than OpenRouter is
# out for the run (no key, turned off, capped), the v4.3 rule applies instead:
# at least MIN_ENSEMBLE_MODELS of the OpenRouter models.
MIN_DRAFTS = 3
MIN_DRAFT_PROVIDERS = 2
MIN_ENSEMBLE_MODELS = 2

# v5.2, Cup run only: if fewer than MAX_QUESTIONS_PER_RUN questions are new, the
# remaining slots go to open Cup questions whose last forecast by this bot is at
# least UPDATE_MIN_AGE_DAYS old, oldest first (select_cup_questions). The rule looks
# only at that age, never at the previous forecast's value, so an update is
# automatic and never a human's choice to rerun (FutureEval rules).
UPDATE_MIN_AGE_DAYS = 7
UPDATE_CLOSING_SOON_HOURS = 24
# Step 38: the query plan, two digests and the synthesis, as before, plus the source page's digest and the follow-up's.
UTILITY_CALLS_FIRST = 4
UTILITY_CALLS_PER_QUESTION = 6
# Per question at worst, as in tests/test_ensemble.BudgetTest: the 6 utility calls,
# every draft sent twice (one retry each), the critique and its revisions.
LLM_CALLS_PER_QUESTION_WORST_CASE = (
    UTILITY_CALLS_PER_QUESTION + 2 * (len(ENSEMBLE_MODELS) + len(EXTRA_DRAFT_MODELS)) + 1 + critic.MAX_REVISIONS_PER_QUESTION
)
# Step 36: on MiniBench and the tournament gpt-5-mini may be asked several times for one question.
MINIBENCH_LLM_CALLS_PER_QUESTION = LLM_CALLS_PER_QUESTION_WORST_CASE + 2 * (minibench.REPEAT_ASKS - 1)
# A posted question: the forecast and the comment.
METACULUS_REQUESTS_PER_QUESTION = 2

# Parser, summarizer and search-query writer: the most reliable of the three
# first (on 2026-10-28 Nemotron 3 Ultra answered every direct call in ~20 s,
# while Gemma's free pool returned 429 "rate-limited upstream" three times);
# OpenRouter falls back to the next ones server-side (one request) if it is
# unavailable.
FREE_OPENROUTER_MODELS = [
    "nvidia/nemotron-3-ultra-550b-a55b:free",
    "nvidia/nemotron-3.5-super-vl:free",
]


def free_openrouter_llm(temperature: float) -> GeneralLlm:
    # allowed_tries=1: the provider registry (providers.py) does the one retry
    # (after a 429 wait, a 5xx, a timeout or an empty answer).
    return GeneralLlm(
        model=f"openrouter/{FREE_OPENROUTER_MODELS[0]}",
        temperature=temperature,
        timeout=180,
        allowed_tries=1,
        extra_body={"models": FREE_OPENROUTER_MODELS},
    )


def registry_name(model: str) -> str:
    """The providers.MODELS name of an ensemble entry or draft name (OpenRouter entries are bare ids)."""
    model = minibench.drafted_by(model)
    return model if model in providers.MODELS else f"openrouter/{model}"


def ensemble_llm(model: str) -> GeneralLlm:
    # No fallbacks: a model that fails is left out of the median rather than
    # silently replaced by another ensemble member. The provider registry
    # retries once (free endpoints return transient 429s). `model` may be a draft name ("...#2", step 36).
    model = minibench.drafted_by(model)
    if model in providers.MODELS:  # Azure, Gemini, Groq: one plain chat request (providers.py)
        return GeneralLlm(model=model, temperature=0.3, timeout=providers.MODELS[model].timeout, allowed_tries=1)
    return GeneralLlm(
        model=f"openrouter/{model}",
        temperature=0.3,
        timeout=180,
        allowed_tries=1,
        extra_body={"reasoning": {"enabled": True}},
    )


class FallbackLlm(GeneralLlm):
    """
    Utility calls (query plan, source digests, synthesis, parse fallback): the
    first model of the chain that can be called and answers. A model that is
    off, capped or failing is skipped without failing the call.
    """

    def __init__(self, chain: list[GeneralLlm]) -> None:
        first = chain[0]
        super().__init__(
            model=first.model, temperature=first.litellm_kwargs.get("temperature"),
            timeout=first.litellm_kwargs.get("timeout"), allowed_tries=1,
        )
        self.chain = chain

    def available(self) -> list[GeneralLlm]:
        registry = providers.ACTIVE
        if registry is None:
            return list(self.chain)
        return [llm for llm in self.chain if registry.unavailable_reason(llm.model) is None]

    async def invoke(self, prompt: Any, system_prompt: str | None = None) -> str:
        last_error: Exception | None = None
        for llm in self.available():
            try:
                return await llm.invoke(prompt, system_prompt)
            except Exception as e:
                last_error = e
                logger.warning(f"Utility model {llm.model} failed ({e.__class__.__name__}); trying the next one")
        raise last_error or providers.ProviderUnavailable("no utility model can be called")


def utility_llm(temperature: float) -> FallbackLlm:
    """Gemini 3.5 Flash-Lite, then 3.1 Flash-Lite, then the free OpenRouter models (v4.3's setup)."""
    return FallbackLlm(
        [
            GeneralLlm(model=providers.GEMINI_LITE, temperature=temperature, timeout=120, allowed_tries=1),
            GeneralLlm(model=providers.GEMINI_LITE_FALLBACK, temperature=temperature, timeout=120, allowed_tries=1),
            free_openrouter_llm(temperature),
        ]
    )


def critic_llms() -> list[GeneralLlm]:
    """The critic chain, in order; no fallbacks inside a call (the registry does the one retry)."""
    return [
        GeneralLlm(model=model, temperature=0.3, timeout=providers.MODELS[model].timeout, allowed_tries=1)
        for model in CRITIC_MODELS
    ]


def model_label(model: str) -> str:
    return model.removesuffix(":free")


def compact_forecast(prediction: Any) -> str:
    """A forecast on one line (the critic's lines in the comment and the job summary)."""
    if isinstance(prediction, (int, float)):
        return f"{prediction:.1%}"
    if isinstance(prediction, PredictedOptionList):
        return ", ".join(f"{o.option_name}: {o.probability:.1%}" for o in prediction.predicted_options)
    if isinstance(prediction, NumericDistribution):
        def show(x: float) -> str:
            if prediction.is_date:
                return datetime.fromtimestamp(x, tz=timezone.utc).strftime("%Y-%m-%d")
            return f"{x:.6g}"

        parts = []
        for point in prediction.get_percentiles_at_target_heights():  # 10, 20, 40, 60, 80, 90
            # At or beyond an open bound: ">X" / "<X", as the previous-forecast line shows it. A median
            # CDF's percentiles stop at the bounds, so a height above the CDF's top reads as the bound.
            if prediction.open_upper_bound and point.value >= prediction.upper_bound:
                value = f">{show(prediction.upper_bound)}"
            elif prediction.open_lower_bound and point.value <= prediction.lower_bound:
                value = f"<{show(prediction.lower_bound)}"
            else:
                value = show(point.value)
            parts.append(f"{point.percentile * 100:g}%: {value}")
        return "percentiles " + ", ".join(parts)
    return str(prediction)


def draft_text(reasoning: str, limit: int) -> str:
    """A draft's reasoning without its "*Model*:" line; the middle is cut if it is longer than `limit`."""
    text = re.sub(r"\A\*Model\*: [^\n]*\n+", "", reasoning).strip()
    if len(text) <= limit:
        return text
    head, tail = int(limit * 0.6), int(limit * 0.4)
    return f"{text[:head]}\n… (middle cut) …\n{text[-tail:]}"


class EnsembleTooSmall(Exception):
    """Fewer than MIN_ENSEMBLE_MODELS forecasts succeeded; the question is not posted."""

    def __init__(
        self, message: str, page_url: str = "", failures: list[tuple[str, Exception]] | None = None
    ) -> None:
        super().__init__(message)
        self.page_url = page_url
        self.failures = failures or []


def split_ensemble_outcomes(
    models: list[str], outcomes: list[Any]
) -> tuple[list[tuple[str, Any]], list[tuple[str, Exception]]]:
    """
    Pair asyncio.gather(..., return_exceptions=True) results with their models:
    (successes, failures). A run-guard abort (BaseException, e.g. the LLM call
    cap) is re-raised instead of being counted as one failed model.
    """
    succeeded, failed = [], []
    for model, outcome in zip(models, outcomes, strict=True):
        if isinstance(outcome, Exception):
            failed.append((model, outcome))
        elif isinstance(outcome, BaseException):
            raise outcome
        else:
            succeeded.append((model, outcome))
    return succeeded, failed


def median_option_list(predictions: list[PredictedOptionList]) -> PredictedOptionList:
    """Per-option median, renormalized to sum to 1 (forecasting-tools averages)."""
    names = [o.option_name for o in predictions[0].predicted_options]
    medians = {
        name: statistics.median(
            o.probability
            for p in predictions
            for o in p.predicted_options
            if o.option_name == name
        )
        for name in names
    }
    total = sum(medians.values())
    if total <= 0:  # e.g. three forecasts each certain of a different option
        medians = {
            name: statistics.mean(
                o.probability
                for p in predictions
                for o in p.predicted_options
                if o.option_name == name
            )
            for name in names
        }
        total = sum(medians.values())
    return PredictedOptionList(
        predicted_options=[
            PredictedOption(option_name=name, probability=medians[name] / total)
            for name in names
        ]
    )


# Multiple choice: a model's option probabilities that sum to within this range
# are renormalized to 1; anything further off means the parse or the forecast
# is unreliable, and that model's forecast is rejected. forecasting-tools'
# PredictedOptionList only accepts 0.99-1.01, so models parse into
# ParsedOptionList first.
MC_RENORMALIZE_SUM_RANGE = (0.85, 1.15)
# Metaculus's minimum per-option probability, as forecasting-tools'
# PredictedOptionList enforces it before posting.
MC_MIN_OPTION_PROBABILITY = 0.001


class ParsedOption(BaseModel):
    option_name: str
    probability: float = Field(ge=0, le=1)


class ParsedOptionList(BaseModel):
    """A model's option probabilities as written, before renormalization."""

    predicted_options: list[ParsedOption]


def renormalize_option_list(parsed: ParsedOptionList) -> tuple[PredictedOptionList, float]:
    """
    (probabilities scaled to sum to 1 with every option >= MC_MIN_OPTION_PROBABILITY,
    original sum). Raises ValueError if the sum is outside MC_RENORMALIZE_SUM_RANGE.
    """
    probabilities = [option.probability for option in parsed.predicted_options]
    total = sum(probabilities)
    low, high = MC_RENORMALIZE_SUM_RANGE
    if not probabilities or not low <= total <= high:
        raise ValueError(
            f"Option probabilities sum to {total:.3f}, outside {low}-{high}; forecast rejected"
        )
    normalized = PredictedOptionList._normalize_with_minimum(
        probabilities, MC_MIN_OPTION_PROBABILITY
    )
    return (
        PredictedOptionList(
            predicted_options=[
                PredictedOption(option_name=option.option_name, probability=probability)
                for option, probability in zip(parsed.predicted_options, normalized, strict=True)
            ]
        ),
        total,
    )


def status_quo_line(
    status_quos: list[tuple[str, StatusQuo, str]], posted: NumericDistribution
) -> str:
    """Comment line: each model's status-quo value and chance, and the posted share at the median value."""
    per_model = "; ".join(
        f"{model_label(model)} {sq.value:g} ({direction}), {sq.chance:.0%}"
        for model, sq, direction in status_quos
    )
    median = StatusQuo(
        value=statistics.median(sq.value for _, sq, _ in status_quos),
        chance=statistics.median(sq.chance for _, sq, _ in status_quos),
    )
    direction = status_quos[0][2]
    share = status_quo_share(posted, median, direction)  # type: ignore[arg-type]
    if share is None:
        posted_text = "value outside the question's range"
    else:
        at, impossible = share
        side = "below" if direction == "floor" else "above"
        posted_text = f"posted {at:.1%} at {median.value:g}, {impossible:.1%} {side} it"
    return f"- Status quo (answer if nothing happens): {per_model}; {posted_text}"


class SearchQueries(NamedTuple):
    latest: str
    archive: str
    note: str = ""  # set when a query fell back to the question text
    # Worded like a market title, for the Tavily search on forecasting
    # platforms; "" = no market search.
    market: str = ""
    # v5.0, "" when the query writer gave none: Exa's two queries (then the
    # latest / archive ones are used) and 2-4 keywords for the market sites'
    # own search (then taken from the market query).
    exa_news: str = ""
    exa_background: str = ""
    keywords: str = ""
    # Step 37: the raw "DATA: ..." lines (measured_data.parse_data_lines checks them); () = none or not asked for.
    data: tuple[str, ...] = ()
    # Step 38: the raw "PAGE: ..." lines (source_pages.choose checks them); () = none or not asked for.
    pages: tuple[str, ...] = ()


MAX_SEARCH_QUERY_CHARS = 200


def parse_search_queries(text: str, fallback: str) -> SearchQueries:
    """Read the "LATEST: ...", "ARCHIVE: ...", "MARKET: ..." (etc.) lines; fall back to the question text."""
    found: dict[str, str] = {}
    for key in ("LATEST", "ARCHIVE", "MARKET", "EXA_NEWS", "EXA_BACKGROUND", "KEYWORDS"):
        match = re.search(rf"^[\s*#>-]*{key}\s*\**\s*:\s*\**\s*(.+)$", text, re.I | re.M)
        if match:
            query = match.group(1).strip().strip("*`\"' ").strip()
            if query:
                found[key] = query[:MAX_SEARCH_QUERY_CHARS]
    note = ""
    if "LATEST" not in found or "ARCHIVE" not in found:
        note = "query writer gave no usable query; question text used"
    elif "MARKET" not in found:
        note = "query writer gave no market query; question text used for the market search"
    return SearchQueries(
        latest=found.get("LATEST", fallback),
        archive=found.get("ARCHIVE", fallback),
        note=note,
        market=found.get("MARKET", fallback),
        exa_news=found.get("EXA_NEWS", ""),
        exa_background=found.get("EXA_BACKGROUND", ""),
        keywords=found.get("KEYWORDS", ""),
        data=measured_data.data_lines(text),
        pages=source_pages.page_lines(text),
    )


_KEYWORD_STOPWORDS = frozenset(
    "a an and are at be been before by after for from has have how in is it many much of on or the "
    "there this to was what when which who will with would than that their its as any does do did "
    "end year month day next new".split()
)


def market_keywords(queries: SearchQueries) -> str:
    """Keywords for the market sites' search: the query writer's, else the first content words of the market query."""
    if queries.keywords:
        # At most three: the sites' searches match every word, and longer queries find little.
        return " ".join(queries.keywords.replace(",", " ").split()[:3])
    words = [w for w in re.findall(r"[A-Za-z][A-Za-z0-9.&'-]*", queries.market) if w.lower() not in _KEYWORD_STOPWORDS]
    return " ".join(words[:3])


# The forecasting model for the current ensemble member. asyncio.gather runs
# each member in its own task, which gets its own copy of this variable.
_current_forecaster: ContextVar[GeneralLlm | None] = ContextVar(
    "_current_forecaster", default=None
)
# The name of the draft being written (minibench.draft_copy), for what is kept per draft; None outside drafts.
_current_draft: ContextVar[str | None] = ContextVar("current_draft", default=None)


class _PromptBuilt(Exception):
    """polypus._prompt_chars: the forecast prompt is ready, and nothing is sent."""

    def __init__(self, chars: int) -> None:
        super().__init__(chars)
        self.chars = chars


class _PromptMeasure:
    """Stands in for a forecaster LLM: takes the prompt's length instead of calling a model."""

    model = "prompt-measure"

    async def invoke(self, prompt: Any, system_prompt: str | None = None) -> str:
        raise _PromptBuilt(len(str(prompt)))


# "asknews/news-summaries" research (polypus._search_asknews) makes one
# latest-news search (6 articles, last 48 h) with its own LLM-written query.
# Step 37: the archive search is never sent (asknews_budget.py: a one-off credit that does not renew).
ASKNEWS_CALLS_PER_QUESTION = ASKNEWS_LATEST_NEWS_COST
# Hard ceiling per question, enforced by RunGuards before each request.
MAX_ASKNEWS_CALLS_PER_QUESTION = 1  # so RunGuards refuses an archive search (5 calls)

# Research text that starts with this is a note, not research; it is posted in
# the comment's research section and not sent to the summarizer.
RESEARCH_SKIPPED_PREFIX = "No news research for this forecast"

# The "researcher" setting for polypus._run_news_research: AskNews when its key
# is set and it works, else Tavily (tavily_news.py), else GDELT (free_news.py).
NEWS_RESEARCHER = "polypus/asknews-else-free-news"
# Tavily basic searches (1 credit each): the latest-news query as a news search,
# the market query as a general search on public forecasting platforms only
# (include_domains) and the archive query as a general search. The per-run cap
# comes from MAX_TAVILY_SEARCHES_PER_RUN (9 for the Cup's 3 questions, 3 for
# Test Bot).
MAX_TAVILY_SEARCHES_PER_QUESTION = 3
# Exa lite searches ($0.004 each): the news query and the background query, and up to MAX_FOLLOW_UPS (step 38).
# Per run: MAX_EXA_SEARCHES_PER_RUN (12 for the Cup's 3 questions, 4 for Test Bot).
MAX_EXA_SEARCHES_PER_QUESTION = 4
EXA_FIRST_SEARCHES = 2
# Step 38: the follow-up search. Each digest ends with one line that names the search for the most important fact still
# missing; at most this many different ones are run as Exa lite searches (the source page's first, then Exa's, Tavily's).
MAX_FOLLOW_UPS = 2
FOLLOW_UP_SOURCE = "Follow-up search"
FOLLOW_UP_MIN_TIME_TO_CLOSE = timedelta(minutes=15)
FOLLOW_UP_LINES = """\
End your answer with one more line: the one web search that would find the most important fact still missing for the forecast, for example the date of a planned vote, decision or release. Write the query as a natural phrase of 5 to 10 words with full names, in one of these forms ("news" finds the last two weeks, "background" anything older):
FOLLOW-UP: news | <query>
FOLLOW-UP: background | <query>
FOLLOW-UP: none"""
_FOLLOW_UP_LINE = re.compile(r"^[\s*#>`-]*FOLLOW-UP\s*\**\s*:.*$", re.I | re.M)
_FOLLOW_UP = re.compile(r"FOLLOW-UP\s*\**\s*:\s*\**\s*(news|background)\s*\|\s*(.+)$", re.I)


def split_follow_up(digest: str) -> tuple[str, tuple[str, str] | None]:
    """A digest without its FOLLOW-UP lines, and the last one's search as ("latest" or "archive", query), or None."""
    lines = _FOLLOW_UP_LINE.findall(digest)
    match = _FOLLOW_UP.search(lines[-1].strip()) if lines else None
    query = " ".join(match.group(2).strip("*`\"' ").split())[:MAX_SEARCH_QUERY_CHARS] if match else ""
    search = ({"news": "latest", "background": "archive"}[match.group(1).lower()], query) if match and query else None
    return _FOLLOW_UP_LINE.sub("", digest).strip(), search


# Market-API requests (keyless): 3 searches, up to 3 shorter-keyword retries
# and up to 2 Manifold multiple-choice lookups.
MAX_MARKET_REQUESTS_PER_QUESTION = 8
# Free-news HTTP requests (GDELT searches incl. retries, robots.txt, article
# pages), enforced by RunGuards. Normal use is 2 searches + 3 x (robots.txt +
# page) = 8; retries or a shorter fallback query can add a few.
MAX_NEWS_REQUESTS_PER_QUESTION = 12
# Not worth starting free research with less than the two searches.
MIN_NEWS_REQUESTS_TO_START = 2


@dataclass
class ResearchRecord:
    """What news research a question got, for the comment header."""

    # "AskNews", "Tavily", "Exa", "Tavily + Exa", "market APIs", "GDELT" or None (no research)
    provider: str | None = None
    queries: SearchQueries | None = None
    tavily: TavilyResult | None = None
    free_news: FreeNewsResult | None = None
    notes: list[str] = field(default_factory=list)
    exa: ExaResult | None = None
    markets: MarketResult | None = None
    # Step 37: the weather / price block and its counts.
    measured: measured_data.DataResult | None = None
    # Step 38: what the page the question resolves by says.
    source: source_pages.SourceResult | None = None
    # Step 38: the search each digest asked for ("source page", "Exa", "Tavily"), and what the follow-up found.
    follow_ups: dict[str, tuple[str, str]] = field(default_factory=dict)
    follow_up: ExaResult | None = None
    # Which sources were turned into dated-fact digests, and by which model ("" = none: v4.3 mode).
    digests: str = ""


MAX_SOURCE_TITLE_CHARS = 120


def short_title(title: str) -> str:
    """Source titles in lists: social-media posts come with a paragraph as their title."""
    if len(title) <= MAX_SOURCE_TITLE_CHARS:
        return title
    return title[:MAX_SOURCE_TITLE_CHARS].rsplit(" ", 1)[0] + " …"


def research_header_lines(record: ResearchRecord | None) -> list[str]:
    """The comment's research lines: source, queries, articles used, notes."""
    if record is None:
        return ["*News research*: none (see the research section)."]
    if record.provider == "AskNews":
        lines = ["*News research*: AskNews"]
    elif record.provider == "Tavily":
        lines = ["*News research*: Tavily web search (basic search)"]
    elif record.provider == "Tavily + Exa":
        lines = ["*News research*: Tavily web search (basic search) + Exa search (lite, highlights)"]
    elif record.provider == "Exa":
        lines = ["*News research*: Exa search (lite, highlights)"]
    elif record.provider == "market APIs":
        lines = ["*News research*: prediction-market APIs only (no news search results)"]
    elif record.provider == "GDELT":
        lines = [f"*News research*: free news search, GDELT DOC 2.0 API ({free_news.GDELT_CITATION})"]
    elif record.measured is not None and record.measured.text:
        lines = ["*News research*: none; measured data only (see the research section)"]
    elif record.source is not None and record.source.text:
        lines = ["*News research*: none; the source page only (see the research section)"]
    else:
        lines = ["*News research*: none (see the research section)"]
    if record.measured is not None and record.measured.text:
        kinds = ", ".join(f"{kind} {count}" for kind, count in sorted(record.measured.found.items()))
        lines.append(f"- Measured data, computed by code from official records ({kinds}): first in the research section")
    if record.source is not None and record.source.text:
        lines.append(f"- Source page read by code ({record.source.read} page(s)): at the top of the research section")
    queries = record.queries
    if queries is not None:
        if record.provider == "AskNews":
            lines.append(f"- Latest news (last 48 h): `{queries.latest}`")
        elif record.tavily is not None:
            lines.append(f"- Latest-news query: `{queries.latest}`")
            if queries.market and (record.markets is None or any(k == "market" for k, _ in record.tavily.searches)):
                lines.append(f"- Market query: `{queries.market}`")
            lines.append(f"- Archive query: `{queries.archive}`")
        elif record.free_news is None and (record.exa is not None or record.markets is not None):
            pass  # Exa / market APIs only: their searches are listed below
        else:
            lines.append(f"- Latest-news query (last {free_news.LATEST_DAYS} days): `{queries.latest}`")
            lines.append(f"- Archive query ({free_news.ARCHIVE_LABEL}): `{queries.archive}`")
        if queries.note:
            lines.append(f"- Note: {queries.note}")
    tavily = record.tavily
    if tavily is not None:
        for kind, search in tavily.searches:
            lines.append(f"- Tavily search ({kind}): {search}")
        if tavily.market_items:
            lines.append(f"- Forecasting-platform pages found ({len(tavily.market_items)}):")
            lines += [
                f"  {n}. [{short_title(item.title)}]({item.url}) ({item.domain}, {item.date or 'date unknown'})"
                for n, item in enumerate(tavily.market_items, 1)
            ]
        if tavily.items:
            lines.append(f"- Sources used ({len(tavily.items)}; excerpts in the research section):")
            lines += [
                f"  {n}. [{short_title(item.title)}]({item.url}) ({item.domain}, {item.date or 'date unknown'})"
                for n, item in enumerate(tavily.items, 1)
            ]
        if tavily.errors:
            lines.append(f"- Tavily problems: {'; '.join(tavily.errors)}")
    if record.follow_up is not None:
        for kind, search in record.follow_up.searches:
            lines.append(f"- Follow-up search ({kind}): {search}")
    exa = record.exa
    if exa is not None:
        for kind, search in exa.searches:
            lines.append(f"- Exa search ({kind}): {search}")
        if exa.items:
            lines.append(f"- Sources used, Exa ({len(exa.items)}):")
            lines += [
                f"  {n}. [{short_title(item.title)}]({item.url}) ({item.domain}, {item.date or 'date unknown'})"
                for n, item in enumerate(exa.items, 1)
            ]
        if exa.errors:
            lines.append(f"- Exa problems: {'; '.join(exa.errors)}")
    markets = record.markets
    if markets is not None:
        searched = ", ".join(f"{platform} `{keywords}`" for platform, keywords in markets.searches)
        lines.append(f"- Market APIs searched: {searched or 'none'}")
        if markets.quotes:
            lines.append(f"- Market prices found ({len(markets.quotes)}; from the platforms' APIs):")
            lines += [f"  {n}. {quote.line()[2:]}" for n, quote in enumerate(markets.quotes, 1)]
        if markets.errors:
            lines.append(f"- Market API problems: {'; '.join(markets.errors)}")
    if record.digests:
        lines.append(f"- Research digests (dated facts, latest values): {record.digests}")
    result = record.free_news
    if result is not None:
        for kind, search in result.searches:
            lines.append(f"- GDELT search ({kind}): `{search}`")
        if result.items:
            sources = ", ".join(f"{item.domain} ({item.date})" for item in result.items)
            lines.append(
                f"- Articles used ({len(result.items)}, readable text for "
                f"{result.articles_with_text}; listed with links in the research section): {sources}"
            )
        if result.errors:
            lines.append(f"- Search problems: {'; '.join(result.errors)}")
    for note in record.notes:
        lines.append(f"- Note: {note}")
    return lines


############################ CUP: NEW QUESTIONS, THEN UPDATES ############################


class PreviousForecast(NamedTuple):
    """This bot's last forecast on a question, from the Cup listing's my_forecasts (no extra request)."""

    time: datetime
    value: str  # one line, in compact_forecast's format


class CupSelection(NamedTuple):
    new: list[MetaculusQuestion]
    updates: list[MetaculusQuestion]
    # By question id (subquestions of a group share the post's page URL).
    previous: dict[int, PreviousForecast]
    due: int  # questions whose last forecast is at least UPDATE_MIN_AGE_DAYS old
    notes: list[str]

    @property
    def questions(self) -> list[MetaculusQuestion]:
        return self.new + self.updates


class UpdateResult(NamedTuple):
    page_url: str
    title: str
    previous: PreviousForecast
    new_value: str


def _my_forecast_entries(question: MetaculusQuestion) -> list[dict]:
    """The bot's own forecasts on this question as the API listed them (latest and history)."""
    try:
        my_forecasts = question.api_json["question"]["my_forecasts"] or {}
    except (KeyError, TypeError):
        return []
    entries = list(my_forecasts.get("history") or [])
    if my_forecasts.get("latest"):
        entries.append(my_forecasts["latest"])
    return [e for e in entries if isinstance(e, dict) and isinstance(e.get("start_time"), (int, float))]


def last_forecast_time(question: MetaculusQuestion) -> datetime | None:
    """When this bot last forecast the question (the latest start_time it has); None if unknown."""
    entries = _my_forecast_entries(question)
    if not entries:
        return None
    return datetime.fromtimestamp(max(e["start_time"] for e in entries), tz=timezone.utc)


def _continuous_xs(question: NumericQuestion | DateQuestion, n: int) -> list[float] | None:
    """The x value of each of the n CDF points: the API's continuous_range, else from the scaling."""
    try:
        scaling = question.api_json["question"]["scaling"]
    except (KeyError, TypeError):
        return None
    xs = scaling.get("continuous_range")
    if isinstance(xs, list) and len(xs) == n and all(isinstance(x, (int, float)) for x in xs):
        return [float(x) for x in xs]
    try:
        low, high = float(scaling["range_min"]), float(scaling["range_max"])
    except (KeyError, TypeError, ValueError):
        return None
    zero = scaling.get("zero_point")
    ts = [i / (n - 1) for i in range(n)]
    if zero is None:
        return [low + (high - low) * t for t in ts]
    ratio = (high - float(zero)) / (low - float(zero))
    return [low + (high - low) * (ratio**t - 1) / (ratio - 1) for t in ts]


def _cdf_percentiles(xs: list[float], cdf: list[float], is_date: bool) -> str:
    def show(x: float) -> str:
        return datetime.fromtimestamp(x, tz=timezone.utc).strftime("%Y-%m-%d") if is_date else f"{x:.6g}"

    parts = []
    for p in (0.1, 0.2, 0.4, 0.6, 0.8, 0.9):  # the heights compact_forecast shows
        if p <= cdf[0]:
            value = f"<{show(xs[0])}"
        elif p >= cdf[-1] and cdf[-1] < 1:  # at or beyond an open upper bound
            value = f">{show(xs[-1])}"
        else:
            i = next(i for i in range(1, len(cdf)) if cdf[i] >= p)
            span = cdf[i] - cdf[i - 1]
            frac = (p - cdf[i - 1]) / span if span > 0 else 0.0
            value = show(xs[i - 1] + frac * (xs[i] - xs[i - 1]))
        parts.append(f"{p * 100:g}%: {value}")
    return "percentiles " + ", ".join(parts)


def previous_forecast(question: MetaculusQuestion) -> PreviousForecast | None:
    """The bot's last forecast (time and value) from the listing; None if it has none."""
    entries = _my_forecast_entries(question)
    if not entries:
        return None
    latest = max(entries, key=lambda e: e["start_time"])
    time = datetime.fromtimestamp(latest["start_time"], tz=timezone.utc)
    values = latest.get("forecast_values")
    value = "(value not readable from the API)"
    try:
        if isinstance(question, BinaryQuestion):
            value = f"{float(values[1]):.1%}"
        elif isinstance(question, MultipleChoiceQuestion):
            if len(values) == len(question.options):
                value = ", ".join(f"{o}: {float(v):.1%}" for o, v in zip(question.options, values))
        elif isinstance(question, (NumericQuestion, DateQuestion)):
            xs = _continuous_xs(question, len(values))
            if xs is not None:
                value = _cdf_percentiles(xs, [float(v) for v in values], isinstance(question, DateQuestion))
    except (TypeError, ValueError, IndexError, ZeroDivisionError):
        pass
    return PreviousForecast(time, value)


def select_cup_questions(
    open_questions: list[MetaculusQuestion],
    max_questions: int,
    now: datetime,
    llm_calls_left: int,
    metaculus_requests_left: int,
) -> CupSelection:
    """
    The Cup run's questions, at most max_questions in total. First the questions
    this bot has not forecast yet, soonest-closing first (as before v5.2). Free
    slots go to updates: questions whose last forecast by this bot is at least
    UPDATE_MIN_AGE_DAYS old, oldest first (ties by question id). Nothing else is
    looked at, never the previous forecast's value. A question whose last forecast
    time is unknown is never updated. A candidate closing within
    UPDATE_CLOSING_SOON_HOURS is skipped if the calls left after the questions
    already chosen (their worst case reserved) can't cover one more question.
    Conditional questions are left out (about 4x the LLM calls). Sends nothing.
    """
    usable = [q for q in open_questions if not isinstance(q, ConditionalQuestion)]
    new = sorted(
        (q for q in usable if not q.already_forecasted),
        key=lambda q: q.close_time.timestamp() if q.close_time else float("inf"),
    )[:max_questions]
    notes: list[str] = []
    candidates: list[tuple[datetime, int, MetaculusQuestion]] = []
    for q in usable:
        if not q.already_forecasted:
            continue
        last = last_forecast_time(q)
        if last is None:
            notes.append(f"{q.page_url} (question {q.id_of_question}): last forecast time unknown, never updated")
            continue
        if now - last >= timedelta(days=UPDATE_MIN_AGE_DAYS):
            candidates.append((last, q.id_of_question or 0, q))
    candidates.sort(key=lambda c: (c[0], c[1]))
    updates: list[MetaculusQuestion] = []
    previous: dict[int, PreviousForecast] = {}
    for _, qid, q in candidates:
        chosen = len(new) + len(updates)
        if chosen >= max_questions:
            break
        closes_soon = q.close_time is not None and q.close_time - now <= timedelta(hours=UPDATE_CLOSING_SOON_HOURS)
        if closes_soon and (
            llm_calls_left - chosen * LLM_CALLS_PER_QUESTION_WORST_CASE < LLM_CALLS_PER_QUESTION_WORST_CASE
            or metaculus_requests_left - chosen * METACULUS_REQUESTS_PER_QUESTION < METACULUS_REQUESTS_PER_QUESTION
        ):
            notes.append(
                f"{q.page_url} (question {qid}): closes within {UPDATE_CLOSING_SOON_HOURS} h and the run has "
                "too few calls left for it; not updated"
            )
            continue
        found = previous_forecast(q)
        assert found is not None  # a candidate has a last forecast time
        updates.append(q)
        previous[qid] = found
    return CupSelection(new, updates, previous, len(candidates), notes)


def update_results(forecast_reports: list[Any], selection: CupSelection) -> list[UpdateResult]:
    """Each posted update with its previous and new value, for the job summary and the log."""
    results = []
    for report in forecast_reports:
        if not isinstance(report, ForecastReport):
            continue
        found = selection.previous.get(report.question.id_of_question or 0)
        if found is not None:
            results.append(
                UpdateResult(
                    report.question.page_url,
                    short_title(report.question.question_text),
                    found,
                    compact_forecast(report.prediction),
                )
            )
    return results


class MiniBenchAlreadyForecast(BaseException):
    """MiniBench: one forecast per question, never an update; raised before any LLM call."""


class UpdateTooSoon(Exception):
    """A Cup update of a question this bot forecast less than UPDATE_MIN_AGE_DAYS ago (a bug)."""


class RunOutcome(NamedTuple):
    posted: list[str]
    # (question URL, why), for questions not posted because fewer than
    # MIN_ENSEMBLE_MODELS models answered; the next Cup run picks them again.
    skipped: list[tuple[str, str]]
    stopped_on_metaculus_429: bool
    # Anything here makes the run exit 1.
    problems: list[str]

    @property
    def exit_code(self) -> int:
        return 1 if self.problems else 0


def _leaf_exceptions(error: BaseException) -> list[BaseException]:
    """The original exceptions inside forecasting-tools' ExceptionGroup / RuntimeError wrappers."""
    if isinstance(error, BaseExceptionGroup):
        return [leaf for sub in error.exceptions for leaf in _leaf_exceptions(sub)]
    if error.__cause__ is not None:
        return _leaf_exceptions(error.__cause__)
    return [error]


def is_auth_error(error: BaseException) -> bool:
    # litellm.AuthenticationError (OpenRouter key rejected) carries status_code 401.
    return getattr(error, "status_code", None) == 401


def classify_run(forecast_reports: list[Any], guards: RunGuards) -> RunOutcome:
    """
    Skipped questions (too few models answered) and the planned stop on a
    Metaculus 429 are not failures. Problems: a per-run cap refusing a
    request, an OpenRouter auth error, any other exception (Metaculus errors,
    tournament lock, bugs), or every attempted question skipped (the free
    models are down). News-source errors never get here: research catches them.
    """
    posted: list[str] = []
    skipped: list[tuple[str, str]] = []
    problems: list[str] = []
    for report in forecast_reports:
        if isinstance(report, ForecastReport):
            posted.append(report.question.page_url)
            continue
        leaves = _leaf_exceptions(report)
        if guards.metaculus_rate_limited and all(
            isinstance(e, MetaculusRateLimited) for e in leaves
        ):
            continue
        if all(isinstance(e, EnsembleTooSmall) for e in leaves):
            auth_errors = [
                f"{model_label(model)}: {error!r}"
                for leaf in leaves
                for model, error in leaf.failures
                if is_auth_error(error)
            ]
            if not auth_errors:
                for leaf in leaves:
                    why = ", ".join(
                        f"{model_label(m)}: {e.__class__.__name__}" for m, e in leaf.failures
                    )
                    skipped.append((leaf.page_url, why))
                continue
            problems.append(f"OpenRouter auth error: {auth_errors}")
            continue
        message = str(report)
        if len(message) > 500:
            message = message[:500] + "..."
        problems.append(f"{report.__class__.__name__}: {message}")
    if guards.budget_exceeded:
        problems.append(f"A per-run cap refused a request ({guards.summary()})")
    # A 402 or a billing / payment message from a provider: stop and look.
    problems += guards.providers.billing_flags
    if skipped and len(skipped) == len(forecast_reports):
        problems.append(
            f"All {len(skipped)} attempted question(s) were skipped (fewer than "
            f"{MIN_ENSEMBLE_MODELS} models answered): the free models may be down"
        )
    return RunOutcome(posted, skipped, guards.metaculus_rate_limited, problems)


def gdelt_status(researcher: FreeNewsResearcher | None) -> str:
    """Whether GDELT returned results or a 429 this run, for the job summary and log."""
    if researcher is None or not researcher.gdelt_outcomes:
        return "not used this run"
    outcomes = researcher.gdelt_outcomes
    if outcomes["returned articles"]:
        verdict = "WORKING (returned articles)"
    elif outcomes["HTTP 429 (rate limited)"]:
        verdict = "RATE LIMITED (HTTP 429), no articles"
    else:
        verdict = "NO ARTICLES"
    status = f"{verdict}; {researcher.gdelt_summary()}"
    if researcher.gdelt_disabled_reason:
        status += (
            f"; turned off after {researcher.gdelt_disabled_reason}, later questions were "
            "forecast without news research"
        )
    return status


def tavily_status(researcher: TavilyResearcher | None) -> str:
    """Whether Tavily worked this run, for the job summary and log."""
    if researcher is None:
        return "not used this run" if tavily_configured() else "not configured (no TAVILY_API_KEY)"
    return researcher.status()


def exa_status(researcher: ExaResearcher | None) -> str:
    if researcher is None:
        return "not used this run" if exa_configured() else "not configured (no EXA_API_KEY)"
    return researcher.status()


def market_status(researcher: MarketResearcher | None) -> str:
    return "not used this run" if researcher is None else researcher.status()


def critique_summary_lines(critiques: list[CritiqueRecord] | None) -> list[str]:
    """The critic's verdicts for every question of the run (job summary and the end-of-run log)."""
    if not critiques:
        return []
    lines = ["", "**Critic** (verdict per draft; plain median of the drafts against what was posted)"]
    for record in critiques:
        first, *rest = record.lines()
        lines.append(f"- {record.page_url}: {first}")
        lines += [f"  {line}" for line in rest]
    return lines


def run_summary_markdown(
    outcome: RunOutcome,
    guards: RunGuards,
    asknews_disabled_reason: str | None,
    free_news_researcher: FreeNewsResearcher | None = None,
    tavily_researcher: TavilyResearcher | None = None,
    exa_researcher: ExaResearcher | None = None,
    market_researcher: MarketResearcher | None = None,
    critiques: list[CritiqueRecord] | None = None,
    updates: list[UpdateResult] | None = None,
    selection_note: str | None = None,
) -> str:
    """For the GitHub job summary. `updates` (Cup run): the posted updates, listed apart from new forecasts."""
    status = "failed" if outcome.problems else "succeeded"
    lines = [f"## Forecast run {status}", ""]
    if selection_note:
        lines += [selection_note, ""]
    if updates is None:
        lines.append(f"**Posted ({len(outcome.posted)})**")
        lines += [f"- {url}" for url in outcome.posted] or ["- none"]
    else:
        new_posted = list(outcome.posted)
        for update in updates:
            if update.page_url in new_posted:
                new_posted.remove(update.page_url)
        lines.append(f"**New forecasts posted ({len(new_posted)})**")
        lines += [f"- {url}" for url in new_posted] or ["- none"]
        lines += [
            "",
            f"**Updates posted ({len(updates)})**: last forecast at least {UPDATE_MIN_AGE_DAYS} days old; old → new",
        ]
        lines += [
            f"- {u.page_url} ({u.title}): {u.previous.value} (posted "
            f"{u.previous.time.strftime('%Y-%m-%d %H:%M')} UTC) → {u.new_value}"
            for u in updates
        ] or ["- none"]
    if outcome.skipped:
        lines += [
            "",
            f"**Skipped ({len(outcome.skipped)}): fewer than {MIN_ENSEMBLE_MODELS} models "
            "answered; not posted, retried on the next run**",
        ]
        lines += [f"- {url} ({why})" for url, why in outcome.skipped]
    if outcome.stopped_on_metaculus_429:
        lines += ["", "**Metaculus returned 429**: the run stopped early as planned."]
    lines += [
        "",
        "**AskNews**: "
        + (
            f"turned off after an error ({asknews_disabled_reason}); Tavily / GDELT "
            "were used instead"
            if asknews_disabled_reason
            else ("no errors" if asknews_configured() else "not configured (Tavily / GDELT used)")
        ),
        "",
        "**Tavily**: " + tavily_status(tavily_researcher),
        "",
        "**Exa**: " + exa_status(exa_researcher),
        "",
        "**Market APIs**: " + market_status(market_researcher),
        "",
        "**Free news (GDELT, last resort)**: " + gdelt_status(free_news_researcher),
        "",
        *guards.providers.summary_lines(),
    ]
    lines += critique_summary_lines(critiques)
    if outcome.problems:
        lines += ["", "**Problems (exit 1)**"]
        lines += [f"- {p}" for p in outcome.problems]
    lines += ["", f"Run guards: {guards.summary()}"]
    return "\n".join(lines) + "\n"


# The class name is posted as "Bot Name" in every forecast comment, so it
# matches the Metaculus bot account name.
class polypus(ForecastBot):  # noqa: N801
    """
    This is the template bot for the Fall 2026 FutureEval Bot Tournament.
    This is a copy of what is used by Metaculus to run the Metac Bots, provided as a template for new bot makers.
    This template is given as-is, and is use-at-your-own-risk.
    We have covered most test cases in forecasting-tools it may be worth double checking key components locally.
    So far our track record has been 1 mentionable bug per season (affecting forecasts for 1-2% of total questions)

    This bot is identical to SummerTemplateBot2026.

    The main entry point of this bot is `bot.forecast_on_tournament(tournament_id)` in the parent class.
    See the script at the bottom of the file for more details on how to run the bot.
    Ignoring the finer details, the general flow is:
    - Load questions from Metaculus
    - For each question
        - Execute run_research a number of times equal to research_reports_per_question
        - Execute respective run_forecast function `predictions_per_research_report * research_reports_per_question` times
        - Aggregate the predictions
        - Submit prediction (if publish_reports_to_metaculus is True)
    - Return a list of ForecastReport objects

    Alternatively, you can use the MetaculusClient to make a custom filter of questions to forecast on
    and forecast them with `bot.forecast_questions(questions)`

    Only the research and forecast functions need to be implemented in ForecastBot subclasses,
    though you may want to override other ForecastBot functions.
    In this example, you can change the prompts to be whatever you want since,
    structure_output uses an LLM to intelligently reformat the output into the needed structure.

    By default (i.e. 'tournament' mode), when you run this script, it will forecast on any open questions in the
    primary bot tournament and MiniBench. If you want to forecast on only one or the other, you can remove one
    of them from the 'tournament' mode code at the bottom of the file.

    You can experiment with what models work best with your bot by using the `llms` parameter when initializing the bot.
    You can initialize the bot with any number of models. For example,
    ```python
    my_bot = MyBot(
        ...
        llms={  # choose your model names or GeneralLlm llms here, otherwise defaults will be chosen for you
            "default": GeneralLlm(
                model="openrouter/openai/gpt-4o", # "anthropic/claude-sonnet-4-20250514", etc (see docs for litellm)
                temperature=0.3,
                timeout=40,
                allowed_tries=2,
            ),
            "summarizer": "openai/gpt-4o-mini",
            "researcher": "asknews/news-summaries",
            "parser": "openai/gpt-4o-mini",
        },
    )
    ```

    Then you can access the model in custom functions like this:
    ```python
    research_strategy = self.get_llm("researcher", "model_name")
    if research_strategy == "asknews/news-summaries":
        ...
    # OR
    summarizer = await self.get_llm("summarizer", "llm").invoke(prompt)
    # OR
    reasoning = await self.get_llm("default", "llm").invoke(prompt)
    ```

    If you end up having trouble with rate limits and want to try a more sophisticated rate limiter try:
    ```python
    from forecasting_tools import RefreshingBucketRateLimiter
    rate_limiter = RefreshingBucketRateLimiter(
        capacity=2,
        refresh_rate=1,
    ) # Allows 1 request per second on average with a burst of 2 requests initially. Set this as a class variable
    await self.rate_limiter.wait_till_able_to_acquire_resources(1) # 1 because it's consuming 1 request (use more if you are adding a token limit)
    ```
    Additionally OpenRouter has large rate limits immediately on account creation
    """

    _max_concurrent_questions = (
        1  # Set this to whatever works for your search-provider/ai-model rate limits
    )
    _concurrency_limiter = asyncio.Semaphore(_max_concurrent_questions)
    # One parse per forecast: the 3-model median already guards against a
    # single bad parse, and each extra sample is another free-tier request.
    _structure_output_validation_samples = 1
    # Set by the entry point; news research is skipped without it.
    run_guards: RunGuards | None = None
    # Created from run_guards on first use (one per run: GDELT spacing, robots cache).
    free_news: FreeNewsResearcher | None = None
    # Created on first use if TAVILY_API_KEY is set (one per run: off after any error).
    tavily: TavilyResearcher | None = None
    # Likewise for EXA_API_KEY, and the keyless market APIs.
    exa: ExaResearcher | None = None
    market_apis: MarketResearcher | None = None
    # Step 37: weather and price data computed by code (one per run: a host that answers 429 is off).
    measured: "measured_data.MeasuredData | None" = None
    # Step 38: opens the pages questions name (one per run, for the same reason).
    page_fetcher: "source_pages.PageFetcher | None" = None
    ensemble_models: list[str] = ENSEMBLE_MODELS
    # Set by the entry point (critic_llms()); None = no critique step (plain median).
    critic_llms: list[GeneralLlm] | None = None
    # Only `--mode tournament` (the automated tournament workflow) sets this,
    # so ALLOW_SCORED_TOURNAMENTS=1 can take effect; every other run (--post-id,
    # --research-only, --no-post, Cup, test questions) is held to
    # ALLOWED_PROJECTS regardless (FutureEval human-in-the-loop rules).
    scored_override_allowed: bool = False
    # v5.2, set only by the Cup run: a question this bot already forecast is
    # refused (UpdateTooSoon) unless its last forecast is at least this many days
    # old. A second check behind select_cup_questions; None elsewhere (--post-id,
    # test questions).
    min_update_age_days: int | None = None
    # Step 26, set only by the MiniBench path (`--mode minibench`): its target ("minibench" or,
    # for the one live check, "bot-testing-area") and the active round's project id. Then every
    # question goes through require_minibench_question instead of the allowlist, a question
    # this bot already forecast is refused (one forecast per question, no updates), and one
    # draft is enough to post (when a model's share is used up the question goes on without it).
    minibench_target: str | None = None
    minibench_project: int | None = None
    # Step 30, set by run_minibench before each question: the questions still to forecast (open now and
    # expected to open), from which the number of drafts is chosen (minibench.draft_target).
    minibench_outlook: "minibench.Outlook | None" = None
    # Step 31: time.monotonic() after which a failed draft is not replaced if another one answered.
    minibench_deadline: float | None = None
    # Step 33, set only by run_minibench for a seasonal-tournament question (minibench_target "tournament"):
    # the project tournament.check_tournament_project accepted (or the bot-testing-area stand-in of the live
    # check). The question then goes through require_tournament_question; everything else of the MiniBench
    # path (one forecast, the comment, content-free logs, one draft enough) applies unchanged.
    tournament_project: "tournament.Project | None" = None

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # Per question page URL, for the comment.
        self._ensemble_results: dict[
            str, tuple[list[tuple[str, ReasonedPrediction]], list[tuple[str, Exception]]]
        ] = {}
        self._research_records: dict[str, ResearchRecord] = {}
        # Per question page URL: the short brief for COMPACT_BRIEF_MODELS.
        self._compact_briefs: dict[str, str] = {}
        # Step 36, MiniBench: questions whose prompt leaves those models no room for a useful brief.
        self._no_compact_brief: set[str] = set()
        # Per numeric question page URL: (model, status quo, direction) for each
        # model that stated one and had it applied, for the comment.
        self._status_quos: dict[str, list[tuple[str, StatusQuo, str]]] = {}
        # Set by the first AskNews error; no AskNews call is made after it.
        self.asknews_disabled_reason: str | None = None
        # v5.1, per question page URL: what the critic did (comment header), and the
        # vote weights of the predictions handed to _aggregate_predictions.
        self._critiques: dict[str, CritiqueRecord] = {}
        # Per question page URL: how many drafts answered (kept; the comment header pops _ensemble_results).
        self.draft_counts: dict[str, int] = {}
        # Step 29, MiniBench's safe log: per question page URL, drafts that answered / failed by provider
        # (provider names and counts only), and how many draft models were planned for it.
        self.draft_providers: dict[str, dict[str, int]] = {}
        self.draft_failures: dict[str, dict[str, int]] = {}
        self._planned_drafts: dict[str, int] = {}
        # Step 37, per question page URL: the measured data's counts for the safe log (kinds and counts only).
        self.data_counts: dict[str, measured_data.DataResult] = {}
        # Step 38: likewise for the source pages (only its counts are logged).
        self.source_counts: dict[str, source_pages.SourceResult] = {}
        self.follow_up_counts: dict[str, int] = {}  # the follow-up searches sent
        self._researched = 0  # the questions this run has researched, the current one included
        self.draft_targets: dict[str, int] = {}  # step 30: the draft target chosen for each MiniBench question
        self._vote_weights: dict[str, list[int]] = {}
        # Every question's record, in order, for the job summary.
        self.critique_log: list[CritiqueRecord] = []
        # v5.2, by question id: the Cup run's updates and this bot's previous forecast
        # on each, for the comment's first lines.
        self.update_previous: dict[int, PreviousForecast] = {}

    async def _run_individual_question(self, question: MetaculusQuestion) -> ForecastReport:
        # Every forecast path (tournament, --post-id) goes through here, before
        # any LLM call or publish. See ALLOWED_PROJECTS in bot_helpers.py.
        if self.minibench_target is not None:
            if self.minibench_target == "tournament":
                require_tournament_question(
                    question.page_url,
                    question.default_project_id,
                    question.tournament_slugs,
                    self.tournament_project,
                )
            else:
                require_minibench_question(
                    question.page_url,
                    question.default_project_id,
                    question.tournament_slugs,
                    self.minibench_target,
                    self.minibench_project,
                )
            if question.already_forecasted:
                raise MiniBenchAlreadyForecast(
                    f"post {question.id_of_post}: this bot already forecast it; MiniBench allows one forecast per question"
                )
        else:
            require_allowed_question(
                question.page_url,
                question.default_project_id,
                question.tournament_slugs,
                allow_override=self.scored_override_allowed,
            )
        if self.min_update_age_days is not None and question.already_forecasted:
            last = last_forecast_time(question)
            if last is None or datetime.now(timezone.utc) - last < timedelta(days=self.min_update_age_days):
                when = (
                    f"was {last.isoformat()}, less than {self.min_update_age_days} days ago"
                    if last
                    else "time is unknown"
                )
                raise UpdateTooSoon(
                    f"{question.page_url} (question {question.id_of_question}): this bot's last forecast {when}; "
                    "not updated"
                )
        return await super()._run_individual_question(question)

    async def _handle_errors_in__run_individual_question(
        self,
        all_predictions: list[Any],
        research_errors: list[str],
        all_errors: list[str],
        exception_group: Any,
    ) -> None:
        # Step 29: forecasting-tools refuses fewer than expected_total_predictions x
        # required_successful_predictions (2 of the 6 draft models) with a plain ValueError,
        # after the drafts were paid for. On MiniBench one draft is enough (_draft_shortfall
        # decides; it raised already if none answered), so that check is skipped there only.
        if self.minibench_target is not None and all_predictions:
            return
        await super()._handle_errors_in__run_individual_question(
            all_predictions, research_errors, all_errors, exception_group
        )

    ##################################### ENSEMBLE #####################################

    def _draft_models_for(self, question: MetaculusQuestion) -> list[str]:
        """
        The drafts for this question: one per model, or on MiniBench and the tournament the share-aware plan
        (steps 29 and 36: partners as their shares allow, gpt-5-mini up to the target).
        """
        if self.minibench_target is None or self.run_guards is None:
            return list(self.ensemble_models)
        registry = self.run_guards.providers
        candidates = self._draft_candidates(question)
        outlook = self.minibench_outlook
        target = minibench.TOURNAMENT_DRAFT_TARGET if self.minibench_target == "tournament" else minibench.DRAFT_TARGET
        self.draft_targets[question.page_url] = target
        planned = minibench.plan_question(
            candidates, minibench_room(registry), target, day_room=minibench_room(registry, per_run=False),
            # Without an outlook (only in tests) this question is the only one left.
            remaining={} if outlook is None else {
                quota: outlook.remaining(minibench.QUOTA_ZONES[quota]) for _, _, quota in candidates},
            full=minibench_full_shares(registry),
        )
        self._planned_drafts[question.page_url] = len(planned)
        return planned

    def _draft_candidates(self, question: MetaculusQuestion) -> list[minibench.Candidate]:
        """MiniBench: the (model, provider, quota) that can draft this question now."""
        assert self.run_guards is not None
        registry = self.run_guards.providers
        return [
            (model, providers.provider_of(registry_name(model)), providers.MODELS[registry_name(model)].quota)
            for model in self.ensemble_models
            if registry.unavailable_reason(registry_name(model)) is None
            and not (model in COMPACT_BRIEF_MODELS and question.page_url in self._no_compact_brief)
        ]

    async def _replace_failed_drafts(
        self, question: MetaculusQuestion, research: str, models: list[str], outcomes: list[Any]
    ) -> tuple[list[str], list[Any]]:
        """
        MiniBench (step 31): while fewer drafts than the target answered, ask the next models with share left,
        providers not yet asked first, then gpt-5-mini again (step 36), until the target is reached or none is
        left. Returns every draft asked for and its outcome. With the question near its close, one draft in hand is
        posted rather than replaced.
        """
        models, outcomes = list(models), list(outcomes)
        registry = self.run_guards.providers
        target = self.draft_targets.get(question.page_url, minibench.DRAFT_TARGET)
        while True:
            if any(isinstance(o, BaseException) and not isinstance(o, Exception) for o in outcomes):
                break  # a run guard abort: split_ensemble_outcomes re-raises it
            answered = [model for model, o in zip(models, outcomes, strict=True) if not isinstance(o, BaseException)]
            if len(answered) >= target:
                break
            if answered and self.minibench_deadline is not None and time.monotonic() >= self.minibench_deadline:
                break
            more = minibench.plan_replacements(
                self._draft_candidates(question), minibench_room(registry), need=target - len(answered),
                asked=models, answered=answered,
                tried={providers.provider_of(registry_name(model)) for model in models},
                day_room=minibench_room(registry, per_run=False), full=minibench_full_shares(registry),
            )
            if not more:
                break
            outcomes += await asyncio.gather(
                *(self._forecast_with_model(model, question, research) for model in more),
                return_exceptions=True,
            )
            models += more
        self._planned_drafts[question.page_url] = len(models)  # the comment header's "asked"
        return models, outcomes

    async def _research_and_make_predictions(
        self, question: MetaculusQuestion
    ) -> ResearchWithPredictions:
        # Same as ForecastBot's, except each prediction comes from a different
        # ensemble model and fewer than MIN_ENSEMBLE_MODELS successes skips the question.
        notepad = await self._get_notepad(question)
        notepad.total_research_reports_attempted += 1
        research = await self.run_research(question)
        # v5.0: one dated-facts digest per source (utility model), then the
        # synthesis. Without the Gemini utility models (or for AskNews / GDELT
        # research) `digested` is the raw research and this is v4.3's flow.
        digested = await self._digest_research(question, research)
        digested = await self._add_follow_up(question, digested)
        summary_report = await self.summarize_research(question, digested)
        logger.info(f"Research summary for {question.page_url}:\n{summary_report}")
        if digested is not research:
            research = f"*Synthesis:*\n{summary_report}\n\n{digested}"
            research_to_use = research
            logger.info(f"Research brief for {question.page_url}:\n{research}")
        else:
            research_to_use = (
                summary_report if self.use_research_summary_to_forecast else research
            )
        without_blocks = research
        self._compact_briefs[question.page_url] = self._compact_brief(question, research, summary_report)
        # Step 37, 38: the measured data and the source page, word for word, at the top of what every model, the critic
        # and the comment get.
        # Added only here, so that no digest or summary call can rewrite it.
        research = self._with_measured_data(question, research)
        research_to_use = self._with_measured_data(question, research_to_use)
        if self.run_guards is not None:  # step 38: in the Cup and the Test Bot too, where a long prompt lost the draft
            brief = await self._fitted_compact_brief(question, self._compact_briefs[question.page_url])
            record = self._research_records.get(question.page_url)
            if brief is None and record is not None and record.source is not None and record.source.compact:
                # Step 38: the source page never costs a draft; the short brief goes without it then.
                record.source.compact = ""
                brief = await self._fitted_compact_brief(question, self._compact_brief(question, without_blocks, summary_report))
            if brief is None and self.minibench_target is not None:
                self._no_compact_brief.add(question.page_url)
            elif brief is not None:
                self._compact_briefs[question.page_url] = brief
        draft_models = self._draft_models_for(question)
        outcomes = await asyncio.gather(
            *(
                self._forecast_with_model(model, question, research_to_use)
                for model in draft_models
            ),
            return_exceptions=True,
        )
        if self.minibench_target is not None and self.run_guards is not None:
            draft_models, outcomes = await self._replace_failed_drafts(question, research_to_use, draft_models, outcomes)
        try:
            succeeded, failed = split_ensemble_outcomes(draft_models, outcomes)
            self._ensemble_results[question.page_url] = (succeeded, failed)
            self.draft_counts[question.page_url] = len(succeeded)  # MiniBench's run summary (counts only)
            self.draft_providers[question.page_url] = provider_counts(model for model, _ in succeeded)
            self.draft_failures[question.page_url] = provider_counts(model for model, _ in failed)
            errors = [f"{model_label(m)}: {e.__class__.__name__}: {e}" for m, e in failed]
            if errors:
                logger.warning(f"Ensemble models failed for {question.page_url}: {errors}")
            shortfall = self._draft_shortfall([model for model, _ in succeeded])
            if shortfall is not None:
                raise EnsembleTooSmall(
                    f"Only {len(succeeded)} of {len(draft_models)} models forecast "
                    f"({shortfall}); not posting. Errors: {errors}",
                    page_url=question.page_url,
                    failures=failed,
                )
            # v5.1: the critic's verdicts, revisions of flagged drafts and the critic's own
            # forecast. Without a critic these are the drafts, unchanged (plain median).
            predictions = await self._critique_and_revise(question, research_to_use, succeeded)
        finally:
            self._compact_briefs.pop(question.page_url, None)
            self._no_compact_brief.discard(question.page_url)
        return ResearchWithPredictions(
            research_report=research,
            summary_report=summary_report,
            errors=errors,
            predictions=predictions,
        )

    def _draft_shortfall(self, succeeded: list[str]) -> str | None:
        """
        Why these successful drafts are too few to post, or None. Normally at
        least MIN_DRAFTS drafts from MIN_DRAFT_PROVIDERS providers; when every
        provider other than OpenRouter is out for this run (no key, off,
        capped), the v4.3 rule: at least MIN_ENSEMBLE_MODELS models.
        """
        if self.minibench_target is not None:
            # MiniBench: forecast with whatever models are left rather than skip the question.
            return None if succeeded else "no draft model answered"
        registry = self.run_guards.providers if self.run_guards is not None else None
        in_play = {
            providers.provider_of(registry_name(model))
            for model in self.ensemble_models
            if registry is None or not registry.provider_off(registry_name(model))
        }
        if not in_play - {"openrouter"}:
            if len(succeeded) < MIN_ENSEMBLE_MODELS:
                return f"minimum {MIN_ENSEMBLE_MODELS}"
            return None
        used = {providers.provider_of(registry_name(model)) for model in succeeded}
        if len(succeeded) < MIN_DRAFTS or len(used) < MIN_DRAFT_PROVIDERS:
            return (
                f"minimum {MIN_DRAFTS} drafts from {MIN_DRAFT_PROVIDERS} providers; "
                f"got {len(succeeded)} from {len(used)}"
            )
        return None

    def _compact_brief(self, question: MetaculusQuestion, research: str, summary: str) -> str:
        """
        The short brief for COMPACT_BRIEF_MODELS: the synthesis and the market prices, else cut research; the
        measured data (step 37) and the source page's values (step 38) go first and are never cut.
        """
        record = self._research_records.get(question.page_url)
        if record is not None and record.digests and summary:
            markets = record.markets.text if record.markets is not None else ""
            brief = f"*Synthesis of the news research:*\n{summary}\n\n{markets}".strip()
        else:
            brief = research
        room = MAX_COMPACT_BRIEF_CHARS - len(self._code_blocks(question, compact=True))
        if len(brief) > room:
            brief = brief[:room].rsplit(" ", 1)[0] + COMPACT_BRIEF_CUT
        return f"{self._with_measured_data(question, brief, compact=True)}\n\n{COMPACT_BRIEF_NOTE}"

    def _code_blocks(self, question: MetaculusQuestion, compact: bool = False) -> str:
        """What code put together for this question: the measured data, then the source page (shorter if `compact`)."""
        record = self._research_records.get(question.page_url)
        if record is None:
            return ""
        measured = record.measured.text if record.measured is not None else ""
        source = "" if record.source is None else record.source.compact if compact else record.source.text
        return "\n\n".join(block for block in (measured, source) if block)

    def _with_measured_data(self, question: MetaculusQuestion, research: str, compact: bool = False) -> str:
        block = self._code_blocks(question, compact)
        return f"{block}\n\n{research}" if block else research

    async def _fitted_compact_brief(self, question: MetaculusQuestion, brief: str) -> str | None:
        """
        Step 36 (MiniBench) and 38 (all runs): `brief` cut so that the whole prompt (instructions, question, criteria) fits the input
        limit of every model in COMPACT_BRIEF_MODELS, which otherwise refuses it without a request; None when less
        than MIN_COMPACT_BRIEF_CHARS of it would be left. The blocks at its top (steps 37 and 38) are never cut.
        """
        limit = min(providers.MODELS[model].max_input_tokens for model in COMPACT_BRIEF_MODELS)
        block = self._code_blocks(question, compact=True)
        head = f"{block}\n\n" if block else ""
        body = brief.removesuffix(COMPACT_BRIEF_NOTE).rstrip().removeprefix(head)
        for _ in range(3):  # the prompt's own clean-up of the text can shift its length a little
            length = await self._prompt_chars(question, brief)
            over = 0 if length is None else length - (3 * limit - 1)  # providers.estimate_tokens: 3 characters a token
            if over <= 0:
                return brief
            keep = len(body) - over - len(COMPACT_BRIEF_CUT)
            if keep < max(0, MIN_COMPACT_BRIEF_CHARS - len(head)):
                return None
            body = body.removesuffix(COMPACT_BRIEF_CUT)[:keep].rsplit(" ", 1)[0] + COMPACT_BRIEF_CUT
            brief = f"{head}{body}\n\n{COMPACT_BRIEF_NOTE}"
        return None

    async def _prompt_chars(self, question: MetaculusQuestion, research: str) -> int | None:
        """The length of the forecast prompt with this research: built, never sent. None if it can't be told."""
        forecasts = (
            (BinaryQuestion, self._run_forecast_on_binary),
            (MultipleChoiceQuestion, self._run_forecast_on_multiple_choice),
            (DateQuestion, self._run_forecast_on_date),
            (NumericQuestion, self._run_forecast_on_numeric),
        )
        build = next((run for kind, run in forecasts if isinstance(question, kind)), None)
        if build is None:
            return None

        async def measure() -> int | None:
            _current_forecaster.set(_PromptMeasure())  # type: ignore[arg-type]
            try:
                await build(question, research)  # type: ignore[arg-type]
            except _PromptBuilt as built:
                return built.chars
            return None

        return await asyncio.create_task(measure())  # its own task: the forecaster set there stays there

    @staticmethod
    def _require_complete(reasoning: str) -> None:
        """Before the parser LLM: an answer cut off at the output limit has no final answer to find."""
        if providers.TRUNCATED_MARKER in reasoning:
            raise ValueError("answer cut off at the output limit before the final answer")

    async def _forecast_with_model(
        self, model: str, question: MetaculusQuestion, research: str, note: str = ""
    ) -> ReasonedPrediction:
        _current_forecaster.set(ensemble_llm(model))
        _current_draft.set(model)
        if model in COMPACT_BRIEF_MODELS:
            research = self._compact_briefs.get(question.page_url, research)
        if note:  # a revision request: the critic's finding, after the research
            research = f"{research}\n\n{note}"
        prediction = await self._make_prediction(question, research)
        return prediction.model_copy(
            update={"reasoning": f"*Model*: {model_label(model)}\n\n{prediction.reasoning}"}
        )

    def _forecaster_llm(self) -> GeneralLlm:
        return _current_forecaster.get() or self.get_llm("default", "llm")

    ##################################### CRITIQUE (v5.1) #####################################

    def _llm_calls_left(self) -> int:
        guards = self.run_guards
        return guards.max_llm_calls - guards.llm_calls if guards is not None else 0

    async def _critique_and_revise(
        self,
        question: MetaculusQuestion,
        research: str,
        drafts: list[tuple[str, ReasonedPrediction]],
    ) -> list[ReasonedPrediction]:
        """
        The predictions to aggregate: the drafts in order (a revised draft in
        place of its first version), then the critic's own forecast; their
        vote weights go to _aggregate_predictions. With no critic configured,
        no critic model available, an incomplete review or any error in this
        step, the drafts are returned unchanged and the plain median is posted
        (v5.0's behaviour); nothing here fails the question or the run.
        """
        predictions = [prediction for _, prediction in drafts]
        if not self.critic_llms or self.run_guards is None:
            return predictions
        record = CritiqueRecord(page_url=question.page_url)
        self._critiques[question.page_url] = record
        self.critique_log.append(record)
        if isinstance(question, ConditionalQuestion) or len(drafts) < 2:
            record.notes.append("not used for conditional questions or a single draft")
            return predictions
        try:
            return await self._run_critique(question, research, drafts, record)
        except Exception as e:  # a bug here must not cost the forecast
            logger.warning(f"Critique step failed for {question.page_url}: {e!r}; posting the plain median")
            record.critic = ""
            record.notes.append(f"the critique step failed ({e.__class__.__name__})")
            self._vote_weights.pop(question.page_url, None)
            return predictions

    async def _run_critique(
        self,
        question: MetaculusQuestion,
        research: str,
        drafts: list[tuple[str, ReasonedPrediction]],
        record: CritiqueRecord,
    ) -> list[ReasonedPrediction]:
        assert self.run_guards is not None and self.critic_llms
        url = question.page_url
        registry = self.run_guards.providers
        predictions = [prediction for _, prediction in drafts]
        record.plain = compact_forecast(await self._median([p.prediction_value for p in predictions], question))

        # 1. The review: the first critic model that can be called and gives every draft a verdict.
        prompt = self._critic_prompt(question, research, drafts)
        tokens = providers.estimate_tokens(prompt)
        verdicts: list[Verdict] | None = None
        answer, reviewer = "", None
        for llm in self.critic_llms:
            label = llm.model.split("/", 1)[1]
            if self._llm_calls_left() < CRITIC_MIN_CALLS_LEFT:
                record.notes.append("too few LLM calls left in this run for the critic")
                break
            reason = registry.unavailable_reason(llm.model, tokens)
            if reason is None and self.minibench_target is not None:
                reason = minibench_azure_critic_refusal(registry, llm.model, tokens)
            if reason is not None:
                record.notes.append(f"{label} not called ({reason})")
                continue
            try:
                answer = await llm.invoke(prompt)
            except Exception as e:
                record.notes.append(f"{label} failed ({getattr(e, 'label', e.__class__.__name__)})")
                continue
            logger.info(f"Critique of {url} by {label}:\n{answer}")
            verdicts = critic.parse_verdicts(answer, len(drafts))
            if verdicts is None:
                record.notes.append(f"{label} did not give a verdict for every draft; its review was not used")
                continue
            reviewer = llm
            record.critic = label if llm is self.critic_llms[0] else f"{label}, fallback"
            break
        if verdicts is None or reviewer is None:
            return predictions
        weights, softened = critic.vote_weights(verdicts)
        if softened:
            record.notes.append(softened)

        # 2. The critic's own forecast, parsed like a draft (regex first), one vote.
        own: ReasonedPrediction | None = None
        own_text = critic.split_answer(answer)[1]
        status_quos = self._status_quos.setdefault(url, [])
        before = len(status_quos)
        if own_text:
            _current_forecaster.set(reviewer)
            _current_draft.set(None)
            try:
                own = await self._reasoning_to_forecast(question, own_text)
            except Exception as e:
                logger.warning(f"The critic's own forecast for {url} could not be read: {e!r}")
        status_quos[before:] = [(CRITIC_LABEL, sq, direction) for _, sq, direction in status_quos[before:]]
        # One model, one vote: if the critic also wrote a draft (the Azure fallback), its forecast
        # as the critic, made after reading every draft, replaces that draft (the first, if it wrote several:
        # the critic never adds to the votes its model already has).
        own_draft = None
        if own is not None:
            own_draft = next((i for i, (model, _) in enumerate(drafts) if registry_name(model) == reviewer.model), None)
        if own_draft is not None:
            weights[own_draft] = 0

        # 3. Revisions: only drafts flagged with a factual or criteria error, by their own model.
        from forecasting_tools.data_models.data_organizer import DataOrganizer

        report_type = DataOrganizer.get_report_type_for_question_type(type(question))
        revised: dict[int, str] = {}
        for index in critic.revision_order(verdicts):
            if index == own_draft:
                continue
            if record.revisions >= critic.MAX_REVISIONS_PER_QUESTION:
                revised[index] = f"Not revised (at most {critic.MAX_REVISIONS_PER_QUESTION} revisions per question)."
                continue
            if self._llm_calls_left() < CRITIC_MIN_CALLS_LEFT:
                revised[index] = "Not revised (too few LLM calls left in this run)."
                continue
            model, draft = drafts[index]
            name = registry_name(model)
            sent_before = registry.model_calls.get(name, 0)
            before = len(status_quos)
            readable = report_type.make_readable_prediction(draft.prediction_value).strip()
            note = self._revision_note(readable, draft.reasoning, verdicts[index])
            try:
                revision = await self._forecast_with_model(model, question, research, note=note)
            except Exception as e:
                del status_quos[before:]
                sent = registry.model_calls.get(name, 0) > sent_before
                record.revisions += int(sent)
                why = e.__class__.__name__ if sent else "its model could not be called"
                revised[index] = f"Not revised ({why}); the verdict stands."
                logger.warning(f"Revision by {model_label(model)} for {url} failed: {e!r}")
                continue
            record.revisions += 1
            # The revised draft replaces the first one and counts at least half a vote.
            status_quos[:before] = [entry for entry in status_quos[:before] if entry[0] != model]
            weights[index] = max(weights[index], critic.REVISED_MIN_WEIGHT)
            first = compact_forecast(draft.prediction_value)
            predictions[index] = revision.model_copy(
                update={
                    "reasoning": revision.reasoning.replace(
                        "\n\n",
                        f"\n\n*Revised after the critic's review ({verdicts[index].text()}) First draft: {first}*\n\n",
                        1,
                    )
                }
            )
            votes = "one vote" if weights[index] >= critic.VOTE_WEIGHTS[critic.KEEP] else "half a vote"
            revised[index] = f"Revised by its model to {compact_forecast(revision.prediction_value)}; counts as {votes}."

        # 4. The record for the comment and the job summary; the votes for the median.
        discarded = {model for (model, _), weight in zip(drafts, weights) if weight == 0}
        status_quos[:] = [entry for entry in status_quos if entry[0] not in discarded]
        for index, ((model, draft), verdict) in enumerate(zip(drafts, verdicts)):
            line = f"{model_label(model)} ({compact_forecast(draft.prediction_value)}): {verdict.text()}"
            if index == own_draft:
                line += " Not counted: this model is also the critic, and its forecast as the critic is its one vote."
            record.draft_lines.append(f"{line} {revised[index]}" if index in revised else line)
        if own is not None:
            record.own = compact_forecast(own.prediction_value)
            predictions.append(
                own.model_copy(update={"reasoning": f"*Model*: {CRITIC_LABEL} ({record.critic})\n\n{answer}"})
            )
            weights.append(critic.CRITIC_WEIGHT)
        else:
            record.notes.append("the critic's own forecast could not be read; it has no vote")
        self._vote_weights[url] = weights
        return predictions

    async def _reasoning_to_forecast(self, question: MetaculusQuestion, reasoning: str) -> ReasonedPrediction:
        """An answer that is already written (the critic's own forecast), parsed like a draft."""
        if isinstance(question, BinaryQuestion):
            return await self._binary_reasoning_to_forecast(question, reasoning)
        if isinstance(question, MultipleChoiceQuestion):
            return await self._multiple_choice_reasoning_to_forecast(question, reasoning)
        if isinstance(question, DateQuestion):
            return await self._date_reasoning_to_forecast(question, reasoning)
        if isinstance(question, NumericQuestion):
            return await self._numeric_reasoning_to_forecast(question, reasoning)
        raise ValueError(f"No critic forecast for question type {type(question).__name__}")

    def _critic_answer_format(self, question: MetaculusQuestion) -> str:
        """The final-answer lines of the critic's own forecast: the same format the drafts use."""
        if isinstance(question, BinaryQuestion):
            return 'The last line is your final answer as: "Probability: ZZ%", 0-100'
        if isinstance(question, MultipleChoiceQuestion):
            return (
                f"The last lines are your final probabilities for the options, in this order {question.options}, as:\n"
                "Option_A: Probability_A\nOption_B: Probability_B\n...\nOption_N: Probability_N"
            )
        percentiles = "\n".join(f"Percentile {p}: XX" for p in (10, 20, 40, 60, 80, 90))
        if isinstance(question, DateQuestion):
            return (
                "Dates as YYYY-MM-DD, in chronological order from Percentile 10 to Percentile 90. "
                "The last lines are your final answer as:\n" + percentiles.replace("XX", "YYYY-MM-DD")
            )
        return (
            "Values in the question's units, never in scientific notation, increasing from Percentile 10 to "
            "Percentile 90. If the answer stays at a value already known today when nothing happens before the "
            "deadline (a record that can only be exceeded, a count that can only grow), that value is the status "
            "quo value: put exactly your estimated chance of no change of the distribution at that value (for "
            "example, a value that can only rise and a 65% chance of no change: Percentiles 10, 20, 40 and 60 all "
            "equal it and Percentile 80 is above it), and never put a percentile where the outcome is impossible. "
            "The last lines are your final answer as:\n"
            'Status quo value: XX (or "none")\nChance of no change: XX% (or "none")\n' + percentiles
        )

    def _critic_prompt(
        self, question: MetaculusQuestion, research: str, drafts: list[tuple[str, ReasonedPrediction]]
    ) -> str:
        from forecasting_tools.data_models.data_organizer import DataOrganizer

        report_type = DataOrganizer.get_report_type_for_question_type(type(question))
        blocks = []
        for number, (_, prediction) in enumerate(drafts, 1):  # no model names: a blind review
            readable = report_type.make_readable_prediction(prediction.prediction_value).strip()
            blocks.append(
                f"=== Draft {number} ===\nIts forecast:\n{readable}\n\nIts reasoning:\n"
                f"{draft_text(prediction.reasoning, MAX_DRAFT_CHARS_FOR_CRITIC)}"
            )
        details = ""
        if isinstance(question, MultipleChoiceQuestion):
            details = f"The options are: {question.options}"
        elif isinstance(question, (NumericQuestion, DateQuestion)):
            upper, lower = self._create_upper_and_lower_bound_messages(question)
            unit = getattr(question, "unit_of_measure", None)
            details = f"{'Units for answer: ' + unit if unit else ''}\n{lower}\n{upper}".strip()
        count = len(drafts)
        verdict_lines = "\n".join(
            f"Draft {n}: <keep, down-weight or discard> | error: <none, factual or criteria> | <reason>"
            for n in range(1, count + 1)
        )
        return clean_indents(
            f"""
            You are the reviewer of a forecasting team. {count} forecasters each wrote a draft forecast for the same question from the same research. Check every draft against the research, the prediction-market lines in it and the question's resolution criteria and fine print. Then give your own forecast.

            The question:
            {question.question_text}

            {details}

            Background:
            {question.background_info}

            Resolution criteria (not yet satisfied):
            {question.resolution_criteria}

            Fine print:
            {question.fine_print}

            Today is {datetime.now().strftime("%Y-%m-%d")}.

            The research every forecaster received (one of them may have had only its measured data, source page values, synthesis and market lines):
            {research}

            The drafts:
            {(chr(10) * 2).join(blocks)}

            How to review each draft:
            - Judge facts only against the research above and the question text. Your own memory may be out of date: never use it to call a draft wrong.
            - Factual error: the draft relies on something the research contradicts or does not contain: a wrong date, value, count or event; an older value where the research has a newer one; a market price that is not in the research; something treated as having happened, or not happened, against the research.
            - Criteria error: the draft forecasts something other than what resolves this question: the wrong deadline or time window, threshold, place, actor or resolution source; fine print ignored; events counted that do not count, or left out although they count; a market on a different event, threshold or deadline used as if it matched.
            - An error matters only if the draft's forecast depends on it. A slip that would not change the forecast is no reason to down-weight.
            - A draft is not wrong because it disagrees with the other drafts or with you. A different judgment of the same facts and criteria is "keep". A short draft is not worse for being short.

            The verdicts:
            - keep: no error that changes the forecast. It counts as one vote.
            - down-weight: an error or an unsupported step that changes the forecast somewhat. It counts as half a vote.
            - discard: the forecast rests on a factual or criteria error, so its number carries no information. It does not count.
            Write the error as "factual" or "criteria" only when that error is your reason for a down-weight or a discard; otherwise "none". A forecaster flagged with a factual or criteria error is asked to revise, so the reason must say exactly what is wrong and what the research or the criteria say instead, with the date or the wording.

            Then your own forecast.
            {self._public_forecast_guidance()}
            Good forecasters put extra weight on the status quo outcome, since the world changes slowly most of the time.

            Answer in exactly this format and nothing else:

            VERDICTS:
            {verdict_lines}

            OWN FORECAST:
            <your reasoning in at most 250 words: what exactly the criteria require, the status quo and the time left, the closest public forecast if there is one, the decisive facts with their dates>
            {self._critic_answer_format(question)}
            """
        )

    @staticmethod
    def _revision_note(readable_forecast: str, reasoning: str, verdict: Verdict) -> str:
        """Appended to the research of a flagged draft's model: what the critic found, and what to do about it."""
        return (
            "---\n"
            "REVIEW OF YOUR FIRST DRAFT (this part is not research)\n"
            "You already wrote a first draft for this question. Your first forecast was:\n"
            f"{readable_forecast}\n\n"
            "A reviewer checked it against the research above and the resolution criteria and reported a "
            f"{verdict.error} error:\n{verdict.reason or '(no details given)'}\n\n"
            "Check the reviewer's point against the research and the criteria. If the reviewer is right, correct "
            "the error and forecast again from the corrected facts or criteria. If the research and the criteria "
            "show that the reviewer is wrong, say why in one sentence and keep your forecast. Do not change your "
            "forecast for any other reason, and do not simply split the difference. Write your full answer again "
            "in the required format.\n\n"
            f"Your first draft's reasoning:\n{draft_text(reasoning, MAX_DRAFT_CHARS_FOR_REVISION)}\n"
            "---"
        )

    async def _aggregate_predictions(
        self, predictions: list[PredictionTypes], question: MetaculusQuestion
    ) -> PredictionTypes:
        # v5.1: a weighted median. After a critique the weights are in half votes
        # (keep 2, down-weight 1, discard 0, the critic's own forecast 2) and each
        # prediction is repeated that many times; without one this is the plain median.
        weights = self._vote_weights.pop(question.page_url, None)
        if weights is not None and len(weights) == len(predictions):
            predictions = critic.expand_votes(predictions, weights) or predictions
        aggregated = await self._median(predictions, question)
        if isinstance(question, BinaryQuestion):
            aggregated = critic.clamp_binary(aggregated)  # type: ignore[arg-type]
        record = self._critiques.get(question.page_url)
        if record is not None:
            record.posted = compact_forecast(aggregated)
        return aggregated

    async def _median(
        self, predictions: list[PredictionTypes], question: MetaculusQuestion
    ) -> PredictionTypes:
        # forecasting-tools already takes the median for binary questions and
        # the median CDF for numeric/date ones, but averages multiple choice.
        if isinstance(question, MultipleChoiceQuestion):
            return median_option_list(predictions)  # type: ignore[arg-type]
        aggregated = await super()._aggregate_predictions(predictions, question)
        if any(isinstance(p, ExactBoundsDistribution) for p in predictions):
            # Keep a status-quo share or a tail at a closed bound in its bins when posted.
            return ExactBoundsDistribution(**aggregated.model_dump())  # type: ignore[union-attr]
        return aggregated

    def _create_unified_explanation(
        self,
        question: MetaculusQuestion,
        research_prediction_collections: list[ResearchWithPredictions],
        aggregated_prediction: PredictionTypes,
        final_cost: float,
        time_spent_in_minutes: float,
    ) -> str:
        explanation = super()._create_unified_explanation(
            question,
            research_prediction_collections,
            aggregated_prediction,
            final_cost,
            time_spent_in_minutes,
        )
        # ForecastReport requires the comment to start with "# SUMMARY" (then
        # RESEARCH and FORECASTS sections), so the header goes inside it, as
        # plain lines rather than headings.
        summary_heading = "# SUMMARY\n"
        explanation = explanation.lstrip()
        assert explanation.startswith(summary_heading), explanation[:50]
        header = self._ensemble_header(question, aggregated_prediction)
        previous = self.update_previous.get(question.id_of_question or 0)
        if previous is not None:
            # v5.2: an update's comment starts with "Update" and the previous forecast.
            # The first heading must still contain "summary" (ForecastReport's sections).
            update_lines = (
                "# Update — SUMMARY\n"
                f"Previous forecast by this bot ({previous.time.strftime('%Y-%m-%d %H:%M')} UTC): "
                f"{previous.value}\n"
                f"Automatic update: this bot's last forecast on this question was at least "
                f"{UPDATE_MIN_AGE_DAYS} days old (Cup rule: oldest first, by the age of the last "
                "forecast only).\n"
            )
            return f"{update_lines}{header}\n\n{explanation.removeprefix(summary_heading)}"
        return f"{summary_heading}{header}\n\n{explanation.removeprefix(summary_heading)}"

    def _ensemble_header(
        self, question: MetaculusQuestion, aggregated_prediction: PredictionTypes
    ) -> str:
        """Version, each model's forecast, and the news research used; first in the comment."""
        from forecasting_tools.data_models.data_organizer import DataOrganizer

        report_type = DataOrganizer.get_report_type_for_question_type(type(question))
        succeeded, failed = self._ensemble_results.pop(question.page_url, ([], []))
        record = self._critiques.pop(question.page_url, None)
        # MiniBench (step 29) asks only the models of its plan; elsewhere every draft model.
        asked = self._planned_drafts.pop(question.page_url, len(self.ensemble_models))
        if record is not None and record.critic:
            ensemble = (
                f"*Ensemble*: {len(succeeded)} of {asked} models answered; posted: "
                "median of the surviving drafts with the critic as one vote (first drafts listed here)"
            )
        else:
            ensemble = f"*Ensemble*: median of {len(succeeded)} of {asked} models"
        lines = [f"Bot version: {BOT_VERSION}", "", ensemble]
        for model, prediction in succeeded:
            readable = report_type.make_readable_prediction(prediction.prediction_value)
            lines.append(f"- {model_label(model)}: {readable}")
        for model, error in failed:
            lines.append(f"- {model_label(model)}: failed ({error.__class__.__name__})")
        lines.append(
            f"- **Posted median**: {report_type.make_readable_prediction(aggregated_prediction)}"
        )
        status_quos = self._status_quos.pop(question.page_url, [])
        if status_quos and isinstance(aggregated_prediction, NumericDistribution):
            lines.append(status_quo_line(status_quos, aggregated_prediction))
        if record is not None:
            lines += ["", *record.lines()]
        lines += ["", *research_header_lines(self._research_records.pop(question.page_url, None))]
        header = "\n".join(lines)
        logger.info(f"Comment header for {question.page_url}:\n{header}")
        return header

    ##################################### RESEARCH #####################################

    async def run_research(self, question: MetaculusQuestion) -> str:
        async with self._concurrency_limiter:
            research = ""
            researcher = self.get_llm("researcher")

            prompt = self._get_research_prompt(question, researcher)

            if isinstance(researcher, GeneralLlm):
                research = await researcher.invoke(prompt)
            elif researcher in (NEWS_RESEARCHER, "asknews/news-summaries"):
                research = await self._run_news_research(question)
            elif (
                researcher == "asknews/deep-research/low-depth"
                or researcher == "asknews/deep-research/medium-depth"
                or researcher == "asknews/deep-research/high-depth"
            ):
                research = await AskNewsSearcher().call_preconfigured_version(
                    researcher, prompt
                )
            elif researcher.startswith("smart-searcher"):
                model_name = researcher.removeprefix("smart-searcher/")
                searcher = SmartSearcher(
                    model=model_name,
                    temperature=0,
                    num_searches_to_run=2,
                    num_sites_per_search=10,
                    use_advanced_filters=False,
                )
                research = await searcher.invoke(prompt)
            elif not researcher or researcher == "None" or researcher == "no_research":
                research = ""
            else:
                research = await self.get_llm("researcher", "llm").invoke(prompt)
            logger.info(f"Found Research for URL {question.page_url}:\n{research}")
            return research

    async def _run_news_research(self, question: MetaculusQuestion) -> str:
        """
        1. AskNews, if its key is set, it hasn't failed earlier this run and its
           per-run cap covers a whole question.
        2. Otherwise, or after any AskNews error or an empty AskNews result,
           Tavily (tavily_news.py), if TAVILY_API_KEY is set, it hasn't failed
           earlier this run and its search cap has room.
        3. Otherwise, or if Tavily errors or finds nothing, GDELT (free_news.py)
           as a last resort: one request, no retries.
        4. If that finds nothing either, the forecast goes ahead without
           research and the comment says why.
        Before any of them (step 37) code fetches measured weather or price data
        if the query writer asked for it (_try_measured_data), and (step 38) opens the
        page the question resolves by (_try_source_page).
        Every source uses the same two LLM-written queries (one LLM call). None
        of this fails the run, except a refusal by our own AskNews cap, which
        counts as a cap breach (the budget is checked first).
        """
        record = ResearchRecord()
        self._research_records[question.page_url] = record
        self._researched += 1
        measured_on, pages_on = self._measured_data_on(), self._source_pages_on()
        if measured_on or pages_on:
            record.queries = await self._write_search_queries(question)
            logger.info(f"Search queries for {question.page_url}: {record.queries._replace(pages=())}")
            await asyncio.gather(
                *([self._try_measured_data(question, record)] if measured_on else []),
                *([self._try_source_page(question, record)] if pages_on else []),
            )
        asknews_skip = self._asknews_skip_reason()
        if asknews_skip is None:
            if record.queries is None:
                record.queries = await self._write_search_queries(question)
                logger.info(f"Search queries for {question.page_url}: {record.queries}")
            research = await self._try_asknews(record)
            if research is not None:
                record.provider = "AskNews"
                return research
        else:
            record.notes.append(asknews_skip)
        research = await self._try_web_research(question, record)
        if research is not None:
            return research
        return await self._try_free_news(question, record)

    def _measured_data_on(self) -> bool:
        """Step 37: off without a request cap (only the workflows set one) or with MEASURED_DATA=false."""
        guards = self.run_guards
        return guards is not None and guards.data_requests_remaining() >= 1 and measured_data.enabled()

    async def _try_measured_data(self, question: MetaculusQuestion, record: ResearchRecord) -> None:
        """The block for the query writer's DATA lines, in record.measured. Any failure only leaves it out."""
        guards = self.run_guards
        assert guards is not None and record.queries is not None
        try:
            if self.measured is None:
                self.measured = measured_data.MeasuredData(
                    measured_data.DataFetcher(guards.try_charge_data_request, guards.widen_data_question)
                )
            requests, invalid = measured_data.parse_data_lines(
                "\n".join(record.queries.data), datetime.now(timezone.utc).date()
            )
            guards.start_data_question()
            record.measured = await self.measured.research(
                requests, unit=getattr(question, "unit_of_measure", None), invalid=invalid
            )
        except Exception as e:  # a bug here must not cost the forecast
            logger.warning(f"Measured data failed ({e.__class__.__name__})")
            record.measured = measured_data.DataResult(failed={"error": 1})
        self.data_counts[question.page_url] = record.measured
        if record.measured.failed or record.measured.invalid:
            record.notes.append(
                f"Measured data: {sum(record.measured.failed.values())} request(s) failed, "
                f"{record.measured.invalid} invalid"
            )

    def _source_pages_on(self) -> bool:
        """Step 38: off without a request cap (only the workflows set one) or with SOURCE_PAGES=false."""
        guards = self.run_guards
        return guards is not None and guards.page_requests_remaining() >= 1 and source_pages.enabled()

    def _gemini_utility(self) -> FallbackLlm | None:
        """The digests' model and its Gemini fallback; not OpenRouter's free models, whose requests are the drafts'."""
        summarizer = self.get_llm("summarizer", "llm")
        if not isinstance(summarizer, FallbackLlm):
            return None
        chain = [llm for llm in summarizer.available() if providers.provider_of(llm.model) == "gemini"]
        return FallbackLlm(chain) if chain else None

    async def _try_source_page(self, question: MetaculusQuestion, record: ResearchRecord) -> None:
        """What the page the question resolves by says, in record.source. Any failure only leaves it out."""
        guards = self.run_guards
        assert guards is not None and record.queries is not None
        try:
            choices = source_pages.choose(
                record.queries.pages, question.question_text, question.resolution_criteria, question.fine_print,
                question.background_info,
            )
            utility = self._gemini_utility()
            if not choices or utility is None:
                return
            if not self._extra_research_fits():
                record.notes.append("Source page not read: the calls left are kept for the forecasts")
                return
            if self.page_fetcher is None:
                self.page_fetcher = source_pages.PageFetcher(guards.try_charge_page_request)
            guards.start_page_question()
            read_at = datetime.now(timezone.utc)
            pages, failed = await self.page_fetcher.read(choices)
            record.source = source_pages.SourceResult(read=len(pages), failed=failed)
            if pages:
                answer = await utility.invoke(source_pages.digest_prompt(
                    question.question_text, question.resolution_criteria, question.fine_print, pages,
                    datetime.now().strftime("%Y-%m-%d"), FOLLOW_UP_LINES if self._follow_up_on() else "",
                ))
                answer = self._take_follow_up(record, "source page", answer)
                record.source = source_pages.build_block(answer, pages, failed, read_at)
        except Exception as e:  # a bug here must not cost the forecast
            logger.warning(f"Source page failed ({e.__class__.__name__})")
            record.source = source_pages.SourceResult(failed=["error"])
        self.source_counts[question.page_url] = record.source
        if record.source.failed:
            record.notes.append(f"Source page: {len(record.source.failed)} page(s) not read ({', '.join(record.source.failed)})")
        elif not record.source.text:
            record.notes.append("Source page: read, but without a value for this question")

    def _asknews_calls_for_question(self) -> int:
        """Step 33: the calls this question's AskNews research takes: its kind's cap with a ledger, else both searches."""
        account = self.run_guards.asknews_account if self.run_guards is not None else None
        return ASKNEWS_CALLS_PER_QUESTION if account is None else account.per_question

    def _asknews_skip_reason(self) -> str | None:
        guards = self.run_guards
        if not asknews_configured():
            return "AskNews not configured (no ASKNEWS_API_KEY)"
        if self.asknews_disabled_reason is not None:
            return f"AskNews failed earlier in this run ({self.asknews_disabled_reason})"
        needed = self._asknews_calls_for_question()
        if needed <= 0:
            return "AskNews not used for this kind of question"
        if guards is None or guards.asknews_calls_remaining() < needed:
            used = guards.asknews_calls if guards else 0
            cap = guards.max_asknews_calls if guards else 0
            logger.warning(f"AskNews call cap reached ({used}/{cap}); trying the free sources")
            return (
                f"AskNews call cap reached ({used}/{cap} used, "
                f"{needed} needed per question)"
            )
        # Step 33: the monthly / seasonal allotment (and, for MiniBench and the Cup, the tournament's reserve)
        # must cover the whole question before a query is written; a request it would refuse is never sent.
        if guards.asknews_account is not None and not guards.asknews_account.can_start(needed):
            return "AskNews monthly or seasonal allotment reached (hard stop under the plan)"
        return None

    async def _try_asknews(self, record: ResearchRecord) -> str | None:
        """AskNews research, or None after noting why (AskNews is then off for the run)."""
        guards = self.run_guards
        assert guards is not None and record.queries is not None
        guards.start_asknews_question()
        try:
            research, articles = await self._search_asknews(record.queries)
        except (AskNewsBudgetExceeded, Exception) as e:
            # Any AskNews error (auth, quota, rate limit, 4xx/5xx, network)
            # only costs AskNews for this run. A refusal by our own cap is a
            # cap breach (the budget is checked first), so the run exits 1.
            if isinstance(e, AskNewsBudgetExceeded):
                guards.budget_exceeded = True
            self.asknews_disabled_reason = e.__class__.__name__
            logger.warning(
                f"AskNews research failed; using the free sources and not calling "
                f"AskNews again this run: {e!r}"
            )
            record.notes.append(f"AskNews failed ({e.__class__.__name__}); free sources tried")
            return None
        if articles == 0:
            record.notes.append("AskNews found no articles; free sources tried")
            return None
        return research

    def _tavily_skip_reason(self) -> str | None:
        """Why Tavily can't be searched for this question, or None (the researcher then exists)."""
        guards = self.run_guards
        if not tavily_configured():
            return "Tavily not configured (no TAVILY_API_KEY)"
        if guards is None or guards.tavily_searches_remaining() < 1:
            used = guards.tavily_searches if guards else 0
            cap = guards.max_tavily_searches if guards else 0
            return f"Tavily search cap reached ({used}/{cap} used)"
        if self.tavily is None:
            self.tavily = TavilyResearcher(
                os.environ["TAVILY_API_KEY"].strip(), guards.try_charge_tavily_search
            )
        if self.tavily.disabled_reason is not None:
            return f"Tavily failed earlier in this run ({self.tavily.disabled_reason})"
        return None

    def _exa_skip_reason(self) -> str | None:
        """Why Exa can't be searched for this question, or None (the researcher then exists)."""
        guards = self.run_guards
        if not exa_configured():
            return "Exa not configured (no EXA_API_KEY)"
        if guards is None or guards.exa_searches_remaining() < 1:
            used = guards.exa_searches if guards else 0
            cap = guards.max_exa_searches if guards else 0
            return f"Exa search cap reached ({used}/{cap} used)"
        if self.exa is None:
            self.exa = ExaResearcher(os.environ["EXA_API_KEY"].strip(), guards.try_charge_exa_search)
        if self.exa.disabled_reason is not None:
            return f"Exa failed earlier in this run ({self.exa.disabled_reason})"
        return None

    async def _try_web_research(self, question: MetaculusQuestion, record: ResearchRecord) -> str | None:
        """
        The market APIs, then Tavily (its market search only if the APIs found
        no market) and Exa, for one question. None, after noting why, if none
        of them found anything (then GDELT is tried). A source that is not
        configured, capped, off or failing is left out; nothing here raises.
        """
        guards = self.run_guards
        tavily_skip = self._tavily_skip_reason()
        exa_skip = self._exa_skip_reason()
        markets_on = guards is not None and guards.market_requests_remaining() >= 1
        if tavily_skip is not None:
            record.notes.append(tavily_skip)
        if exa_skip is not None and exa_configured():
            record.notes.append(exa_skip)
        if tavily_skip is not None and exa_skip is not None and not markets_on:
            return None
        assert guards is not None
        if record.queries is None:
            record.queries = await self._write_search_queries(question)
            logger.info(f"Search queries for {question.page_url}: {record.queries}")
        queries = record.queries

        if markets_on:
            if self.market_apis is None:
                self.market_apis = MarketResearcher(guards.try_charge_market_request)
            guards.start_market_question()
            try:
                record.markets = await self.market_apis.research(market_keywords(queries))
            except Exception as e:  # a bug here must not cost the forecast
                logger.warning(f"Market API research failed: {e!r}")
                record.notes.append(f"Market APIs failed ({e.__class__.__name__})")
        market_prices = record.markets is not None and bool(record.markets.quotes)

        tavily_failed = ""
        if tavily_skip is None:
            assert self.tavily is not None
            guards.start_tavily_question()
            try:
                # Tavily's search of forecasting-platform pages is only the fallback now.
                record.tavily = await self.tavily.research(
                    queries.latest, queries.archive, "" if market_prices else queries.market
                )
            except Exception as e:  # a bug here must not cost the forecast
                logger.warning(f"Tavily research failed: {e!r}")
                tavily_failed = f"Tavily search failed ({e.__class__.__name__})"
        if exa_skip is None:
            assert self.exa is not None
            guards.start_exa_question()
            try:
                record.exa = await self.exa.research(
                    queries.exa_news or queries.latest, queries.exa_background or queries.archive
                )
            except Exception as e:  # a bug here must not cost the forecast
                logger.warning(f"Exa research failed: {e!r}")
                record.notes.append(f"Exa search failed ({e.__class__.__name__})")

        tavily, exa = record.tavily, record.exa
        tavily_found = tavily is not None and bool(tavily.items or tavily.market_items)
        if tavily is not None and exa is not None:  # the same page from both: keep Tavily's
            seen = {item.url.rstrip("/") for item in tavily.items + tavily.market_items}
            exa.items = [item for item in exa.items if item.url.rstrip("/") not in seen]
        exa_found = exa is not None and bool(exa.items)
        nothing = not (tavily_found or exa_found or market_prices)
        if tavily_failed:
            record.notes.append(tavily_failed + ("; GDELT tried" if nothing else ""))
        elif tavily is not None and not tavily_found:
            record.notes.append("Tavily found nothing" + ("; GDELT tried" if nothing else ""))
        if exa is not None and not exa_found:
            record.notes.append("Exa found nothing")
        if nothing:
            return None
        parts = []
        if market_prices:
            assert record.markets is not None
            parts.append(record.markets.text)
        if tavily_found:
            assert tavily is not None
            parts.append(tavily.text)
        if exa_found:
            assert exa is not None
            parts.append(exa.text)
        if tavily_found and exa_found:
            record.provider = "Tavily + Exa"
        elif tavily_found:
            record.provider = "Tavily"
        elif exa_found:
            record.provider = "Exa"
        else:
            record.provider = "market APIs"
        return "\n".join(parts)

    def _digest_model(self) -> str | None:
        """The Gemini utility model that would write the digests, or None (then v4.3's flow is used)."""
        summarizer = self.get_llm("summarizer", "llm")
        if self.run_guards is None or not isinstance(summarizer, FallbackLlm):
            return None
        for llm in summarizer.available():
            if providers.provider_of(llm.model) == "gemini":
                return llm.model
        return None

    async def _digest_research(self, question: MetaculusQuestion, research: str) -> str:
        """
        One utility call per source (Tavily, Exa): its search results as dated
        facts, with the latest dated value of every price or count. Returns the
        market prices plus the digests (each with its source list), or
        `research` itself, unchanged, when there is nothing to digest or no
        Gemini utility model can be called (v4.3's flow: raw results).
        """
        record = self._research_records.get(question.page_url)
        if (
            record is None
            or record.provider not in ("Tavily", "Exa", "Tavily + Exa")
            or research.startswith(RESEARCH_SKIPPED_PREFIX)
        ):
            return research
        model = self._digest_model()
        if model is None:
            return research
        parts, digested = [], []
        if record.markets is not None and record.markets.quotes:
            parts.append(record.markets.text)
        for name, result in (("Tavily", record.tavily), ("Exa", record.exa)):
            if result is None or not result.text:
                continue
            try:
                digest = self._take_follow_up(record, name, await self._digest_source(question, name, result.text))
            except Exception as e:  # the raw results of this source are used instead
                logger.warning(f"{name} digest failed ({e!r}); using its raw results")
                parts.append(result.text)
                continue
            digested.append(name)
            sources = [
                f"{n}. [{short_title(item.title)}]({item.url}) ({item.domain}, {item.date or 'date unknown'})"
                for n, item in enumerate([*getattr(result, "market_items", []), *result.items], 1)
            ]
            parts.append(
                f"*Dated facts from the {name} search results:*\n{digest.strip()}\n\n"
                f"Sources ({name}):\n" + "\n".join(sources) + "\n"
            )
        if not digested:
            return research
        record.digests = f"{', '.join(digested)} ({model.split('/', 1)[1]})"
        return "\n".join(parts)

    async def _digest_source(self, question: MetaculusQuestion, source: str, text: str) -> str:
        prompt = clean_indents(
            f"""
            You extract dated facts from search results for a forecaster. The forecaster must predict:
            {question.question_text}

            It resolves according to these criteria:
            {question.resolution_criteria}

            {question.fine_print}

            Today is {datetime.now().strftime("%Y-%m-%d")}.

            Write only what the search results below say. Add no opinion, no forecast and nothing from your own knowledge. Use exactly these five headings:

            Dated facts:
            Every recent fact in the results that bears on the question, most recent first, one per line as
            - [YYYY-MM-DD] fact (source: domain)
            The date is the date the fact refers to when the text states it, otherwise the result's published date; write [date unknown] if neither is given. Keep exact numbers, names, statements by officials, scheduled dates and deadlines. At most 20 lines. Leave out results that are about something else.

            Background and base rates:
            What the results say about history and how often comparable things have happened (past cases, frequencies, typical sizes and speeds of change, historical records), one per line with the period it covers and (source: domain). At most 10 lines; "none" if the results have nothing of the kind.

            Latest values:
            Only if the results state a price, index level, count, total, poll number or other quantity that the resolution depends on: one line per quantity, naming it, then its latest value with that value's date and source, then any earlier values with their dates. The latest value is the one with the most recent date, never the first one mentioned or the one repeated most often. If two results give different values for the same date, give both. If the results state no such quantity, write only "none".

            Public forecasts:
            Every prediction-market price or forecasting-platform forecast in the results, copied exactly, with the platform, the market's question and the date of the data. Never estimate or invent a price. "none" if there are none.

            Not found:
            One line: what the forecaster would need that these results do not contain.

            Figures stated in the question itself (a current record, a threshold, a starting value, a date) are fixed: never replace them with a different figure from the results.

            The search results ({source}); each has a published date:
            {text}
            """
        )
        logger.info(f"Digesting {source} results for {question.page_url}")
        if source != FOLLOW_UP_SOURCE and self._follow_up_on():
            prompt = f"{prompt}\n\n(End of the search results.)\n{FOLLOW_UP_LINES}"
        return await self.get_llm("summarizer", "llm").invoke(prompt)

    def _follow_up_on(self) -> bool:
        """Step 38: only where the source pages' request cap is set (the workflows); SOURCE_PAGES does not matter."""
        return self.run_guards is not None and self.run_guards.max_page_requests > 0

    def _take_follow_up(self, record: ResearchRecord, name: str, digest: str) -> str:
        """The digest without its FOLLOW-UP line, whose search is kept in the record."""
        if not self._follow_up_on():
            return digest
        digest, search = split_follow_up(digest)
        if search is not None:
            record.follow_ups[name] = search
        return digest

    def _follow_up_searches(self, question: MetaculusQuestion, record: ResearchRecord) -> list[tuple[str, str]]:
        """The searches to run now; [] when none was asked for, the question closes soon or a budget is short."""
        wanted: dict[str, tuple[str, str]] = {}
        for name in ("source page", "Exa", "Tavily"):
            if name in record.follow_ups:
                wanted.setdefault(record.follow_ups[name][1].lower().rstrip("?. "), record.follow_ups[name])
        closes = question.close_time
        if closes is not None:
            closes = closes if closes.tzinfo is not None else closes.replace(tzinfo=timezone.utc)
            if closes - datetime.now(timezone.utc) < FOLLOW_UP_MIN_TIME_TO_CLOSE:
                return []
        searches = list(wanted.values())[:MAX_FOLLOW_UPS]
        while searches and not self._extra_research_fits(follow_ups=len(searches)):
            searches.pop()
        return searches

    def _extra_research_fits(self, follow_ups: int = 0) -> bool:
        """
        Step 38, part D: whether the source page (or, with `follow_ups` searches, the follow-up search) leaves enough
        for what comes before it. The source page leaves every other question its four first utility calls; the
        follow-up also their source page and their first Exa searches. So the follow-up goes first, then the page.
        """
        guards = self.run_guards
        if guards is None:
            return False
        outlook = self.minibench_outlook if self.minibench_target is not None else None
        others = max(0, outlook.todo - 1) if outlook is not None else 0
        # This question, from here on: the page's digest, two digests and the synthesis, or the follow-up's digest and
        # the synthesis.
        here, each = (2, UTILITY_CALLS_PER_QUESTION - 1) if follow_ups else (UTILITY_CALLS_FIRST, UTILITY_CALLS_FIRST)
        worst = MINIBENCH_LLM_CALLS_PER_QUESTION if self.minibench_target is not None else LLM_CALLS_PER_QUESTION_WORST_CASE
        if self._llm_calls_left() < here + worst - UTILITY_CALLS_PER_QUESTION:
            return False
        if self._utility_calls_left() < here + each * others:
            return False
        in_this_run = min(others, max(0, minibench.QUESTIONS_PER_RUN - self._researched))
        return not follow_ups or guards.exa_searches_remaining() >= follow_ups + EXA_FIRST_SEARCHES * in_this_run

    def _utility_calls_left(self) -> int:
        """Flash-Lite calls that this run and its quota day still allow, both models together."""
        assert self.run_guards is not None
        registry, left = self.run_guards.providers, 0
        for model in (providers.GEMINI_LITE, providers.GEMINI_LITE_FALLBACK):
            quota = providers.QUOTAS[providers.MODELS[model].quota]
            if registry.unavailable_reason(model) is None:
                left += min(registry.per_run[quota.name] - registry.calls[quota.name],
                            registry.day_cap(quota) - registry.day_used(quota))
        return left

    async def _add_follow_up(self, question: MetaculusQuestion, digested: str) -> str:
        """
        `digested` plus the follow-up search: the results of the searches the digests asked for, digested in one call,
        before the synthesis. Any failure, or nothing new, returns `digested` itself.
        """
        record = self._research_records.get(question.page_url)
        if record is None or not self._follow_up_on() or self._exa_skip_reason() is not None:
            return digested
        try:
            searches = self._follow_up_searches(question, record)
            utility = self._gemini_utility()
            if not searches or utility is None:
                return digested
            seen = {item.url.rstrip("/") for result in (record.tavily, record.exa) if result is not None
                    for item in [*getattr(result, "market_items", []), *result.items]}
            seen |= {address.rstrip("/") for address in (record.source.addresses if record.source is not None else [])}
            assert self.exa is not None
            if record.exa is None and self.run_guards is not None:  # Exa was not searched for this question yet
                self.run_guards.start_exa_question()
            record.follow_up = result = await self.exa.follow_up(searches, seen)
            self.follow_up_counts[question.page_url] = len(result.searches)
            logger.info(f"Follow-up search: {len(result.searches)} search(es), {len(result.items)} new page(s)")
            if not result.items:
                return digested
            digest = await self._digest_source(question, FOLLOW_UP_SOURCE, result.text)
        except Exception as e:  # a bug here must not cost the forecast
            logger.warning(f"Follow-up search failed ({e.__class__.__name__})")
            return digested
        sources = [f"{n}. [{short_title(item.title)}]({item.url}) ({item.domain}, {item.date or 'date unknown'})"
                   for n, item in enumerate(result.items, 1)]
        section = (f"*Dated facts from the {FOLLOW_UP_SOURCE.lower()} (for what the first searches left open):*\n"
                   f"{digest.strip()}\n\nSources ({FOLLOW_UP_SOURCE}):\n" + "\n".join(sources) + "\n")
        if not record.digests:
            record.digests = f"{FOLLOW_UP_SOURCE} ({utility.model.split('/', 1)[1]})"
        return section if digested.startswith(RESEARCH_SKIPPED_PREFIX) else f"{digested}\n{section}"

    async def _try_free_news(self, question: MetaculusQuestion, record: ResearchRecord) -> str:
        guards = self.run_guards
        if guards is None or guards.news_requests_remaining() < MIN_NEWS_REQUESTS_TO_START:
            used = guards.news_requests if guards else 0
            cap = guards.max_news_requests if guards else 0
            logger.warning(f"Free-news request cap reached ({used}/{cap}); skipping research")
            return self._no_research_note(
                record, f"the per-run free-news request cap was reached ({used}/{cap})"
            )
        if self.free_news is None:
            # Last resort: one GDELT request per question, no retries.
            self.free_news = FreeNewsResearcher(guards.try_charge_news_request, single_attempt=True)
        if self.free_news.gdelt_disabled_reason is not None:
            return self._no_research_note(
                record,
                f"GDELT failed earlier in this run ({self.free_news.gdelt_disabled_reason})",
            )
        if record.queries is None:
            record.queries = await self._write_search_queries(question)
            logger.info(f"Search queries for {question.page_url}: {record.queries}")
        guards.start_news_question()
        try:
            result = await self.free_news.research(record.queries.latest, record.queries.archive)
        except Exception as e:  # a bug here must not cost the forecast
            logger.warning(f"Free news research failed: {e!r}")
            return self._no_research_note(record, f"free news search failed ({e.__class__.__name__})")
        record.free_news = result
        if not result.items:
            why = "; ".join(result.errors) or "no articles found"
            return self._no_research_note(record, f"the free news search (GDELT) found nothing ({why})")
        record.provider = "GDELT"
        return result.text

    @staticmethod
    def _no_research_note(record: ResearchRecord, why: str) -> str:
        notes = "; ".join([*record.notes, why])
        return (
            f"{RESEARCH_SKIPPED_PREFIX}: {notes}. This forecast was made without news research."
        )

    async def _write_search_queries(self, question: MetaculusQuestion) -> SearchQueries:
        """One LLM call; any failure falls back to the question text."""
        prompt = self._query_prompt(question, with_data=self._measured_data_on(), with_pages=self._source_pages_on())
        try:
            text = await self.get_llm("summarizer", "llm").invoke(prompt)
        except Exception as e:
            logger.warning(f"Search query writer failed; using the question text: {e!r}")
            text = ""
        return parse_search_queries(text, fallback=question.question_text)

    @staticmethod
    def _query_prompt(question: MetaculusQuestion, with_data: bool, with_pages: bool = False) -> str:
        """The query writer's prompt; `with_data` (step 37) also asks for the DATA lines, `with_pages` (38) for PAGE."""
        prompt = clean_indents(
            f"""
            You write news search queries for a forecaster. The forecaster must predict:
            {question.question_text}

            It resolves according to these criteria:
            {question.resolution_criteria}

            {question.fine_print}

            Today is {datetime.now().strftime("%Y-%m-%d")}.

            Write five web search queries and one keyword line. The search engines match by meaning, not by keywords, so write each query as a short, natural phrase of 5 to 10 words, the way a news headline would describe the topic, not a list of keywords.
            - Use the everyday words news articles use, not the question's resolution wording (for example "interest rate cut", not "a reduction of the policy rate").
            - Pin down the exact topic so it can't match a different subject that shares some words: full names of the people, organisations, companies and countries, and the specific law, treaty, programme or event (for example "Section 230 of the US Communications Decency Act", not "Section 230").
            - No quotes, operators, site: filters, or filler words such as "latest", "news" or "updates".
            The lines:
            - LATEST: recent news (the last two weeks) on the specific event, actors or numbers the resolution depends on; end it with the month and year.
            - ARCHIVE: background and base rates: the current status and history of what the resolution depends on, and how often similar things have happened before.
            - MARKET: searched only on prediction markets and forecasting sites (Polymarket, Kalshi, Manifold, Metaculus, Good Judgment Open). Word it the way such a site would title a market on the same event, usually a short question with the deadline (for example "Will the Fed cut interest rates in December 2026?" or "Bitcoin price at end of 2026").
            - EXA_NEWS: for a second search engine, recent news again but from another angle than LATEST: the most recent value, decision, statement or scheduled date of the exact quantity or actor the resolution depends on; end it with the month and year.
            - EXA_BACKGROUND: for the second search engine, the reference class: how often and how fast comparable things have happened (base rates, past cases, typical sizes of change), not this event's own history.
            - KEYWORDS: 2 or 3 plain keywords for the search box of a prediction-market site, the main names only (for example "Fed rate cut" or "Nvidia stock"), no dates and no question words.

            Answer with exactly these six lines and nothing else:
            LATEST: <query>
            ARCHIVE: <query>
            MARKET: <query>
            EXA_NEWS: <query>
            EXA_BACKGROUND: <query>
            KEYWORDS: <keywords>
            """
        )
        extra = [(measured_data.PROMPT_LINES, "DATA: <weather, price or none>")] if with_data else []
        extra += [(source_pages.PROMPT_LINES, source_pages.ANSWER_LINE)] if with_pages else []
        if not extra:
            return prompt
        start, end = prompt.split("Answer with exactly these six lines and nothing else:")
        return (
            start + "\n".join(lines for lines, _ in extra) + "\n\n"
            + f"Answer with exactly these lines and nothing else:{end.rstrip()}\n"
            + "".join(f"{line}\n" for _, line in extra)
        )

    async def _search_asknews(self, queries: SearchQueries) -> tuple[str, int]:
        """(formatted articles, number of articles)."""
        # AskNewsSearcher.get_formatted_news_async with a separate query per
        # search (it sends the same query to both).
        # Step 37: one latest-news search (1 call); the archive search (5) is never sent. Its reserved worst case is
        # settled to the article text received.
        searcher = AskNewsSearcher()
        account = self.run_guards.asknews_account if self.run_guards is not None else None

        def settle(cost: int, articles: list) -> None:
            if account is not None:
                text = searcher._format_articles(articles) if articles else ""
                account.settle(asknews_budget.TOKENS_WORST[cost], asknews_budget.tokens_of(text))

        async with AsyncAskNewsSDK(
            client_id=searcher.client_id,
            client_secret=searcher.client_secret,
            api_key=searcher.api_key,
            scopes={"news"},
        ) as ask:
            hot_response = await ask.news.search_news(
                query=queries.latest,
                n_articles=6,
                return_type="both",
                strategy="latest news",
                try_cache=searcher._default_try_cache,
            )
            hot_articles = hot_response.as_dicts
            settle(ASKNEWS_LATEST_NEWS_COST, hot_articles)
        formatted_articles = "Here are the relevant news articles:\n\n"
        if hot_articles:
            formatted_articles += searcher._format_articles(hot_articles)
        else:
            formatted_articles += "No articles were found.\n\n"
        return formatted_articles, len(hot_articles)

    async def summarize_research(self, question: MetaculusQuestion, research: str) -> str:
        # Don't spend an LLM call summarizing a "research skipped" note.
        if research.startswith(RESEARCH_SKIPPED_PREFIX):
            return research
        if not self.enable_summarize_research:
            return "Summarize research was disabled for this run"
        # ForecastBot.summarize_research, with the question's figures held fixed
        # and every public forecast listed.
        prompt = clean_indents(
            f"""
            Please summarize the following research in 1-2 paragraphs. The research tries to help answer the following question:
            {question.question_text}

            The question resolves according to these criteria:
            {question.resolution_criteria}

            {question.fine_print}

            Only summarize the research. Do not answer the question. Just say what the research says w/o any opinions added.
            Dates matter: when the research gives several values of the same price, index, count or total from different dates, the current value is the one with the most recent date. State it with its date, and mention older values only as history with their dates. Begin the summary with "As of <the most recent date in the research>:".
            Figures stated in the question or its resolution criteria (a current record, a threshold, a starting value, a date) are fixed: whenever you mention one, use the question's value and never replace it with a different figure from the research (such as a 52-week high, an intraday high or a value from another date). A different figure from the research may only be mentioned as what it is, never as the question's figure.

            Then write "Public forecasts found:" and list every prediction-market price or forecasting-platform forecast in the research (Polymarket, Kalshi, Manifold, Metaculus, Good Judgment Open or any other), one per line, as:
            - Platform; the exact market question as written; the probability or price; the date of that data; whether its resolution criteria and deadline match this question: same, close or different, with a few words on why
            Copy numbers exactly as they appear. If a page shows no price or probability, write "no price shown". Never estimate or invent a price. If the research has none, write "Public forecasts found: none".
            List the same and close ones first, each on its own line; clearly different ones may share one final line that only names them.

            At the end mention what websites/sources were used (and copy links verbatim if possible)

            The research is:
            {research}
            """
        )
        try:
            logger.info(f"Summarizing research for question: {question.page_url}")
            return await self.get_llm("summarizer", "llm").invoke(prompt)
        except Exception as e:
            if self.use_research_summary_to_forecast:
                raise
            logger.warning(f"Could not summarize research. {e}")
            return f"{e.__class__.__name__} exception while summarizing research"

    @staticmethod
    def _public_forecast_guidance() -> str:
        """How the forecast prompts weigh market prices and the question's own figures."""
        return clean_indents(
            """
            How to use public forecasts and figures in the research:
            - If the research shows a public forecast (a prediction-market price or a forecasting-platform forecast) on the same event, with resolution criteria matching this question's and a similar deadline, it is your starting point: write "Starting point: <platform>, <its value>, <its date or 'date unknown'>". Your forecast equals that value (for a numeric question a community estimate is a median: about half your distribution below it, half above) unless you write a reason to move: a difference in resolution criteria or timing, or news newer than that forecast's date. For each reason, state the direction and roughly how far it moves your forecast. Without such a reason, do not move away from it.
            - If it doesn't match closely (a different event, threshold, deadline or resolution source), treat it as weak evidence.
            - Never invent or guess a market price: use only numbers that appear in the research.
            - Figures stated in the question (a current record, a threshold, a date) are correct as stated; if the research gives a different figure, use the question's.
            - If the research starts with Measured data, code computed it from official records. For a weather or market-price question start from its combined share or table. Move away from it only for a specific dated reason you can name, such as a newer observation, an official forecast or a scheduled announcement. Without such a reason keep your probability within 10 points of it, and your Percentile 10 and 90 close to its P10 and P90.
            - If the research has a block that starts with "Source page", code copied its values from the page this question resolves by: for the current value of what decides the question it outranks every article. The question is usually about a later date, so start from the newest value and judge from the earlier values how far it can move until then.
            - The current value of any price, index, count or total is the one with the most recent date in the research (see "Latest values" when the research has that heading), never an older one. Write the value and its date when you use it.
            """
        )

    @staticmethod
    def _get_research_prompt(
        question: MetaculusQuestion, researcher: str | GeneralLlm
    ) -> str:
        if GeneralLlm.to_model_name(researcher) in ("asknews/news-summaries", NEWS_RESEARCHER):
            return question.question_text

        prompt = clean_indents(
            f"""
            You are an assistant to a superforecaster.
            The superforecaster will give you a question they intend to forecast on.
            To be a great assistant, you generate a concise but detailed rundown of the most relevant news, including if the question would resolve Yes or No based on current information.
            You do not produce forecasts yourself.

            Question:
            {question.question_text}

            This question's outcome will be determined by the specific criteria below:
            {question.resolution_criteria}

            {question.fine_print}
            """
        )
        return prompt

    ##################################### BINARY QUESTIONS #####################################

    async def _run_forecast_on_binary(
        self, question: BinaryQuestion, research: str
    ) -> ReasonedPrediction[float]:
        prompt = clean_indents(
            f"""
            You are a professional forecaster interviewing for a job.

            Your interview question is:
            {question.question_text}

            Question background:
            {question.background_info}


            This question's outcome will be determined by the specific criteria below. These criteria have not yet been satisfied:
            {question.resolution_criteria}

            {question.fine_print}


            Your research assistant says:
            {research}

            Today is {datetime.now().strftime("%Y-%m-%d")}.

            {self._public_forecast_guidance()}

            Before answering you write:
            (a) The time left until the outcome to the question is known.
            (b) The status quo outcome if nothing changed.
            (c) A brief description of a scenario that results in a No outcome.
            (d) A brief description of a scenario that results in a Yes outcome.

            You write your rationale remembering that good forecasters put extra weight on the status quo outcome since the world changes slowly most of the time.
            {self._get_conditional_disclaimer_if_necessary(question)}

            The last thing you write is your final answer as: "Probability: ZZ%", 0-100
            """
        )

        return await self._binary_prompt_to_forecast(question, prompt)

    async def _binary_prompt_to_forecast(
        self,
        question: BinaryQuestion,
        prompt: str,
    ) -> ReasonedPrediction[float]:
        reasoning = await self._forecaster_llm().invoke(prompt)
        logger.info(f"Reasoning for URL {question.page_url}: {reasoning}")
        return await self._binary_reasoning_to_forecast(question, reasoning)

    async def _binary_reasoning_to_forecast(
        self, question: BinaryQuestion, reasoning: str
    ) -> ReasonedPrediction[float]:
        parsing_instructions = clean_indents(
            f"""
            The text given to you is trying to give a probability forecast for a binary question.
            {self._create_resolved_question_parsing_message()}
            """
        )
        # Regex first ("Probability: ZZ%"); the parser LLM only if that finds nothing.
        probability = parse_binary(reasoning)
        if probability is None:
            self._require_complete(reasoning)
            binary_prediction: BinaryPrediction = await structure_output(
                reasoning,
                BinaryPrediction,
                model=self.get_llm("parser", "llm"),
                num_validation_samples=self._structure_output_validation_samples,
                allowed_tries=PARSER_TRIES,
                additional_instructions=parsing_instructions,
            )
            probability = binary_prediction.prediction_in_decimal
        decimal_pred = max(0.01, min(0.99, probability))

        logger.info(
            f"Forecasted URL {question.page_url} with prediction: {decimal_pred}."
        )
        return ReasonedPrediction(prediction_value=decimal_pred, reasoning=reasoning)

    ##################################### MULTIPLE CHOICE QUESTIONS #####################################

    async def _run_forecast_on_multiple_choice(
        self, question: MultipleChoiceQuestion, research: str
    ) -> ReasonedPrediction[PredictedOptionList]:
        prompt = clean_indents(
            f"""
            You are a professional forecaster interviewing for a job.

            Your interview question is:
            {question.question_text}

            The options are: {question.options}


            Background:
            {question.background_info}

            {question.resolution_criteria}

            {question.fine_print}


            Your research assistant says:
            {research}

            Today is {datetime.now().strftime("%Y-%m-%d")}.

            {self._public_forecast_guidance()}

            Before answering you write:
            (a) The time left until the outcome to the question is known.
            (b) The status quo outcome if nothing changed.
            (c) A description of a scenario that results in an unexpected outcome.

            {self._get_conditional_disclaimer_if_necessary(question)}
            You write your rationale remembering that (1) good forecasters put extra weight on the status quo outcome since the world changes slowly most of the time, and (2) good forecasters leave some moderate probability on most options to account for unexpected outcomes.

            The last thing you write is your final probabilities for the N options in this order {question.options} as:
            Option_A: Probability_A
            Option_B: Probability_B
            ...
            Option_N: Probability_N
            """
        )
        return await self._multiple_choice_prompt_to_forecast(question, prompt)

    async def _multiple_choice_prompt_to_forecast(
        self,
        question: MultipleChoiceQuestion,
        prompt: str,
    ) -> ReasonedPrediction[PredictedOptionList]:
        reasoning = await self._forecaster_llm().invoke(prompt)
        logger.info(f"Reasoning for URL {question.page_url}: {reasoning}")
        return await self._multiple_choice_reasoning_to_forecast(question, reasoning)

    async def _multiple_choice_reasoning_to_forecast(
        self, question: MultipleChoiceQuestion, reasoning: str
    ) -> ReasonedPrediction[PredictedOptionList]:
        parsing_instructions = clean_indents(
            f"""
            Make sure that all option names are one of the following:
            {question.options}

            The text you are parsing may prepend these options with some variation of "Option" which you should remove if not part of the option names I just gave you.
            Additionally, you may sometimes need to parse a 0% probability. Please do not skip options with 0% but rather make it an entry in your final list with 0% probability.
            {self._create_resolved_question_parsing_message()}
            """
        )
        # Regex first (every "Option: probability" line, summing to about 1); else the parser LLM.
        parsed: ParsedOptionList | None = None
        found = parse_options(reasoning, list(question.options))
        low, high = MC_RENORMALIZE_SUM_RANGE
        if found is not None and low <= sum(probability for _, probability in found) <= high:
            parsed = ParsedOptionList(
                predicted_options=[ParsedOption(option_name=name, probability=p) for name, p in found]
            )
        if parsed is None:
            self._require_complete(reasoning)
            parsed = await structure_output(
                text_to_structure=reasoning,
                output_type=ParsedOptionList,
                model=self.get_llm("parser", "llm"),
                num_validation_samples=self._structure_output_validation_samples,
                allowed_tries=PARSER_TRIES,
                additional_instructions=parsing_instructions,
            )
        predicted_option_list, total = renormalize_option_list(parsed)
        if not math.isclose(total, 1, abs_tol=1e-6):
            logger.warning(
                f"Renormalized {model_label(self._forecaster_llm().model.removeprefix('openrouter/'))}'s option "
                f"probabilities for {question.page_url}: they summed to {total:.4f}"
            )

        logger.info(
            f"Forecasted URL {question.page_url} with prediction: {predicted_option_list}."
        )
        return ReasonedPrediction(
            prediction_value=predicted_option_list, reasoning=reasoning
        )

    ##################################### NUMERIC QUESTIONS #####################################

    async def _run_forecast_on_numeric(
        self, question: NumericQuestion, research: str
    ) -> ReasonedPrediction[NumericDistribution]:
        upper_bound_message, lower_bound_message = (
            self._create_upper_and_lower_bound_messages(question)
        )
        prompt = clean_indents(
            f"""
            You are a professional forecaster interviewing for a job.

            Your interview question is:
            {question.question_text}

            Background:
            {question.background_info}

            {question.resolution_criteria}

            {question.fine_print}

            Units for answer: {question.unit_of_measure if question.unit_of_measure else "Not stated (please infer this)"}

            Your research assistant says:
            {research}

            Today is {datetime.now().strftime("%Y-%m-%d")}.

            {self._public_forecast_guidance()}

            {lower_bound_message}
            {upper_bound_message}

            Formatting Instructions:
            - Please notice the units requested and give your answer in these units (e.g. whether you represent a number as 1,000,000 or 1 million).
            - Never use scientific notation.
            - Always start with a smaller number (more negative if negative) and then increase from there. The value for percentile 10 should always be less than the value for percentile 20, and so on.

            Before answering you write:
            (a) The time left until the outcome to the question is known.
            (b) The outcome if nothing changed.
            (c) The outcome if the current trend continued.
            (d) The expectations of experts and markets.
            (e) A brief description of an unexpected scenario that results in a low outcome.
            (f) A brief description of an unexpected scenario that results in a high outcome.
            (g) The status quo value: whether the answer stays at a value already known today if nothing happens before the deadline. Examples: the current record when the question asks for an all-time high or the maximum over a period; a count or total so far that can only grow; any value that can only move one way. If there is one, write it, which way the answer can move from it, and estimate the probability that nothing moves it before the deadline, reasoning from how far it has to move (for a price: the percentage move needed, the number of trading days left, and the volatility), the time left and the base rate. If there is none, say so.
            For a price or index that has to reach a level at least once before the deadline: z = |ln(level / current value)| / (annual volatility × √(trading days left / 252)), and the chance it gets there ≈ 2 × (1 − Φ(z)): z 0.5 → 62%, 1.0 → 32%, 1.5 → 13%, 2.0 → 5%, 2.5 → 1%. Write the volatility you use, z and that chance; the chance of no change is 100% minus it. Treat a scheduled event (earnings, a central-bank decision) as an extra move on top of the volatility; daily closes reach a level slightly less often than intraday highs.

            {self._get_conditional_disclaimer_if_necessary(question)}
            You remind yourself that good forecasters are humble and set wide 90/10 confidence intervals to account for unknown unknowns. That width goes on the side where the answer can still move, never past a status quo value.

            If there is a status quo value:
            - Put exactly your estimated "chance of no change" of the distribution at that value. Example: a value that can only rise and a 65% chance of no change means Percentile 10, 20, 40 and 60 all equal that value and Percentile 80 is above it; with a 15% chance, Percentile 10 equals it and Percentile 20 is above it.
            - Never put a percentile where the outcome is impossible: below a value that can only rise, above a value that can only fall.

            The last thing you write is your final answer as:
            "
            Status quo value: XX (or "none")
            Chance of no change: XX% (or "none")
            Percentile 10: XX (lowest number value)
            Percentile 20: XX
            Percentile 40: XX
            Percentile 60: XX
            Percentile 80: XX
            Percentile 90: XX (highest number value)
            "
            """
        )
        return await self._numeric_prompt_to_forecast(question, prompt)

    async def _numeric_prompt_to_forecast(
        self,
        question: NumericQuestion,
        prompt: str,
    ) -> ReasonedPrediction[NumericDistribution]:
        reasoning = await self._forecaster_llm().invoke(prompt)
        logger.info(f"Reasoning for URL {question.page_url}: {reasoning}")
        return await self._numeric_reasoning_to_forecast(question, reasoning)

    async def _numeric_reasoning_to_forecast(
        self, question: NumericQuestion, reasoning: str
    ) -> ReasonedPrediction[NumericDistribution]:
        parsing_instructions = clean_indents(
            f"""
            The text given to you is trying to give a forecast distribution for a numeric question.
            - This text is trying to answer the numeric question: "{question.question_text}".
            {self._create_single_distribution_parsing_message(question)}
            {self._create_resolved_question_parsing_message()}
            - When parsing the text, please make sure to give the values (the ones assigned to percentiles) in terms of the correct units.
            - The units for the forecast are: {question.unit_of_measure}
            - Your work will be shown publicly with these units stated verbatim after the numbers your parse.
            - As an example, someone else guessed that the answer will be between {question.lower_bound} {question.unit_of_measure} and {question.upper_bound} {question.unit_of_measure}, so the numbers parsed from an answer like this would be verbatim "{question.lower_bound}" and "{question.upper_bound}".
            - If the answer doesn't give the answer in the correct units, you should parse it in the right units. For instance if the answer gives numbers as $500,000,000 and units are "B $" then you should parse the answer as 0.5 (since $500,000,000 is $0.5 billion).
            - If percentiles are not explicitly given (e.g. only a single value is given) please don't return a parsed output, but rather indicate that the answer is not explicitly given in the text.
            - Turn any values that are in scientific notation into regular numbers.
            """
        )
        # Regex first (the six "Percentile N: value" lines, plain numbers inside a
        # plausible range); the parser LLM for anything else (units, other formats).
        percentile_list: list[Percentile] | None = None
        pairs = parse_percentiles(reasoning)
        if pairs is not None and self._plausible_values(question, [value for _, value in pairs]):
            percentile_list = [Percentile(percentile=p / 100, value=value) for p, value in pairs]
        if percentile_list is None:
            self._require_complete(reasoning)
            percentile_list = await structure_output(
                reasoning,
                list[Percentile],
                model=self.get_llm("parser", "llm"),
                additional_instructions=parsing_instructions,
                num_validation_samples=self._structure_output_validation_samples,
                allowed_tries=PARSER_TRIES,
            )
        prediction = self._numeric_distribution(question, percentile_list, reasoning)
        logger.info(
            f"Forecasted URL {question.page_url} with prediction: {prediction.declared_percentiles}."
        )
        return ReasonedPrediction(prediction_value=prediction, reasoning=reasoning)

    @staticmethod
    def _plausible_values(question: NumericQuestion, values: list[float]) -> bool:
        """Regex-parsed values far outside the question's range are probably in other units."""
        try:
            lower, upper = float(question.lower_bound), float(question.upper_bound)
        except (TypeError, ValueError):
            return False
        span = upper - lower
        return span > 0 and all(lower - 2 * span <= value <= upper + 2 * span for value in values)

    def _numeric_distribution(
        self, question: NumericQuestion, percentiles: list[Percentile], reasoning: str
    ) -> NumericDistribution:
        """
        The model's percentiles as a distribution; if it stated a status quo value
        and chance of no change (see numeric_floor.py), that share goes on the
        value and 10% on the side it calls impossible. If that can't be applied, the
        model's own percentiles are used. Step 36: both with numeric_floor's tails.
        """
        status_quo = parse_status_quo(reasoning)
        if status_quo is None:
            return tailed_distribution(percentiles, question)
        # The draft's name, so that repeated drafts of one model stay apart (step 36); the critic has none.
        model = _current_draft.get() or self._forecaster_llm().model.removeprefix("openrouter/")
        try:
            distribution = status_quo_distribution(percentiles, question, status_quo)
            if distribution is None:
                raise ValueError("direction unclear or value outside the question's range")
            distribution.get_cdf()  # fail here, not when aggregating or posting
        except ValueError as e:
            logger.warning(
                f"Status quo {status_quo} from {model_label(model)} not applied for "
                f"{question.page_url} ({e}); using its percentiles as given"
            )
            return tailed_distribution(percentiles, question)
        direction = status_quo_direction(percentiles, status_quo.value)
        logger.info(
            f"Status quo for {question.page_url} from {model_label(model)}: {status_quo.value:g} "
            f"({direction}), chance of no change {status_quo.chance:.0%}"
        )
        self._status_quos.setdefault(question.page_url, []).append(
            (model, status_quo, direction)  # type: ignore[arg-type]
        )
        return distribution

    ##################################### DATE QUESTIONS #####################################

    async def _run_forecast_on_date(
        self, question: DateQuestion, research: str
    ) -> ReasonedPrediction[NumericDistribution]:
        upper_bound_message, lower_bound_message = (
            self._create_upper_and_lower_bound_messages(question)
        )
        prompt = clean_indents(
            f"""
            You are a professional forecaster interviewing for a job.

            Your interview question is:
            {question.question_text}

            Background:
            {question.background_info}

            {question.resolution_criteria}

            {question.fine_print}

            Your research assistant says:
            {research}

            Today is {datetime.now().strftime("%Y-%m-%d")}.

            {self._public_forecast_guidance()}

            {lower_bound_message}
            {upper_bound_message}

            Formatting Instructions:
            - This is a date question, and as such, the answer must be expressed in terms of dates.
            - The dates must be written in the format of YYYY-MM-DD. If hours matter, please append the date with the hour in UTC and military time: YYYY-MM-DDTHH:MM:SSZ. No other formatting is allowed.
            - Always start with a lower date chronologically and then increase from there.
            - Do NOT forget this. The dates must be written in chronological order starting at the earliest time at percentile 10 and increasing from there.

            Before answering you write:
            (a) The time left until the outcome to the question is known.
            (b) The outcome if nothing changed.
            (c) The outcome if the current trend continued.
            (d) The expectations of experts and markets.
            (e) A brief description of an unexpected scenario that results in a low outcome.
            (f) A brief description of an unexpected scenario that results in a high outcome.

            {self._get_conditional_disclaimer_if_necessary(question)}
            You remind yourself that good forecasters are humble and set wide 90/10 confidence intervals to account for unknown unknowns.

            The last thing you write is your final answer as:
            "
            Percentile 10: YYYY-MM-DD (oldest date)
            Percentile 20: YYYY-MM-DD
            Percentile 40: YYYY-MM-DD
            Percentile 60: YYYY-MM-DD
            Percentile 80: YYYY-MM-DD
            Percentile 90: YYYY-MM-DD (newest date)
            "
            """
        )
        forecast = await self._date_prompt_to_forecast(question, prompt)
        return forecast

    async def _date_prompt_to_forecast(
        self,
        question: DateQuestion,
        prompt: str,
    ) -> ReasonedPrediction[NumericDistribution]:
        reasoning = await self._forecaster_llm().invoke(prompt)
        logger.info(f"Reasoning for URL {question.page_url}: {reasoning}")
        return await self._date_reasoning_to_forecast(question, reasoning)

    async def _date_reasoning_to_forecast(
        self, question: DateQuestion, reasoning: str
    ) -> ReasonedPrediction[NumericDistribution]:
        parsing_instructions = clean_indents(
            f"""
            The text given to you is trying to give a forecast distribution for a date question.
            - This text is trying to answer the question: "{question.question_text}".
            {self._create_single_distribution_parsing_message(question)}
            {self._create_resolved_question_parsing_message()}
            - As an example, someone else guessed that the answer will be between {question.lower_bound} and {question.upper_bound}, so the numbers parsed from an answer like this would be verbatim "{question.lower_bound}" and "{question.upper_bound}".
            - The output is given as dates/times please format it into a valid datetime parsable string. Assume midnight UTC if no hour is given.
            - If percentiles are not explicitly given (e.g. only a single value is given) please don't return a parsed output, but rather indicate that the answer is not explicitly given in the text.
            """
        )
        dated = parse_date_percentiles(reasoning)  # regex first
        if dated is not None:
            percentile_list = [
                Percentile(percentile=p / 100, value=moment.timestamp()) for p, moment in dated
            ]
        else:
            self._require_complete(reasoning)
            date_percentile_list: list[DatePercentile] = await structure_output(
                reasoning,
                list[DatePercentile],
                model=self.get_llm("parser", "llm"),
                additional_instructions=parsing_instructions,
                num_validation_samples=self._structure_output_validation_samples,
                allowed_tries=PARSER_TRIES,
            )
            percentile_list = [
                Percentile(
                    percentile=percentile.percentile,
                    value=percentile.value.timestamp(),
                )
                for percentile in date_percentile_list
            ]
        prediction = tailed_distribution(percentile_list, question)
        logger.info(
            f"Forecasted URL {question.page_url} with prediction: {prediction.declared_percentiles}."
        )
        return ReasonedPrediction(prediction_value=prediction, reasoning=reasoning)

    def _create_resolved_question_parsing_message(self) -> str:
        return "- If the text concludes that the question has already resolved *in the past* (i.e. it treats the question as decided rather than something to forecast), please DO NOT return a parsed output, even if a final forecast is also given. Instead indicate that the answer is not explicitly given in the text.\n"

    def _create_single_distribution_parsing_message(
        self, question: NumericQuestion | DateQuestion
    ) -> str:
        message = (
            "- The text may contain multiple percentile distributions (e.g. forecasts for several related questions/entities, or intermediate drafts before a final answer). You must return exactly ONE distribution: the single final distribution that answers the question stated above.\n"
            "- Never merge or concatenate percentile lists that refer to different entities, options, or scenarios. Each percentile should appear at most once in your output.\n"
            "- If there are multiple final distributions and you cannot tell which one answers the question stated above, do not guess or combine them. Instead indicate that the answer is not explicitly given in the text."
        )
        if question.group_question_option is not None:
            message += (
                f'\n- This question is specifically about "{question.group_question_option}" (one subquestion within a group of related questions). '
                f'If the text gives distributions for multiple subjects, return only the distribution for "{question.group_question_option}".'
            )
        return message

    def _create_upper_and_lower_bound_messages(
        self, question: NumericQuestion | DateQuestion
    ) -> tuple[str, str]:
        if isinstance(question, NumericQuestion):
            if question.nominal_upper_bound is not None:
                upper_bound_number = question.nominal_upper_bound
            else:
                upper_bound_number = question.upper_bound
            if question.nominal_lower_bound is not None:
                lower_bound_number = question.nominal_lower_bound
            else:
                lower_bound_number = question.lower_bound
            unit_of_measure = question.unit_of_measure
        elif isinstance(question, DateQuestion):
            upper_bound_number = question.upper_bound.date().isoformat()
            lower_bound_number = question.lower_bound.date().isoformat()
            unit_of_measure = ""
        else:
            raise ValueError()

        if question.open_upper_bound:
            upper_bound_message = f"The question creator thinks the number is likely not higher than {upper_bound_number} {unit_of_measure}."
        else:
            upper_bound_message = f"The outcome can not be higher than {upper_bound_number} {unit_of_measure}."

        if question.open_lower_bound:
            lower_bound_message = f"The question creator thinks the number is likely not lower than {lower_bound_number} {unit_of_measure}."
        else:
            lower_bound_message = f"The outcome can not be lower than {lower_bound_number} {unit_of_measure}."
        return upper_bound_message, lower_bound_message

    ##################################### CONDITIONAL QUESTIONS #####################################

    async def _run_forecast_on_conditional(
        self, question: ConditionalQuestion, research: str
    ) -> ReasonedPrediction[ConditionalPrediction]:
        parent_info, full_research = await self._get_question_prediction_info(
            question.parent, research, "parent"
        )
        child_info, full_research = await self._get_question_prediction_info(
            question.child, research, "child"
        )
        yes_info, full_research = await self._get_question_prediction_info(
            question.question_yes, full_research, "yes"
        )
        no_info, full_research = await self._get_question_prediction_info(
            question.question_no, full_research, "no"
        )
        full_reasoning = clean_indents(
            f"""
            ## Parent Question Reasoning
            {parent_info.reasoning}
            ## Child Question Reasoning
            {child_info.reasoning}
            ## Yes Question Reasoning
            {yes_info.reasoning}
            ## No Question Reasoning
            {no_info.reasoning}
        """
        )
        full_prediction = ConditionalPrediction(
            parent=parent_info.prediction_value,  # type: ignore
            child=child_info.prediction_value,  # type: ignore
            prediction_yes=yes_info.prediction_value,  # type: ignore
            prediction_no=no_info.prediction_value,  # type: ignore
        )
        return ReasonedPrediction(
            reasoning=full_reasoning, prediction_value=full_prediction
        )

    async def _get_question_prediction_info(
        self, question: MetaculusQuestion, research: str, question_type: str
    ) -> tuple[ReasonedPrediction[PredictionTypes | PredictionAffirmed], str]:
        from forecasting_tools.data_models.data_organizer import DataOrganizer

        previous_forecasts = question.previous_forecasts
        if (
            question_type in ["parent", "child"]
            and previous_forecasts
            and question_type not in self.force_reforecast_in_conditional
        ):
            # TODO: add option to not affirm current parent/child forecasts, create new forecast
            previous_forecast = previous_forecasts[-1]
            current_utc_time = datetime.now(timezone.utc)
            if (
                previous_forecast.timestamp_end is None
                or previous_forecast.timestamp_end > current_utc_time
            ):
                pretty_value = DataOrganizer.get_readable_prediction(previous_forecast)  # type: ignore
                prediction = ReasonedPrediction(
                    prediction_value=PredictionAffirmed(),
                    reasoning=f"Already existing forecast reaffirmed at {pretty_value}.",
                )
                return (prediction, research)  # type: ignore
        info = await self._make_prediction(question, research)
        full_research = self._add_reasoning_to_research(research, info, question_type)
        return info, full_research  # type: ignore

    def _add_reasoning_to_research(
        self,
        research: str,
        reasoning: ReasonedPrediction[PredictionTypes],
        question_type: str,
    ) -> str:
        from forecasting_tools.data_models.data_organizer import DataOrganizer

        question_type = question_type.title()
        return clean_indents(
            f"""
            {research}
            ---
            ## {question_type} Question Information
            You have previously forecasted the {question_type} Question to the value: {DataOrganizer.get_readable_prediction(reasoning.prediction_value)}
            This is relevant information for your current forecast, but it is NOT your current forecast, but previous forecasting information that is relevant to your current forecast.
            The reasoning for the {question_type} Question was as such:
            ```
            {reasoning.reasoning}
            ```
            This is absolutely essential: do NOT use this reasoning to re-forecast the {question_type} question.
            """
        )

    def _get_conditional_disclaimer_if_necessary(
        self, question: MetaculusQuestion
    ) -> str:
        if question.conditional_type not in ["yes", "no"]:
            return ""
        return clean_indents(
            """
            As you are given a conditional question with a parent and child, you are to only forecast the **CHILD** question, given the parent question's resolution.
            You never re-forecast the parent question under any circumstances, but you use probabilistic reasoning, strongly considering the parent question's resolution, to forecast the child question.
            """
        )


def scored_override_allowed(run_mode: str, post_id: list[int] | None, read_only: bool) -> bool:
    """
    ALLOW_SCORED_TOURNAMENTS=1 can only take effect in the automated tournament
    mode. FutureEval: a bot maker "cannot preview how their bot forecasts on open
    or upcoming questions" nor rerun it on a question, so single-question
    (--post-id), --research-only and --no-post runs stay on ALLOWED_PROJECTS.
    """
    return run_mode == "tournament" and post_id is None and not read_only


async def forecast_single_post(
    bot: polypus, client: MetaculusClient, post_id: int
) -> list[ForecastReport | BaseException]:
    """--post-id: re-forecast one allowlisted post (posted unless --no-post)."""
    bot.skip_previously_forecasted_questions = False
    question = client.get_question_by_post_id(post_id)
    # Never ALLOW_SCORED_TOURNAMENTS (see scored_override_allowed).
    require_allowed_question(
        question.page_url, question.default_project_id, question.tournament_slugs
    )
    return await bot.forecast_questions([question], return_exceptions=True)


async def run_research_only(
    bot: polypus, client: MetaculusClient, post_ids: list[int]
) -> list[str]:
    """
    --research-only: for each post, one at a time, the same query writing, news
    research (AskNews -> Tavily -> GDELT) and research summary as a forecast,
    under the same RunGuards and caps, then a report (queries, searches,
    sources, summary). Never forecasts and never posts: no forecasting call is
    made, publishing is turned off, and the run guards refuse any Metaculus
    request other than a GET before it is sent.
    """
    assert bot.run_guards is not None
    bot.run_guards.metaculus_read_only = True
    bot.publish_reports_to_metaculus = False
    reports = []
    for post_id in post_ids:
        question = client.get_question_by_post_id(post_id)
        # Never ALLOW_SCORED_TOURNAMENTS: previewing open scored questions is a human in the loop.
        require_allowed_question(
            question.page_url, question.default_project_id, question.tournament_slugs
        )
        research = await bot.run_research(question)
        digested = await bot._digest_research(question, research)
        digested = await bot._add_follow_up(question, digested)
        summary = await bot.summarize_research(question, digested)
        blocks = bot._code_blocks(question)
        record = bot._research_records.pop(question.page_url, None)
        lines = [
            f"## {question.question_text}",
            question.page_url,
            "",
            *research_header_lines(record),
            "",
            *([blocks, ""] if blocks else []),
            *(["Research digests:", digested, ""] if digested is not research else []),
            "Research summary:",
            summary,
        ]
        reports.append("\n".join(lines))
    return reports


##################################### MINIBENCH (step 26) #####################################

# Metaculus requests a question may need: its GET, the forecast, the comment with up to three
# retries, a comment check before each retry. A question is not started with fewer left.
MINIBENCH_METACULUS_PER_QUESTION = 9
# The private comment: tries and the waits between them (seconds); a 429's Retry-After wins, up to 120 s.
MINIBENCH_COMMENT_WAITS = (15.0, 45.0, 90.0)
MINIBENCH_MAX_RETRY_AFTER = 120.0


class MiniBenchForecastNotPosted(Exception):
    """The forecast POST failed and the forecast is not on Metaculus: the question may be retried."""


def silence_for_minibench() -> None:
    """
    MiniBench logs hold only counts, post ids, timings and error types. Everything the
    bot and its libraries would print or log (research, drafts, the comment, titles) is
    dropped here; the workflow also sends the process's stdout and stderr to /dev/null.
    The only output is minibench.SafeLog (file descriptor 3) and the job summary.
    """
    logging.disable(logging.CRITICAL)
    devnull = open(os.devnull, "w")  # noqa: SIM115  (for the life of the process)
    sys.stdout = devnull
    sys.stderr = devnull
    try:
        import litellm

        litellm.suppress_debug_info = True
        litellm.set_verbose = False
    except Exception:
        pass


def _error_type(error: BaseException) -> str:
    """The class name of the innermost error: the only thing MiniBench logs about a failure."""
    leaves = _leaf_exceptions(error) if isinstance(error, BaseException) else []
    return (leaves[0] if leaves else error).__class__.__name__


def _error_where(error: BaseException) -> str:
    """
    Step 29: the function that raised the innermost error (its qualified name, e.g.
    ForecastBot._handle_errors_in__run_individual_question): code, not content, so MiniBench
    logs it next to the error type. Characters outside a log word become "_".
    """
    leaves = _leaf_exceptions(error) if isinstance(error, BaseException) else []
    tb = (leaves[0] if leaves else error).__traceback__
    name = ""
    while tb is not None:
        code = tb.tb_frame.f_code
        name = getattr(code, "co_qualname", code.co_name)
        tb = tb.tb_next
    name = re.sub(r"[^A-Za-z0-9_.]", "_", name.replace("<locals>.", ""))
    return name[-64:].lstrip("._") or "unknown"  # the end is the specific part


def provider_counts(models: Iterable[str]) -> dict[str, int]:
    """Draft models -> {provider: count} (names and counts only, for MiniBench's log)."""
    counts: dict[str, int] = {}
    for model in models:
        provider = providers.provider_of(registry_name(model)) or "other"
        counts[provider] = counts.get(provider, 0) + 1
    return counts


def only_share_shortfalls(error: BaseException) -> bool:
    """
    A question that got no draft only because the shares or caps ran out: no model could be
    planned, or every planned one refused before a request (ProviderUnavailable). Postponed,
    not failed (step 29).
    """
    leaves = _leaf_exceptions(error) if isinstance(error, BaseException) else []
    leaf = leaves[0] if leaves else error
    return isinstance(leaf, EnsembleTooSmall) and all(
        isinstance(e, providers.ProviderUnavailable) for _, e in leaf.failures
    )


def _metaculus_get(client: MetaculusClient, path: str, params: dict[str, Any] | None = None) -> Any:
    import requests

    response = requests.get(f"{client.base_url}{path}", params=params, timeout=30, **client._get_auth_headers())
    response.raise_for_status()
    return response.json()


def _my_forecast_exists(client: MetaculusClient, post_id: int) -> bool:
    post = _metaculus_get(client, f"/posts/{post_id}/")
    return any(minibench.has_my_forecast(q) for q in minibench._questions(post))


def _my_comment_exists(client: MetaculusClient, post_id: int, me: int) -> bool:
    data = _metaculus_get(
        client, "/comments/", {"post": post_id, "author": me, "is_private": "true", "limit": 20}
    )
    return any(int(c.get("on_post") or -1) == post_id for c in data.get("results") or [])


def _post_comment_once(client: MetaculusClient, post_id: int, text: str) -> None:
    import requests

    response = requests.post(
        f"{client.base_url}/comments/create/",
        json={"on_post": post_id, "text": text, "is_private": True, "included_forecast": True},
        timeout=client.timeout,
        **client._get_auth_headers(),
    )
    response.raise_for_status()


def post_comment_with_retries(
    client: MetaculusClient,
    guards: RunGuards,
    post_id: int,
    text: str,
    me: int,
    log: Any,
    sleep: Any = None,
) -> bool:
    """
    Post the private comment that every MiniBench forecast needs. A failure (429, 5xx,
    network, the run's 429 stop) is retried after a wait; before each retry the bot's
    comments on the post are read, so a comment that did arrive is not posted twice.
    True once the comment is on Metaculus.
    """
    import time as _time

    sleep = sleep or _time.sleep
    waits = list(MINIBENCH_COMMENT_WAITS)
    attempt = 0
    while True:
        attempt += 1
        try:
            if attempt > 1 and _my_comment_exists(client, post_id, me):
                return True
            _post_comment_once(client, post_id, text)
            return True
        except (Exception, MetaculusRateLimited) as e:
            if not waits:
                log("comment-failed", post=post_id, error=_error_type(e), attempts=attempt)
                return False
            wait = waits.pop(0)
            response = getattr(e, "response", None)
            retry_after = getattr(response, "headers", {}).get("Retry-After") if response is not None else None
            if retry_after and str(retry_after).isdigit():
                wait = min(max(wait, float(retry_after)), MINIBENCH_MAX_RETRY_AFTER)
            log("comment-retry", post=post_id, error=_error_type(e), wait_s=int(wait))
            sleep(wait)
            # The comment must still go out: the run's stop on a 429 does not apply to it after a wait.
            guards.metaculus_rate_limited = False
            if guards.metaculus_requests >= guards.max_metaculus_requests:
                guards.max_metaculus_requests = guards.metaculus_requests + 2


async def publish_minibench_forecast(
    report: ForecastReport,
    client: MetaculusClient,
    guards: RunGuards,
    me: int,
    pending: minibench.PendingComments,
    log: Any,
    sleep: Any = None,
) -> bool:
    """
    Post the forecast, then its private comment. Returns True when both are on Metaculus.
    If the forecast POST fails, Metaculus is asked whether it arrived: if not,
    MiniBenchForecastNotPosted (no forecast, so the question may be retried); if it did,
    the comment is posted as usual. A comment that still fails after its retries is kept
    in `pending` for the next run, which posts it before anything else.
    """
    question = report.question
    post_id = int(question.id_of_post or 0)
    captured: list[str] = []

    def capture(post: int, comment_text: str, *args: Any, **kwargs: Any) -> None:
        captured.append(comment_text)

    client.post_question_comment = capture  # type: ignore[method-assign]
    try:
        await report.publish_report_to_metaculus(metaculus_client=client)
    except (Exception, MetaculusRateLimited) as e:
        log("forecast-post-error", post=post_id, error=_error_type(e))
        try:
            landed = _my_forecast_exists(client, post_id)
        except (Exception, MetaculusRateLimited):
            landed = None
        if landed is False:
            raise MiniBenchForecastNotPosted(_error_type(e)) from None
        if landed is None:
            # Unknown: keep the comment so the next run posts it if the forecast is there.
            pending.add(post_id, question.id_of_question, report.explanation, datetime.now(timezone.utc))
            log("comment-pending", post=post_id, why="forecast-state-unknown")
            return False
    finally:
        del client.post_question_comment
    text = captured[0] if captured else report.explanation
    if post_comment_with_retries(client, guards, post_id, text, me, log, sleep=sleep):
        return True
    pending.add(post_id, question.id_of_question, text, datetime.now(timezone.utc))
    log("comment-pending", post=post_id, why="comment-post-failed")
    return False


def post_pending_comments(
    client: MetaculusClient,
    guards: RunGuards,
    me: int,
    pending: minibench.PendingComments,
    stats: minibench.RunStats,
    log: Any,
    sleep: Any = None,
) -> None:
    """First thing in a run: the comments an earlier run could not post."""
    for key in list(pending.items):
        post_id = int(key)
        try:
            if not _my_forecast_exists(client, post_id):
                pending.remove(post_id)  # no forecast there: nothing to comment on
                log("pending-dropped", post=post_id, why="no-forecast")
                continue
            if _my_comment_exists(client, post_id, me):
                pending.remove(post_id)
                continue
        except (Exception, MetaculusRateLimited) as e:
            log("pending-check-failed", post=post_id, error=_error_type(e))
            stats.comments_pending.append(post_id)
            continue
        if post_comment_with_retries(client, guards, post_id, pending.items[key]["text"], me, log, sleep=sleep):
            pending.remove(post_id)
            stats.pending_posted += 1
            log("pending-comment-posted", post=post_id)
        else:
            stats.comments_pending.append(post_id)


def minibench_forecasts(client: MetaculusClient, me: int, now: datetime, max_pages: int = 3,
                        also: Iterable[int] = ()) -> list[tuple[int, datetime]]:
    """
    (post id, time) of this bot's MiniBench forecasts of this month and of every provider day now; step 33:
    also those on the projects in `also` (the seasonal tournament while it is on).
    """
    posts: list[dict] = []
    for _ in range(max_pages):
        data = _metaculus_get(
            client,
            "/posts/",
            {
                "forecaster_id": me,
                "open_time__gte": minibench.usage_window_start(now).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "statuses": ["open", "closed", "resolved"],
                "limit": 100,
                "offset": len(posts),
                "with_cp": "true",
            },
        )
        results = data.get("results") or []
        posts += results
        if not results or not data.get("next"):
            break
    return minibench.my_minibench_forecasts(posts, also=also)


def workflow_forecasts_by_kind(client: MetaculusClient, me: int, now: datetime, tournament_id: int | None,
                               max_pages: int = 3) -> list[tuple[int, str, datetime]]:
    """
    Step 33, for AskNews's stateless floor: (post id, "minibench" | "tournament", time) of this bot's forecasts
    on MiniBench and (while on) the seasonal tournament, from the same listing as minibench_forecasts.
    """
    posts: list[dict] = []
    for _ in range(max_pages):
        data = _metaculus_get(
            client, "/posts/",
            {"forecaster_id": me, "open_time__gte": minibench.usage_window_start(now).strftime("%Y-%m-%dT%H:%M:%SZ"),
             "statuses": ["open", "closed", "resolved"], "limit": 100, "offset": len(posts), "with_cp": "true"},
        )
        results = data.get("results") or []
        posts += results
        if not results or not data.get("next"):
            break
    found = []
    for post in posts:
        project = (post.get("projects") or {}).get("default_project") or {}
        kind = "minibench" if minibench.is_minibench_project(project) else (
            "tournament" if tournament_id is not None and project.get("id") == tournament_id else None)
        if kind is None:
            continue
        for question in minibench._questions(post):
            for entry in minibench.forecast_entries(question):
                when = minibench._parse_time(entry.get("start_time"))
                if when is not None:
                    found.append((int(post["id"]), kind, when))
    return found


def minibench_usage(client: MetaculusClient, me: int, now: datetime, max_pages: int = 3) -> minibench.Usage:
    """Stateless: what MiniBench used today / this month, from this bot's MiniBench forecasts."""
    return minibench.stateless_usage([when for _, when in minibench_forecasts(client, me, now, max_pages)], now)


GROQ_QUOTA = "groq-qwen3.8-27b"


def count_minibench_usage(
    registry: providers.ProviderRegistry,
    searches: minibench.SearchLedger,
    forecasts: list[tuple[int, datetime]],
    now: datetime,
) -> minibench.Counted:
    """
    Step 29: what MiniBench used, from its ledger's actual counts for the forecasts the ledger
    knows, plus the stateless overestimate for the forecasts it does not (minibench.count_usage).
    """
    ledger = registry.ledger
    # A ledger without a record of forecasts (none, or one written before step 29): step 26's rule.
    has_record = ledger.track_minibench and ledger.has_forecast_record
    return minibench.count_usage(
        forecasts, now,
        known_posts=ledger.known_forecasts() if has_record else None,
        ledger_requests={name: ledger.day_count(quota) for name, quota in providers.QUOTAS.items()},
        ledger_groq_tokens=ledger.day_tokens(providers.QUOTAS[GROQ_QUOTA]),
        ledger_azure_usd=ledger.day_usd("azure"),
        ledger_azure_usd_month=ledger.month_usd("azure"),
        ledger_exa_month=searches.exa_month(now),
        ledger_tavily_month=searches.tavily_month(now),
        searches_known=searches.loaded,
    )


# MiniBench's own shares (step 26-30), used whenever the seasonal tournament is off.
MINIBENCH_ONLY_SHARES = tournament.Shares(
    requests=minibench.SHARES,
    groq_tokens=minibench.GROQ_TOKENS_PER_DAY,
    azure_usd_day=minibench.AZURE_USD_PER_DAY,
    exa_month=minibench.EXA_SEARCHES_PER_MONTH,
    tavily_month=minibench.TAVILY_SEARCHES_PER_MONTH,
    azure_usd_month=minibench.AZURE_USD_PER_MONTH,
)


def configure_minibench_quotas(
    guards: RunGuards, usage: minibench.Usage | minibench.Counted, searches: minibench.SearchLedger, now: datetime,
    shares: tournament.Shares = MINIBENCH_ONLY_SHARES, reserve: tournament.Reserve = tournament.NO_RESERVE,
    run_caps: tuple[int, int] | None = None,
) -> tuple[int, int]:
    """
    MiniBench's shares per provider day; what it used so far as floors. With a Counted (step 29)
    the floors are already reconciled with the ledger; a Usage (stateless only) is combined with
    the search ledger the step-26 way.

    Step 33: `shares` are tournament.SHARED while the seasonal tournament is on (MiniBench's own shares
    otherwise), and a MiniBench question gets them less `reserve` (what the tournament questions still
    expected may take: first claim). Called again before each question then; `run_caps` are the run's own
    Exa and Tavily caps from the first call (returned by it), so a later call never raises them.
    """
    registry = guards.providers
    registry.day_caps = {q: max(0, n - reserve.requests.get(q, 0)) for q, n in shares.requests.items()}
    registry.day_floors = dict(usage.requests)
    registry.day_token_caps = {GROQ_QUOTA: max(0, shares.groq_tokens - reserve.groq_tokens)}
    registry.day_token_floors = {GROQ_QUOTA: usage.groq_tokens}
    registry.azure_usd_day_cap = max(0.0, shares.azure_usd_day - reserve.azure_usd)
    registry.azure_usd_day_floor = usage.azure_usd
    registry.azure_usd_month_cap = max(0.0, shares.azure_usd_month - reserve.azure_usd_month)
    registry.azure_usd_month_floor = usage.azure_usd_month
    registry.azure_usd_cap = min(registry.azure_usd_cap, minibench.AZURE_USD_PER_RUN)
    if isinstance(usage, minibench.Counted):
        exa_used, tavily_used = usage.exa_month, usage.tavily_month
    else:
        exa_used = max(searches.exa_month(now), usage.exa_month)
        tavily_used = max(searches.tavily_month(now), usage.tavily_month)
    exa_run, tavily_run = run_caps or (guards.max_exa_searches, guards.max_tavily_searches)
    guards.max_exa_searches = max(0, min(exa_run, shares.exa_month - reserve.exa - exa_used))
    guards.max_tavily_searches = max(0, min(tavily_run, shares.tavily_month - reserve.tavily - tavily_used))
    return exa_run, tavily_run


def minibench_room(registry: providers.ProviderRegistry, per_run: bool = True) -> dict[str, float]:
    """
    How many more drafts each quota's MiniBench share allows (step 29; for minibench.plan_drafts).
    `per_run` False leaves out the run's own caps (the day's room, which a later run can still use).
    Groq's tokens count at what a draft is expected to use (settled to the real tokens after each call),
    and none at all while a draft's worst case would not fit; Azure's dollars the same way. Step 36: Azure's
    requests count too, not only its dollars, and its month.
    """
    room: dict[str, float] = {}
    for name, quota in providers.QUOTAS.items():
        left: float = registry.day_cap(quota) - registry.day_used(quota)
        if per_run:
            left = min(left, registry.per_run[name] - registry.calls[name])
        if quota.provider == "azure":
            usd = registry.azure_usd_cap - registry.azure_usd if per_run else float("inf")
            if registry.azure_usd_day_cap is not None:
                usd = min(usd, registry.azure_usd_day_cap - registry.azure_day_usd())
            if registry.azure_usd_month_cap is not None:
                usd = min(usd, registry.azure_usd_month_cap - registry.azure_month_usd())
            spare = usd - minibench.AZURE_USD_PER_CALL_WORST
            left = min(left, 0.0 if spare < 0 else 1 + spare / minibench.AZURE_USD_PER_DRAFT)
        if name in registry.day_token_caps:
            tokens = registry.day_token_caps[name] - registry.day_tokens_used(quota)
            fits = 0 if tokens < minibench.GROQ_TOKENS_PER_DRAFT_WORST else (
                1 + (tokens - minibench.GROQ_TOKENS_PER_DRAFT_WORST) // minibench.GROQ_TOKENS_PER_DRAFT_EXPECTED
            )
            left = min(left, fits)
        room[name] = float(max(0, left))
    return room


def minibench_full_shares(registry: providers.ProviderRegistry) -> dict[str, float]:
    """Each quota's whole MiniBench share for a day, in drafts (step 31; what minibench_room is a part of)."""
    full: dict[str, float] = {}
    for name, quota in providers.QUOTAS.items():
        drafts = float(registry.day_cap(quota))
        if quota.provider == "azure":
            drafts = min(drafts, (registry.azure_usd_day_cap or 0.0) / minibench.AZURE_USD_PER_DRAFT)
        if name in registry.day_token_caps:
            spare = registry.day_token_caps[name] - minibench.GROQ_TOKENS_PER_DRAFT_WORST
            drafts = min(drafts, float(1 + spare // minibench.GROQ_TOKENS_PER_DRAFT_EXPECTED))
        full[name] = drafts
    return full


def minibench_azure_critic_refusal(registry: providers.ProviderRegistry, model: str, tokens: int) -> str | None:
    """
    MiniBench: Azure as the critic only while its day keeps AZURE_DRAFT_RESERVE_USD for drafts (step 29), and since
    step 36 its month and its requests of the day as well.
    """
    if providers.provider_of(model) != "azure" or registry.azure_usd_day_cap is None:
        return None
    worst = providers.azure_cost(max(tokens, 1), providers.MODELS[model].max_output_tokens)
    if registry.azure_day_usd() + worst + minibench.AZURE_DRAFT_RESERVE_USD > registry.azure_usd_day_cap:
        return f"Azure's day is kept for drafts (${minibench.AZURE_DRAFT_RESERVE_USD:.2f} reserve)"
    month_cap = registry.azure_usd_month_cap
    if month_cap is not None and registry.azure_month_usd() + worst + minibench.AZURE_DRAFT_RESERVE_USD > month_cap:
        return f"Azure's month is kept for drafts (${minibench.AZURE_DRAFT_RESERVE_USD:.2f} reserve)"
    quota = providers.QUOTAS[providers.MODELS[model].quota]
    requests = round(minibench.AZURE_DRAFT_RESERVE_USD / minibench.AZURE_USD_PER_DRAFT)
    if quota.name in registry.day_caps and registry.day_used(quota) + 1 + requests > registry.day_cap(quota):
        return f"Azure's requests are kept for drafts ({requests} reserve)"
    return None


def minibench_shares(registry: providers.ProviderRegistry, guards: RunGuards,
                     counted: minibench.Counted,
                     shares: tournament.Shares = MINIBENCH_ONLY_SHARES) -> tuple[dict[str, float], dict[str, float]]:
    """(used, left) per share, for MiniBench's log: quota names, counts, tokens and dollars only."""
    used: dict[str, float] = {}
    left: dict[str, float] = {}
    for name, quota in providers.QUOTAS.items():
        used[name] = registry.day_used(quota)
        left[name] = max(0, registry.day_cap(quota) - registry.day_used(quota))
    groq = providers.QUOTAS[GROQ_QUOTA]
    used["groq-tokens"] = registry.day_tokens_used(groq)
    left["groq-tokens"] = max(0, registry.day_token_caps.get(GROQ_QUOTA, 0) - registry.day_tokens_used(groq))
    used["azure-usd"] = round(registry.azure_day_usd(), 4)
    left["azure-usd"] = round(max(0.0, (registry.azure_usd_day_cap or 0.0) - registry.azure_day_usd()), 4)
    used["azure-usd-month"] = round(registry.azure_month_usd(), 4)
    left["azure-usd-month"] = round(max(0.0, (registry.azure_usd_month_cap or 0.0) - registry.azure_month_usd()), 4)
    # The month's searches: counted at the run's start plus this run's (the run cap is not the share).
    used["exa-month"] = counted.exa_month + guards.exa_searches
    left["exa-month"] = max(0, shares.exa_month - used["exa-month"])
    used["tavily-month"] = counted.tavily_month + guards.tavily_searches
    left["tavily-month"] = max(0, shares.tavily_month - used["tavily-month"])
    return used, left


def minibench_draft_model_left(bot: polypus) -> bool:
    registry = bot.run_guards.providers if bot.run_guards is not None else None
    if registry is None:
        return True
    return any(registry.unavailable_reason(registry_name(model)) is None for model in bot.ensemble_models)


def _cup_run_active() -> bool | None:
    """None when GitHub can't be asked (no token: local runs and tests). Step 34: the Cup's repository, see minibench.cup_github."""
    try:
        github = minibench.cup_github(os.environ)
        return None if github is None else minibench.cup_run_active(github.cup_runs())
    except minibench.HttpFailure:
        return True  # can't tell: take no new question


def minibench_round_timing(client: MetaculusClient, target: str, max_pages: int = 3) -> dict[int, datetime | None]:
    """
    Post id -> opening time of every question the round has opened so far (open, closed and resolved), from one
    listing; ids and times only. Used to tell how many questions are still to come (minibench.expected_openings).
    """
    seen: dict[int, datetime | None] = {}
    posts: list[dict] = []
    for _ in range(max_pages):
        data = _metaculus_get(
            client, "/posts/",
            {"tournaments": target, "statuses": ["open", "closed", "resolved"], "limit": 100, "offset": len(posts)},
        )
        results = data.get("results") or []
        posts += results
        if not results or not data.get("next"):
            break
    for post in posts:
        for question in minibench._questions(post):
            seen[int(post["id"])] = min(
                (t for t in (seen.get(int(post["id"])), minibench._parse_time(question.get("open_time"))) if t is not None),
                default=None,
            )
    return seen


async def run_minibench(
    bot: polypus,
    client: MetaculusClient,
    guards: RunGuards,
    target: str,
    budget_minutes: float,
    log: Any,
    pending: minibench.PendingComments,
    searches: minibench.SearchLedger,
    now: Any = None,
    clock: Any = None,
    sleep: Any = None,
    cup_active: Any = None,
    max_questions: int | None = None,
    tournament_project: "tournament.Project | None" = None,
    minibench_on: bool = True,
    minibench_budget_minutes: float | None = None,
    asknews: "asknews_budget.Account | None" = None,
    question_minutes: minibench.QuestionMinutes | None = None,
) -> minibench.RunStats:
    """
    The MiniBench path. Questions of `target` that are open and not yet forecast by this
    bot, closing soonest first, one at a time, each forecast once with whatever models
    still have a share today, its private comment posted right after. Stops taking new
    questions at 08:50 Sofia time, when a Cup run is queued or running, when the run's
    minutes, LLM calls or Metaculus requests run short, or when no draft model is left
    (the rest are postponed to a later check). Logs only counts, ids, timings, error types.

    Step 33: with target "minibench" the run also takes the FutureEval seasonal tournament's open
    questions when `tournament_project` is given (main.py passes it only while TOURNAMENT_ENABLED is
    "true" and the project checked out), all in one queue, soonest close first. A tournament question
    goes through require_tournament_question and gets the shared shares whole (first claim, 6 drafts as
    far as they go); a MiniBench question gets them less what the tournament questions still expected
    may take, and is taken only within `minibench_budget_minutes`. Target "tournament-test" runs the
    tournament path on bot-testing-area (the live check).
    """
    import time as _time

    now = now or (lambda: datetime.now(timezone.utc))
    clock = clock or _time.monotonic
    cup_active = cup_active or _cup_run_active
    started = clock()
    stats = minibench.RunStats(target=target)
    # (source, listing target, project the posts must belong to)
    sources: list[tuple[str, str, tournament.Project | None]] = []
    if target == tournament.TEST_TARGET:
        sources.append(("tournament", tournament.TEST_SLUG, tournament.TEST_STAND_IN))
        stats.tournament = "test"
    elif target == MINIBENCH_TEST_TARGET_NAME:
        sources.append(("minibench", target, None))
    else:
        if minibench_on:
            sources.append(("minibench", MINIBENCH_SLUG, None))
        if tournament_project is not None and not tournament_project.test:
            sources.append(("tournament", str(tournament_project.id), tournament_project))
            stats.tournament = "on"
    tournament_on = stats.tournament == "on"
    minibench_listing = next((listing for source, listing, _ in sources if source == "minibench"), None)
    bot.minibench_target = minibench_listing or "tournament"
    bot.publish_reports_to_metaculus = False  # published here: forecast, then its comment
    bot.skip_previously_forecasted_questions = True
    bot.min_update_age_days = None
    shares = tournament.SHARED if tournament_on else MINIBENCH_ONLY_SHARES

    me = int(_metaculus_get(client, "/users/me")["id"])
    post_pending_comments(client, guards, me, pending, stats, log, sleep=sleep)
    start = now()
    forecasts = minibench_forecasts(client, me, start, also=(tournament_project.id,) if tournament_on else ())
    usage = minibench.stateless_usage([when for _, when in forecasts], start)
    counted = count_minibench_usage(guards.providers, searches, forecasts, start)
    run_caps = configure_minibench_quotas(guards, counted, searches, start, shares=shares)
    if counted.mode == "stateless":
        # Step 36: the ledger is lost (or new). What the month may have held beyond its forecasts goes into the new
        # one, so later runs count it too.
        guards.providers.ledger.add_month_usd("azure", minibench.AZURE_USD_LOST_LEDGER)
    # Step 29: is the ledger carried over from the last run (Actions cache)? known/unknown: this
    # bot's MiniBench forecasts that it has / has not counted (unknown ones: stateless count).
    log("ledger", found=guards.providers.ledger.loaded, searches_found=searches.loaded, mode=counted.mode,
        known=counted.known, unknown=counted.unknown)
    log("quotas", forecasts_today_utc=usage.forecasts_today_utc, exa_left=guards.max_exa_searches,
        tavily_left=guards.max_tavily_searches, azure_usd_today=round(guards.providers.azure_day_usd(), 4))
    used, left = minibench_shares(guards.providers, guards, counted, shares)
    log("shares-start", used=used, left=left)
    if asknews is not None:
        log("asknews-start", mode=asknews.used.mode, unknown=asknews.used.unknown, **asknews.summary())

    # Step 30: how many questions the round has opened and when it began, for the number of drafts.
    seen: dict[int, datetime | None] = {}
    timing_known = False
    if minibench_listing == MINIBENCH_SLUG:
        try:
            seen = minibench_round_timing(client, MINIBENCH_SLUG)
            timing_known = bool(seen)
        except (Exception, MetaculusRateLimited) as e:
            log("round-timing", ok=False, error=_error_type(e))
        else:
            log("round-timing", ok=timing_known, opened=len(seen),
                first_open=min((t for t in seen.values() if t is not None), default=None) or "-")

    tried: set[int] = set()
    while True:
        elapsed = (clock() - started) / 60
        if minibench.in_cup_block(now()):
            stats.stopped = "cup-window-0850"
            break
        if cup_active() is True:
            stats.stopped = "cup-run-queued-or-running"
            break
        if elapsed + minibench.QUESTION_MINUTES > budget_minutes:
            stats.stopped = "run-minutes"
            break
        if max_questions is not None and len(tried) >= max_questions:
            stats.stopped = "question-cap"
            break
        if guards.metaculus_rate_limited:
            stats.stopped = "metaculus-429"
            break
        if guards.max_metaculus_requests - guards.metaculus_requests < MINIBENCH_METACULUS_PER_QUESTION + len(sources):
            stats.stopped = "metaculus-request-cap"
            break
        if guards.max_llm_calls - guards.llm_calls < MINIBENCH_LLM_CALLS_PER_QUESTION:
            stats.stopped = "llm-call-cap"
            break
        questions: list[minibench.OpenQuestion] = []
        try:
            for source, listing, project in sources:
                posts = []
                for _ in range(3):
                    data = _metaculus_get(
                        client, "/posts/",
                        # with_cp=true, or the listing leaves my_forecasts (this bot's forecasts) null.
                        {"tournaments": listing, "statuses": "open", "limit": 100, "offset": len(posts), "with_cp": "true"},
                    )
                    posts += data.get("results") or []
                    if not data.get("results") or not data.get("next"):
                        break
                if source == "minibench" and listing == MINIBENCH_SLUG:
                    projects = {minibench_project_id((p.get("projects") or {}).get("default_project")) for p in posts}
                    if len(projects) > 1:
                        raise _StopRun("several-minibench-projects")
                    bot.minibench_project = next(iter(projects), bot.minibench_project)
                if project is not None:
                    # A post listed in the tournament whose own project is another one is never selected.
                    kept = [p for p in posts if ((p.get("projects") or {}).get("default_project") or {}).get("id") == project.id]
                    if len(kept) != len(posts):
                        log("tournament-posts-dropped", other_project=len(posts) - len(kept))
                    posts = kept
                questions += minibench.open_questions(posts, now(), source=source)
        except _StopRun as e:
            stats.stopped = str(e)
            break
        except (Exception, MetaculusRateLimited) as e:
            stats.stopped = f"listing-{_error_type(e)}"
            break
        current = now()
        for q in questions:
            if q.source == "minibench":
                seen[q.post_id] = q.open_time or seen.get(q.post_id)
        stats.open_questions = max(stats.open_questions, len(questions))
        stats.already_forecast = sum(1 for q in questions if q.forecast)
        stats.state_unknown = sum(1 for q in questions if not q.known)
        todo = minibench.to_forecast(questions, current, skip=tried)
        stats.too_late = sum(
            1 for q in questions
            if not q.forecast and q.close_time - current < minibench.QUESTION_MIN_TIME_TO_CLOSE
        )
        if minibench_budget_minutes is not None and elapsed + minibench.QUESTION_MINUTES > minibench_budget_minutes:
            # Step 33: the month's minutes left beyond the tournament's are used up: tournament questions only.
            kept_back = [q.post_id for q in todo if q.source == "minibench"]
            if kept_back:
                stats.postpone("minutes-kept-for-tournament", kept_back)
            todo = [q for q in todo if q.source != "minibench"]
            if not todo and kept_back:
                stats.stopped = "minutes-kept-for-tournament"
        if not todo:
            break
        if not minibench_draft_model_left(bot):
            stats.postpone("no-draft-model-left", [q.post_id for q in todo])
            stats.stopped = "no-draft-model-left"
            break
        pick = todo[0]
        tried.add(pick.post_id)
        q_started = clock()
        exa_before, tavily_before = guards.exa_searches, guards.tavily_searches
        tournament_todo = sum(1 for q in todo if q.source == "tournament")
        minibench_todo = len(todo) - tournament_todo
        if pick.source == "tournament":
            bot.minibench_target = "tournament"
            bot.tournament_project = next(project for source, _, project in sources if source == "tournament")
            # First claim on the shares, so only the tournament's own questions are still to come. The live check
            # forecasts one question, whatever else is open in the testing area.
            bot.minibench_outlook = minibench.Outlook(
                todo=tournament_todo if tournament_on else 1, now=current, expects_more=False,
                per_day=tournament.QUESTIONS_PER_DAY_RESERVE if tournament_on else 0.0,
            )
            reserve = tournament.NO_RESERVE
        else:
            bot.minibench_target = minibench_listing
            bot.tournament_project = None
            # Before each question: those left to forecast (open now) and, with the round's timing, those to come.
            # No known first opening (listing failed): all the round's questions not yet seen count as to come.
            first_open = min((t for t in seen.values() if t is not None), default=None) if timing_known else None
            # So the live check (bot-testing-area, no timing) plans as on a round's first day: tight shares.
            bot.minibench_outlook = minibench.Outlook(
                todo=minibench_todo, now=current, opened=len(seen), first_open=first_open,
            )
            reserve = tournament.share_reserve(current, tournament_todo) if tournament_on else tournament.NO_RESERVE
        if tournament_on:
            configure_minibench_quotas(guards, counted, searches, current, shares=shares, reserve=reserve, run_caps=run_caps)
        if asknews is not None:
            asknews.set_question(pick.source, tournament_todo if tournament_on else None)
        bot.minibench_deadline = (
            time.monotonic() + (pick.close_time - current).total_seconds() - minibench.REPLACE_MARGIN.total_seconds()
        )
        log("question-start", post=pick.post_id, closes=pick.close_time, todo=len(todo), opened=len(seen),
            source=pick.source)
        try:
            question = client.get_question_by_post_id(pick.post_id)
            if question.already_forecasted:
                log("question-skipped", post=pick.post_id, why="already-forecast")
                continue
            reports = await bot.forecast_questions([question], return_exceptions=True)
            report = reports[0] if reports else MiniBenchForecastNotPosted("no-report")
            if isinstance(report, BaseException):
                raise report
            published = await publish_minibench_forecast(report, client, guards, me, pending, log, sleep=sleep)
        except (Exception, MetaculusRateLimited, MiniBenchAlreadyForecast) as e:
            error = _error_type(e)
            if error == "MiniBenchAlreadyForecast":
                log("question-skipped", post=pick.post_id, why="already-forecast")
                continue
            if only_share_shortfalls(e):
                # Every planned model's share ran out before it was asked: no draft, nothing posted.
                stats.postpone("no-draft-model-left", [pick.post_id])
                log("question-postponed", post=pick.post_id, why="no-draft-model-left",
                    minutes=round((clock() - q_started) / 60, 2), source=pick.source)
                continue
            stats.fail(error, pick.post_id)
            log("question-failed", post=pick.post_id, error=error, where=_error_where(e),
                minutes=round((clock() - q_started) / 60, 2), source=pick.source)
            continue
        finally:
            searches.add(now(), guards.exa_searches - exa_before, guards.tavily_searches - tavily_before)
        # The ledger now holds this forecast's calls: later runs count it by them, not statelessly.
        guards.providers.ledger.add_forecast(pick.post_id, now())
        if asknews is not None:
            asknews.ledger.add_post(pick.post_id, now())
        if question_minutes is not None and pick.source == "tournament":
            question_minutes.add((clock() - q_started) / 60)  # step 34: for the check's minutes reserve
        drafts = bot.draft_counts.get(question.page_url, 0)
        by_provider = bot.draft_providers.get(question.page_url, {})
        failed_by_provider = bot.draft_failures.get(question.page_url, {})
        for provider, count in by_provider.items():
            stats.drafts_by_provider[provider] = stats.drafts_by_provider.get(provider, 0) + count
        stats.drafts_per_forecast[drafts] = stats.drafts_per_forecast.get(drafts, 0) + 1
        draft_target = bot.draft_targets.get(question.page_url)
        if draft_target is not None:
            stats.draft_targets[draft_target] = stats.draft_targets.get(draft_target, 0) + 1
        record = next((r for r in reversed(bot.critique_log) if r.page_url == question.page_url), None)
        stats.critic_used += int(bool(record is not None and record.critic))
        stats.forecast_now.append(pick.post_id)
        stats.by_source[pick.source] = stats.by_source.get(pick.source, 0) + 1
        if published:
            stats.comments_posted += 1
        else:
            stats.comments_pending.append(pick.post_id)
        # Step 37: kinds and counts only, never a place, symbol, date, threshold or value.
        data = getattr(bot, "data_counts", {}).get(question.page_url) or measured_data.DataResult()
        for kind, count in data.found.items():
            stats.measured[kind] = stats.measured.get(kind, 0) + count
        # Step 38: counts only, never an address, a host, a title or a query.
        follow_ups = getattr(bot, "follow_up_counts", {}).get(question.page_url, 0)
        stats.follow_ups += follow_ups
        source = getattr(bot, "source_counts", {}).get(question.page_url) or source_pages.SourceResult()
        stats.source_blocks += int(bool(source.text))
        log("question-done", post=pick.post_id, drafts=drafts, target=draft_target or 0, by_provider=by_provider,
            failed_by_provider=failed_by_provider, data=data.found, data_failed=data.failed, data_invalid=data.invalid,
            pages=source.read, pages_failed=len(source.failed), source_block=bool(source.text), follow_ups=follow_ups,
            comment=published,
            minutes=round((clock() - q_started) / 60, 2), source=pick.source)

    stats.azure_usd = guards.providers.azure_usd
    stats.tavily, stats.exa = guards.tavily_searches, guards.exa_searches
    stats.market_requests = guards.market_requests
    stats.data_requests = guards.data_requests
    stats.page_requests = guards.page_requests
    stats.llm_calls, stats.metaculus_requests = guards.llm_calls, guards.metaculus_requests
    stats.minutes = (clock() - started) / 60
    if tournament_on:
        configure_minibench_quotas(guards, counted, searches, now(), shares=shares, run_caps=run_caps)
    used, left = minibench_shares(guards.providers, guards, counted, shares)
    log("shares-end", used=used, left=left)
    if asknews is not None:
        log("asknews-end", **asknews.summary())
    log("run-end", stopped=stats.stopped or "nothing-left", forecast=len(stats.forecast_now),
        failed=stats.failed, postponed=len(stats.postponed), pending_comments=len(stats.comments_pending),
        by_source=stats.by_source, tournament=stats.tournament)
    return stats


class _StopRun(Exception):
    """A listing that stops the run (its message is a single log word)."""


def cup_run_settings(env: Any, default_questions: int) -> tuple[int, dict[str, int] | None]:
    """
    Step 33: the Cup run's questions and per-day quota caps. Tournament off: MAX_QUESTIONS_PER_RUN and the
    caps of providers.QUOTAS (None: nothing set), exactly as before. On: CUP_QUESTIONS_WITH_TOURNAMENT
    (default 1) and the Cup's smaller reserve, so the tournament and MiniBench can share the rest.
    """
    questions = tournament.cup_questions_per_run(env, default_questions)
    caps = dict(tournament.CUP_DAY_CAPS_WITH_TOURNAMENT) if tournament.enabled(env) else None
    return questions, caps


def asknews_allowed(ledger_file: str | None, run_mode: str, post_id: Any) -> bool:
    """
    Step 33: AskNews only where a ledger counts it: the Cup run and the MiniBench workflow's runs with
    ASKNEWS_LEDGER_FILE set. Anything else (local runs, Test Bot, --post-id) gets no AskNews call.
    """
    return bool(ledger_file) and run_mode in ("minibench", "metaculus_cup") and post_id is None


OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"


def drop_openrouter_models_no_longer_free(registry: providers.ProviderRegistry) -> None:
    """
    One GET of OpenRouter's public model list (no key): a configured model that
    is gone or no longer priced at 0 is turned off for the run before any call.
    If the list can't be read the run goes on (the ":free" rule still holds).
    """
    import httpx

    try:
        response = httpx.get(OPENROUTER_MODELS_URL, timeout=15)
        listing = response.json() if response.status_code == 200 else None
    except Exception as e:  # network error, bad JSON
        logger.warning(f"OpenRouter model list not read ({e.__class__.__name__}); free-price check skipped")
        return
    for model, why in providers.openrouter_models_not_free(listing).items():
        registry.off[f"openrouter/{model}"] = why
        logger.warning(f"OpenRouter model {model} is off for this run: {why}")


def measured_status(bot: polypus) -> str:
    """Counts only (step 37)."""
    if not measured_data.enabled():
        return "off (MEASURED_DATA=false)"
    results = list(bot.data_counts.values())
    found, failed = (sum(sum(getattr(r, name).values()) for r in results) for name in ("found", "failed"))
    off = ", ".join(sorted(bot.measured.fetcher.off)) if bot.measured is not None else ""
    return (f"{found} block section(s), {failed} failed, {sum(r.invalid for r in results)} invalid line(s) in "
            f"{len(results)} question(s)" + (f"; off after HTTP 429: {off}" if off else ""))


def source_status(bot: polypus) -> str:
    """Counts only (step 38)."""
    if not source_pages.enabled():
        return "off (SOURCE_PAGES=false)"
    results = list(bot.source_counts.values())
    return (f"{sum(bool(r.text) for r in results)} block(s), {sum(r.read for r in results)} page(s) read, "
            f"{sum(len(r.failed) for r in results)} failed, {sum(r.dropped for r in results)} value(s) dropped in "
            f"{len(results)} question(s)")


def print_run_status(bot: polypus, guards: RunGuards) -> None:
    print(f"Run guards: {guards.summary()}")
    print(f"Tavily: {tavily_status(bot.tavily)}")
    print(f"Exa: {exa_status(bot.exa)}")
    print(f"Market APIs: {market_status(bot.market_apis)}")
    print(f"Measured data: {measured_status(bot)}")
    print(f"Source pages: {source_status(bot)}")
    print(f"Follow-up searches: {sum(bot.follow_up_counts.values())} in {len(bot.follow_up_counts)} question(s)")
    print(f"GDELT: {gdelt_status(bot.free_news)}")
    print("\n".join(guards.providers.summary_lines()))
    print("\n".join(critique_summary_lines(bot.critique_log)))


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    # httpx logs every request URL at INFO; the Azure one contains the resource name.
    logging.getLogger("httpx").setLevel(logging.WARNING)

    parser = argparse.ArgumentParser(description="Run the template forecasting bot")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["tournament", "metaculus_cup", "test_questions", "minibench"],
        default="tournament",
        help="What to forecast on (default: tournament; FutureEval stays locked). minibench: the "
        "MiniBench path (step 26), one forecast per open MiniBench question, logs without content",
    )
    parser.add_argument(
        "--minibench-target",
        choices=list(MINIBENCH_RUN_TARGETS),
        default=MINIBENCH_SLUG,
        help="--mode minibench only: the active MiniBench round (and, when TOURNAMENT_ENABLED is true, the "
        "seasonal tournament of TOURNAMENT_PROJECT), or bot-testing-area / tournament-test for a live check "
        "of the MiniBench / tournament path",
    )
    parser.add_argument(
        "--post-id",
        type=int,
        nargs="+",
        default=None,
        help="Forecast only this Metaculus post (overrides --mode targets; re-forecasts); "
        "several only with --research-only",
    )
    parser.add_argument(
        "--research-only",
        action="store_true",
        help="Only write the search queries, run the news research and summarize it for "
        "the --post-id posts; never forecasts or posts",
    )
    parser.add_argument(
        "--no-post",
        action="store_true",
        help="Forecast as usual (bot-testing-area and Metaculus Cup only) but never post a "
        "forecast or comment",
    )
    args = parser.parse_args()
    if args.research_only and args.post_id is None:
        parser.error("--research-only needs --post-id")
    if args.research_only and args.no_post:
        parser.error("--research-only already never posts; drop --no-post")
    if args.post_id is not None and len(args.post_id) > 1 and not args.research_only:
        parser.error("several --post-id values are only allowed with --research-only")
    if args.no_post and args.post_id is None and args.mode == "tournament":
        # Previewing the bot on open scored questions is a human in the loop.
        parser.error("--no-post is not allowed in tournament mode")
    if args.mode == "minibench" and (args.post_id is not None or args.research_only or args.no_post):
        # MiniBench questions are never previewed, re-run or forecast one by one by hand.
        parser.error("--mode minibench takes no --post-id, --research-only or --no-post")
    if args.mode != "minibench" and args.minibench_target != MINIBENCH_SLUG:
        parser.error("--minibench-target only goes with --mode minibench")
    run_mode: Literal["tournament", "metaculus_cup", "test_questions", "minibench"] = args.mode
    minibench_log = None
    if run_mode == "minibench":
        # Before anything else prints: MiniBench logs hold only counts, ids, timings, error types.
        silence_for_minibench()
        minibench_log = minibench.SafeLog.from_environment()
        minibench_log("run-start", target=args.minibench_target)

    check_environment(strict=True)
    read_only = args.research_only or args.no_post
    publish_to_metaculus = not read_only
    if args.research_only:
        banner_target = f"research only, posts {args.post_id}"
    elif args.post_id is not None:
        banner_target = f"post {args.post_id[0]}"
    else:
        banner_target = run_mode
    print_startup_banner(banner_target, will_publish=publish_to_metaculus)

    # Hard per-run limits; see RunGuards in bot_helpers.py. The provider
    # registry (providers.py) holds the per-provider caps: per run from the
    # MAX_*_CALLS_PER_RUN variables, per day in the ledger file.
    guards = RunGuards(
        providers=providers.ProviderRegistry(
            ledger=providers.ProviderLedger(
                os.getenv("PROVIDER_LEDGER_FILE", ".provider_usage.json"),
                # MiniBench's own ledger (its own file and cache key) also counts Azure dollars per day,
                # Groq tokens per day and the forecasts it has counted (step 29).
                track_day_usd=run_mode == "minibench",
                track_minibench=run_mode == "minibench",
            )
        ),
        max_exa_searches=int(os.getenv("MAX_EXA_SEARCHES_PER_RUN", "4")),
        max_exa_searches_per_question=MAX_EXA_SEARCHES_PER_QUESTION,
        max_market_requests=int(os.getenv("MAX_MARKET_REQUESTS_PER_RUN", "16")),
        max_market_requests_per_question=MAX_MARKET_REQUESTS_PER_QUESTION,
        # Step 37: weather and price data; per question 10 (45 for the one-request-per-year fallback).
        max_data_requests=int(os.getenv("MAX_DATA_REQUESTS_PER_RUN", "300")),
        # Step 38: the pages questions name, and the follow-up search; off without this cap.
        max_page_requests=int(os.getenv("MAX_PAGE_REQUESTS_PER_RUN", "0")),
        max_alphavantage_per_day=measured_data.ALPHAVANTAGE_PER_DAY.get(
            {"minibench": "workflow", "metaculus_cup": "cup"}.get(run_mode, ""), 0
        ),
        max_llm_calls=int(os.getenv("MAX_LLM_CALLS_PER_RUN", "40")),
        max_metaculus_requests=int(os.getenv("MAX_METACULUS_REQUESTS_PER_RUN", "20")),
        max_asknews_calls=int(os.getenv("MAX_ASKNEWS_CALLS_PER_RUN", "14")),
        max_asknews_calls_per_question=MAX_ASKNEWS_CALLS_PER_QUESTION,
        max_news_requests=int(os.getenv("MAX_NEWS_REQUESTS_PER_RUN", "24")),
        max_news_requests_per_question=MAX_NEWS_REQUESTS_PER_QUESTION,
        max_tavily_searches=int(os.getenv("MAX_TAVILY_SEARCHES_PER_RUN", "6")),
        max_tavily_searches_per_question=MAX_TAVILY_SEARCHES_PER_QUESTION,
        # --research-only and --no-post: any non-GET Metaculus request is refused before it is sent.
        metaculus_read_only=read_only,
    ).install()
    # Metaculus Cup mode forecasts at most this many not-yet-forecast questions. Step 33: one a day
    # (tournament.CUP_QUESTIONS_WITH_TOURNAMENT, or the CUP_QUESTIONS_WITH_TOURNAMENT setting) while the
    # seasonal tournament is on, with the Cup's smaller reserve of the free quotas; off, as before.
    max_questions_per_run, cup_day_caps = cup_run_settings(os.environ, int(os.getenv("MAX_QUESTIONS_PER_RUN", "2")))
    if run_mode == "metaculus_cup" and cup_day_caps is not None:
        guards.providers.day_caps = cup_day_caps
    # Step 33: AskNews's monthly / seasonal ledger (asknews_budget.py), so the one-off credit is never overdrawn.
    # The Cup and the MiniBench workflow keep separate ledgers with fixed allotments.
    asknews_ledger_file = os.getenv("ASKNEWS_LEDGER_FILE")
    asknews_workflow = "workflow" if run_mode == "minibench" else "cup"
    if asknews_configured() and not asknews_allowed(asknews_ledger_file, run_mode, args.post_id):
        # Only the Cup and MiniBench workflows keep an AskNews ledger; any other run (local, Test Bot,
        # --post-id) would spend calls no ledger counts, so it gets none.
        guards.max_asknews_calls = 0

    drop_openrouter_models_no_longer_free(guards.providers)
    # Drafts: the free OpenRouter models plus every other provider whose key is set.
    draft_models = ENSEMBLE_MODELS + [
        model
        for model in EXTRA_DRAFT_MODELS
        if guards.providers.configured(providers.provider_of(model))
    ]
    logger.info(f"Draft models: {draft_models}")

    # Every purpose is set explicitly so forecasting-tools never picks its
    # env-var-based defaults (gpt-4o etc.). Forecasts come from draft_models
    # (one prediction each); "default" is only a fallback. Research is AskNews
    # if ASKNEWS_API_KEY is set and works, else the market APIs + Tavily + Exa,
    # else one GDELT request, all capped by RunGuards; the query plan, source
    # digests, synthesis and parse fallback use the utility chain (Gemini
    # Flash-Lite, then the free OpenRouter models). After the drafts the critic
    # (critic_llms: Gemini 3.8 Flash, else Azure gpt-5-mini) reviews them.
    template_bot = polypus(
        research_reports_per_question=1,
        predictions_per_research_report=len(draft_models),
        required_successful_predictions=MIN_ENSEMBLE_MODELS / len(draft_models),
        use_research_summary_to_forecast=False,
        publish_reports_to_metaculus=publish_to_metaculus,
        folder_to_save_reports_to=None,
        skip_previously_forecasted_questions=True,
        extra_metadata_in_explanation=True,
        llms={
            "default": ensemble_llm(ENSEMBLE_MODELS[0]),
            "summarizer": utility_llm(temperature=0.3),
            "researcher": NEWS_RESEARCHER,
            "parser": utility_llm(temperature=0.0),
        },
    )
    template_bot.ensemble_models = draft_models
    template_bot.critic_llms = critic_llms()
    template_bot.run_guards = guards
    template_bot.scored_override_allowed = scored_override_allowed(run_mode, args.post_id, read_only)

    # Per-mode tournament URL shown in the summary banner footer. These
    # piggyback on the forecasting_tools SDK constants and need updating
    # whenever those rotate seasons.
    # Dispatch on mode. Each branch produces a list of ForecastReport (or
    # exceptions, since return_exceptions=True) which then flows into the
    # summary printers below.
    client = MetaculusClient()
    # Step 33: the Cup's project from the CUP_PROJECT setting. 33108 (unset, or set to it) is the Fall 2026
    # Cup as before, with no extra request; any other id is fetched and must check out as a Metaculus Cup
    # season (tournament.check_cup_project), then replaces 33108 in ALLOWED_PROJECTS.
    cup_project_id, cup_slug = tournament.DEFAULT_CUP_PROJECT, tournament.DEFAULT_CUP_SLUG
    if run_mode != "minibench":
        configured_cup = tournament.project_setting(os.getenv("CUP_PROJECT"))
        if configured_cup is not None and configured_cup != tournament.DEFAULT_CUP_PROJECT:
            cup = tournament.check_cup_project(
                _metaculus_get(client, f"/projects/tournaments/{configured_cup}/"), configured_cup
            )
            set_cup_project(cup)
            cup_project_id, cup_slug = cup.id, cup.slug
            logger.info(f"Cup project from CUP_PROJECT: {cup.id} ({cup.slug})")
    tournament_page = "https://www.metaculus.com/tournament/{}/".format
    TOURNAMENT_URLS = {
        "tournament": tournament_page("fall-futureeval-2026"),
        "metaculus_cup": tournament_page(cup_slug),
        "test_questions": tournament_page("bot-testing-area"),
    }
    # Set by the Cup run only (v5.2: new questions and updates, listed apart in the job summary).
    cup_selection: CupSelection | None = None
    cup_selection_note: str | None = None
    if args.research_only:
        for report in asyncio.run(run_research_only(template_bot, client, args.post_id)):
            print(f"\n{report}\n")
        print_run_status(template_bot, guards)
        sys.exit(1 if guards.budget_exceeded or guards.providers.billing_flags else 0)
    if args.post_id is not None:
        forecast_reports = asyncio.run(
            forecast_single_post(template_bot, client, args.post_id[0])
        )
    elif run_mode == "minibench":
        # Step 26: the MiniBench path, the only way the bot forecasts MiniBench questions.
        assert minibench_log is not None
        pending = minibench.PendingComments(os.getenv("MINIBENCH_PENDING_FILE", ".minibench_pending.json"))
        searches = minibench.SearchLedger(os.getenv("MINIBENCH_SEARCH_LEDGER", ".minibench_searches.json"))
        budget = float(os.getenv("MINIBENCH_RUN_MINUTES") or minibench.MAX_RUN_MINUTES)
        mb_budget_text = os.getenv("MINIBENCH_BUDGET_MINUTES") or ""
        try:
            # Step 33: the seasonal tournament joins the scheduled run only while TOURNAMENT_ENABLED is "true",
            # and only once its project checks out; a refused project stops nothing but the tournament.
            tournament_project = None
            if args.minibench_target == MINIBENCH_SLUG and tournament.enabled(os.environ):
                try:
                    configured = tournament.project_setting(os.getenv("TOURNAMENT_PROJECT"))
                    if configured is None:
                        raise tournament.ProjectRefused("no project set")
                    tournament_project = tournament.check_tournament_project(
                        _metaculus_get(client, f"/projects/tournaments/{configured}/"), configured
                    )
                    minibench_log("tournament", state="on", project=tournament_project.id)
                except (tournament.ProjectRefused, Exception) as e:
                    minibench_log("tournament", state="refused", error=_error_type(e))
            else:
                minibench_log("tournament", state="test" if args.minibench_target == tournament.TEST_TARGET else "off")
            asknews_account = None
            if asknews_configured() and asknews_ledger_file:
                me_id = int(_metaculus_get(client, "/users/me")["id"])
                ledger = asknews_budget.Ledger(asknews_ledger_file)
                start_now = datetime.now(timezone.utc)
                listed = workflow_forecasts_by_kind(
                    client, me_id, start_now, tournament_project.id if tournament_project is not None else None
                )
                allotment = asknews_budget.ALLOTMENTS[asknews_workflow]
                asknews_account = asknews_budget.Account(ledger, allotment, asknews_budget.count_used(ledger, listed, start_now, allotment))
                guards.asknews_account = asknews_account
            mb_stats = asyncio.run(
                run_minibench(
                    template_bot, client, guards, args.minibench_target, min(budget, minibench.MAX_RUN_MINUTES),
                    minibench_log, pending, searches,
                    max_questions=int(os.environ["MINIBENCH_MAX_QUESTIONS"]) if os.getenv("MINIBENCH_MAX_QUESTIONS") else None,
                    tournament_project=tournament_project,
                    minibench_on=tournament.minibench_enabled(os.environ),
                    minibench_budget_minutes=float(mb_budget_text) if mb_budget_text.strip() else None,
                    asknews=asknews_account,
                    question_minutes=minibench.QuestionMinutes(os.getenv("MINIBENCH_MINUTES_FILE") or None),
                )
            )
            crashed = None
        except BaseException as e:  # noqa: BLE001  (logged by type only; exit 1)
            mb_stats, crashed = minibench.RunStats(target=args.minibench_target), _error_type(e)
            minibench_log("run-crashed", error=crashed)
        if crashed:
            mb_stats.fail(crashed)
            mb_stats.stopped = "crashed"
        summary_path = os.getenv("GITHUB_STEP_SUMMARY")
        if summary_path:
            with open(summary_path, "a", encoding="utf-8") as f:
                f.write(mb_stats.markdown())
        problems = bool(crashed or mb_stats.comments_pending or guards.providers.billing_flags)
        sys.exit(1 if problems else 0)
    elif run_mode == "tournament":
        # FutureEval only (refused by the lock unless ALLOW_SCORED_TOURNAMENTS=1, which no
        # workflow sets). MiniBench left this mode in step 26: only --mode minibench forecasts it.
        require_allowed_project(client.CURRENT_AI_COMPETITION_ID)
        forecast_reports = asyncio.run(
            template_bot.forecast_on_tournament(
                client.CURRENT_AI_COMPETITION_ID, return_exceptions=True
            )
        )
    elif run_mode == "metaculus_cup":
        # The Metaculus Cup may be uninitialized near the start of a season
        # (Jan/May/Sep). MetaculusClient.ACX_2025_TOURNAMENT = 32564 and
        # MetaculusClient.AI_2027_TOURNAMENT_ID = "ai-2027" are also valid
        # targets here.
        require_allowed_project(cup_project_id)
        # At most max_questions_per_run questions: first those this bot hasn't
        # forecast yet, soonest-closing first; v5.2: free slots go to updates of
        # questions whose last forecast by this bot is at least UPDATE_MIN_AGE_DAYS
        # old, oldest first (select_cup_questions). The last forecast's time and
        # value come with the one listing request (my_forecasts), so finding them
        # costs no Metaculus request. Conditional questions need ~4x the LLM calls
        # and would hit the per-run cap, so they are left out.
        listing_errors: list[BaseException] = []
        try:
            open_questions = client.get_all_open_questions_from_tournament(cup_project_id)
        except MetaculusRateLimited as e:
            # The planned stop on a 429 (or the request cap); classify_run tells them apart.
            logger.warning(f"Metaculus stopped the run before any question: {e}")
            open_questions = []
            listing_errors.append(e)
        if asknews_configured() and asknews_ledger_file and args.post_id is None:
            now_cup = datetime.now(timezone.utc)
            cup_ledger = asknews_budget.Ledger(asknews_ledger_file)
            cup_forecasts = sorted({
                (int(q.id_of_post or 0), "cup", when)
                for q in open_questions
                for when in (minibench._parse_time(e.get("start_time")) for e in _my_forecast_entries(q))
                if when is not None
            })
            allotment = asknews_budget.ALLOTMENTS["cup"]
            guards.asknews_account = asknews_budget.Account(
                cup_ledger, allotment, asknews_budget.count_used(cup_ledger, cup_forecasts, now_cup, allotment)
            )
            guards.asknews_account.set_question("cup", None)
        cup_selection = select_cup_questions(
            open_questions,
            max_questions_per_run,
            now=datetime.now(timezone.utc),
            llm_calls_left=guards.max_llm_calls - guards.llm_calls,
            metaculus_requests_left=guards.max_metaculus_requests - guards.metaculus_requests,
        )
        not_yet_forecast = sum(
            1 for q in open_questions if not q.already_forecasted and not isinstance(q, ConditionalQuestion)
        )
        cup_selection_note = (
            f"**Cup selection**: {len(open_questions)} open, {not_yet_forecast} not yet forecast, "
            f"{cup_selection.due} due for an update (last forecast ≥ {UPDATE_MIN_AGE_DAYS} days old); "
            f"forecasting {len(cup_selection.new)} new + {len(cup_selection.updates)} update(s) "
            f"(at most {max_questions_per_run} in total)"
        )
        logger.info(cup_selection_note.replace("**", ""))
        for update in cup_selection.updates:
            found = cup_selection.previous[update.id_of_question or 0]
            logger.info(
                f"Update {update.page_url} (question {update.id_of_question}): previous forecast "
                f"{found.time.isoformat()}: {found.value}"
            )
        for note in cup_selection.notes:
            logger.warning(f"Cup selection: {note}")
        # The selection decides; forecasting-tools' own skip would drop the updates.
        template_bot.skip_previously_forecasted_questions = False
        template_bot.min_update_age_days = UPDATE_MIN_AGE_DAYS
        template_bot.update_previous = dict(cup_selection.previous)
        forecast_reports = listing_errors + asyncio.run(
            template_bot.forecast_questions(cup_selection.questions, return_exceptions=True)
        )
        if guards.asknews_account is not None:
            for report in forecast_reports:
                if not isinstance(report, BaseException) and report.question.id_of_post:
                    guards.asknews_account.ledger.add_post(int(report.question.id_of_post), datetime.now(timezone.utc))
    elif run_mode == "test_questions":
        # The bot-testing-area tournament contains all question types and is
        # the recommended target for smoke-testing your bot.
        # https://www.metaculus.com/tournament/bot-testing-area/
        require_allowed_project("bot-testing-area")
        template_bot.skip_previously_forecasted_questions = False
        forecast_reports = asyncio.run(
            template_bot.forecast_on_tournament(
                "bot-testing-area", return_exceptions=True
            )
        )

    print_run_status(template_bot, guards)
    template_bot.log_report_summary(forecast_reports, raise_errors=False)
    print_run_summary_banner(
        forecast_reports,
        will_publish=publish_to_metaculus,
        tournament_url=None if args.post_id is not None else TOURNAMENT_URLS.get(run_mode),
    )
    # The exit code comes from classify_run: skipped questions, the planned
    # stop on a Metaculus 429 and news-source errors don't fail the run.
    outcome = classify_run(forecast_reports, guards)
    if outcome.skipped:
        logger.warning(
            f"Skipped {len(outcome.skipped)} question(s), not posted (fewer than "
            f"{MIN_ENSEMBLE_MODELS} models answered; the next run picks them again): "
            f"{outcome.skipped}"
        )
    if outcome.stopped_on_metaculus_429:
        logger.warning("Metaculus returned 429; the run stopped early as planned")
    for problem in outcome.problems:
        logger.error(f"Run problem: {problem}")
    posted_updates = update_results(forecast_reports, cup_selection) if cup_selection is not None else None
    for update in posted_updates or []:
        logger.info(
            f"Updated {update.page_url} ({update.title}): {update.previous.value} "
            f"(posted {update.previous.time.isoformat()}) -> {update.new_value}"
        )
    summary_path = os.getenv("GITHUB_STEP_SUMMARY")
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as f:
            f.write(
                run_summary_markdown(
                    outcome,
                    guards,
                    template_bot.asknews_disabled_reason,
                    template_bot.free_news,
                    template_bot.tavily,
                    template_bot.exa,
                    template_bot.market_apis,
                    template_bot.critique_log,
                    updates=posted_updates,
                    selection_note=cup_selection_note,
                )
            )
    sys.exit(outcome.exit_code)
