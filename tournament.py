"""
Step 33: the FutureEval seasonal bot tournament path, locked until the owner turns it on, and the
Metaculus Cup's project as a setting. Standard library only, so the cheap check (minibench_check.py)
can use it before any dependency is installed.

- The tournament's project comes from the repository variable TOURNAMENT_PROJECT and is used only
  while TOURNAMENT_ENABLED is exactly "true". Before anything is listed, the project is fetched and
  must check out as a FutureEval seasonal bot tournament: slug "<season>-futureeval-<year>", name
  "<Season> <year> FutureEval Bot Tournament" (same season and year), type "tournament", and not one
  of the projects the bot may never forecast through this path. Anything else: ProjectRefused.
- The Cup's project comes from CUP_PROJECT (default 33108, the Fall 2026 Cup, trusted as before); any
  other value is fetched and must check out as "metaculus-cup-<season>-<year>" / "Metaculus Cup
  <Season> <year>" / "tournament".
- When the tournament is on, the Cup drops to CUP_QUESTIONS_WITH_TOURNAMENT questions a day and keeps
  a smaller reserve of the free quotas (CUP_DAY_CAPS_WITH_TOURNAMENT); the tournament and MiniBench
  share the rest (SHARED), and MiniBench leaves room for the tournament questions still expected
  (share_reserve). With the tournament off none of this is used: the Cup and MiniBench run as before.

Measured on the Fall 2026 FutureEval tournament (project 33121, its 277 closed questions, metadata only,
2026-12-20): every question a single question (no groups), 276 of 277 open exactly 3 hours (one warm-up
question 22 days), opening on the hour on a 3-hour UTC grid (00, 03, ..., 21; 7 at :30), every day of
the week; from the season start (2026-09-28) 3.3 a day on average (25 a week in steady state; at most
12 in a day, 6 or fewer on 81 of 83 days), at most 6 open at once.
"""
from __future__ import annotations

import math
import re
import statistics
from dataclasses import dataclass, field
from datetime import datetime, time as dtime, timedelta, timezone
from typing import Any, Mapping, Sequence
from zoneinfo import ZoneInfo

# ---------------------------------------------------------------- projects

SEASON_SLUG = re.compile(r"(spring|summer|fall)-futureeval-(\d{4})")
SEASON_NAME = re.compile(r"(Spring|Summer|Fall) (\d{4}) FutureEval Bot Tournament")
CUP_SLUG = re.compile(r"metaculus-cup-(spring|summer|fall)-(\d{4})")
CUP_NAME = re.compile(r"Metaculus Cup (Spring|Summer|Fall) (\d{4})")

DEFAULT_CUP_PROJECT = 33108  # Metaculus Cup Fall 2026 (forecasting ends 2027-01-01)
DEFAULT_CUP_SLUG = "metaculus-cup-fall-2026"
TEST_PROJECT = 32977
TEST_SLUG = "bot-testing-area"
# Never a seasonal tournament or a Cup, whatever its metadata says (any other project that is not one is
# refused by the slug and name checks).
NEVER = frozenset({TEST_PROJECT})
# The tournament path's live check: one bot-testing-area question with the same code.
TEST_TARGET = "tournament-test"


class ProjectRefused(BaseException):
    """A project setting that is not a number, or a project that does not check out (BaseException: never retried)."""


@dataclass(frozen=True)
class Project:
    id: int
    slug: str
    name: str = ""
    test: bool = False  # the bot-testing-area stand-in of the tournament path's live check


TEST_STAND_IN = Project(TEST_PROJECT, TEST_SLUG, "Bot testing area", test=True)


def project_setting(value: str | None) -> int | None:
    """A TOURNAMENT_PROJECT / CUP_PROJECT value: empty -> None, digits -> int, anything else refused."""
    text = (value or "").strip()
    if not text:
        return None
    if not text.isdigit():
        raise ProjectRefused("a project setting must be a project id (digits only)")
    return int(text)


def _check(meta: Mapping[str, Any] | None, configured: int, slug_re: re.Pattern, name_re: re.Pattern,
           kind: str) -> Project:
    meta = meta or {}
    project_id, slug, name = meta.get("id"), str(meta.get("slug") or ""), str(meta.get("name") or "")
    slug_m, name_m = slug_re.fullmatch(slug), name_re.fullmatch(name)
    if (
        not isinstance(project_id, int)
        or isinstance(project_id, bool)
        or project_id != configured
        or project_id in NEVER
        or meta.get("type") != "tournament"
        or slug_m is None
        or name_m is None
        or slug_m.group(1) != name_m.group(1).lower()
        or slug_m.group(2) != name_m.group(2)
    ):
        raise ProjectRefused(
            f"Refusing project {configured}: it does not check out as a {kind} (id {project_id!r}, "
            f"type {meta.get('type')!r}, slug and name patterns)"
        )
    return Project(project_id, slug, name)


def check_tournament_project(meta: Mapping[str, Any] | None, configured: int) -> Project:
    """The FutureEval seasonal bot tournament `configured` names, from GET /projects/tournaments/<id>/; else refused."""
    return _check(meta, configured, SEASON_SLUG, SEASON_NAME, "FutureEval seasonal bot tournament")


def check_cup_project(meta: Mapping[str, Any] | None, configured: int) -> Project:
    """The Metaculus Cup season `configured` names; else refused."""
    return _check(meta, configured, CUP_SLUG, CUP_NAME, "Metaculus Cup season")


def is_season_project(project: Mapping[str, Any] | None) -> bool:
    """A FutureEval seasonal tournament by its slug (for counting and reviews, never for unlocking)."""
    return bool(SEASON_SLUG.fullmatch(str((project or {}).get("slug") or "")))


def is_cup_project(project: Mapping[str, Any] | None) -> bool:
    return bool(CUP_SLUG.fullmatch(str((project or {}).get("slug") or "")))


# ---------------------------------------------------------------- settings


def enabled(env: Mapping[str, str]) -> bool:
    """The tournament is on only while TOURNAMENT_ENABLED is exactly "true" (the repository variable)."""
    return (env.get("TOURNAMENT_ENABLED") or "").strip() == "true"


def minibench_enabled(env: Mapping[str, str]) -> bool:
    """MiniBench in the combined check: on unless MINIBENCH_ENABLED is set to something other than "true"."""
    value = env.get("MINIBENCH_ENABLED")
    return value is None or value.strip() == "true"


# The Cup's questions a day while the tournament is on (a setting: repository variable
# CUP_QUESTIONS_WITH_TOURNAMENT); off, the Cup keeps MAX_QUESTIONS_PER_RUN (3).
CUP_QUESTIONS_WITH_TOURNAMENT = 1


def cup_questions_per_run(env: Mapping[str, str], default: int) -> int:
    if not enabled(env):
        return default
    text = (env.get("CUP_QUESTIONS_WITH_TOURNAMENT") or "").strip()
    wanted = int(text) if text.isdigit() else CUP_QUESTIONS_WITH_TOURNAMENT
    return max(0, min(default, wanted))


# ---------------------------------------------------------------- shares while the tournament is on

# The Cup's reserve per provider day at one question a day (its caps in providers.QUOTAS are for three:
# openrouter 35, Gemini 3.6 Flash 5, critic 6, Flash-Lite 80, its fallback 40, Groq 12, Azure 12).
CUP_DAY_CAPS_WITH_TOURNAMENT: dict[str, int] = {
    "openrouter": 15,
    "gemini-3.6-flash": 2,
    "gemini-3.8-flash": 2,
    "gemini-3.5-flash-lite": 30,
    "gemini-3.1-flash-lite": 15,
    "groq-qwen3.8-27b": 4,
    "azure-gpt-5-mini": 4,
}
CUP_EXA_PER_DAY_WITH_TOURNAMENT = 4  # one question x 4 (12 for three)
CUP_TAVILY_PER_DAY_WITH_TOURNAMENT = 3  # one question x 3 (was 9)


@dataclass(frozen=True)
class Shares:
    """What the MiniBench workflow's runs may use per quota day (requests), Groq tokens a UTC day, Azure
    dollars a UTC day and a month, and Exa / Tavily searches a month."""

    requests: Mapping[str, int]
    groq_tokens: int
    azure_usd_day: float
    exa_month: int
    tavily_month: int
    azure_usd_month: float


# The tournament and MiniBench together: MiniBench's own shares (minibench.SHARES and the constants next
# to it, unchanged) plus what the Cup frees at one question a day. Azure's limits are the student credit's
# (step 36): the same with and without the tournament.
SHARED = Shares(
    requests={
        "gemini-3.6-flash": 10 + (5 - 2),
        "gemini-3.8-flash": 9 + (6 - 2),
        "gemini-3.5-flash-lite": 325 + (80 - 30),
        "gemini-3.1-flash-lite": 390 + (40 - 15),
        "openrouter": 12 + (35 - 15),
        "groq-qwen3.8-27b": 60,  # a backstop; the tokens bind
        "azure-gpt-5-mini": 400,
    },
    groq_tokens=102_500 + (12 - 4) * 7_500,
    azure_usd_day=2.00,
    exa_month=2_060 + (12 - CUP_EXA_PER_DAY_WITH_TOURNAMENT) * 31,
    tavily_month=450 + (9 - CUP_TAVILY_PER_DAY_WITH_TOURNAMENT) * 31,
    azure_usd_month=12.00,
)

# What MiniBench leaves for each tournament question still expected (first claim): one draft from each
# of the three free providers, the critic, the Flash-Lite utility calls, Groq at an expected 5,000 tokens, Azure
# for three drafts, the critic and a revision (step 36), four Exa (step 38) and three Tavily searches.
RESERVE_PER_QUESTION: dict[str, int] = {
    "gemini-3.6-flash": 1,
    "gemini-3.8-flash": 1,
    "gemini-3.5-flash-lite": 6,
    "gemini-3.1-flash-lite": 0,
    "openrouter": 1,
    "groq-qwen3.8-27b": 1,
    "azure-gpt-5-mini": 5,
}
RESERVE_GROQ_TOKENS = 5_000
RESERVE_AZURE_USD = 0.030
RESERVE_EXA = 4
RESERVE_TAVILY = 3
# Tournament questions expected per day: for a quota day, 6 (more on only 2 of 83 measured days); for the
# month (searches, AskNews, Actions minutes), 4 (the busiest measured week was 30, i.e. 4.3 a day; the
# busiest month 103, 3.4 a day).
QUESTIONS_PER_DAY_RESERVE = 6.0
QUESTIONS_PER_DAY_MONTH = 4.0
# Billed Actions minutes a tournament question takes when a run starts for it alone (setup ~2, the
# question 4-7, rounded up per job). Used until enough questions are measured (step 34).
MINUTES_PER_QUESTION = 8
# Step 34: with at least MINUTES_MIN_SAMPLES measured tournament questions, their average plus the setup, never
# under the floor (the quickest question measured, 2.6 minutes, was a job of about 4 billed minutes).
MINUTES_SETUP = 2
MINUTES_MIN_SAMPLES = 5
MINUTES_FLOOR = 5

PACIFIC = ZoneInfo("America/Los_Angeles")
UTC = ZoneInfo("UTC")
QUOTA_ZONES: dict[str, ZoneInfo] = {
    "gemini-3.6-flash": PACIFIC,
    "gemini-3.8-flash": PACIFIC,
    "gemini-3.5-flash-lite": PACIFIC,
    "gemini-3.1-flash-lite": PACIFIC,
    "openrouter": UTC,
    "groq-qwen3.8-27b": UTC,
    "azure-gpt-5-mini": UTC,
}


def _day_end(now: datetime, zone: ZoneInfo) -> datetime:
    local = now.astimezone(zone)
    return datetime.combine(local.date() + timedelta(days=1), dtime(0, 0), tzinfo=zone).astimezone(timezone.utc)


def month_end(now: datetime) -> datetime:
    first = now.astimezone(timezone.utc).replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    return (first + timedelta(days=32)).replace(day=1)


def expected_in_day(now: datetime, zone: ZoneInfo, todo: int) -> float:
    """Tournament questions to forecast before the quota day in `zone` ends: those open now plus the rate."""
    hours = (_day_end(now, zone) - now).total_seconds() / 3600
    return todo + QUESTIONS_PER_DAY_RESERVE * hours / 24


def expected_in_month(now: datetime, todo: int) -> float:
    days = (month_end(now) - now).total_seconds() / 86400
    return todo + QUESTIONS_PER_DAY_MONTH * days


@dataclass(frozen=True)
class Reserve:
    requests: Mapping[str, int] = field(default_factory=dict)
    groq_tokens: int = 0
    azure_usd: float = 0.0
    exa: int = 0
    tavily: int = 0
    azure_usd_month: float = 0.0


NO_RESERVE = Reserve()


def share_reserve(now: datetime, todo: int) -> Reserve:
    """What a MiniBench question must leave for the tournament questions still expected (`todo` open now)."""
    utc_day = expected_in_day(now, UTC, todo)
    month = expected_in_month(now, todo)
    return Reserve(
        requests={q: math.ceil(n * expected_in_day(now, QUOTA_ZONES[q], todo)) for q, n in RESERVE_PER_QUESTION.items()},
        groq_tokens=math.ceil(RESERVE_GROQ_TOKENS * utc_day),
        azure_usd=round(RESERVE_AZURE_USD * utc_day, 4),
        exa=math.ceil(RESERVE_EXA * month),
        tavily=math.ceil(RESERVE_TAVILY * month),
        azure_usd_month=round(RESERVE_AZURE_USD * month, 4),
    )


def minutes_per_question(measured: Sequence[float]) -> float:
    """Billed minutes a tournament question takes: the measured average plus the setup, or the fixed 8 until measured."""
    if len(measured) < MINUTES_MIN_SAMPLES:
        return MINUTES_PER_QUESTION
    return max(MINUTES_FLOOR, round(statistics.fmean(measured) + MINUTES_SETUP, 1))


def minutes_reserve(now: datetime, todo: int, per_question: float = MINUTES_PER_QUESTION) -> int:
    """Actions minutes kept for the tournament questions expected this month: MiniBench forecasts only beyond them."""
    return math.ceil(per_question * expected_in_month(now, todo))
