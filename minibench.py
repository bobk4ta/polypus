"""
Step 26: MiniBench (the $1k bot tournament of back-to-back two-week rounds; the slug
"minibench" is always the active round). Standard library only, so the cheap check
(minibench_check.py) runs on the runner's own python3 before uv or any dependency is
installed; main.py's MiniBench path uses the same functions.

FutureEval human-in-the-loop rules this module helps enforce:
- Nothing from an open or upcoming MiniBench question may be read, printed or logged
  except counts, post ids, timings and error types. SafeLog refuses any other value.
- One forecast per question: selection only takes open questions without this bot's
  forecast (`has_my_forecast`); there are no updates on MiniBench.

Numbers measured on 2026-12-01 (metadata of the closed rounds minibench-2026-09-21 ...
-11-16 and the closed part of the active round): 60 questions a round, all single
questions (binary, numeric, discrete, multiple choice), every one open exactly 3 hours,
rounds start on a Monday around 00:00 UTC, about two thirds of the questions open on the
first day and all within 7 days, up to 15 open at once.
"""
from __future__ import annotations

import json
import math
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, time as dtime, timedelta, timezone
from typing import Any, Callable, Iterable, Mapping
from zoneinfo import ZoneInfo

SOFIA = ZoneInfo("Europe/Sofia")
PACIFIC = ZoneInfo("America/Los_Angeles")

# Step 33: "minibench" is the scheduled check (MiniBench and, when enabled, the seasonal tournament);
# "bot-testing-area" and "tournament-test" are the live checks of the MiniBench and tournament paths.
TARGETS = ("minibench", "bot-testing-area", "tournament-test")
SOURCES = ("minibench", "tournament")

# ---------------------------------------------------------------- the Cup comes first

# The daily Cup run starts at 09:07 Sofia time (cron-job.org). No MiniBench run starts in
# this window, and a run already going takes no new question in it.
CUP_BLOCK_START = dtime(8, 50)
CUP_BLOCK_END = dtime(9, 40)
CUP_WORKFLOW = "run_bot_on_metaculus_cup.yaml"
# Step 34: the repository the Cup (and the test and review workflows) runs in, and nowhere else.
CUP_HOME = "owner/private-repository"
FINISHED_RUN_STATUSES = ("completed",)


def in_cup_block(now: datetime) -> bool:
    local = now.astimezone(SOFIA).time()
    return CUP_BLOCK_START <= local < CUP_BLOCK_END


def cup_run_active(runs: Iterable[Mapping[str, Any]]) -> bool:
    """Any Cup run in this list (the workflow's most recent runs) queued, waiting or in progress."""
    return any(run.get("status") not in FINISHED_RUN_STATUSES for run in runs)


# ---------------------------------------------------------------- Actions minutes

# Private repo on GitHub Free: 2,000 minutes a month, each job billed in whole minutes, no
# payment method (running out would stop the Cup too). The owner's ceiling is 1,600.
# Step 34: a public repository's standard runners are free, so the check skips this guard there.
MONTH_MINUTES_LIMIT = 1600
# Per day still to come in the month (today included): the Cup's daily run (6.6 min on
# average since 2026-11-17, 14 at most; November: 61 runs, about 205 billed minutes) plus the
# late GitHub backup (a 1-minute no-op). The reserve is a monthly sum, so the average counts.
CUP_RESERVE_PER_DAY = 10
# Test Bot runs and checks by hand in a month.
OTHER_RESERVE = 30
# A MiniBench run stops taking questions after this many minutes (the next check goes on).
MAX_RUN_MINUTES = 45
# The questions the per-run search caps are made for (a question takes about 3 minutes).
QUESTIONS_PER_RUN = 15
# A question is not started unless this much run time is left; also the shortest time to
# its close for it to be started.
QUESTION_MINUTES = 10
QUESTION_MIN_TIME_TO_CLOSE = timedelta(minutes=12)


def _parse_time(value: Any) -> datetime | None:
    """ISO strings (question times) or Unix seconds (my_forecasts' start_time, as the API sends it)."""
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return datetime.fromtimestamp(float(value), tz=timezone.utc)
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None


def billed_minutes(run: Mapping[str, Any], now: datetime) -> int:
    """A run's minutes as billed (whole minutes, rounded up); skipped runs use no runner."""
    if run.get("conclusion") == "skipped":
        return 0
    start = _parse_time(run.get("run_started_at") or run.get("created_at"))
    if start is None:
        return 0
    end = now if run.get("status") != "completed" else (_parse_time(run.get("updated_at")) or now)
    return max(1, math.ceil((end - start).total_seconds() / 60))


def check_ticks(start: datetime, end: datetime) -> int:
    """
    Checks the cron-job.org schedule fires in [start, end): Sofia time, minute 45, every
    hour on Monday and Tuesday, every even hour (00:45, 02:45, ...) Wednesday to Sunday.
    """
    count = 0
    tick = start.astimezone(SOFIA).replace(minute=45, second=0, microsecond=0)
    if tick < start:
        tick += timedelta(hours=1)
    while tick < end:
        local = tick.astimezone(SOFIA)
        if local.weekday() in (0, 1) or local.hour % 2 == 0:
            count += 1
        tick = (tick.astimezone(timezone.utc) + timedelta(hours=1)).astimezone(SOFIA).replace(minute=45)
    return count


def month_end(now: datetime) -> datetime:
    first = now.astimezone(timezone.utc).replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    return (first + timedelta(days=32)).replace(day=1)


def forecasting_minutes_left(used_this_month: int, now: datetime) -> int:
    """
    Minutes MiniBench may still spend on forecasting this month: the ceiling, less what
    every workflow of the repository has used, the Cup's reserve for each day left, the
    other reserve and one minute for every check still to come.
    """
    end = month_end(now)
    days_left = (end.date() - now.astimezone(timezone.utc).date()).days
    reserve = CUP_RESERVE_PER_DAY * days_left + OTHER_RESERVE + check_ticks(now, end)
    return MONTH_MINUTES_LIMIT - used_this_month - reserve


# ---------------------------------------------------------------- quotas

# MiniBench's share of each free quota per provider day: what is left after the Cup's own
# per-day cap (providers.QUOTAS, unchanged), a reserve for the owner's other local use
# of the same keys, and a margin (a second Cup run on one Pacific day, or a
# lost ledger). Tests check these sums against providers.QUOTAS.
SHARES: dict[str, int] = {
    "gemini-3.6-flash": 10,  # 20 - Cup 5 - reserve 1 - margin 4
    "gemini-3.8-flash": 9,  # 20 - Cup 6 - reserve 1 - margin 4
    # Step 38: the local pass is over, so 50 are kept for it instead of 200; a question takes 6 calls instead of 4.
    "gemini-3.5-flash-lite": 325,  # 500 - Cup 80 - reserve 50 - margin 45
    "gemini-3.1-flash-lite": 390,  # 500 - Cup 40 - reserve 50 - margin 20
    "openrouter": 12,  # 50 (whole account) - Cup 35 - margin 3 (failed requests count)
    # Step 29: Groq's share is in tokens (GROQ_TOKENS_PER_DAY); this request count is only a backstop.
    "groq-qwen3.8-27b": 60,
    # Step 36: 60 -> 400. On 2026-12-28 the 60 bound with a third of the day's dollars left, and the last
    # questions got no gpt-5-mini draft. A question takes 3 drafts, sometimes the critic and a revision.
    "azure-gpt-5-mini": 400,
}
# Groq qwen3.8-27b, free: 30 requests and 8,000 tokens a minute, 1,000 requests and 200,000 tokens
# a day (console.groq.com/docs/rate-limits, read 2026-12-06): the tokens a day bind long before the
# 1,000 requests. Step 30: 200,000 - Cup 12 x 7,500 (its day cap at the worst case) - margin 7,500
# = 102,500 (step 29's 60,000 also left 42,500 tokens for the owner's other local use of the same
# key; that use is over and its allowance is 0 now). Counted from the tokens Groq reports; a call
# is sent only if its worst case (estimated prompt + 3,200 output tokens) still fits. Pacing stays one
# request a minute (8,000 tokens a minute, a request up to 7,500).
GROQ_TOKENS_PER_DAY = 102_500
GROQ_TOKENS_PER_DRAFT_WORST = 7_500
# What a draft is taken to use when the room in the tokens is counted (measured: 3,367 on 2026-12-06;
# the simulation of step 29 used 5,000). Tokens are settled to the actual use after each call.
GROQ_TOKENS_PER_DRAFT_EXPECTED = 5_000
# The day each quota resets in: Gemini at midnight Pacific (10:00 Sofia most of the year, so
# a MiniBench run from then until the next morning shares a quota day with the 09:07 Cup
# run), OpenRouter at 00:00 UTC (its API's "current UTC day"), Groq replenishes continuously
# (counted per UTC day here), Azure is our own cap per UTC day.
QUOTA_ZONES: dict[str, ZoneInfo] = {
    "gemini-3.6-flash": PACIFIC,
    "gemini-3.8-flash": PACIFIC,
    "gemini-3.5-flash-lite": PACIFIC,
    "gemini-3.1-flash-lite": PACIFIC,
    "openrouter": ZoneInfo("UTC"),
    "groq-qwen3.8-27b": ZoneInfo("UTC"),
    "azure-gpt-5-mini": ZoneInfo("UTC"),
}
# Step 36: the student credit has about $90 left until November 2027 and was barely used ($0.15 a run and $0.50 a
# day before). The month is a hard stop kept in the ledger.
AZURE_USD_PER_RUN = 0.75
AZURE_USD_PER_DAY = 2.00
AZURE_USD_PER_MONTH = 12.00
# What this month is taken to have used on top of its forecasts when the ledger is lost (failed questions, live
# checks): a lost ledger never reads as zero. Written into the new ledger, so it counts until the month ends.
AZURE_USD_LOST_LEDGER = 1.00
# Exa: $10 a month = 2,500 lite searches. Step 29: the local pass is over (its allowance is 0 until
# a new pass is decided), so MiniBench gets a monthly share: 2,500 - Cup 31 x 12 - 68 (Test Bot runs,
# margin) = 2,060 (step 38: 4 searches a question). Monthly rather than daily, because a round's first day has about
# 40 questions.
EXA_SEARCHES_PER_MONTH = 2_060
# Tavily: 1,000 credits a month (reset on the 1st): Cup 9 x 31 + reserve 8 x 31 = 527, and
# about 20 for Test Bot runs; MiniBench gets 450.
TAVILY_SEARCHES_PER_MONTH = 450

# Stateless counting: what one posted MiniBench forecast is taken to have used. A forecast
# does not say which models answered, so this counts every draft model as used once (an
# overcount when a model was off, which only makes the share run out sooner); the ledger
# (carried between runs in the Actions cache) counts retries, revisions and failed questions,
# and the larger of the two is used.
PER_FORECAST: dict[str, int] = {
    "gemini-3.6-flash": 1,
    "gemini-3.8-flash": 1,
    "gemini-3.5-flash-lite": 6,
    "gemini-3.1-flash-lite": 0,
    "openrouter": 3,
    "groq-qwen3.8-27b": 1,
    "azure-gpt-5-mini": 6,  # step 36: 3 drafts, the critic, a revision, a retry
}
AZURE_USD_PER_FORECAST = 0.06  # step 36: above the live check of 2027-01-01 ($0.053 for five requests)
EXA_PER_FORECAST = 4
TAVILY_PER_FORECAST = 3
GROQ_TOKENS_PER_FORECAST = GROQ_TOKENS_PER_DRAFT_WORST

# ---------------------------------------------------------------- drafts per question (steps 29 and 36)

# Answered drafts a question aims at. Step 36: always 4 on MiniBench (it was 2 while the free shares were tight) and
# 6 on the seasonal tournament. The free providers ("partners") stay rationed by their shares: one partner draft a
# question while they are tight, one of each partner when they cover every question left in their day
# (`partner_drafts`). gpt-5-mini, paid from the student credit, fills up to the target with separate requests.
DRAFT_TARGET = 4
TOURNAMENT_DRAFT_TARGET = 6
REPEAT_QUOTA = "azure-gpt-5-mini"  # the one model that may draft a question several times
REPEAT_DRAFTS = 3  # at most this many answered drafts of it per question
REPEAT_ASKS = 4  # and at most this many requests for one (a failed one may be asked again once)
# Step 31: a failed draft is not replaced this close to the question's close once another draft answered
# (the critic, the post and the comment still have to fit).
REPLACE_MARGIN = timedelta(minutes=6)
# What one draft is taken to cost when the room in a share is counted.
AZURE_USD_PER_DRAFT = 0.006  # measured: 3 Cup drafts $0.0168 (2026-12-06)
# One Azure request at its limits (40,000 tokens in, 14,000 out): the registry sends none that might not fit.
AZURE_USD_PER_CALL_WORST = 0.038
# The Azure critic (the fallback when Gemini 3.8 Flash's share is used) runs only if this much of Azure's day and
# month, and the requests for it, stay free for drafts after its worst case: drafts come first. Step 36: $0.10 ->
# $0.40, the same fifth of the day as before (about 66 drafts, 22 questions).
AZURE_DRAFT_RESERVE_USD = 0.40


def plan_drafts(candidates: Iterable[tuple[str, str, str]], room: Mapping[str, float],
                target: int = DRAFT_TARGET, day_room: Mapping[str, float] | None = None,
                full: Mapping[str, float] | None = None, tried: Iterable[str] = (), one_each: bool = False) -> list[str]:
    """
    The draft models for one question: `candidates` are (model, provider, quota) of the models
    that can be called now, in the bot's order; `room` is how many more drafts each quota's share
    allows today. At most `target`, one per provider first, most room first; then more models of
    a provider while their quota has room. Ties keep the bot's order.

    Step 31: with `day_room` (drafts left today per quota) and `full` (each whole share in drafts), the model
    with the largest part of its share left comes first, so the partners rotate and each small share is used.
    `tried` are providers already asked for this question (a replacement for a failed draft): the others come
    first. Step 36: only the partners are planned here (`plan_question`, `plan_replacements`); `one_each` True
    never takes a second model of a provider, nor any of a tried one.
    """
    left = {quota: float(value) for quota, value in room.items()}
    pool = [(i, model, provider, quota) for i, (model, provider, quota) in enumerate(candidates)]
    chosen: list[tuple[int, str]] = []
    providers_used: set[str] = set(tried)

    def rank(quota: str) -> tuple[float, float]:
        if day_room is None or full is None:
            return (left.get(quota, 0.0), 0.0)
        today = day_room.get(quota, 0.0)
        return (today / max(full.get(quota, 0.0), 1.0), today)

    for one_per_provider in (True,) if one_each else (True, False):
        while len(chosen) < target:
            options = [
                (rank(quota), -i, model, provider, quota) for i, model, provider, quota in pool
                if left.get(quota, 0.0) >= 1 and model not in {m for _, m in chosen}
                and (not one_per_provider or provider not in providers_used)
            ]
            if not options:
                break
            _, neg_i, model, provider, quota = max(options)
            chosen.append((-neg_i, model))
            providers_used.add(provider)
            left[quota] -= 1
    return [model for _, model in sorted(chosen)]


# ---------------------------------------------------------------- how many questions are still to come (step 30)

# Measured on the five closed rounds (ids and times only): every round has 60
# questions, each open for 3 h. Share of a round's questions opened by 0, 6, 12, ... hours after its
# first opening (mean of the five rounds; the first opening was Monday 00:04-00:45 UTC in all five).
ROUND_QUESTIONS = 60
ROUND_OPEN_PROFILE_STEP_HOURS = 6
ROUND_OPEN_PROFILE: tuple[float, ...] = (
    0.017, 0.220, 0.410, 0.593, 0.713, 0.793, 0.850, 0.913, 0.940, 0.953, 0.963, 0.970, 0.987, 1.0,
)  # 0 h ... 72 h, then 78 h (the last straggler of a round came 184 h after the first opening)


def round_opened_fraction(hours: float) -> float:
    """Share of a round's questions opened `hours` after the first one (linear between the 6-hour points)."""
    if hours <= 0:
        return ROUND_OPEN_PROFILE[0]
    position = hours / ROUND_OPEN_PROFILE_STEP_HOURS
    index = int(position)
    if index >= len(ROUND_OPEN_PROFILE) - 1:
        return 1.0
    low, high = ROUND_OPEN_PROFILE[index], ROUND_OPEN_PROFILE[index + 1]
    return low + (high - low) * (position - index)


def quota_day_end(now: datetime, zone: ZoneInfo) -> datetime:
    """The next midnight in the quota's own time zone (UTC for OpenRouter, Groq and Azure; Pacific for Gemini)."""
    local = now.astimezone(zone)
    tomorrow = datetime.combine(local.date() + timedelta(days=1), dtime(0, 0), tzinfo=zone)
    return tomorrow.astimezone(timezone.utc)


def expected_openings(now: datetime, end: datetime, first_open: datetime | None, opened: int,
                      total: int | None = None) -> float:
    """
    Questions of the round expected to open between `now` and `end`: what the round has opened by `end`
    by the measured profile (total x share), less what it has opened so far; at most what is left of
    the round's `total`. With no first opening known (the round could not be read), every question
    of the round not yet seen is expected: the pessimistic answer, which gives fewer drafts.
    """
    total = ROUND_QUESTIONS if total is None else total
    left = max(0, total - opened)
    if first_open is None:
        return float(left)
    by_end = total * round_opened_fraction((end - first_open).total_seconds() / 3600)
    return float(min(left, max(0.0, by_end - opened)))


@dataclass(frozen=True)
class Outlook:
    """
    What the run knows about the questions still to forecast, set before each question: `todo` open
    questions without a forecast (the one about to start included), `opened` questions the round has
    opened so far, the time of its first opening and whether more of the round's questions are to come.
    Step 36: the seasonal tournament has no rounds; `per_day` is the rate its questions are expected at.
    """

    todo: int
    now: datetime
    opened: int = 0
    first_open: datetime | None = None
    expects_more: bool = True
    per_day: float = 0.0

    def remaining(self, zone: ZoneInfo) -> float:
        """Questions still to forecast before the quota day in `zone` ends."""
        if not self.expects_more:
            hours = (quota_day_end(self.now, zone) - self.now).total_seconds() / 3600
            return self.todo + self.per_day * hours / 24
        return self.todo + expected_openings(self.now, quota_day_end(self.now, zone), self.first_open, self.opened)


Candidate = tuple[str, str, str]  # (model, provider, quota), as for plan_drafts


def draft_copy(model: str, number: int) -> str:
    """The name of a model's n-th draft of one question: "azure/gpt-5-mini", "azure/gpt-5-mini#2", ..."""
    return model if number == 1 else f"{model}#{number}"


def drafted_by(name: str) -> str:
    """The model behind a draft's name (draft_copy)."""
    return name.split("#", 1)[0]


def partner_drafts(partners: Iterable[Candidate], day_room: Mapping[str, float], remaining: Mapping[str, float],
                   one_each: bool = True) -> int:
    """
    How many partner drafts every question still to forecast today can have: for each quota what is left of its
    share today (in drafts) over the questions left in its day, at most one draft a question (`one_each`) or one per
    model; the sum, rounded down. `remaining` counts the question about to start.
    """
    models: dict[str, int] = {}
    for _, _, quota in partners:
        models[quota] = 1 if one_each else models.get(quota, 0) + 1
    return int(sum(min(n, day_room.get(q, 0.0) / max(1.0, remaining.get(q, 1.0))) for q, n in models.items()) + 1e-9)


def _split(candidates: Iterable[Candidate]) -> tuple[list[Candidate], str | None]:
    candidates = list(candidates)
    own = next((model for model, _, quota in candidates if quota == REPEAT_QUOTA), None)
    return [c for c in candidates if c[2] != REPEAT_QUOTA], own


def plan_question(candidates: Iterable[Candidate], room: Mapping[str, float], target: int, day_room: Mapping[str, float],
                  remaining: Mapping[str, float], full: Mapping[str, float]) -> list[str]:
    """
    Step 36: the first drafts of a question, in the bot's order (draft names, see draft_copy). One partner draft while
    the partners' shares are tight, up to one of each when they cover every question left in their day; gpt-5-mini
    fills up to `target`, at most REPEAT_DRAFTS. When it can't (its limits), the partners give more, second models
    included, as far as their shares cover that for every question left.
    """
    candidates = list(candidates)
    partners, own = _split(candidates)
    own_left = min(REPEAT_DRAFTS, int(room.get(REPEAT_QUOTA, 0.0))) if own is not None else 0
    wanted = min(partner_drafts(partners, day_room, remaining), target - min(own_left, 1))
    one_each = wanted + own_left >= target
    if not one_each:
        wanted = min(partner_drafts(partners, day_room, remaining, one_each=False), target - own_left)
    chosen = plan_drafts(partners, room, target=max(1, wanted), day_room=day_room, full=full, one_each=one_each)
    copies = [draft_copy(own, n) for n in range(1, min(own_left, target - len(chosen)) + 1)] if own is not None else []
    order = [model for model, _, _ in candidates]
    return sorted(chosen + copies, key=lambda name: order.index(drafted_by(name)))


def plan_replacements(candidates: Iterable[Candidate], room: Mapping[str, float], need: int, asked: Iterable[str],
                      answered: Iterable[str], tried: Iterable[str], day_room: Mapping[str, float],
                      full: Mapping[str, float]) -> list[str]:
    """
    Steps 31 and 36: up to `need` more drafts after failures. First partners with share left that were not asked
    for this question (`tried`: the providers that were), then gpt-5-mini within REPEAT_DRAFTS, then another model
    of a partner already asked. `asked` and `answered` are draft names.
    """
    asked, tried = list(asked), set(tried)
    partners, own = _split(candidates)
    partners = [c for c in partners if c[0] not in asked]
    chosen = plan_drafts(partners, room, target=need, day_room=day_room, full=full, tried=tried, one_each=True)
    if own is not None:
        mine = sum(drafted_by(name) == own for name in asked)
        done = sum(drafted_by(name) == own for name in answered)
        more = min(need - len(chosen), REPEAT_DRAFTS - done, REPEAT_ASKS - mine, int(room.get(REPEAT_QUOTA, 0.0)))
        chosen += [draft_copy(own, mine + n) for n in range(1, more + 1)]
    if len(chosen) < need:
        left = dict(room)
        for model, _, quota in partners:
            if model in chosen:
                left[quota] = left.get(quota, 0.0) - 1
        chosen += plan_drafts([c for c in partners if c[0] not in chosen], left, target=need - len(chosen),
                              day_room=day_room, full=full, tried=tried)
    return chosen


def is_minibench_project(project: Mapping[str, Any] | None) -> bool:
    """A MiniBench round: the active one ("minibench") or a past one ("minibench-YYYY-MM-DD")."""
    slug = str((project or {}).get("slug") or "")
    return slug == "minibench" or bool(re.fullmatch(r"minibench-\d{4}-\d{2}-\d{2}", slug))


def _questions(post: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    if post.get("question"):
        return [post["question"]]
    group = post.get("group_of_questions") or {}
    return list(group.get("questions") or [])


def forecast_entries(question: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    mine = question.get("my_forecasts") or {}
    history = mine.get("history") or []
    if history:
        return list(history)
    return [mine["latest"]] if mine.get("latest") else []


def has_my_forecast(question: Mapping[str, Any]) -> bool:
    return bool(forecast_entries(question))


def forecast_state_known(question: Mapping[str, Any]) -> bool:
    """
    Whether the listing told us this bot's forecasts on the question at all. The posts
    listing fills `my_forecasts` only with `with_cp=true`; without it the field is null for
    every question, forecast or not (checked live 2026-12-01). Unknown counts as "may be
    forecast": such a question is never selected.
    """
    return isinstance(question.get("my_forecasts"), Mapping)


def my_minibench_forecast_times(posts: Iterable[Mapping[str, Any]]) -> list[datetime]:
    """When this bot forecast on MiniBench questions (any round), from a posts listing."""
    return [when for _, when in my_minibench_forecasts(posts)]


def my_minibench_forecasts(posts: Iterable[Mapping[str, Any]], also: Iterable[int] = ()) -> list[tuple[int, datetime]]:
    """
    (post id, time) of each of this bot's forecasts on MiniBench questions (any round) and, step 33, on the
    projects in `also` (the seasonal tournament while it is on: it shares MiniBench's quotas).
    """
    found = []
    extra = set(also)
    for post in posts:
        project = (post.get("projects") or {}).get("default_project")
        if not is_minibench_project(project) and (project or {}).get("id") not in extra:
            continue
        for question in _questions(post):
            for entry in forecast_entries(question):
                when = _parse_time(entry.get("start_time"))
                if when is not None:
                    found.append((int(post["id"]), when))
    return found


@dataclass
class Usage:
    """What MiniBench used so far in each provider day, counted from its forecasts."""

    requests: dict[str, int]
    azure_usd: float
    exa_today: int
    tavily_month: int
    forecasts_today_utc: int
    exa_month: int = 0
    groq_tokens: int = 0
    azure_usd_month: float = 0.0


def stateless_usage(times: Iterable[datetime], now: datetime) -> Usage:
    times = list(times)

    def same_day(when: datetime, zone: ZoneInfo) -> bool:
        return when.astimezone(zone).date() == now.astimezone(zone).date()

    requests = {
        quota: PER_FORECAST[quota] * sum(1 for t in times if same_day(t, zone))
        for quota, zone in QUOTA_ZONES.items()
    }
    utc_today = sum(1 for t in times if same_day(t, ZoneInfo("UTC")))
    month = now.astimezone(timezone.utc).strftime("%Y-%m")
    this_month = sum(1 for t in times if t.astimezone(timezone.utc).strftime("%Y-%m") == month)
    groq_zone = QUOTA_ZONES["groq-qwen3.8-27b"]
    return Usage(
        requests=requests,
        azure_usd=round(AZURE_USD_PER_FORECAST * utc_today, 6),
        exa_today=EXA_PER_FORECAST * utc_today,
        tavily_month=TAVILY_PER_FORECAST * this_month,
        forecasts_today_utc=utc_today,
        exa_month=EXA_PER_FORECAST * this_month,
        groq_tokens=GROQ_TOKENS_PER_FORECAST * sum(1 for t in times if same_day(t, groq_zone)),
        azure_usd_month=round(AZURE_USD_PER_FORECAST * this_month, 6),
    )


@dataclass
class Counted:
    """
    What MiniBench used, per counter, for the run's start: the ledger's actual counts for the
    forecasts it knows, plus the stateless overestimate for each forecast it does not know
    (a lost or older ledger). With no record of forecasts at all (no ledger, or one from before
    step 29), the larger of the ledger and the stateless count of every forecast (step 26's rule).
    """

    requests: dict[str, int]
    groq_tokens: int
    azure_usd: float
    exa_month: int
    tavily_month: int
    known: int
    unknown: int
    mode: str  # "ledger" or "stateless"
    azure_usd_month: float = 0.0


def count_usage(
    forecasts: Iterable[tuple[int, datetime]],
    now: datetime,
    known_posts: Iterable[int] | None,
    ledger_requests: Mapping[str, int],
    ledger_groq_tokens: int,
    ledger_azure_usd: float,
    ledger_exa_month: int,
    ledger_tavily_month: int,
    searches_known: bool = True,
    ledger_azure_usd_month: float = 0.0,
) -> Counted:
    """
    `known_posts` None: the ledger keeps no record of forecasts (fallback). See Counted. Step 36: Azure's month is
    counted the same way, and without such a record it also gets AZURE_USD_LOST_LEDGER, so it is never zero.
    """
    forecasts = list(forecasts)
    every = stateless_usage([when for _, when in forecasts], now)
    if known_posts is None:
        return Counted(
            requests={q: max(int(ledger_requests.get(q, 0)), every.requests[q]) for q in every.requests},
            groq_tokens=max(int(ledger_groq_tokens), every.groq_tokens),
            azure_usd=round(max(float(ledger_azure_usd), every.azure_usd), 6),
            exa_month=max(int(ledger_exa_month), every.exa_month),
            tavily_month=max(int(ledger_tavily_month), every.tavily_month),
            known=0, unknown=len(forecasts), mode="stateless",
            azure_usd_month=round(
                max(float(ledger_azure_usd_month), every.azure_usd_month) + AZURE_USD_LOST_LEDGER, 6),
        )
    known = set(known_posts)
    unknown = stateless_usage([when for post, when in forecasts if post not in known], now)
    searches_unknown = unknown if searches_known else every
    return Counted(
        requests={q: int(ledger_requests.get(q, 0)) + unknown.requests[q] for q in unknown.requests},
        groq_tokens=int(ledger_groq_tokens) + unknown.groq_tokens,
        azure_usd=round(float(ledger_azure_usd) + unknown.azure_usd, 6),
        exa_month=int(ledger_exa_month) + searches_unknown.exa_month,
        tavily_month=int(ledger_tavily_month) + searches_unknown.tavily_month,
        known=sum(1 for post, _ in forecasts if post in known),
        unknown=sum(1 for post, _ in forecasts if post not in known),
        mode="ledger",
        azure_usd_month=round(float(ledger_azure_usd_month) + unknown.azure_usd_month, 6),
    )


def usage_window_start(now: datetime) -> datetime:
    """Questions opened since then cover every forecast of this month and of every provider day now."""
    month_start = now.astimezone(timezone.utc).replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    return min(month_start, now - timedelta(hours=30))


# ---------------------------------------------------------------- selection


@dataclass(frozen=True)
class OpenQuestion:
    post_id: int
    question_id: int
    open_time: datetime | None
    close_time: datetime
    forecast: bool
    known: bool = True  # False: the listing did not say whether this bot forecast it (never selected)
    single: bool = True  # False: one question of a group post, which the bot cannot forecast (never selected)
    source: str = "minibench"  # step 33: "minibench" or "tournament" (the seasonal tournament)


def open_questions(posts: Iterable[Mapping[str, Any]], now: datetime, source: str = "minibench") -> list[OpenQuestion]:
    """Ids and times only (titles and texts are never read) of the open questions in a listing."""
    found = []
    for post in posts:
        for question in _questions(post):
            close = _parse_time(question.get("actual_close_time")) or _parse_time(question.get("scheduled_close_time"))
            opened = _parse_time(question.get("open_time"))
            if close is None or close <= now or (opened is not None and opened > now):
                continue
            found.append(
                OpenQuestion(
                    post_id=int(post["id"]),
                    question_id=int(question["id"]),
                    open_time=opened,
                    close_time=close,
                    forecast=has_my_forecast(question),
                    known=forecast_state_known(question),
                    single=bool(post.get("question")),
                    source=source,
                )
            )
    return found


def to_forecast(questions: Iterable[OpenQuestion], now: datetime, skip: Iterable[int] = ()) -> list[OpenQuestion]:
    """
    Open questions without this bot's forecast, closing soonest first (step 33: across MiniBench and the
    seasonal tournament; on equal closing times the tournament first); never one already forecast.
    """
    skipped = set(skip)
    # A post with a forecast on any of its questions is left out whole (MiniBench posts are single
    # questions; a group post is never half-forecast and then forecast again).
    forecast_posts = {q.post_id for q in questions if q.forecast or not q.known}
    chosen: dict[int, OpenQuestion] = {}
    for q in sorted(questions, key=lambda q: (q.close_time, q.source != "tournament", q.post_id)):
        if q.post_id in forecast_posts or q.post_id in skipped or q.post_id in chosen or not q.single:
            continue  # group posts: forecasting-tools fetches single-question posts only (step 29)
        if q.close_time - now >= QUESTION_MIN_TIME_TO_CLOSE:
            chosen[q.post_id] = q
    return list(chosen.values())


# ---------------------------------------------------------------- content-free log

_SAFE_STR = re.compile(r"[A-Za-z0-9_.:+\-]{1,64}")


class UnsafeLogValue(ValueError):
    """A value for the MiniBench log that is not a count, an id, a time or an error type."""


def _safe_value(value: Any) -> str:
    if isinstance(value, bool) or value is None:
        return str(value).lower()
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:.4f}".rstrip("0").rstrip(".")
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if isinstance(value, str):
        if not _SAFE_STR.fullmatch(value):
            raise UnsafeLogValue("a MiniBench log value must be one word: an id, a time or an error type")
        return value
    if isinstance(value, (list, tuple, set, frozenset)):
        items = sorted(value) if isinstance(value, (set, frozenset)) else list(value)
        return ",".join(_safe_value(item) for item in items) or "-"
    if isinstance(value, Mapping):
        return ",".join(f"{_safe_value(k)}:{_safe_value(v)}" for k, v in sorted(value.items())) or "-"
    raise UnsafeLogValue(f"a MiniBench log value of type {type(value).__name__} is not allowed")


def safe_line(event: str, **fields: Any) -> str:
    """`event key=value ...` from counts, ids, times and error types only; anything else raises."""
    parts = [_safe_value(event)] + [f"{_safe_value(key)}={_safe_value(value)}" for key, value in fields.items()]
    return " ".join(parts)


class SafeLog:
    """
    The MiniBench run's only output. In the workflow the run's stdout and stderr go to
    /dev/null and file descriptor 3 is the step's log; these lines are written there (or
    to MINIBENCH_SAFE_LOG, or kept in memory) and nowhere else.
    """

    def __init__(self, fd: int | None = None, path: str | None = None, clock: Callable[[], datetime] | None = None) -> None:
        self.lines: list[str] = []
        self._fd = fd
        self._path = path
        self._clock = clock or (lambda: datetime.now(timezone.utc))

    @classmethod
    def from_environment(cls) -> "SafeLog":
        fd = None
        try:
            os.fstat(3)
            fd = 3
        except OSError:
            pass
        return cls(fd=fd, path=os.getenv("MINIBENCH_SAFE_LOG") or None)

    def __call__(self, event: str, **fields: Any) -> str:
        line = f"{_safe_value(self._clock())} {safe_line(event, **fields)}"
        self.lines.append(line)
        data = (line + "\n").encode()
        if self._fd is not None:
            try:
                os.write(self._fd, data)
            except OSError:
                pass
        if self._path:
            with open(self._path, "ab") as f:
                f.write(data)
        return line


# ---------------------------------------------------------------- run summary


@dataclass
class RunStats:
    target: str = "minibench"
    open_questions: int = 0
    already_forecast: int = 0
    state_unknown: int = 0
    forecast_now: list[int] = field(default_factory=list)
    postponed: list[int] = field(default_factory=list)
    postponed_why: dict[str, int] = field(default_factory=dict)
    failed: dict[str, int] = field(default_factory=dict)
    failed_posts: list[int] = field(default_factory=list)
    drafts_per_forecast: dict[int, int] = field(default_factory=dict)
    drafts_by_provider: dict[str, int] = field(default_factory=dict)
    draft_targets: dict[int, int] = field(default_factory=dict)  # step 30: draft target -> forecasts
    by_source: dict[str, int] = field(default_factory=dict)  # step 33: forecasts per source
    tournament: str = "off"  # step 33: "off", "on" or "test"
    critic_used: int = 0
    comments_posted: int = 0
    comments_pending: list[int] = field(default_factory=list)
    pending_posted: int = 0
    too_late: int = 0
    azure_usd: float = 0.0
    tavily: int = 0
    exa: int = 0
    market_requests: int = 0
    data_requests: int = 0  # step 37
    measured: dict[str, int] = field(default_factory=dict)  # step 37: kind -> questions' block sections
    page_requests: int = 0  # step 38
    source_blocks: int = 0  # step 38: questions whose source page gave a block
    follow_ups: int = 0  # step 38: follow-up searches sent
    llm_calls: int = 0
    metaculus_requests: int = 0
    minutes: float = 0.0
    stopped: str = ""

    def fail(self, error_type: str, post_id: int | None = None) -> None:
        self.failed[error_type] = self.failed.get(error_type, 0) + 1
        if post_id is not None:
            self.failed_posts.append(post_id)

    def postpone(self, why: str, post_ids: Iterable[int]) -> None:
        ids = [p for p in post_ids if p not in self.postponed]
        self.postponed += ids
        self.postponed_why[why] = self.postponed_why.get(why, 0) + len(ids)

    def markdown(self) -> str:
        """The job summary: counts, post ids, timings and error types; no question content."""
        lines = [
            f"### MiniBench run ({_safe_value(self.target)})",
            f"- Questions open: {self.open_questions}; already forecast by this bot: {self.already_forecast}"
            + (f"; forecast state not given by the listing (left alone): {self.state_unknown}" if self.state_unknown else ""),
            f"- Forecast now: {len(self.forecast_now)} (posts {_safe_value(self.forecast_now)}); by source "
            f"{_safe_value(self.by_source)}; seasonal tournament {_safe_value(self.tournament)}",
            f"- Postponed: {len(self.postponed)} (posts {_safe_value(self.postponed)}; why {_safe_value(self.postponed_why)})",
            f"- Too close to their close to start: {self.too_late}",
            f"- Failed: {sum(self.failed.values())} by error type {_safe_value(self.failed)} (posts {_safe_value(self.failed_posts)})",
            f"- Drafts per forecast (drafts:forecasts): {_safe_value(self.drafts_per_forecast)}; critic used on {self.critic_used}",
            f"- Drafts by provider (all forecasts): {_safe_value(self.drafts_by_provider)}",
            f"- Draft target chosen (target:forecasts): {_safe_value(self.draft_targets)}",
            f"- Private comments posted: {self.comments_posted}; pending (forecast without comment yet): "
            f"{len(self.comments_pending)} (posts {_safe_value(self.comments_pending)}); pending ones posted now: {self.pending_posted}",
            f"- Azure: ${self.azure_usd:.4f}; searches: Tavily {self.tavily}, Exa {self.exa}, market APIs {self.market_requests}",
            f"- Measured data: {_safe_value(self.measured)}; requests {self.data_requests}",
            f"- Source page: {self.source_blocks} question(s); requests {self.page_requests}; follow-up searches {self.follow_ups}",
            f"- LLM calls: {self.llm_calls}; Metaculus requests: {self.metaculus_requests}; minutes: {self.minutes:.1f}",
            f"- Stopped: {_safe_value(self.stopped or 'nothing-left')}",
        ]
        return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- HTTP for the cheap check


class HttpFailure(Exception):
    def __init__(self, kind: str) -> None:
        super().__init__(kind)
        self.kind = kind


def http_json(url: str, headers: Mapping[str, str], timeout: float = 30.0) -> Any:
    """One GET; errors become an HttpFailure whose kind is only a status code or class name."""
    request = urllib.request.Request(url, headers=dict(headers), method="GET")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raise HttpFailure(f"HTTP{e.code}") from None
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise HttpFailure(e.__class__.__name__) from None
    except ValueError:
        raise HttpFailure("InvalidJSON") from None


class Metaculus:
    """GETs only, at least 3.5 s apart, stop on a 429, at most `max_requests` (the cheap check)."""

    def __init__(self, token: str, base: str = "https://www.metaculus.com/api", max_requests: int = 8,
                 get: Callable[[str, Mapping[str, str]], Any] = http_json, sleep: Callable[[float], None] = time.sleep) -> None:
        self._headers = {"Authorization": f"Token {token}", "Accept": "application/json",
                         "User-Agent": "polypus-metaculus-bot/minibench-check"}
        self.base = base.rstrip("/")
        self.max_requests = max_requests
        self.requests = 0
        self._last = 0.0
        self._get = get
        self._sleep = sleep

    def get(self, path: str, params: Mapping[str, Any] | None = None) -> Any:
        if self.requests >= self.max_requests:
            raise HttpFailure("RequestCap")
        wait = self._last + 3.5 - time.monotonic()
        if wait > 0 and self.requests:
            self._sleep(wait)
        self.requests += 1
        self._last = time.monotonic()
        query = urllib.parse.urlencode(params or {}, doseq=True)
        return self._get(f"{self.base}{path}{'?' + query if query else ''}", self._headers)

    def open_posts(self, target: str, pages: int = 3) -> list[Mapping[str, Any]]:
        posts: list[Mapping[str, Any]] = []
        for page in range(pages):
            # with_cp=true: without it the listing leaves my_forecasts null (this bot's own forecasts).
            data = self.get("/posts/", {"tournaments": target, "statuses": "open", "limit": 100, "offset": len(posts),
                                        "with_cp": "true"})
            results = data.get("results") or []
            posts += results
            if not results or not data.get("next"):
                break
        return posts


class GitHub:
    def __init__(self, token: str, repo: str, get: Callable[[str, Mapping[str, str]], Any] = http_json) -> None:
        self.repo = repo
        self._headers = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json",
                         "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "polypus-minibench-check"}
        self._get = get

    def is_public(self) -> bool:
        """Only an explicit `private: false` counts as public (step 34: no minutes guard there)."""
        return self._get(f"https://api.github.com/repos/{self.repo}", self._headers).get("private") is False

    def cup_runs(self) -> list[Mapping[str, Any]]:
        url = f"https://api.github.com/repos/{self.repo}/actions/workflows/{CUP_WORKFLOW}/runs?per_page=10"
        return list(self._get(url, self._headers).get("workflow_runs") or [])

    def month_runs(self, now: datetime, max_pages: int = 12) -> list[Mapping[str, Any]]:
        since = now.astimezone(timezone.utc).strftime("%Y-%m-01")
        runs: list[Mapping[str, Any]] = []
        for page in range(1, max_pages + 1):
            url = (f"https://api.github.com/repos/{self.repo}/actions/runs?per_page=100&page={page}"
                   f"&created=%3E%3D{since}")
            batch = list(self._get(url, self._headers).get("workflow_runs") or [])
            runs += batch
            if len(batch) < 100:
                break
        return runs


_REPO_NAME = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")


def cup_github(env: Mapping[str, str], get: Callable[[str, Mapping[str, str]], Any] = http_json) -> GitHub | None:
    """
    Step 34: the client the Cup guard reads the Cup's runs with. In the Cup's own repository: the run's
    GITHUB_TOKEN, as before. In any other: CUP_REPO with CUP_GUARD_TOKEN; without both (or with CUP_REPO naming
    the repository itself, whose Cup workflow never runs) an HttpFailure, so nothing is forecast.
    None outside GitHub Actions (no repository or no token of its own: local runs and tests).
    """
    token, repo = env.get("GITHUB_TOKEN") or "", env.get("GITHUB_REPOSITORY") or ""
    if not repo:
        return None
    if repo.lower() == CUP_HOME.lower():
        return GitHub(token, repo, get) if token else None
    cup_repo, cup_token = (env.get("CUP_REPO") or "").strip(), (env.get("CUP_GUARD_TOKEN") or "").strip()
    if not cup_token or not _REPO_NAME.fullmatch(cup_repo) or cup_repo.lower() == repo.lower():
        raise HttpFailure("not-configured")
    return GitHub(cup_token, cup_repo, get)


# ---------------------------------------------------------------- small state files (Actions cache)


def _atomic_write(path: str, data: Any) -> None:
    tmp = f"{path}.tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(data, f, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _load(path: str | None) -> dict[str, Any]:
    if not path or not os.path.exists(path):
        return {}
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


class SearchLedger:
    """MiniBench's Exa searches per UTC day and Tavily searches per month (counts only)."""

    def __init__(self, path: str | None) -> None:
        self.path = path
        data = _load(path)
        self.loaded = bool(data)
        self.exa: dict[str, int] = {k: int(v) for k, v in (data.get("exa") or {}).items()}
        self.tavily: dict[str, int] = {k: int(v) for k, v in (data.get("tavily") or {}).items()}
        # Step 29: Exa per month too (MiniBench's Exa share is monthly). A file from before has
        # only the last days; the forecasts it does not cover are counted the stateless way.
        self.exa_months: dict[str, int] = {k: int(v) for k, v in (data.get("exa_month") or {}).items()}

    @staticmethod
    def _day(now: datetime) -> str:
        return now.astimezone(timezone.utc).strftime("%Y-%m-%d")

    @staticmethod
    def _month(now: datetime) -> str:
        return now.astimezone(timezone.utc).strftime("%Y-%m")

    def exa_today(self, now: datetime) -> int:
        return self.exa.get(self._day(now), 0)

    def tavily_month(self, now: datetime) -> int:
        return self.tavily.get(self._month(now), 0)

    def exa_month(self, now: datetime) -> int:
        month = self._month(now)
        if month in self.exa_months:
            return self.exa_months[month]
        return sum(v for k, v in self.exa.items() if k.startswith(month))

    def add(self, now: datetime, exa: int, tavily: int) -> None:
        # The month's total is written every time, before the days it may come from are pruned.
        self.exa_months[self._month(now)] = self.exa_month(now) + exa
        if exa:
            self.exa[self._day(now)] = self.exa_today(now) + exa
        if tavily:
            self.tavily[self._month(now)] = self.tavily_month(now) + tavily
        keep = self._day(now - timedelta(days=3))
        self.exa = {k: v for k, v in self.exa.items() if k >= keep}
        old_month = self._month(now - timedelta(days=40))
        self.tavily = {k: v for k, v in self.tavily.items() if k >= old_month}
        self.exa_months = {k: v for k, v in self.exa_months.items() if k >= old_month}
        if self.path:
            _atomic_write(self.path, {"exa": self.exa, "tavily": self.tavily, "exa_month": self.exa_months})


class QuestionMinutes:
    """Step 34: the minutes of the last tournament questions (numbers only), for tournament.minutes_per_question."""

    KEEP = 40

    def __init__(self, path: str | None) -> None:
        self.path = path
        found = _load(path).get("minutes")
        self.minutes: list[float] = [
            float(m) for m in (found if isinstance(found, list) else [])
            if isinstance(m, (int, float)) and not isinstance(m, bool) and 0 <= m < 1_000
        ][-self.KEEP:]

    def add(self, minutes: float) -> None:
        self.minutes = [*self.minutes, round(minutes, 2)][-self.KEEP:]
        if self.path:
            _atomic_write(self.path, {"minutes": self.minutes})


class PendingComments:
    """
    A forecast whose private comment could not be posted after every retry keeps its
    comment here (Actions cache only; never printed or logged) until a later run posts it.
    """

    def __init__(self, path: str | None) -> None:
        self.path = path
        self.items: dict[str, dict[str, Any]] = {
            k: v for k, v in _load(path).items() if isinstance(v, dict) and isinstance(v.get("text"), str)
        }

    def add(self, post_id: int, question_id: int | None, text: str, now: datetime) -> None:
        self.items[str(post_id)] = {"question_id": question_id, "text": text, "since": now.isoformat()}
        self.save()

    def remove(self, post_id: int) -> None:
        self.items.pop(str(post_id), None)
        self.save()

    def save(self) -> None:
        if self.path:
            _atomic_write(self.path, self.items)
