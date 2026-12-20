"""
Step 33: AskNews for the bot-maker plan (key expected around 2027-01-01; no key is set yet). Standard
library only.

The plan (Metaculus's bot tournament resources page, read 2026-12-20): 1,000 calls a month, 4,000 calls
for the tournament season, 5M tokens; a latest-news search (last 48 h) costs 1 call, anything that
reaches the archive 5 (bot_helpers.asknews_request_cost). Returning bot makers renew each season.

So that it can never bill, every AskNews request is checked against a ledger before it is sent and
refused (AskNewsBudgetExceeded) unless it fits under a hard stop well inside the plan:
- calls: 900 a month and 3,600 a season (seasons Jan-Apr, May-Aug, Sep-Dec);
- tokens: 1,125,000 a month and 4,500,000 a season, counted as the article text received (characters /
  3, the bot's usual high estimate), a request's worst case reserved before it is sent.
The two workflows keep separate ledgers (separate Actions caches), so each has a fixed allotment and the
allotments add up to the hard stop: the Cup 40 calls a month, the MiniBench workflow (MiniBench and the
tournament) 860. Within the MiniBench workflow the tournament has first claim: a MiniBench question uses
AskNews only beyond what the tournament questions still expected this month and season would take.

A lost ledger (cache evicted) is never read as zero: every forecast of this bot in the month is then
counted at its kind's per-question cap (the stateless floor), and earlier months of the season at the
whole allotment.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Iterable, Mapping

PLAN_CALLS_PER_MONTH = 1_000
PLAN_CALLS_PER_SEASON = 4_000
PLAN_TOKENS = 5_000_000
STOP_CALLS_PER_MONTH = 900
STOP_CALLS_PER_SEASON = 3_600
STOP_TOKENS_PER_MONTH = 1_125_000
STOP_TOKENS_PER_SEASON = 4_500_000

LATEST_COST = 1  # strategy "latest news", 6 articles
ARCHIVE_COST = 5  # strategy "news knowledge", 10 articles
# A request's worst case in tokens (reserved before it is sent; settled to the article text received).
TOKENS_WORST = {LATEST_COST: 4_000, ARCHIVE_COST: 6_000}


@dataclass(frozen=True)
class Allotment:
    calls_month: int
    calls_season: int
    tokens_month: int
    tokens_season: int


ALLOTMENTS: dict[str, Allotment] = {
    "cup": Allotment(40, 160, 50_000, 200_000),
    "workflow": Allotment(860, 3_440, 1_075_000, 4_300_000),
}

# Calls per question: the tournament gets both searches (latest news + archive), MiniBench and the Cup
# the latest-news search only. Expected a month: tournament ~110 x 6 = 660, MiniBench ~130 x 1, Cup 31 x 1:
# about 821 of the 900.
PER_QUESTION: dict[str, int] = {"tournament": LATEST_COST + ARCHIVE_COST, "minibench": LATEST_COST, "cup": LATEST_COST}
# Calls per run (the workflow's MAX_ASKNEWS_CALLS_PER_RUN): the Cup at most 3 questions x 1; a MiniBench
# workflow run at most 45 minutes: 4 tournament questions x 6 + 12 MiniBench questions x 1.
PER_RUN: dict[str, int] = {"cup": 3, "workflow": 36}
TOURNAMENT_PER_DAY_MONTH = 4.0  # tournament questions expected a day (tournament.QUESTIONS_PER_DAY_MONTH)


def month_key(now: datetime) -> str:
    return now.astimezone(timezone.utc).strftime("%Y-%m")


def season_key(now: datetime) -> str:
    utc = now.astimezone(timezone.utc)
    return f"{utc.year}-S{(utc.month - 1) // 4 + 1}"


def months_before_in_season(now: datetime) -> int:
    return (now.astimezone(timezone.utc).month - 1) % 4


def _season_end(now: datetime) -> datetime:
    utc = now.astimezone(timezone.utc)
    first_month = ((utc.month - 1) // 4) * 4 + 1
    month = first_month + 4
    year = utc.year + (month > 12)
    return datetime(year, (month - 1) % 12 + 1, 1, tzinfo=timezone.utc)


def _month_end(now: datetime) -> datetime:
    utc = now.astimezone(timezone.utc)
    return datetime(utc.year + (utc.month == 12), utc.month % 12 + 1, 1, tzinfo=timezone.utc)


def tokens_of(text: str) -> int:
    return len(text) // 3 + 1


class Ledger:
    """AskNews calls and tokens per month and per season, and the posts already counted (counts and ids only)."""

    def __init__(self, path: str | None) -> None:
        self.path = path
        data: dict[str, Any] = {}
        if path and os.path.exists(path):
            try:
                with open(path, encoding="utf-8") as f:
                    loaded = json.load(f)
                data = loaded if isinstance(loaded, dict) else {}
            except (OSError, ValueError):
                data = {}
        self.loaded = bool(data)
        self.months: dict[str, dict[str, int]] = {k: dict(v) for k, v in (data.get("months") or {}).items()}
        self.seasons: dict[str, dict[str, int]] = {k: dict(v) for k, v in (data.get("seasons") or {}).items()}
        self.posts: dict[str, str] = {str(k): str(v) for k, v in (data.get("posts") or {}).items()}

    def _bump(self, now: datetime, key: str, amount: int) -> None:
        for table, name in ((self.months, month_key(now)), (self.seasons, season_key(now))):
            entry = table.setdefault(name, {"calls": 0, "tokens": 0})
            entry[key] = int(entry.get(key, 0)) + int(amount)

    def add(self, now: datetime, calls: int = 0, tokens: int = 0) -> None:
        if calls:
            self._bump(now, "calls", calls)
        if tokens:
            self._bump(now, "tokens", tokens)
        self.save(now)

    def add_post(self, post_id: int, now: datetime) -> None:
        self.posts[str(post_id)] = month_key(now)
        self.save(now)

    def known(self, now: datetime) -> set[int]:
        month = month_key(now)
        return {int(k) for k, v in self.posts.items() if v == month}

    def month(self, now: datetime) -> dict[str, int]:
        return dict(self.months.get(month_key(now), {"calls": 0, "tokens": 0}))

    def season(self, now: datetime) -> dict[str, int]:
        return dict(self.seasons.get(season_key(now), {"calls": 0, "tokens": 0}))

    def save(self, now: datetime) -> None:
        if not self.path:
            return
        # Kept: the months of the current season, this season and later, this month's posts.
        data = {"months": {k: v for k, v in self.months.items() if k >= _first_of_season(now)},
                "seasons": {k: v for k, v in self.seasons.items() if k >= season_key(now)},
                "posts": {k: v for k, v in self.posts.items() if v == month_key(now)}}
        tmp = f"{self.path}.tmp"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, sort_keys=True)
        os.replace(tmp, self.path)


def _first_of_season(now: datetime) -> str:
    utc = now.astimezone(timezone.utc)
    return f"{utc.year}-{((utc.month - 1) // 4) * 4 + 1:02d}"


@dataclass
class Used:
    calls_month: int
    tokens_month: int
    calls_season: int
    tokens_season: int
    mode: str  # "ledger" or "stateless"
    unknown: int = 0


def count_used(ledger: Ledger, forecasts: Iterable[tuple[int, str, datetime]], now: datetime,
               allotment: Allotment) -> Used:
    """
    What this workflow's AskNews use is taken to be at the start of a run. `forecasts` are (post id, kind,
    time) of this bot's forecasts in the workflow's projects this month; a forecast the ledger does not know
    counts at its kind's per-question cap and worst-case tokens. Without a ledger, the earlier months of the
    season count at the whole allotment.
    """
    month = month_key(now)
    this_month = [(post, kind) for post, kind, when in forecasts if month_key(when) == month]
    known = ledger.known(now) if ledger.loaded else set()
    unknown = [(post, kind) for post, kind in this_month if post not in known]
    extra_calls = sum(PER_QUESTION.get(kind, ARCHIVE_COST + LATEST_COST) for _, kind in unknown)
    extra_tokens = sum(_worst_tokens(PER_QUESTION.get(kind, ARCHIVE_COST + LATEST_COST)) for _, kind in unknown)
    m, s = ledger.month(now), ledger.season(now)
    if ledger.loaded:
        return Used(m["calls"] + extra_calls, m["tokens"] + extra_tokens, s["calls"] + extra_calls,
                    s["tokens"] + extra_tokens, "ledger", len(unknown))
    before = months_before_in_season(now)
    return Used(extra_calls, extra_tokens, extra_calls + before * allotment.calls_month,
                extra_tokens + before * allotment.tokens_month, "stateless", len(unknown))


def _worst_tokens(calls: int) -> int:
    archive, latest = divmod(calls, ARCHIVE_COST)
    return archive * TOKENS_WORST[ARCHIVE_COST] + latest * TOKENS_WORST[LATEST_COST]


class Account:
    """
    The run's AskNews account: refuses a request that would pass this workflow's allotment (less the
    tournament's reserve for a MiniBench or Cup question), reserves its worst-case tokens, and records it.
    RunGuards asks `refusal(cost)` before every AskNews request and calls `spend(cost)` once it is allowed.
    """

    def __init__(self, ledger: Ledger, allotment: Allotment, used: Used, now_fn: Any = None) -> None:
        self.ledger = ledger
        self.allotment = allotment
        self.used = used
        self.kind = "cup"
        self.reserve_calls_month = 0
        self.reserve_calls_season = 0
        self.reserve_tokens_month = 0
        self.reserve_tokens_season = 0
        self.calls = 0
        self.tokens = 0
        self._now = now_fn or (lambda: datetime.now(timezone.utc))

    def set_question(self, kind: str, tournament_todo: int | None) -> None:
        """Before each question: its kind, and (tournament on) the tournament questions open and unforecast."""
        self.kind = kind
        if kind == "tournament" or tournament_todo is None:
            self.reserve_calls_month = self.reserve_calls_season = 0
            self.reserve_tokens_month = self.reserve_tokens_season = 0
            return
        now = self._now()
        per = PER_QUESTION["tournament"]
        month_q = tournament_todo + TOURNAMENT_PER_DAY_MONTH * (_month_end(now) - now).total_seconds() / 86400
        season_q = tournament_todo + TOURNAMENT_PER_DAY_MONTH * (_season_end(now) - now).total_seconds() / 86400
        self.reserve_calls_month = math.ceil(per * month_q)
        self.reserve_calls_season = math.ceil(per * season_q)
        self.reserve_tokens_month = math.ceil(_worst_tokens(per) * month_q)
        self.reserve_tokens_season = math.ceil(_worst_tokens(per) * season_q)

    @property
    def per_question(self) -> int:
        return PER_QUESTION.get(self.kind, 0)

    def left(self) -> dict[str, int]:
        a, u = self.allotment, self.used
        return {
            "calls_month": a.calls_month - u.calls_month - self.calls - self.reserve_calls_month,
            "calls_season": a.calls_season - u.calls_season - self.calls - self.reserve_calls_season,
            "tokens_month": a.tokens_month - u.tokens_month - self.tokens - self.reserve_tokens_month,
            "tokens_season": a.tokens_season - u.tokens_season - self.tokens - self.reserve_tokens_season,
        }

    def refusal(self, cost: int) -> str | None:
        left = self.left()
        worst = TOKENS_WORST.get(cost, TOKENS_WORST[ARCHIVE_COST])
        for name, need in (("calls_month", cost), ("calls_season", cost), ("tokens_month", worst), ("tokens_season", worst)):
            if left[name] < need:
                return f"AskNews {name.replace('_', ' a ')} allotment would be passed ({left[name]} left, {need} needed)"
        return None

    def can_start(self, calls: int) -> bool:
        """Whether a whole question's searches (`calls`) fit: checked before any query is written."""
        left = self.left()
        return (left["calls_month"] >= calls and left["calls_season"] >= calls
                and left["tokens_month"] >= _worst_tokens(calls) and left["tokens_season"] >= _worst_tokens(calls))

    def spend(self, cost: int) -> None:
        worst = TOKENS_WORST.get(cost, TOKENS_WORST[ARCHIVE_COST])
        self.calls += cost
        self.tokens += worst
        self.ledger.add(self._now(), calls=cost, tokens=worst)

    def settle(self, reserved: int, actual: int) -> None:
        """Replace a request's reserved worst case by the tokens of the article text it returned."""
        delta = actual - reserved
        if delta:
            self.tokens += delta
            self.ledger.add(self._now(), tokens=delta)

    def summary(self) -> Mapping[str, int]:
        return {"calls_run": self.calls, "tokens_run": self.tokens, **{k: max(v, -1) for k, v in self.left().items()}}
