"""
Step 26: the cheap MiniBench check, run on the runner's own python3 (standard library
only) before uv, the dependencies or any LLM key is touched. It decides whether this
workflow run goes on to forecast:

1. not between 08:50 and 09:40 Sofia time (the 09:07 Cup run);
2. no Cup run queued, waiting or in progress;
3. enough of the month's Actions minutes left for MiniBench (minibench.forecasting_minutes_left);
4. at least one open question of the target without this bot's forecast, or a recent
   forecast of this bot that has no private comment yet.

Prints and writes to the job summary only counts, post ids, timings and reasons; never a
title, text or forecast. Writes `run`, `budget_minutes` and `reason` to $GITHUB_OUTPUT.
Exit 0 whatever it decides (a "no" is not a failure); 1 only on a bug.
"""
from __future__ import annotations

import os
import sys
from datetime import datetime, timedelta, timezone

import minibench
from minibench import HttpFailure, SafeLog

MIN_BUDGET_MINUTES = minibench.QUESTION_MINUTES + 2
COMMENT_CHECK_HOURS = 6


def decide(now: datetime, target: str, github: minibench.GitHub | None, metaculus: minibench.Metaculus,
           log: SafeLog) -> dict[str, str]:
    out = {"run": "false", "budget_minutes": "0", "reason": ""}

    def stop(reason: str) -> dict[str, str]:
        out["reason"] = reason
        log("check-decision", run=False, reason=reason)
        return out

    if minibench.in_cup_block(now):
        return stop("cup-window-0850-0940-sofia")
    budget = minibench.MAX_RUN_MINUTES
    if github is not None:
        try:
            if minibench.cup_run_active(github.cup_runs()):
                return stop("cup-run-queued-or-running")
            runs = github.month_runs(now)
        except HttpFailure as e:
            return stop(f"github-api-{e.kind}")
        used = sum(minibench.billed_minutes(run, now) for run in runs)
        left = minibench.forecasting_minutes_left(used, now)
        log("check-minutes", used_this_month=used, forecasting_minutes_left=left)
        budget = min(budget, left - 1)
        if budget < MIN_BUDGET_MINUTES:
            return stop("actions-minutes-budget")
    try:
        posts = metaculus.open_posts(target)
        me = metaculus.get("/users/me").get("id")
        comments = metaculus.get(
            "/comments/", {"author": me, "is_private": "true", "limit": 100, "sort": "-created_at"}
        )
    except HttpFailure as e:
        return stop(f"metaculus-{e.kind}")
    questions = minibench.open_questions(posts, now)
    todo = minibench.to_forecast(questions, now)
    commented = {int(c["on_post"]) for c in comments.get("results") or [] if c.get("on_post") is not None}
    recent = now - timedelta(hours=COMMENT_CHECK_HOURS)
    missing = sorted(
        {
            int(post["id"])
            for post in posts
            for question in minibench._questions(post)
            for entry in minibench.forecast_entries(question)
            if (minibench._parse_time(entry.get("start_time")) or now) >= recent and int(post["id"]) not in commented
        }
    )
    log(
        "check-metaculus",
        target=target,
        open=len(questions),
        already_forecast=sum(1 for q in questions if q.forecast),
        state_unknown=sum(1 for q in questions if not q.known),
        to_forecast=len(todo),
        to_forecast_posts=[q.post_id for q in todo],
        forecast_without_comment=missing,
        next_close=todo[0].close_time if todo else None,
        metaculus_requests=metaculus.requests,
    )
    if not todo and not missing:
        return stop("nothing-to-do")
    out.update(run="true", budget_minutes=str(budget), reason="work")
    log("check-decision", run=True, budget_minutes=budget)
    return out


def main() -> int:
    target = os.getenv("TARGET") or "minibench"
    if target not in minibench.TARGETS:
        print(f"unknown target {target!r}")
        return 1
    log = SafeLog(fd=1)
    now = datetime.now(timezone.utc)
    gh_token, repo = os.getenv("GITHUB_TOKEN", ""), os.getenv("GITHUB_REPOSITORY", "")
    github = minibench.GitHub(gh_token, repo) if gh_token and repo else None
    metaculus = minibench.Metaculus(os.getenv("METACULUS_TOKEN", ""))
    out = decide(now, target, github, metaculus, log)
    if os.getenv("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as f:
            for key, value in out.items():
                f.write(f"{key}={value}\n")
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write("### MiniBench check\n\n```\n" + "\n".join(log.lines) + "\n```\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
