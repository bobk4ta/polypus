"""
Step 26: the cheap MiniBench check, run on the runner's own python3 (standard library
only) before uv, the dependencies or any LLM key is touched. It decides whether this
workflow run goes on to forecast:

1. not between 08:50 and 09:40 Sofia time (the 09:07 Cup run);
2. no Cup run queued, waiting or in progress;
3. enough of the month's Actions minutes left for MiniBench (minibench.forecasting_minutes_left; step 34:
   not asked in a public repository, whose minutes are free);
4. at least one open question of the target without this bot's forecast, or a recent
   forecast of this bot that has no private comment yet.

Step 33: the scheduled target ("minibench") looks at MiniBench (unless MINIBENCH_ENABLED is set to
something other than "true") and, only while TOURNAMENT_ENABLED is "true", at the FutureEval seasonal
tournament named by TOURNAMENT_PROJECT, after that project checks out (tournament.check_tournament_project;
a refused project is skipped and logged, MiniBench goes on). "tournament-test" is the tournament path's
live check on bot-testing-area. The tournament has first claim on the month's minutes: MiniBench
forecasts only beyond the minutes kept for the tournament questions still expected
(`minibench_budget_minutes`), counted at the measured average per question (tournament.minutes_per_question).

Step 34: outside the Cup's repository the Cup's runs are read from CUP_REPO with CUP_GUARD_TOKEN
(minibench.cup_github); if they can't be read, nothing is forecast.

Prints and writes to the job summary only counts, post ids, timings and reasons; never a
title, text or forecast. Writes `run`, `budget_minutes` and `reason` to $GITHUB_OUTPUT.
Exit 0 whatever it decides (a "no" is not a failure); 1 only on a bug.
"""
from __future__ import annotations

import os
import sys
from datetime import datetime, timedelta, timezone

import minibench
import tournament
from minibench import HttpFailure, SafeLog

MIN_BUDGET_MINUTES = minibench.QUESTION_MINUTES + 2
COMMENT_CHECK_HOURS = 6


def sources(target: str, env, metaculus: minibench.Metaculus, log: SafeLog) -> list[tuple[str, str, int | None]]:
    """(source, listing target, project id to check posts against) for this check; logs the tournament's state."""
    if target == "bot-testing-area":
        return [("minibench", "bot-testing-area", None)]
    if target == tournament.TEST_TARGET:
        log("check-tournament", state="test", project=tournament.TEST_PROJECT)
        return [("tournament", tournament.TEST_SLUG, tournament.TEST_PROJECT)]
    found = []
    if tournament.minibench_enabled(env):
        found.append(("minibench", "minibench", None))
    if not tournament.enabled(env):
        log("check-tournament", state="off")
        return found
    try:
        configured = tournament.project_setting(env.get("TOURNAMENT_PROJECT"))
        if configured is None:
            log("check-tournament", state="refused", why="no-project-set")
            return found
        project = tournament.check_tournament_project(metaculus.get(f"/projects/tournaments/{configured}/"), configured)
    except tournament.ProjectRefused:
        log("check-tournament", state="refused", why="project-does-not-check-out")
        return found
    except HttpFailure as e:
        log("check-tournament", state="refused", why=f"metaculus-{e.kind}")
        return found
    log("check-tournament", state="on", project=project.id)
    found.append(("tournament", str(project.id), project.id))
    return found


def decide(now: datetime, target: str, github: minibench.GitHub | None, metaculus: minibench.Metaculus,
           log: SafeLog, env=None, cup: minibench.GitHub | None = None) -> dict[str, str]:
    """`github`: this repository (its minutes); `cup`: where the Cup runs (default: this repository)."""
    env = os.environ if env is None else env
    out = {"run": "false", "budget_minutes": "0", "minibench_budget_minutes": "0", "reason": ""}

    def stop(reason: str) -> dict[str, str]:
        out["reason"] = reason
        log("check-decision", run=False, reason=reason)
        return out

    if minibench.in_cup_block(now):
        return stop("cup-window-0850-0940-sofia")
    budget = minibench.MAX_RUN_MINUTES
    month_left: int | None = None
    cup = cup or github
    if cup is not None:
        try:
            if minibench.cup_run_active(cup.cup_runs()):
                return stop("cup-run-queued-or-running")
        except HttpFailure as e:
            return stop(f"cup-guard-{e.kind}")
        log("check-cup-guard", ok=True)
    if github is not None:
        try:
            public = github.is_public()
            runs = [] if public else github.month_runs(now)
        except HttpFailure as e:
            return stop(f"github-api-{e.kind}")
    if github is not None and public:
        log("check-minutes", guard="skipped-public-repository")
    elif github is not None:
        used = sum(minibench.billed_minutes(run, now) for run in runs)
        left = minibench.forecasting_minutes_left(used, now)
        log("check-minutes", used_this_month=used, forecasting_minutes_left=left)
        budget = min(budget, left - 1)
        month_left = left - 1
        if budget < MIN_BUDGET_MINUTES:
            return stop("actions-minutes-budget")
    try:
        listed = sources(target, env, metaculus, log)
        if not listed:
            return stop("nothing-enabled")
        posts = []
        questions = []
        for source, listing, project_id in listed:
            got = metaculus.open_posts(listing)
            if project_id is not None:
                kept = [p for p in got if ((p.get("projects") or {}).get("default_project") or {}).get("id") == project_id]
                if len(kept) != len(got):
                    log("check-tournament", dropped_other_project=len(got) - len(kept))
                got = kept
            posts += got
            questions += minibench.open_questions(got, now, source=source)
        me = metaculus.get("/users/me").get("id")
        comments = metaculus.get(
            "/comments/", {"author": me, "is_private": "true", "limit": 100, "sort": "-created_at"}
        )
    except HttpFailure as e:
        return stop(f"metaculus-{e.kind}")
    todo = minibench.to_forecast(questions, now)
    tournament_todo = [q for q in todo if q.source == "tournament"]
    minibench_budget = budget
    if month_left is not None and any(source == "tournament" for source, _, _ in listed) and target == "minibench":
        measured = minibench.QuestionMinutes(env.get("MINIBENCH_MINUTES_FILE")).minutes
        per_question = tournament.minutes_per_question(measured)
        reserve = tournament.minutes_reserve(now, len(tournament_todo), per_question)
        minibench_budget = min(budget, month_left - reserve)
        log("check-minutes-tournament", reserved=reserve, minibench_minutes_left=max(minibench_budget, 0),
            per_question=per_question, measured=len(measured))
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
        tournament_to_forecast=len(tournament_todo),
        forecast_without_comment=missing,
        next_close=todo[0].close_time if todo else None,
        metaculus_requests=metaculus.requests,
    )
    if not todo and not missing:
        return stop("nothing-to-do")
    if not tournament_todo and not missing and minibench_budget < MIN_BUDGET_MINUTES:
        return stop("actions-minutes-kept-for-tournament")
    out.update(run="true", budget_minutes=str(budget), minibench_budget_minutes=str(max(minibench_budget, 0)), reason="work")
    log("check-decision", run=True, budget_minutes=budget, minibench_budget_minutes=max(minibench_budget, 0))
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
    # Step 33: up to 3 pages per source, the project check, /users/me and the comments.
    metaculus = minibench.Metaculus(os.getenv("METACULUS_TOKEN", ""), max_requests=12)
    try:
        cup = minibench.cup_github(os.environ)
    except HttpFailure as e:
        out = {"run": "false", "budget_minutes": "0", "minibench_budget_minutes": "0", "reason": f"cup-guard-{e.kind}"}
        log("check-decision", run=False, reason=out["reason"])
    else:
        out = decide(now, target, github, metaculus, log, cup=cup)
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
