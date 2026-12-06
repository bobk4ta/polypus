"""
Daily guard for the Metaculus Cup workflow: the first step of the job, run
before dependencies are installed and before any Metaculus, AskNews or LLM
call. If another run of the same workflow earlier on the same UTC day has
already succeeded or is still queued/running, this run is a no-op.

The Cup run has two triggers (an external cron-job.org call to
workflow_dispatch, GitHub's own schedule as a late backup), so on most days one
of them must do nothing. `force=true` (manual dispatch input) skips the guard.

Standard library only (runs on the runner's Python without `uv sync`).
Writes `skip=true|false` to $GITHUB_OUTPUT and a short note plus trigger
timing to $GITHUB_STEP_SUMMARY. Exits 1 if the GitHub API can't be read; the
bot then doesn't run, and a later trigger that day retries.

Run (CI only): python daily_guard.py
"""
from __future__ import annotations

import json
import os
import sys
import urllib.parse
import urllib.request
from datetime import datetime, timedelta
from typing import Any, NamedTuple

# Run statuses that mean "not finished yet" (GitHub Actions API).
ACTIVE_STATUSES = {"queued", "in_progress", "waiting", "requested", "pending"}


class GuardDecision(NamedTuple):
    skip: bool
    reason: str


def parse_time(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def format_delay(delta: timedelta) -> str:
    seconds = int(delta.total_seconds())
    sign = "-" if seconds < 0 else ""
    hours, rest = divmod(abs(seconds), 3600)
    minutes, secs = divmod(rest, 60)
    return f"{sign}{hours}h{minutes:02d}m{secs:02d}s"


def decide(current_run: dict[str, Any], runs: list[dict[str, Any]], force: bool) -> GuardDecision:
    """Skip if an earlier run on the same UTC day succeeded or is unfinished."""
    if force:
        return GuardDecision(False, "force=true: daily guard bypassed")
    created = parse_time(current_run["created_at"])
    current_key = (created, current_run["id"])
    for run in sorted(runs, key=lambda r: (parse_time(r["created_at"]), r["id"])):
        run_created = parse_time(run["created_at"])
        if run["id"] == current_run["id"] or run_created.date() != created.date():
            continue
        if (run_created, run["id"]) >= current_key:
            continue  # later than this run
        if run["status"] == "completed" and run["conclusion"] == "success":
            return GuardDecision(
                True,
                f"run {run['id']} ({run['event']}, created {run['created_at']}) already "
                f"succeeded today (UTC)",
            )
        if run["status"] in ACTIVE_STATUSES:
            return GuardDecision(
                True,
                f"run {run['id']} ({run['event']}, created {run['created_at']}) is still "
                f"{run['status']}",
            )
    return GuardDecision(False, "no earlier successful or unfinished run today (UTC)")


def scheduled_time(cron: str, created: datetime) -> datetime | None:
    """Nominal fire time of a daily "M H * * *" cron on the run's UTC day."""
    fields = cron.split()
    if len(fields) != 5 or fields[2:] != ["*", "*", "*"]:
        return None
    if not (fields[0].isdigit() and fields[1].isdigit()):
        return None
    return created.replace(hour=int(fields[1]), minute=int(fields[0]), second=0, microsecond=0)


def timing_markdown(
    current_run: dict[str, Any], event: str, schedule: str, now: datetime
) -> str:
    created = parse_time(current_run["created_at"])
    started = parse_time(current_run["run_started_at"])
    lines = [
        "### Trigger timing",
        f"- Event: `{event}`",
        f"- created_at: {current_run['created_at']}",
        f"- run_started_at: {current_run['run_started_at']}",
        f"- Delay created_at → run_started_at: {format_delay(started - created)}",
    ]
    if event == "schedule" and schedule:
        nominal = scheduled_time(schedule, created)
        if nominal is not None:
            lines.append(
                f"- Delay cron `{schedule}` ({nominal.isoformat().replace('+00:00', 'Z')}) "
                f"→ created_at: {format_delay(created - nominal)}"
            )
    lines.append(f"- Guard step reached at: {now.isoformat(timespec='seconds').replace('+00:00', 'Z')}")
    return "\n".join(lines) + "\n"


def github_get(path: str, token: str) -> Any:
    api = os.environ.get("GITHUB_API_URL", "https://api.github.com")
    request = urllib.request.Request(
        f"{api}{path}",
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def append_file(env_name: str, text: str) -> None:
    path = os.environ.get(env_name)
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(text)
    else:
        print(text, end="")


def main(now: datetime | None = None) -> int:
    now = now or datetime.now().astimezone()
    token = os.environ["GITHUB_TOKEN"]
    repo = os.environ["GITHUB_REPOSITORY"]
    event = os.environ.get("GITHUB_EVENT_NAME", "")
    force = os.environ.get("FORCE", "false").lower() == "true"
    try:
        current = github_get(f"/repos/{repo}/actions/runs/{os.environ['GITHUB_RUN_ID']}", token)
        append_file(
            "GITHUB_STEP_SUMMARY",
            timing_markdown(current, event, os.environ.get("SCHEDULE", ""), now),
        )
        runs: list[dict[str, Any]] = []
        if not force:
            day = parse_time(current["created_at"]).date().isoformat()
            query = urllib.parse.urlencode({"created": f">={day}", "per_page": 100})
            runs = github_get(
                f"/repos/{repo}/actions/workflows/{current['workflow_id']}/runs?{query}", token
            )["workflow_runs"]
    except Exception as error:  # noqa: BLE001 - any API failure: don't forecast
        note = f"Daily guard: GitHub API check failed ({type(error).__name__}: {error}); bot not run.\n"
        append_file("GITHUB_STEP_SUMMARY", note)
        print(note, end="", file=sys.stderr)
        return 1
    decision = decide(current, runs, force)
    if decision.skip:
        note = f"Daily guard: skipped, {decision.reason}. No Metaculus, AskNews or LLM calls.\n"
    else:
        note = f"Daily guard: running, {decision.reason}.\n"
    append_file("GITHUB_STEP_SUMMARY", note)
    append_file("GITHUB_OUTPUT", f"skip={'true' if decision.skip else 'false'}\n")
    print(note, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
