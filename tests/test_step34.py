"""
Step 34: the MiniBench-and-tournament workflow in one repository (BOT_WORKFLOW_HOME), the Cup, test and
review workflows in another: the Cup guard across repositories, no minutes guard in a public repository,
the measured minutes per tournament question, and the workflows' hardening (pinned actions, minimal
permissions, dispatch only). Offline: GitHub and Metaculus are fakes.
"""
import io
import os
import re
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "tests"))

import offline_env  # noqa: E402, F401  (before main)

import yaml  # noqa: E402

import main  # noqa: E402
import minibench  # noqa: E402
import minibench_check  # noqa: E402
import test_step33 as s33  # noqa: E402
import tournament  # noqa: E402

UTC = timezone.utc
WORKFLOWS = REPO_ROOT / ".github" / "workflows"
MINIBENCH_WORKFLOW = "run_bot_on_minibench.yaml"
HOME = minibench.CUP_HOME
OTHER = "someone/public-copy"  # any repository that is not the Cup's
OWN, GUARD = "own-run-token", "cup-guard-token"
OUTSIDE = {"GITHUB_REPOSITORY": OTHER, "GITHUB_TOKEN": OWN, "CUP_REPO": "someone/cup-repository", "CUP_GUARD_TOKEN": GUARD}
NOW = s33.NOW


def load(name: str) -> dict:
    data = yaml.safe_load((WORKFLOWS / name).read_text())
    data["on"] = data.pop(True) if True in data else data["on"]
    return data


class FakeApi:
    """http_json for GitHub: answers by URL, records (url, bearer token)."""

    def __init__(self, cup_status: str = "completed", private: bool | None = False, fail_cup: str | None = None) -> None:
        self.cup_status, self.private, self.fail_cup = cup_status, private, fail_cup
        self.calls: list[tuple[str, str]] = []

    def __call__(self, url, headers):
        self.calls.append((url.removeprefix("https://api.github.com/repos/"), headers["Authorization"].removeprefix("Bearer ")))
        if f"/workflows/{minibench.CUP_WORKFLOW}/runs" in url:
            if self.fail_cup:
                raise minibench.HttpFailure(self.fail_cup)
            return {"workflow_runs": [{"status": self.cup_status}]}
        if "/actions/runs?" in url:
            return {"workflow_runs": []}
        return {} if self.private is None else {"private": self.private}


# ------------------------------------------------------------------ 1. the Cup guard


class CupGuardTest(unittest.TestCase):
    def test_in_the_cups_repository_the_runs_own_token(self) -> None:
        api = FakeApi()
        # CUP_REPO and CUP_GUARD_TOKEN play no part there.
        client = minibench.cup_github({**OUTSIDE, "GITHUB_REPOSITORY": HOME}, get=api)
        client.cup_runs()
        self.assertEqual(api.calls, [(f"{HOME}/actions/workflows/{minibench.CUP_WORKFLOW}/runs?per_page=10", OWN)])

    def test_elsewhere_cup_repo_with_the_guard_token(self) -> None:
        api = FakeApi()
        client = minibench.cup_github(OUTSIDE, get=api)
        client.cup_runs()
        self.assertEqual(api.calls, [(f"someone/cup-repository/actions/workflows/{minibench.CUP_WORKFLOW}/runs?per_page=10", GUARD)])

    def test_elsewhere_not_configured_is_a_failure(self) -> None:
        for change in ({"CUP_REPO": ""}, {"CUP_GUARD_TOKEN": ""}, {"CUP_REPO": "", "CUP_GUARD_TOKEN": ""},
                       {"CUP_REPO": OTHER}, {"CUP_REPO": OTHER.upper()}, {"CUP_REPO": "no-owner"},
                       {"CUP_REPO": "a/b/../c"}, {"GITHUB_TOKEN": "", "CUP_REPO": ""}):
            with self.subTest(change=change), self.assertRaises(minibench.HttpFailure):
                minibench.cup_github({**OUTSIDE, **change})

    def test_not_on_github(self) -> None:
        self.assertIsNone(minibench.cup_github({}))
        self.assertIsNone(minibench.cup_github({"GITHUB_TOKEN": OWN}))

    def test_a_run_takes_no_question_when_the_cup_cannot_be_read(self) -> None:
        with mock.patch.dict(os.environ, {**OUTSIDE, "CUP_GUARD_TOKEN": ""}):
            self.assertIs(main._cup_run_active(), True)
        for status, expected in (("completed", False), ("queued", True), ("in_progress", True)):
            real = minibench.cup_github
            api = FakeApi(status)
            with mock.patch.dict(os.environ, OUTSIDE), \
                    mock.patch.object(minibench, "cup_github", lambda env: real(env, get=api)):
                self.assertIs(main._cup_run_active(), expected)
            self.assertEqual({token for _, token in api.calls}, {GUARD})

    def test_a_failed_read_stops_the_check(self) -> None:
        out, log = check(FakeApi(fail_cup="HTTP404"))
        self.assertEqual((out["run"], out["reason"]), ("false", "cup-guard-HTTP404"))
        out, log = check(FakeApi(cup_status="queued"))
        self.assertEqual((out["run"], out["reason"]), ("false", "cup-run-queued-or-running"))


def check(api: FakeApi, env: dict | None = None, listings=None):
    """minibench_check.decide as main() calls it outside the Cup's repository."""
    log = minibench.SafeLog(clock=lambda: NOW)
    fake = s33.FakeCheckMetaculus(listings if listings is not None else s33.CheckTest.LISTINGS, s33.SPRING)
    out = minibench_check.decide(NOW, "minibench", minibench.GitHub(OWN, OTHER, get=api), fake, log, env=env or {},
                                 cup=minibench.cup_github(OUTSIDE, get=api))
    return out, log


class CheckProcessTest(unittest.TestCase):
    def test_main_without_the_guard_token_asks_nobody(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "output"
            env = {**OUTSIDE, "CUP_GUARD_TOKEN": "", "TARGET": "tournament-test", "GITHUB_OUTPUT": str(output),
                   "GITHUB_STEP_SUMMARY": str(Path(tmp) / "summary")}
            with mock.patch.dict(os.environ, env), redirect_stdout(io.StringIO()), \
                    mock.patch.object(minibench, "http_json", side_effect=AssertionError("a request was sent")):
                self.assertEqual(minibench_check.main(), 0)
            text = output.read_text()
        self.assertIn("run=false\n", text)
        self.assertIn("reason=cup-guard-not-configured\n", text)


# ------------------------------------------------------------------ 2. minutes


class MinutesTest(unittest.TestCase):
    TOURNAMENT = {"TOURNAMENT_ENABLED": "true", "TOURNAMENT_PROJECT": "33300"}

    def test_a_public_repository_has_no_minutes_guard(self) -> None:
        for env in ({}, self.TOURNAMENT):
            api = FakeApi(private=False)
            with mock.patch.object(minibench, "forecasting_minutes_left", return_value=-500):
                out, log = check(api, env)
            self.assertEqual(out["run"], "true")
            self.assertEqual(out["budget_minutes"], str(minibench.MAX_RUN_MINUTES))
            self.assertEqual(out["minibench_budget_minutes"], out["budget_minutes"])  # nothing kept back
            self.assertFalse(any("/actions/runs?" in url for url, _ in api.calls))
            self.assertIn((OTHER, OWN), api.calls)
            self.assertTrue(any("check-minutes guard=skipped-public-repository" in line for line in log.lines))

    def test_private_or_unknown_keeps_it(self) -> None:
        for private in (True, None):
            with mock.patch.object(minibench, "forecasting_minutes_left", return_value=-500):
                out, _ = check(FakeApi(private=private))
            self.assertEqual((out["run"], out["reason"]), ("false", "actions-minutes-budget"))

    def test_minutes_per_question(self) -> None:
        per = tournament.minutes_per_question
        self.assertEqual(per([]), 8)
        self.assertEqual(per([2.6] * 4), 8)  # too few measured
        self.assertEqual(per([2.6] * 5), 5)  # never under the floor
        self.assertEqual(per([4.0, 5.0, 6.0, 5.0, 5.0]), 7)  # average 5 + 2 for the setup
        self.assertEqual(per([10.0] * 5), 12)  # slower than the fixed 8: more is kept
        now = datetime(2027, 1, 15, tzinfo=UTC)
        self.assertLess(tournament.minutes_reserve(now, 0, per([4.0] * 5)), tournament.minutes_reserve(now, 0))

    def test_the_check_uses_the_measured_minutes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "minutes.json")
            for minutes in [4.0] * 6:
                minibench.QuestionMinutes(path).add(minutes)
            env = {**self.TOURNAMENT, "MINIBENCH_MINUTES_FILE": path}
            with mock.patch.object(minibench, "forecasting_minutes_left", return_value=5_000):
                _, log = check(FakeApi(private=True), env)
                _, unmeasured = check(FakeApi(private=True), self.TOURNAMENT)
        line = next(line for line in log.lines if "check-minutes-tournament" in line)
        self.assertIn(f"reserved={tournament.minutes_reserve(NOW, 1, 6)} ", line)
        self.assertIn("per_question=6 measured=6", line)
        self.assertTrue(any("per_question=8 measured=0" in line for line in unmeasured.lines))

    def test_the_file_holds_the_last_numbers_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "minutes.json")
            kept = minibench.QuestionMinutes(path)
            for n in range(50):
                kept.add(n)
            self.assertEqual(minibench.QuestionMinutes(path).minutes, [float(n) for n in range(10, 50)])
            Path(path).write_text('{"minutes": ["x", true, -1, 3.5, 1e9]}')
            self.assertEqual(minibench.QuestionMinutes(path).minutes, [3.5])
            Path(path).write_text("not json")
            self.assertEqual(minibench.QuestionMinutes(path).minutes, [])
        self.assertEqual(minibench.QuestionMinutes(None).minutes, [])


# ------------------------------------------------------------------ 3. the workflows


class WhereEachWorkflowRunsTest(unittest.TestCase):
    def test_every_job_names_its_repository(self) -> None:
        for path in WORKFLOWS.glob("*.yaml"):
            for name, job in load(path.name)["jobs"].items():
                with self.subTest(workflow=path.name, job=name):
                    if path.name == MINIBENCH_WORKFLOW:
                        self.assertTrue(job["if"].startswith("vars.BOT_WORKFLOW_HOME == github.repository && ("))
                        self.assertTrue(job["if"].endswith(")"))
                        inner = job["if"].split("&& (", 1)[1]
                        self.assertEqual((inner.count("("), inner.count(")")), (0, 1))  # one bracket holds every "||"
                    elif path.name == "review_bot.yaml":
                        self.assertRegex(job["if"], rf"^github\.repository == '{re.escape(HOME)}' && \([^()]*\)$")
                    else:
                        self.assertEqual(job["if"], f"github.repository == '{HOME}'")

    def test_the_two_conditions_cannot_meet_on_one_question(self) -> None:
        # Only the MiniBench workflow reaches MiniBench or the tournament, and only it reads BOT_WORKFLOW_HOME.
        for path in WORKFLOWS.glob("*.yaml"):
            text = path.read_text()
            self.assertEqual("--mode minibench" in text, path.name == MINIBENCH_WORKFLOW, path.name)
            self.assertEqual("vars.BOT_WORKFLOW_HOME" in text, path.name == MINIBENCH_WORKFLOW, path.name)

    def test_the_guard_settings_reach_the_check_and_the_run(self) -> None:
        steps = load(MINIBENCH_WORKFLOW)["jobs"]["minibench_job"]["steps"]
        for wanted in ("Cheap check", "Run MiniBench"):
            env = next(s for s in steps if s.get("name") == wanted)["env"]
            self.assertEqual(env["CUP_REPO"], "${{ vars.CUP_REPO }}")
            self.assertEqual(env["CUP_GUARD_TOKEN"], "${{ secrets.CUP_GUARD_TOKEN }}")
            self.assertEqual(env["GITHUB_TOKEN"], "${{ secrets.GITHUB_TOKEN }}")
        for step in steps:
            if step.get("name") not in ("Cheap check", "Run MiniBench"):
                self.assertNotIn("secrets.", str(step), step.get("name"))


class HardeningTest(unittest.TestCase):
    def test_every_action_is_pinned_to_a_commit(self) -> None:
        pins: dict[str, set[str]] = {}
        for path in WORKFLOWS.glob("*.yaml"):
            for line in path.read_text().splitlines():
                if re.match(r"\s*(- )?uses:", line):
                    with self.subTest(workflow=path.name, line=line.strip()):
                        found = re.fullmatch(r"\s*(?:- )?uses: ([\w-]+/[\w-]+)(?:/[\w-]+)?@([0-9a-f]{40}) # v\d+\.\d+\.\d+", line)
                        self.assertIsNotNone(found)
                        pins.setdefault(found.group(1), set()).add(found.group(2))
        self.assertEqual({owner for owner in pins if not owner.startswith("actions/")}, {"astral-sh/setup-uv"})
        for action, commits in pins.items():
            self.assertEqual(len(commits), 1, action)

    def test_minimal_permissions(self) -> None:
        for path in WORKFLOWS.glob("*.yaml"):
            data = load(path.name)
            for job in data["jobs"].values():
                permissions = job.get("permissions", data.get("permissions"))
                self.assertIsInstance(permissions, dict, path.name)  # never the repository's default
                needs_actions = path.name in (MINIBENCH_WORKFLOW, "run_bot_on_metaculus_cup.yaml")
                self.assertEqual(permissions, {"contents": "read", **({"actions": "read"} if needs_actions else {})}, path.name)

    def test_triggers(self) -> None:
        self.assertEqual(set(load(MINIBENCH_WORKFLOW)["on"]), {"workflow_dispatch"})
        for path in WORKFLOWS.glob("*.yaml"):
            self.assertLessEqual(set(load(path.name)["on"]), {"workflow_dispatch", "schedule"}, path.name)

    def test_no_input_is_pasted_into_the_public_workflows_scripts(self) -> None:
        for step in load(MINIBENCH_WORKFLOW)["jobs"]["minibench_job"]["steps"]:
            self.assertNotIn("${{", step.get("run", ""))


if __name__ == "__main__":
    unittest.main()
