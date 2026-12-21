"""
Offline tests for the Cup workflow's daily guard (daily_guard.py) and its
wiring in run_bot_on_metaculus_cup.yaml. No network: GitHub API responses are
mocked.

Run: uv run python -m unittest discover -s tests -v
"""
import io
import json
import os
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import offline_env  # noqa: E402, F401  (no test may reach the network)
import daily_guard  # noqa: E402

WORKFLOW_ID = 398170612


def run(run_id: int, created_at: str, status: str = "completed", conclusion: str | None = "success",
        event: str = "workflow_dispatch") -> dict:
    return {
        "id": run_id,
        "workflow_id": WORKFLOW_ID,
        "event": event,
        "status": status,
        "conclusion": conclusion,
        "created_at": created_at,
        "run_started_at": created_at,
    }


CURRENT = run(500, "2026-11-02T12:20:01Z", status="in_progress", conclusion=None, event="schedule")


class DecideTest(unittest.TestCase):
    def test_no_earlier_run(self) -> None:
        decision = daily_guard.decide(CURRENT, [CURRENT], force=False)
        self.assertFalse(decision.skip)

    def test_earlier_successful_run_skips(self) -> None:
        earlier = run(400, "2026-11-02T07:07:05Z")
        decision = daily_guard.decide(CURRENT, [CURRENT, earlier], force=False)
        self.assertTrue(decision.skip)
        self.assertIn("400", decision.reason)
        self.assertIn("succeeded", decision.reason)

    def test_earlier_failed_run_does_not_skip(self) -> None:
        for conclusion in ("failure", "cancelled", "timed_out"):
            earlier = run(400, "2026-11-02T07:07:05Z", conclusion=conclusion)
            self.assertFalse(daily_guard.decide(CURRENT, [CURRENT, earlier], force=False).skip)

    def test_run_in_progress_skips(self) -> None:
        for status in ("in_progress", "queued", "waiting"):
            earlier = run(400, "2026-11-02T07:07:05Z", status=status, conclusion=None)
            decision = daily_guard.decide(CURRENT, [CURRENT, earlier], force=False)
            self.assertTrue(decision.skip)
            self.assertIn(status, decision.reason)

    def test_force_skips_guard(self) -> None:
        earlier = run(400, "2026-11-02T07:07:05Z")
        in_progress = run(450, "2026-11-02T08:00:00Z", status="in_progress", conclusion=None)
        decision = daily_guard.decide(CURRENT, [CURRENT, earlier, in_progress], force=True)
        self.assertFalse(decision.skip)
        self.assertIn("force", decision.reason)

    def test_previous_day_and_later_runs_ignored(self) -> None:
        yesterday = run(300, "2026-11-01T23:59:59Z")
        later = run(600, "2026-11-02T13:00:00Z", status="queued", conclusion=None)
        self.assertFalse(daily_guard.decide(CURRENT, [yesterday, CURRENT, later], force=False).skip)

    def test_failed_then_successful_retry_skips(self) -> None:
        failed = run(400, "2026-11-02T07:07:05Z", conclusion="failure")
        retry = run(450, "2026-11-02T09:00:00Z")
        self.assertTrue(daily_guard.decide(CURRENT, [CURRENT, retry, failed], force=False).skip)


class TimingTest(unittest.TestCase):
    def test_schedule_delay_from_cron(self) -> None:
        text = daily_guard.timing_markdown(
            CURRENT, "schedule", "17 4 * * *", datetime(2026, 11, 2, 12, 20, 20, tzinfo=timezone.utc)
        )
        self.assertIn("Event: `schedule`", text)
        self.assertIn("created_at: 2026-11-02T12:20:01Z", text)
        self.assertIn("run_started_at: 2026-11-02T12:20:01Z", text)
        self.assertIn("Delay created_at → run_started_at: 0h00m00s", text)
        self.assertIn("→ created_at: 8h03m01s", text)

    def test_dispatch_has_no_cron_delay(self) -> None:
        current = dict(CURRENT, event="workflow_dispatch", run_started_at="2026-11-02T12:20:31Z")
        text = daily_guard.timing_markdown(
            current, "workflow_dispatch", "", datetime(2026, 11, 2, 12, 21, tzinfo=timezone.utc)
        )
        self.assertIn("Delay created_at → run_started_at: 0h00m30s", text)
        self.assertNotIn("cron", text)


class MainTest(unittest.TestCase):
    """main() end to end with the GitHub API mocked: output, summary, exit code."""

    def run_main(self, runs: list[dict], force: str = "false", fail: bool = False):
        calls: list[str] = []

        def fake_urlopen(request, timeout):
            calls.append(request.full_url)
            if fail:
                raise OSError("network down")
            if "/workflows/" in request.full_url:
                return io.StringIO(json.dumps({"workflow_runs": runs}))
            return io.StringIO(json.dumps(CURRENT))

        with tempfile.TemporaryDirectory() as tmp:
            summary, output = Path(tmp, "summary"), Path(tmp, "output")
            env = {
                "GITHUB_TOKEN": "test-token",
                "GITHUB_REPOSITORY": "owner/repo",
                "GITHUB_RUN_ID": str(CURRENT["id"]),
                "GITHUB_EVENT_NAME": "schedule",
                "GITHUB_STEP_SUMMARY": str(summary),
                "GITHUB_OUTPUT": str(output),
                "FORCE": force,
                "SCHEDULE": "17 10 * * *",
            }
            with mock.patch.dict(os.environ, env), mock.patch.object(
                daily_guard.urllib.request, "urlopen", fake_urlopen
            ), mock.patch("sys.stdout", io.StringIO()), mock.patch("sys.stderr", io.StringIO()):
                code = daily_guard.main(now=datetime(2026, 11, 2, 12, 20, 20, tzinfo=timezone.utc))
            return (
                code,
                summary.read_text() if summary.exists() else "",
                output.read_text() if output.exists() else "",
                calls,
            )

    def test_skip_writes_output_and_summary(self) -> None:
        code, summary, output, calls = self.run_main([CURRENT, run(400, "2026-11-02T07:07:05Z")])
        self.assertEqual(code, 0)
        self.assertEqual(output, "skip=true\n")
        self.assertIn("Daily guard: skipped, run 400", summary)
        self.assertIn("Event: `schedule`", summary)
        self.assertIn("created=%3E%3D2026-11-02", calls[1])
        self.assertTrue(all(url.startswith("https://api.github.com/repos/owner/repo/") for url in calls))

    def test_no_earlier_run_runs_bot(self) -> None:
        code, summary, output, _ = self.run_main([CURRENT])
        self.assertEqual((code, output), (0, "skip=false\n"))
        self.assertIn("Daily guard: running", summary)

    def test_force_does_not_list_runs(self) -> None:
        code, _, output, calls = self.run_main([CURRENT, run(400, "2026-11-02T07:07:05Z")], force="true")
        self.assertEqual((code, output), (0, "skip=false\n"))
        self.assertEqual(len(calls), 1)

    def test_api_error_exits_1_without_output(self) -> None:
        code, summary, output, _ = self.run_main([], fail=True)
        self.assertEqual(code, 1)
        self.assertEqual(output, "")  # skip unset, but the failed step stops the job
        self.assertIn("GitHub API check failed", summary)


class WorkflowTest(unittest.TestCase):
    """run_bot_on_metaculus_cup.yaml: guard first, force input, backup cron, no overlap."""

    @classmethod
    def setUpClass(cls) -> None:
        text = (REPO_ROOT / ".github" / "workflows" / "run_bot_on_metaculus_cup.yaml").read_text()
        cls.workflow = yaml.safe_load(text)
        cls.triggers = cls.workflow[True]  # YAML 1.1 reads the key `on` as True
        cls.job = cls.workflow["jobs"]["forecast_job"]

    def test_force_input_defaults_false(self) -> None:
        force = self.triggers["workflow_dispatch"]["inputs"]["force"]
        self.assertEqual(force["type"], "boolean")
        self.assertIs(force["default"], False)
        self.assertFalse(force.get("required", False))

    def test_backup_schedule_10_17_utc(self) -> None:
        self.assertEqual(self.triggers["schedule"], [{"cron": "17 10 * * *"}])

    def test_concurrency_no_overlap(self) -> None:
        self.assertIn("group", self.workflow["concurrency"])
        self.assertIs(self.workflow["concurrency"]["cancel-in-progress"], False)

    def test_minimal_token_permissions(self) -> None:
        self.assertEqual(self.job["permissions"], {"actions": "read", "contents": "read"})

    def test_guard_runs_before_anything_else(self) -> None:
        steps = self.job["steps"]
        names = [step.get("name", step.get("uses")) for step in steps]
        guard_index = names.index("Daily guard")
        self.assertEqual(steps[guard_index]["run"], "python daily_guard.py")
        self.assertEqual(steps[guard_index]["id"], "guard")
        for step in steps[:guard_index]:
            self.assertTrue(step["uses"].startswith(("actions/checkout@", "actions/setup-python@")))
        for step in steps[guard_index + 1:]:
            # Every later step is skipped by the guard (the ledger save also runs after a failed bot step).
            self.assertIn("steps.guard.outputs.skip != 'true'", step["if"])
        # Step 33: the bot step, then the ledger saves (the provider ledger, then the Cup's AskNews ledger).
        bot = next(i for i, step in enumerate(steps) if "main.py" in step.get("run", ""))
        self.assertEqual(len(steps) - bot, 3)
        for step in steps[bot + 1:]:
            self.assertTrue(step["uses"].startswith("actions/cache/save@"))
            self.assertTrue(step["if"].startswith("always() && steps.guard.outputs.skip != 'true'"))
        self.assertEqual(steps[bot + 1]["if"], "always() && steps.guard.outputs.skip != 'true'")


if __name__ == "__main__":
    unittest.main()
