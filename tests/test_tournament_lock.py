"""
Offline tests for the tournament allowlist (ALLOWED_PROJECTS in bot_helpers.py).
No network: the subprocess test points HTTP(S) at a dead proxy so any request
that slipped past the lock would fail instead of reaching Metaculus.

Run: uv run python -m unittest discover -s tests -v
"""
import asyncio
import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import offline_env  # noqa: E402, F401  (before main: keeps the real Tavily key out)

from bot_helpers import (  # noqa: E402
    ScoredTournamentRefused,
    require_allowed_project,
    require_allowed_question,
)

SCORED_TARGETS = [33121, "fall-futureeval-2026", "minibench", "market-pulse-26q4", 33022]


class AllowlistTest(unittest.TestCase):
    def setUp(self) -> None:
        patcher = mock.patch.dict(os.environ)
        patcher.start()
        self.addCleanup(patcher.stop)
        os.environ.pop("ALLOW_SCORED_TOURNAMENTS", None)

    def test_allowed_targets(self) -> None:
        for target in [32977, "bot-testing-area", 33108, "metaculus-cup-fall-2026"]:
            require_allowed_project(target)

    def test_scored_targets_refused(self) -> None:
        for target in SCORED_TARGETS:
            with self.subTest(target=target), self.assertRaises(ScoredTournamentRefused):
                require_allowed_project(target)

    def test_allowed_question(self) -> None:
        require_allowed_question("q", 32977, ["bot-testing-area"])
        require_allowed_question("q", 33108, ["metaculus-cup-fall-2026"])
        require_allowed_question("q", 32977, [])

    def test_scored_questions_refused(self) -> None:
        cases = [
            (33121, ["fall-futureeval-2026"]),  # FutureEval
            (32977, ["bot-testing-area", "minibench"]),  # cross-listed
            (33108, ["metaculus-cup-fall-2026", "market-pulse-26q4"]),
            (None, []),  # unknown project: fail closed
        ]
        for project_id, slugs in cases:
            with self.subTest(project_id=project_id, slugs=slugs):
                with self.assertRaises(ScoredTournamentRefused):
                    require_allowed_question("q", project_id, slugs)

    def test_override_env(self) -> None:
        for value in ["", "0", "true", "yes"]:
            os.environ["ALLOW_SCORED_TOURNAMENTS"] = value
            with self.assertRaises(ScoredTournamentRefused):
                require_allowed_project(33121)
        os.environ["ALLOW_SCORED_TOURNAMENTS"] = "1"
        require_allowed_project(33121)
        require_allowed_question("q", 33121, ["fall-futureeval-2026"], allow_override=True)
        # Without allow_override (everything but the automated tournament mode) the
        # override is ignored.
        with self.assertRaises(ScoredTournamentRefused):
            require_allowed_question("q", 33121, ["fall-futureeval-2026"])

    def test_bot_refuses_before_any_work(self) -> None:
        import main
        from forecasting_tools import BinaryQuestion, ForecastBot

        bot = main.polypus(
            publish_reports_to_metaculus=False,
            llms={
                "default": main.free_openrouter_llm(0.3),
                "summarizer": main.free_openrouter_llm(0.3),
                "researcher": "no_research",
                "parser": main.free_openrouter_llm(0.0),
            },
        )
        question = BinaryQuestion(
            question_text="Scored question?",
            id_of_post=1,
            page_url="https://www.metaculus.com/questions/1",
            default_project_id=33121,
            tournament_slugs=["fall-futureeval-2026"],
        )
        with mock.patch.object(
            ForecastBot, "_run_individual_question", side_effect=AssertionError("forecast ran")
        ) as parent:
            reports = asyncio.run(bot.forecast_questions([question], return_exceptions=True))
        self.assertIsInstance(reports[0], ScoredTournamentRefused)
        parent.assert_not_called()


class MainEntryPointTest(unittest.TestCase):
    def run_main(self, *args: str) -> subprocess.CompletedProcess:
        env = {
            k: v for k, v in os.environ.items() if k != "ALLOW_SCORED_TOURNAMENTS"
        }
        env.update(
            METACULUS_TOKEN="offline-test",
            OPENROUTER_API_KEY="offline-test",
            HTTP_PROXY="http://127.0.0.1:9",
            HTTPS_PROXY="http://127.0.0.1:9",
            NO_PROXY="",
        )
        return subprocess.run(
            [sys.executable, "main.py", *args],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )

    def test_tournament_mode_refused(self) -> None:
        result = self.run_main("--mode", "tournament")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("ScoredTournamentRefused", result.stderr)
        self.assertNotIn("Metaculus request 1", result.stderr)


if __name__ == "__main__":
    unittest.main()
