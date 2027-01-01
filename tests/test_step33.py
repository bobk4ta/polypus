"""
Step 33: getting ready for the Spring 2027 season with every scored tournament still locked. Offline tests for
- the seasonal tournament path's lock: a project from TOURNAMENT_PROJECT is used only while TOURNAMENT_ENABLED is
  exactly "true" and only once it checks out as a FutureEval seasonal bot tournament (slug, name, type); every
  other project is refused as before (the allowlist, the MiniBench lock, --post-id / --research-only / --no-post);
- the Cup's project as a setting (CUP_PROJECT), checked the same way; 33108 until it is set;
- the combined check and run (MiniBench and, when on, the tournament; soonest close first; the tournament's
  first claim on shares and minutes; content-free logs);
- the Cup unchanged while the tournament is off, and at one question a day with a smaller reserve when it is on;
- AskNews: per-question and per-run caps, the monthly / seasonal ledger that stops under the plan, a lost
  ledger never read as zero, latest-news only for MiniBench and the Cup.

Run: uv run python -m unittest discover -s tests
"""
import ast
import asyncio
import os
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

import httpx
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import offline_env  # noqa: E402, F401  (before main)

import asknews_budget  # noqa: E402
import bot_helpers  # noqa: E402
import main  # noqa: E402
import minibench  # noqa: E402
import minibench_check  # noqa: E402
import providers  # noqa: E402
import tournament  # noqa: E402
from bot_helpers import (  # noqa: E402
    MiniBenchProjectRefused,
    RunGuards,
    ScoredTournamentRefused,
    require_allowed_project,
    require_allowed_question,
    require_minibench_question,
    require_tournament_question,
)
from forecasting_tools import BinaryQuestion, ForecastBot  # noqa: E402

import test_minibench_step29 as s29  # noqa: E402

UTC = timezone.utc
WORKFLOWS = REPO_ROOT / ".github" / "workflows"
NOW = datetime(2027, 1, 12, 13, 20, tzinfo=UTC)
SECRET = s29.SECRET
SPRING = {"id": 33300, "slug": "spring-futureeval-2027", "name": "Spring 2027 FutureEval Bot Tournament", "type": "tournament"}
FALL_2026 = {"id": 33121, "slug": "fall-futureeval-2026", "name": "Fall 2026 FutureEval Bot Tournament", "type": "tournament"}
CUP_FALL = {"id": 33108, "slug": "metaculus-cup-fall-2026", "name": "Metaculus Cup Fall 2026", "type": "tournament"}
CUP_SPRING = {"id": 33301, "slug": "metaculus-cup-spring-2027", "name": "Metaculus Cup Spring 2027", "type": "tournament"}
MB_ROUND = {"id": 33250, "slug": "minibench", "name": "MiniBench 2027-01-11", "type": "question_series"}
SPRING_PROJECT = tournament.check_tournament_project(SPRING, 33300)


def keep_allowlist(test: unittest.TestCase) -> None:
    saved = dict(bot_helpers.ALLOWED_PROJECTS)

    def restore() -> None:
        bot_helpers.ALLOWED_PROJECTS.clear()
        bot_helpers.ALLOWED_PROJECTS.update(saved)

    test.addCleanup(restore)


# ------------------------------------------------------------------ 1. project checks


class ProjectCheckTest(unittest.TestCase):
    def test_a_seasonal_tournament_checks_out(self) -> None:
        project = tournament.check_tournament_project(SPRING, 33300)
        self.assertEqual((project.id, project.slug, project.test), (33300, "spring-futureeval-2027", False))
        # the measured Fall 2026 project has the same shape (as the API returned it, 2026-12-20)
        self.assertEqual(tournament.check_tournament_project(FALL_2026, 33121).id, 33121)
        for season in ("summer", "fall"):
            meta = {**SPRING, "slug": f"{season}-futureeval-2027", "name": f"{season.title()} 2027 FutureEval Bot Tournament"}
            tournament.check_tournament_project(meta, 33300)

    def test_anything_else_is_refused(self) -> None:
        bad = [
            None, {},
            {**SPRING, "id": 33301},  # not the configured project
            {**SPRING, "id": True},
            {**SPRING, "id": "33300"},
            {**SPRING, "type": "question_series"},
            {**SPRING, "type": None},
            {**SPRING, "slug": "spring-futureeval-2026"},  # year differs from the name
            {**SPRING, "slug": "fall-futureeval-2027"},  # season differs
            {**SPRING, "slug": "spring-futureeval-2027-x"},
            {**SPRING, "slug": "spring-aib-2027"},
            {**SPRING, "name": "Spring 2027 FutureEval"},
            {**SPRING, "name": "spring 2027 FutureEval Bot Tournament"},
            {**MB_ROUND, "id": 33300},
            {**CUP_SPRING, "id": 33300},
            {"id": 33300, "slug": "market-pulse-27q1", "name": "Market Pulse 27Q1", "type": "tournament"},
            {"id": 32977, "slug": "fall-futureeval-2026", "name": "Fall 2026 FutureEval Bot Tournament", "type": "tournament"},
        ]
        for meta in bad:
            configured = 32977 if meta and meta.get("id") == 32977 else 33300
            with self.subTest(meta=meta), self.assertRaises(tournament.ProjectRefused):
                tournament.check_tournament_project(meta, configured)

    def test_cup_checks(self) -> None:
        self.assertEqual(tournament.check_cup_project(CUP_FALL, 33108).slug, "metaculus-cup-fall-2026")  # as the API returns it
        self.assertEqual(tournament.check_cup_project(CUP_SPRING, 33301).id, 33301)
        for meta in (SPRING, FALL_2026, MB_ROUND, {**CUP_SPRING, "type": "question_series"},
                     {**CUP_SPRING, "name": "Metaculus Cup Fall 2027"}, {**CUP_SPRING, "id": 33302}):
            with self.subTest(meta=meta), self.assertRaises(tournament.ProjectRefused):
                tournament.check_cup_project(meta, 33301)

    def test_settings(self) -> None:
        self.assertIsNone(tournament.project_setting(None))
        self.assertIsNone(tournament.project_setting("  "))
        self.assertEqual(tournament.project_setting(" 33300 "), 33300)
        for value in ("abc", "33300;1", "-1", "33300x", "spring-futureeval-2027"):
            with self.subTest(value=value), self.assertRaises(tournament.ProjectRefused):
                tournament.project_setting(value)
        self.assertTrue(tournament.enabled({"TOURNAMENT_ENABLED": "true"}))
        for value in (None, "", "True", "1", "yes", "false", "on"):
            env = {} if value is None else {"TOURNAMENT_ENABLED": value}
            self.assertFalse(tournament.enabled(env), value)
        self.assertTrue(tournament.minibench_enabled({}))
        self.assertTrue(tournament.minibench_enabled({"MINIBENCH_ENABLED": "true"}))
        self.assertFalse(tournament.minibench_enabled({"MINIBENCH_ENABLED": ""}))
        self.assertFalse(tournament.minibench_enabled({"MINIBENCH_ENABLED": "false"}))


# ------------------------------------------------------------------ 2. the lock


class LockTest(unittest.TestCase):
    def setUp(self) -> None:
        keep_allowlist(self)
        patcher = mock.patch.dict(os.environ)
        patcher.start()
        self.addCleanup(patcher.stop)
        os.environ.pop("ALLOW_SCORED_TOURNAMENTS", None)

    def test_tournament_question_only_of_the_checked_project(self) -> None:
        require_tournament_question("q", 33300, ["spring-futureeval-2027"], SPRING_PROJECT)
        require_tournament_question("q", 33300, [], SPRING_PROJECT)
        refused = [
            (33300, ["spring-futureeval-2027", "minibench"], SPRING_PROJECT),  # cross-listed
            (33300, ["spring-futureeval-2027", "metaculus-cup-spring-2027"], SPRING_PROJECT),
            (33121, ["fall-futureeval-2026"], SPRING_PROJECT),  # another season
            (None, ["spring-futureeval-2027"], SPRING_PROJECT),
            (33300, ["spring-futureeval-2027"], None),  # no checked project
            (33108, ["metaculus-cup-fall-2026"], tournament.Project(33108, "metaculus-cup-fall-2026", "Metaculus Cup Fall 2026")),
            (33108, ["fall-futureeval-2026"], tournament.Project(33108, "fall-futureeval-2026",
                                                                 "Fall 2026 FutureEval Bot Tournament")),  # allowlisted id
            (32977, ["bot-testing-area"], tournament.Project(32977, "bot-testing-area", "x")),  # not the stand-in
            (33250, ["minibench"], tournament.Project(33250, "minibench", "MiniBench")),
            (33300, ["spring-futureeval-2027"], tournament.Project(33300, "spring-futureeval-2027", "made up")),
        ]
        for default_id, slugs, project in refused:
            with self.subTest(default_id=default_id, slugs=slugs, project=project), self.assertRaises(ScoredTournamentRefused):
                require_tournament_question("q", default_id, slugs, project)

    def test_the_live_check_stand_in_is_bot_testing_area_only(self) -> None:
        require_tournament_question("q", 32977, ["bot-testing-area"], tournament.TEST_STAND_IN)
        for default_id, slugs in ((33300, ["spring-futureeval-2027"]), (32977, ["bot-testing-area", "minibench"]),
                                  (33108, ["metaculus-cup-fall-2026"])):
            with self.subTest(default_id=default_id), self.assertRaises(ScoredTournamentRefused):
                require_tournament_question("q", default_id, slugs, tournament.TEST_STAND_IN)

    def test_everything_else_stays_refused_as_before(self) -> None:
        for target in (33300, "spring-futureeval-2027", 33121, "fall-futureeval-2026", "minibench", 33301):
            with self.subTest(target=target), self.assertRaises(ScoredTournamentRefused):
                require_allowed_project(target)
        for default_id, slugs in ((33300, ["spring-futureeval-2027"]), (33121, ["fall-futureeval-2026"])):
            with self.assertRaises(ScoredTournamentRefused):
                require_allowed_question("q", default_id, slugs)
            with self.assertRaises(ScoredTournamentRefused):
                require_minibench_question("q", default_id, slugs, "minibench", 33250)
        self.assertEqual(bot_helpers.ALLOWED_PROJECTS, {32977: "bot-testing-area", 33108: "metaculus-cup-fall-2026"})
        with self.assertRaises(MiniBenchProjectRefused):
            bot_helpers.minibench_project_id(SPRING)

    def test_the_cup_project_setting(self) -> None:
        bot_helpers.set_cup_project(tournament.check_cup_project(CUP_SPRING, 33301))
        self.assertEqual(bot_helpers.ALLOWED_PROJECTS, {32977: "bot-testing-area", 33301: "metaculus-cup-spring-2027"})
        require_allowed_project(33301)
        require_allowed_question("q", 33301, ["metaculus-cup-spring-2027"])
        with self.assertRaises(ScoredTournamentRefused):
            require_allowed_question("q", 33108, ["metaculus-cup-fall-2026"])
        for project in (tournament.TEST_STAND_IN, SPRING_PROJECT,
                        tournament.Project(33121, "metaculus-cup-fall-2026", "Metaculus Cup Fall 2026"),
                        tournament.Project(33302, "metaculus-cup-spring-2027", "Metaculus Cup Fall 2027")):
            with self.subTest(project=project), self.assertRaises(ScoredTournamentRefused):
                bot_helpers.set_cup_project(project)

    def make_bot(self) -> main.polypus:
        return main.polypus(
            publish_reports_to_metaculus=False,
            llms={"default": main.free_openrouter_llm(0.3), "summarizer": main.free_openrouter_llm(0.3),
                  "researcher": "no_research", "parser": main.free_openrouter_llm(0.0)},
        )

    def question(self, project_id: int, slugs: list[str], forecast: bool = False) -> BinaryQuestion:
        return BinaryQuestion(question_text=f"{SECRET}?", id_of_post=5, page_url="https://www.metaculus.com/questions/5",
                              default_project_id=project_id, tournament_slugs=slugs, already_forecasted=forecast)

    def test_the_bot_refuses_before_any_work(self) -> None:
        cases = [
            (None, self.question(33300, ["spring-futureeval-2027"])),  # the tournament path without a checked project
            (SPRING_PROJECT, self.question(33121, ["fall-futureeval-2026"])),
            (SPRING_PROJECT, self.question(33300, ["spring-futureeval-2027", "minibench"])),
        ]
        for project, question in cases:
            bot = self.make_bot()
            bot.minibench_target, bot.tournament_project = "tournament", project
            with self.subTest(project=project), mock.patch.object(
                    ForecastBot, "_run_individual_question", side_effect=AssertionError("forecast ran")) as parent:
                reports = asyncio.run(bot.forecast_questions([question], return_exceptions=True))
            self.assertIsInstance(reports[0], ScoredTournamentRefused)
            parent.assert_not_called()
        # Off the tournament path (the Cup, --post-id) the same question is refused by the allowlist.
        bot = self.make_bot()
        with mock.patch.object(ForecastBot, "_run_individual_question", side_effect=AssertionError("ran")):
            reports = asyncio.run(bot.forecast_questions([self.question(33300, ["spring-futureeval-2027"])],
                                                         return_exceptions=True))
        self.assertIsInstance(reports[0], ScoredTournamentRefused)

    def test_one_forecast_per_tournament_question(self) -> None:
        bot = self.make_bot()
        bot.minibench_target, bot.tournament_project = "tournament", SPRING_PROJECT
        with mock.patch.object(ForecastBot, "_run_individual_question", side_effect=AssertionError("ran")) as parent:
            reports = asyncio.run(bot.forecast_questions([self.question(33300, ["spring-futureeval-2027"], forecast=True)],
                                                         return_exceptions=True))
        self.assertIsInstance(reports[0], main.MiniBenchAlreadyForecast)
        parent.assert_not_called()
        with mock.patch.object(ForecastBot, "_run_individual_question", return_value="ok") as parent:
            asyncio.run(bot.forecast_questions([self.question(33300, ["spring-futureeval-2027"])], return_exceptions=True))
        parent.assert_called_once()

    def run_main(self, *args: str) -> subprocess.CompletedProcess:
        env = {k: v for k, v in os.environ.items() if k != "ALLOW_SCORED_TOURNAMENTS"}
        env.update(METACULUS_TOKEN="offline-test", OPENROUTER_API_KEY="offline-test", HTTP_PROXY="http://127.0.0.1:9",
                   HTTPS_PROXY="http://127.0.0.1:9", NO_PROXY="", TOURNAMENT_ENABLED="true", TOURNAMENT_PROJECT="33300")
        return subprocess.run([sys.executable, "main.py", *args], cwd=REPO_ROOT, env=env, capture_output=True, text=True,
                              timeout=120)

    def test_no_preview_or_single_question_on_the_tournament_path(self) -> None:
        for extra in (["--post-id", "5"], ["--no-post"], ["--post-id", "5", "--research-only"]):
            with self.subTest(extra=extra):
                result = self.run_main("--mode", "minibench", "--minibench-target", "tournament-test", *extra)
                self.assertEqual(result.returncode, 2)
        result = self.run_main("--mode", "metaculus_cup", "--minibench-target", "tournament-test")
        self.assertEqual(result.returncode, 2)
        # --post-id on a tournament question stays refused by the allowlist, whatever the tournament variables say.
        self.assertEqual(main.scored_override_allowed("minibench", None, False), False)


# ------------------------------------------------------------------ 3. the check


class FakeCheckMetaculus:
    def __init__(self, listings: dict[str, list[dict]], project_meta: dict | None = None, me: int = 7) -> None:
        self.listings = listings
        self.project_meta = project_meta
        self.me = me
        self.paths: list[tuple[str, dict]] = []
        self.requests = 0

    def get(self, path, params=None):
        self.requests += 1
        self.paths.append((path, dict(params or {})))
        if path.startswith("/projects/tournaments/"):
            if self.project_meta is None:
                raise minibench.HttpFailure("HTTP404")
            return self.project_meta
        if path == "/users/me":
            return {"id": self.me}
        if path == "/comments/":
            return {"results": []}
        raise AssertionError(path)

    def open_posts(self, target, pages=3):
        self.paths.append(("open_posts", {"tournaments": target}))
        return self.listings.get(str(target), [])


def post(post_id: int, project: dict, close_in_min: int = 120, forecast: bool = False) -> dict:
    history = [{"start_time": (NOW - timedelta(hours=1)).timestamp()}] if forecast else []
    return {"id": post_id, "title": f"{SECRET} post", "projects": {"default_project": project},
            "question": {"id": post_id + 100000, "title": f"{SECRET} q", "open_time": (NOW - timedelta(minutes=30)).isoformat(),
                         "scheduled_close_time": (NOW + timedelta(minutes=close_in_min)).isoformat(),
                         "actual_close_time": None, "my_forecasts": {"history": history, "latest": None}}}


class FakeGitHub:
    def __init__(self, used: int) -> None:
        self.used = used

    def cup_runs(self):
        return []

    def is_public(self):
        return False

    def month_runs(self, now):
        start = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
        return [{"status": "completed", "conclusion": "success", "run_started_at": start.isoformat(),
                 "updated_at": (start + timedelta(minutes=self.used)).isoformat()}] if self.used else []


class CheckTest(unittest.TestCase):
    LISTINGS = {"minibench": [post(50001, MB_ROUND, 100), post(50002, MB_ROUND, 40)],
                "33300": [post(60001, SPRING, 70), post(60002, {**SPRING, "id": 33121}, 30)]}

    def decide(self, env: dict, meta: dict | None = SPRING, github=None, target="minibench"):
        fake = FakeCheckMetaculus(self.LISTINGS, meta)
        log = minibench.SafeLog(clock=lambda: NOW)
        out = minibench_check.decide(NOW, target, github, fake, log, env=env)
        return out, fake, log

    def test_tournament_off_lists_minibench_only(self) -> None:
        for env in ({}, {"TOURNAMENT_ENABLED": "True", "TOURNAMENT_PROJECT": "33300"},
                    {"TOURNAMENT_ENABLED": "false", "TOURNAMENT_PROJECT": "33300"}):
            out, fake, log = self.decide(env)
            self.assertEqual(out["run"], "true")
            self.assertNotIn("33300", [p.get("tournaments") for _, p in fake.paths])
            self.assertFalse(any(path.startswith("/projects/") for path, _ in fake.paths))
            self.assertTrue(any("check-tournament state=off" in line for line in log.lines))
            self.assertIn("to_forecast_posts=50002,50001", next(line for line in log.lines if "check-metaculus" in line))

    def test_tournament_on_after_the_project_checks_out(self) -> None:
        out, fake, log = self.decide({"TOURNAMENT_ENABLED": "true", "TOURNAMENT_PROJECT": "33300"})
        self.assertEqual(out["run"], "true")
        self.assertIn(("/projects/tournaments/33300/", {}), fake.paths)
        line = next(line for line in log.lines if "check-metaculus" in line)
        # soonest close first across both; the post of another project listed in the tournament is dropped
        self.assertIn("to_forecast_posts=50002,60001,50001", line)
        self.assertIn("tournament_to_forecast=1", line)
        self.assertTrue(any("dropped_other_project=1" in line for line in log.lines))
        for line in log.lines:
            self.assertNotIn(SECRET, line)

    def test_a_refused_project_skips_the_tournament_only(self) -> None:
        for env, meta in (({"TOURNAMENT_ENABLED": "true"}, SPRING),
                          ({"TOURNAMENT_ENABLED": "true", "TOURNAMENT_PROJECT": "33300"}, {**MB_ROUND, "id": 33300}),
                          ({"TOURNAMENT_ENABLED": "true", "TOURNAMENT_PROJECT": "33300"}, None),
                          ({"TOURNAMENT_ENABLED": "true", "TOURNAMENT_PROJECT": "spring"}, SPRING),
                          ({"TOURNAMENT_ENABLED": "true", "TOURNAMENT_PROJECT": "33121"}, SPRING)):
            out, fake, log = self.decide(env, meta)
            self.assertNotIn("33300", [p.get("tournaments") for _, p in fake.paths])
            self.assertTrue(any("check-tournament state=refused" in line for line in log.lines), log.lines)
            self.assertEqual(out["run"], "true")  # MiniBench goes on

    def test_minibench_off_tournament_on(self) -> None:
        out, fake, log = self.decide({"MINIBENCH_ENABLED": "false", "TOURNAMENT_ENABLED": "true", "TOURNAMENT_PROJECT": "33300"})
        self.assertEqual([p["tournaments"] for path, p in fake.paths if path == "open_posts"], ["33300"])
        out, fake, log = self.decide({"MINIBENCH_ENABLED": "false"})
        self.assertEqual(out["reason"], "nothing-enabled")

    def test_the_live_checks(self) -> None:
        out, fake, log = self.decide({}, target="tournament-test")
        self.assertEqual([p["tournaments"] for path, p in fake.paths if path == "open_posts"], ["bot-testing-area"])
        out, fake, log = self.decide({"TOURNAMENT_ENABLED": "true", "TOURNAMENT_PROJECT": "33300"}, target="bot-testing-area")
        self.assertEqual([p["tournaments"] for path, p in fake.paths if path == "open_posts"], ["bot-testing-area"])

    def test_minutes_kept_for_the_tournament(self) -> None:
        env = {"TOURNAMENT_ENABLED": "true", "TOURNAMENT_PROJECT": "33300"}
        # Plenty of the month left: both run, MiniBench within what is beyond the tournament's reserve.
        out, _, log = self.decide(env, github=FakeGitHub(0))
        self.assertEqual(out["run"], "true")
        left = minibench.forecasting_minutes_left(0, NOW) - 1
        self.assertEqual(int(out["minibench_budget_minutes"]), max(0, min(45, left - tournament.minutes_reserve(NOW, 1))))
        # Only MiniBench to do and the month's minutes all kept for the tournament: no run.
        listings = {"minibench": self.LISTINGS["minibench"], "33300": []}
        fake = FakeCheckMetaculus(listings, SPRING)
        log = minibench.SafeLog(clock=lambda: NOW)
        out = minibench_check.decide(NOW, "minibench", FakeGitHub(600), fake, log, env=env)
        self.assertEqual(out["reason"], "actions-minutes-kept-for-tournament")
        # Tournament off: the same month's minutes go to MiniBench as before.
        out = minibench_check.decide(NOW, "minibench", FakeGitHub(600), FakeCheckMetaculus(listings), log, env={})
        self.assertEqual(out["run"], "true")
        self.assertEqual(out["budget_minutes"], out["minibench_budget_minutes"])


# ------------------------------------------------------------------ 4. the combined run


def tournament_question(post_id: int) -> BinaryQuestion:
    return BinaryQuestion(
        question_text=f"{SECRET} title {post_id}?", id_of_post=post_id, id_of_question=post_id + 100000,
        page_url=f"https://www.metaculus.com/questions/{post_id}", default_project_id=33300,
        tournament_slugs=["spring-futureeval-2027"], resolution_criteria=f"{SECRET} rc", fine_print="fp",
    )


def listing(post_id: int, project: dict, close_in_min: int) -> dict:
    return {"id": post_id, "title": f"{SECRET} post", "projects": {"default_project": project},
            "question": {"id": post_id + 100000, "title": f"{SECRET} q", "open_time": (s29.NOW - timedelta(minutes=20)).isoformat(),
                         "scheduled_close_time": (s29.NOW + timedelta(minutes=close_in_min)).isoformat(),
                         "actual_close_time": None, "my_forecasts": {"history": [], "latest": None}}}


class CombinedRunTest(unittest.TestCase):
    """run_minibench with the real bot, fake Metaculus and providers: MiniBench and the tournament together."""

    def setUp(self) -> None:
        s29.restore_patches(self)
        env = mock.patch.dict(os.environ, s29.KEYS)
        env.start()
        self.addCleanup(env.stop)
        self.fake = s29.FakeProviders()
        self.posted: list[int] = []
        self.listed: list[str] = []
        self.locks: list[str] = []

    def run_both(self, mb_posts, t_posts, project=SPRING_PROJECT, target="minibench", minibench_budget=None, ledger=None,
            asknews=None, question_minutes=None):
        bot, guards = s29.build_bot(self.fake, ledger=ledger or s29.ledger_with(), forecasts=[])
        guards.providers.off["openrouter"] = "test"  # offline, OpenRouter can only fail
        mb_project = s29.MB_PROJECT

        def get(client, path, params=None):
            params = params or {}
            if path == "/users/me":
                return {"id": 7}
            if path == "/posts/" and "forecaster_id" in params:
                return {"results": [], "next": None}
            if path == "/posts/" and isinstance(params.get("statuses"), list):
                return {"results": [], "next": None}
            if path == "/posts/":
                self.listed.append(str(params["tournaments"]))
                source = mb_posts if params["tournaments"] in ("minibench", "bot-testing-area") and target != "tournament-test" else t_posts
                return {"results": [p for p in source if p["id"] not in self.posted], "next": None}
            raise AssertionError(path)

        async def publish(report, client, guards_, me, pending, log, sleep=None):
            self.posted.append(report.question.id_of_post)
            return True

        class Client:
            def get_question_by_post_id(self_, post_id):
                if post_id >= 60000:
                    return tournament_question(post_id)
                if target == "tournament-test":
                    return s29.mb_question(post_id, "bot-testing-area")
                return s29.mb_question(post_id)

        real_lock = main.require_tournament_question

        def lock(*args, **kwargs):
            self.locks.append(str(args[1]))
            return real_lock(*args, **kwargs)

        log = minibench.SafeLog(clock=lambda: s29.NOW)
        clock = iter(range(0, 100_000, 60))
        with mock.patch.object(main, "_metaculus_get", get), mock.patch.object(main, "publish_minibench_forecast", publish), \
                mock.patch.object(main, "require_tournament_question", lock), \
                mock.patch.object(minibench, "ROUND_QUESTIONS", max(1, len(mb_posts))):
            stats = asyncio.run(main.run_minibench(
                bot, Client(), guards, target, 45, log, minibench.PendingComments(None), minibench.SearchLedger(None),
                now=lambda: s29.NOW, clock=lambda: float(next(clock)), sleep=lambda s: None, cup_active=lambda: False,
                tournament_project=project, minibench_budget_minutes=minibench_budget, asknews=asknews,
                question_minutes=question_minutes,
            ))
        self.assertTrue(mb_project)
        return stats, log, bot, guards

    def test_soonest_close_first_across_both_and_each_through_its_own_lock(self) -> None:
        mb = [listing(46901, s29.MB_PROJECT, 150), listing(46902, s29.MB_PROJECT, 50)]
        tq = [listing(60001, SPRING, 90)]
        stats, log, _, _ = self.run_both(mb, tq)
        self.assertEqual(self.posted, [46902, 60001, 46901])
        self.assertEqual(stats.by_source, {"minibench": 2, "tournament": 1})
        self.assertEqual(self.locks, ["33300"])  # only the tournament question went through the tournament lock
        done = [line for line in log.lines if " question-done " in line]
        self.assertTrue(done[1].endswith("source=tournament"))
        self.assertIn("seasonal tournament on", stats.markdown())
        for line in log.lines:
            self.assertNotIn(SECRET, line)
            self.assertNotIn("Probability", line)

    def test_only_tournament_questions_minutes_are_kept(self) -> None:  # step 34
        kept = minibench.QuestionMinutes(None)
        stats, _, _, _ = self.run_both([listing(46909, s29.MB_PROJECT, 150)], [listing(60007, SPRING, 90)], question_minutes=kept)
        self.assertEqual(stats.by_source, {"minibench": 1, "tournament": 1})
        self.assertEqual(len(kept.minutes), 1)
        self.assertGreater(kept.minutes[0], 0)

    def test_without_a_project_the_tournament_is_not_listed(self) -> None:
        mb = [listing(46903, s29.MB_PROJECT, 150)]
        stats, log, _, _ = self.run_both(mb, [listing(60002, SPRING, 90)], project=None)
        self.assertEqual(self.posted, [46903])
        self.assertEqual(set(self.listed), {"minibench"})
        self.assertEqual(stats.tournament, "off")

    def test_a_tournament_post_of_another_project_is_never_selected(self) -> None:
        stats, log, _, _ = self.run_both([], [listing(60003, {**SPRING, "id": 33121}, 90)])
        self.assertEqual(self.posted, [])
        self.assertTrue(any("tournament-posts-dropped other_project=1" in line for line in log.lines))

    def test_the_tournament_gets_the_full_target_and_minibench_leaves_its_reserve(self) -> None:
        stats, log, bot, guards = self.run_both([listing(46904, s29.MB_PROJECT, 150)], [listing(60004, SPRING, 50)])
        done = {line.split(" post=")[1].split(" ")[0]: line for line in log.lines if " question-done " in line}
        self.assertIn("target=6", done["60004"])  # step 36
        self.assertIn("target=4", done["46904"])
        # After the run the caps are the shared shares again (the last MiniBench question had them less the reserve).
        self.assertEqual(guards.providers.day_caps["gemini-3.6-flash"], tournament.SHARED.requests["gemini-3.6-flash"])
        self.assertEqual(guards.providers.day_token_caps[main.GROQ_QUOTA], tournament.SHARED.groq_tokens)

    def test_each_question_forecasts_under_its_own_caps(self) -> None:
        seen: dict[int, tuple[int, int]] = {}
        real = main.polypus.forecast_questions

        async def spy(bot, questions, return_exceptions=False):
            caps = bot.run_guards.providers
            seen[questions[0].id_of_post] = (caps.day_caps["gemini-3.6-flash"], caps.day_token_caps[main.GROQ_QUOTA])
            return await real(bot, questions, return_exceptions=return_exceptions)

        with mock.patch.object(main.polypus, "forecast_questions", spy):
            self.run_both([listing(46908, s29.MB_PROJECT, 150)], [listing(60006, SPRING, 50)])
        reserve = tournament.share_reserve(s29.NOW, 0)
        self.assertEqual(seen[60006], (tournament.SHARED.requests["gemini-3.6-flash"], tournament.SHARED.groq_tokens))
        self.assertEqual(seen[46908], (tournament.SHARED.requests["gemini-3.6-flash"] - reserve.requests["gemini-3.6-flash"],
                                       tournament.SHARED.groq_tokens - reserve.groq_tokens))

    def test_minutes_kept_for_the_tournament_postpone_minibench_only(self) -> None:
        stats, log, _, _ = self.run_both([listing(46905, s29.MB_PROJECT, 30)], [listing(60005, SPRING, 150)], minibench_budget=5)
        self.assertEqual(self.posted, [60005])
        self.assertEqual(stats.postponed, [46905])
        self.assertEqual(stats.postponed_why, {"minutes-kept-for-tournament": 1})

    def test_the_tournament_live_check_runs_on_bot_testing_area(self) -> None:
        stats, log, _, _ = self.run_both([], [listing(46906, {"id": 32977, "slug": "bot-testing-area"}, 90)],
                                    project=None, target="tournament-test")
        self.assertEqual(self.posted, [46906])
        self.assertEqual(self.listed[0], "bot-testing-area")
        self.assertEqual(self.locks, ["32977"])
        self.assertEqual(stats.by_source, {"tournament": 1})
        self.assertEqual(stats.tournament, "test")

    def test_minibench_alone_is_as_before(self) -> None:
        stats, log, _, guards = self.run_both([listing(46907, s29.MB_PROJECT, 150)], [], project=None)
        self.assertEqual(guards.providers.day_caps, dict(minibench.SHARES))
        self.assertEqual(guards.providers.day_token_caps, {main.GROQ_QUOTA: minibench.GROQ_TOKENS_PER_DAY})
        self.assertEqual(guards.providers.azure_usd_day_cap, minibench.AZURE_USD_PER_DAY)
        self.assertEqual(self.locks, [])


# ------------------------------------------------------------------ 5. shares, the Cup


class SharesTest(unittest.TestCase):
    def test_the_shared_shares_are_minibench_plus_what_the_cup_frees(self) -> None:
        for quota, cup in tournament.CUP_DAY_CAPS_WITH_TOURNAMENT.items():
            self.assertLessEqual(cup, providers.QUOTAS[quota].per_day, quota)
            if quota in ("groq-qwen3.8-27b", "azure-gpt-5-mini"):
                continue  # backstops; tokens and dollars bind
            self.assertEqual(tournament.SHARED.requests[quota] + cup,
                             minibench.SHARES[quota] + providers.QUOTAS[quota].per_day, quota)
        self.assertEqual(tournament.SHARED.groq_tokens + 4 * minibench.GROQ_TOKENS_PER_DRAFT_WORST,
                         minibench.GROQ_TOKENS_PER_DAY + 12 * minibench.GROQ_TOKENS_PER_DRAFT_WORST)
        self.assertLessEqual(tournament.SHARED.groq_tokens + 4 * 7_500 + 7_500, 200_000)
        self.assertEqual(tournament.SHARED.azure_usd_day, minibench.AZURE_USD_PER_DAY)  # the credit is not stretched
        self.assertLessEqual(tournament.SHARED.exa_month + 31 * tournament.CUP_EXA_PER_DAY_WITH_TOURNAMENT, 2_500)
        self.assertEqual(tournament.SHARED.exa_month + 31 * 2, minibench.EXA_SEARCHES_PER_MONTH + 31 * 6)
        self.assertEqual(tournament.SHARED.tavily_month + 31 * 3, minibench.TAVILY_SEARCHES_PER_MONTH + 31 * 9)

    def test_the_reserve_shrinks_through_the_day_and_month(self) -> None:
        morning = tournament.share_reserve(datetime(2027, 1, 12, 0, 30, tzinfo=UTC), 0)
        evening = tournament.share_reserve(datetime(2027, 1, 12, 23, 0, tzinfo=UTC), 0)
        self.assertGreater(morning.requests["openrouter"], evening.requests["openrouter"])
        self.assertGreater(morning.groq_tokens, evening.groq_tokens)
        self.assertEqual(tournament.share_reserve(datetime(2027, 1, 12, 23, 0, tzinfo=UTC), 2).requests["openrouter"], 3)
        self.assertGreater(tournament.share_reserve(datetime(2027, 1, 2, tzinfo=UTC), 0).exa,
                           tournament.share_reserve(datetime(2027, 1, 30, tzinfo=UTC), 0).exa)
        # a whole day's reserve never takes more than the shared share
        for quota, n in morning.requests.items():
            self.assertLess(n, tournament.SHARED.requests[quota], quota)
        self.assertLess(morning.azure_usd, tournament.SHARED.azure_usd_day)

    def test_minutes_reserve(self) -> None:
        self.assertEqual(tournament.minutes_reserve(datetime(2027, 1, 31, 23, 59, tzinfo=UTC), 2), 17)  # 8 x (2 + 4/1440), up
        self.assertGreater(tournament.minutes_reserve(datetime(2027, 1, 1, tzinfo=UTC), 0), 900)

    def test_configure_without_the_tournament_is_unchanged(self) -> None:
        registry = providers.ProviderRegistry(env={})
        guards = RunGuards(providers=registry, max_llm_calls=1, max_metaculus_requests=1, max_exa_searches=30,
                           max_tavily_searches=45)
        counted = minibench.count_usage([], NOW, None, {}, 0, 0.0, 100, 10)
        main.configure_minibench_quotas(guards, counted, minibench.SearchLedger(None), NOW)
        self.assertEqual(registry.day_caps, dict(minibench.SHARES))
        self.assertEqual(registry.day_token_caps, {main.GROQ_QUOTA: minibench.GROQ_TOKENS_PER_DAY})
        self.assertEqual(registry.azure_usd_day_cap, minibench.AZURE_USD_PER_DAY)
        self.assertEqual((guards.max_exa_searches, guards.max_tavily_searches), (30, 45))
        # With the shared shares and a reserve, the run's own caps are never raised by a later call.
        guards.max_exa_searches, guards.max_tavily_searches = 30, 45
        caps = main.configure_minibench_quotas(guards, counted, minibench.SearchLedger(None), NOW, shares=tournament.SHARED,
                                               reserve=tournament.Reserve(requests={"openrouter": 30}, exa=2_300))
        self.assertEqual(caps, (30, 45))
        self.assertEqual(registry.day_caps["openrouter"], 2)
        self.assertEqual(guards.max_exa_searches, 0)
        main.configure_minibench_quotas(guards, counted, minibench.SearchLedger(None), NOW, shares=tournament.SHARED,
                                        run_caps=caps)
        self.assertEqual(guards.max_exa_searches, 30)

    def test_cup_settings(self) -> None:
        self.assertEqual(main.cup_run_settings({}, 3), (3, None))
        self.assertEqual(main.cup_run_settings({"CUP_QUESTIONS_WITH_TOURNAMENT": "2"}, 3), (3, None))
        self.assertEqual(main.cup_run_settings({"TOURNAMENT_ENABLED": "True"}, 3), (3, None))
        questions, caps = main.cup_run_settings({"TOURNAMENT_ENABLED": "true"}, 3)
        self.assertEqual((questions, caps), (1, tournament.CUP_DAY_CAPS_WITH_TOURNAMENT))
        self.assertEqual(main.cup_run_settings({"TOURNAMENT_ENABLED": "true", "CUP_QUESTIONS_WITH_TOURNAMENT": "2"}, 3)[0], 2)
        self.assertEqual(main.cup_run_settings({"TOURNAMENT_ENABLED": "true", "CUP_QUESTIONS_WITH_TOURNAMENT": "9"}, 3)[0], 3)
        self.assertEqual(main.cup_run_settings({"TOURNAMENT_ENABLED": "true", "CUP_QUESTIONS_WITH_TOURNAMENT": "x"}, 3)[0], 1)


class CupUnchangedTest(unittest.TestCase):
    def test_the_cup_workflow_keeps_its_values_with_the_variables_unset(self) -> None:
        cup = yaml.safe_load((WORKFLOWS / "run_bot_on_metaculus_cup.yaml").read_text())
        steps = cup["jobs"]["forecast_job"]["steps"]
        run = next(s for s in steps if s.get("name") == "Run bot")
        env = run["env"]
        self.assertEqual(run["run"].strip(), "uv run python main.py --mode metaculus_cup")
        self.assertEqual(env["MAX_QUESTIONS_PER_RUN"], "3")
        self.assertEqual(env["CUP_PROJECT"], "${{ vars.CUP_PROJECT }}")
        self.assertEqual(env["TOURNAMENT_ENABLED"], "${{ vars.TOURNAMENT_ENABLED }}")
        self.assertNotIn("ALLOW_SCORED_TOURNAMENTS", env)
        # The provider ledger's cache is untouched (its path list decides its version); AskNews has its own.
        restore = next(s for s in steps if s.get("name") == "Restore provider usage ledger")
        self.assertEqual(restore["with"]["path"], ".provider_usage.json")
        self.assertEqual(restore["with"]["restore-keys"], "provider-usage-")
        self.assertEqual(cup[True]["schedule"], [{"cron": "17 10 * * *"}])  # YAML reads "on" as True

    def test_the_cup_target_is_33108_until_cup_project_is_set(self) -> None:
        self.assertEqual(tournament.DEFAULT_CUP_PROJECT, 33108)
        self.assertEqual(bot_helpers.ALLOWED_PROJECTS.get(33108), "metaculus-cup-fall-2026")
        source = (REPO_ROOT / "main.py").read_text()
        self.assertNotIn("CURRENT_METACULUS_CUP_ID", source)  # the Cup's project comes from the setting
        self.assertIn("configured_cup != tournament.DEFAULT_CUP_PROJECT", source)  # 33108: no extra request


# ------------------------------------------------------------------ 6. AskNews


def account(kind: str = "minibench", used=None, allotment=None, ledger=None, todo=None, now=NOW):
    ledger = ledger or asknews_budget.Ledger(None)
    allotment = allotment or asknews_budget.ALLOTMENTS["workflow"]
    used = used or asknews_budget.Used(0, 0, 0, 0, "ledger")
    acc = asknews_budget.Account(ledger, allotment, used, now_fn=lambda: now)
    acc.set_question(kind, todo)
    return acc


class AskNewsBudgetTest(unittest.TestCase):
    def test_the_stops_are_inside_the_plan_and_the_allotments_add_up_to_them(self) -> None:
        a = asknews_budget
        self.assertLess(a.STOP_CALLS_PER_MONTH, a.PLAN_CALLS_PER_MONTH)
        self.assertLess(a.STOP_CALLS_PER_SEASON, a.PLAN_CALLS_PER_SEASON)
        self.assertLess(a.STOP_TOKENS_PER_SEASON, a.PLAN_TOKENS)
        self.assertEqual(sum(x.calls_month for x in a.ALLOTMENTS.values()), a.STOP_CALLS_PER_MONTH)
        self.assertEqual(sum(x.calls_season for x in a.ALLOTMENTS.values()), a.STOP_CALLS_PER_SEASON)
        self.assertEqual(sum(x.tokens_month for x in a.ALLOTMENTS.values()), a.STOP_TOKENS_PER_MONTH)
        self.assertEqual(sum(x.tokens_season for x in a.ALLOTMENTS.values()), a.STOP_TOKENS_PER_SEASON)
        # the expected month fits: tournament ~110 x 6, MiniBench ~130 x 1 in the workflow; the Cup 31 x 1
        self.assertLessEqual(110 * a.PER_QUESTION["tournament"] + 130 * a.PER_QUESTION["minibench"],
                             a.ALLOTMENTS["workflow"].calls_month)
        self.assertLessEqual(31 * a.PER_QUESTION["cup"], a.ALLOTMENTS["cup"].calls_month)
        self.assertEqual(a.PER_QUESTION["tournament"], bot_helpers.ASKNEWS_LATEST_NEWS_COST + bot_helpers.ASKNEWS_ARCHIVE_COST)
        self.assertLessEqual(a.PER_QUESTION["tournament"], main.MAX_ASKNEWS_CALLS_PER_QUESTION)
        self.assertEqual(a.season_key(datetime(2027, 1, 1, tzinfo=UTC)), "2027-S1")
        self.assertEqual(a.season_key(datetime(2027, 4, 30, tzinfo=UTC)), "2027-S1")
        self.assertEqual(a.season_key(datetime(2027, 5, 1, tzinfo=UTC)), "2027-S2")

    def test_the_workflows_use_the_per_run_caps(self) -> None:
        mb = yaml.safe_load((WORKFLOWS / "run_bot_on_minibench.yaml").read_text())
        mb_env = next(s for s in mb["jobs"]["minibench_job"]["steps"] if s.get("name") == "Run MiniBench")["env"]
        cup = yaml.safe_load((WORKFLOWS / "run_bot_on_metaculus_cup.yaml").read_text())
        cup_env = next(s for s in cup["jobs"]["forecast_job"]["steps"] if s.get("name") == "Run bot")["env"]
        self.assertEqual(int(mb_env["MAX_ASKNEWS_CALLS_PER_RUN"]), asknews_budget.PER_RUN["workflow"])
        self.assertEqual(int(cup_env["MAX_ASKNEWS_CALLS_PER_RUN"]), asknews_budget.PER_RUN["cup"])
        self.assertEqual(mb_env["ASKNEWS_LEDGER_FILE"], ".asknews_usage.json")
        self.assertEqual(cup_env["ASKNEWS_LEDGER_FILE"], ".asknews_usage_cup.json")
        # no key is added anywhere: only the secret's name
        for env in (mb_env, cup_env):
            self.assertEqual(env["ASKNEWS_API_KEY"], "${{ secrets.ASKNEWS_API_KEY }}")
        # 4 tournament questions x 6 + 12 MiniBench questions x 1 in one 45-minute run
        self.assertGreaterEqual(asknews_budget.PER_RUN["workflow"], 4 * 6 + 12)

    def test_the_month_allotment_is_a_hard_stop(self) -> None:
        acc = account("tournament", used=asknews_budget.Used(855, 0, 855, 0, "ledger"))
        self.assertIsNone(acc.refusal(5))
        acc.spend(5)
        self.assertIsNotNone(acc.refusal(1))  # 860 reached
        self.assertFalse(acc.can_start(6))
        acc = account("tournament", used=asknews_budget.Used(0, 0, 3_438, 0, "ledger"))
        self.assertIsNotNone(acc.refusal(5))  # the season
        acc = account("tournament", used=asknews_budget.Used(0, 1_072_000, 0, 1_072_000, "ledger"))
        self.assertIsNotNone(acc.refusal(1))  # tokens: 4,000 reserved for a latest-news search do not fit

    def test_minibench_leaves_the_tournament_its_reserve(self) -> None:
        late = datetime(2027, 1, 30, 12, 0, tzinfo=UTC)
        used = asknews_budget.Used(820, 0, 1_500, 0, "ledger")
        mb = account("minibench", used=used, todo=1, now=late)
        tour = account("tournament", used=used, todo=1, now=late)
        self.assertIsNone(tour.refusal(5))
        self.assertIsNotNone(mb.refusal(1))  # 820 + (1 + 4 x 1.5 days) x 6 > 860
        # tournament off (no reserve): MiniBench may use the allotment
        self.assertIsNone(account("minibench", used=used, todo=None, now=late).refusal(1))

    def test_the_ledger_survives_and_a_lost_one_is_never_zero(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            path = str(Path(d) / "asknews.json")
            ledger = asknews_budget.Ledger(path)
            acc = account("tournament", ledger=ledger)
            acc.spend(1)
            acc.settle(asknews_budget.TOKENS_WORST[1], 1_234)
            acc.spend(5)
            ledger.add_post(60001, NOW)
            again = asknews_budget.Ledger(path)
            self.assertTrue(again.loaded)
            self.assertEqual(again.month(NOW), {"calls": 6, "tokens": 1_234 + 6_000})
            self.assertEqual(again.known(NOW), {60001})
            forecasts = [(60001, "tournament", NOW), (60002, "tournament", NOW), (50001, "minibench", NOW),
                         (50002, "minibench", NOW - timedelta(days=40))]  # last month: not counted
            used = asknews_budget.count_used(again, forecasts, NOW, asknews_budget.ALLOTMENTS["workflow"])
            self.assertEqual((used.calls_month, used.unknown, used.mode), (6 + 6 + 1, 2, "ledger"))
        lost = asknews_budget.Ledger(None)
        feb = datetime(2027, 2, 10, tzinfo=UTC)
        used = asknews_budget.count_used(lost, [(60001, "tournament", feb), (50001, "minibench", feb)], feb,
                                         asknews_budget.ALLOTMENTS["workflow"])
        self.assertEqual(used.mode, "stateless")
        self.assertEqual(used.calls_month, 7)
        self.assertEqual(used.calls_season, 7 + 860)  # January counted at its whole allotment

    def test_requests_go_through_the_account_before_they_are_sent(self) -> None:
        s29.restore_patches(self)
        guards = RunGuards(max_llm_calls=0, max_metaculus_requests=0, max_asknews_calls=100).install()
        acc = account("tournament", used=asknews_budget.Used(855, 0, 855, 0, "ledger"))
        guards.asknews_account = acc
        sent = []

        def handler(request):
            sent.append(request.url.params.get("strategy"))
            return httpx.Response(200, json={})

        async def go():
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                await client.get("https://api.asknews.app/v1/news/search", params={"strategy": "news knowledge"})
                with self.assertRaises(bot_helpers.AskNewsBudgetExceeded):
                    await client.get("https://api.asknews.app/v1/news/search", params={"strategy": "latest news"})

        asyncio.run(go())
        self.assertEqual(sent, ["news knowledge"])
        self.assertEqual(acc.calls, 5)

    def test_asknews_only_where_a_ledger_counts_it(self) -> None:
        self.assertTrue(main.asknews_allowed(".asknews_usage.json", "minibench", None))
        self.assertTrue(main.asknews_allowed(".asknews_usage_cup.json", "metaculus_cup", None))
        self.assertFalse(main.asknews_allowed(None, "metaculus_cup", None))
        self.assertFalse(main.asknews_allowed(".x.json", "test_questions", None))
        self.assertFalse(main.asknews_allowed(".x.json", "metaculus_cup", [5]))

    def test_latest_news_only_for_minibench_and_the_cup(self) -> None:
        calls = []

        class Response:
            as_dicts = []

        class News:
            async def search_news(self, **kwargs):
                calls.append(kwargs["strategy"])
                return Response()

        class SDK:
            def __init__(self, **kwargs):
                self.news = News()

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

        class Searcher:
            client_id = client_secret = api_key = None
            _default_try_cache = False
            _default_rate_limit = 0

            def _format_articles(self, articles):
                return ""

        queries = main.SearchQueries("latest", "archive", "", "", "", "")
        for kind, expected in (("minibench", ["latest news"]), ("cup", ["latest news"]),
                               ("tournament", ["latest news", "news knowledge"])):
            calls.clear()
            bot = main.polypus(publish_reports_to_metaculus=False,
                               llms={"default": main.free_openrouter_llm(0.3), "summarizer": main.free_openrouter_llm(0.3),
                                     "researcher": "no_research", "parser": main.free_openrouter_llm(0.0)})
            bot.run_guards = RunGuards(max_llm_calls=0, max_metaculus_requests=0, max_asknews_calls=36)
            bot.run_guards.asknews_account = account(kind)
            with mock.patch.object(main, "AsyncAskNewsSDK", SDK), mock.patch.object(main, "AskNewsSearcher", Searcher):
                asyncio.run(bot._search_asknews(queries))
            self.assertEqual(calls, expected, kind)


# ------------------------------------------------------------------ 7. workflows


class WorkflowTest(unittest.TestCase):
    def test_no_workflow_turns_anything_on(self) -> None:
        for path in WORKFLOWS.glob("*.yaml"):
            text = path.read_text()
            data = yaml.safe_load(text)
            for job in data["jobs"].values():
                for step in job["steps"]:
                    self.assertNotIn("ALLOW_SCORED_TOURNAMENTS", step.get("env") or {}, path.name)
                self.assertNotIn("ALLOW_SCORED_TOURNAMENTS", job.get("env") or {}, path.name)
            for name in ("TOURNAMENT_ENABLED", "TOURNAMENT_PROJECT", "CUP_PROJECT", "MINIBENCH_ENABLED"):
                for line in text.splitlines():
                    if line.strip().startswith(f"{name}:"):
                        self.assertEqual(line.split(":", 1)[1].strip(), "${{ vars.%s }}" % name, (path.name, line))
        tour = yaml.safe_load((WORKFLOWS / "run_bot_on_tournament.yaml").read_text())
        self.assertNotIn("schedule", tour[True] if True in tour else tour["on"])

    def test_the_combined_workflow_keeps_its_file_and_trigger(self) -> None:
        mb = yaml.safe_load((WORKFLOWS / "run_bot_on_minibench.yaml").read_text())
        on = mb[True] if True in mb else mb["on"]
        self.assertEqual(set(on), {"workflow_dispatch"})  # no schedule, no pull_request
        self.assertEqual(on["workflow_dispatch"]["inputs"]["target"]["default"], "minibench")
        self.assertEqual(on["workflow_dispatch"]["inputs"]["target"]["options"],
                         ["minibench", "bot-testing-area", "tournament-test"])
        job = mb["jobs"]["minibench_job"]
        self.assertIn("vars.TOURNAMENT_ENABLED == 'true'", job["if"])
        self.assertEqual(mb["concurrency"], {"group": "minibench", "cancel-in-progress": False})
        run = next(s for s in job["steps"] if s.get("name") == "Run MiniBench")
        self.assertIn("3>&1 >/dev/null 2>&1", run["run"])  # stdout and stderr still go nowhere
        self.assertIn("tournament-test", run["env"]["MINIBENCH_MAX_QUESTIONS"])
        state = next(s for s in job["steps"] if s.get("name") == "Restore MiniBench state")
        self.assertNotIn("asknews", state["with"]["path"])  # MiniBench's cache version unchanged

    def test_the_check_and_main_agree_on_targets(self) -> None:
        self.assertEqual(set(minibench.TARGETS), set(bot_helpers.MINIBENCH_RUN_TARGETS))
        tree = ast.parse((REPO_ROOT / "minibench_check.py").read_text())
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        self.assertNotIn("ALLOW_SCORED_TOURNAMENTS", names)


if __name__ == "__main__":
    unittest.main()
