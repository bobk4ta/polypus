"""
Step 26: MiniBench. Offline tests for the lock, one forecast per question (no updates),
the private comment, the Cup guard and the 08:50-09:40 rule, the quota shares and
forecasting with fewer models, the cheap check, content-free logs, and the Cup left as it was.

Run: uv run python -m unittest discover -s tests
"""
import ast
import asyncio
import copy
import hashlib
import os
import re
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import offline_env  # noqa: E402, F401  (before main)

import yaml  # noqa: E402

import bot_helpers  # noqa: E402
import main  # noqa: E402
import minibench  # noqa: E402
import minibench_check  # noqa: E402
import providers  # noqa: E402
from bot_helpers import (  # noqa: E402
    MiniBenchProjectRefused,
    RunGuards,
    ScoredTournamentRefused,
    minibench_project_id,
    require_allowed_project,
    require_allowed_question,
    require_minibench_question,
)
from forecasting_tools import BinaryQuestion, ForecastBot  # noqa: E402

WORKFLOWS = REPO_ROOT / ".github" / "workflows"
MB_PROJECT = {"id": 33204, "slug": "minibench", "name": "MiniBench", "type": "question_series"}
SECRET = "ZQX-SECRET"  # stands for any title, text or reasoning: must never reach a log
NOW = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)  # 14:00 Sofia


def post_json(post_id: int, close_in_min: int = 120, forecast_at: datetime | None = None,
              project: dict | None = None, opened_min_ago: int = 30) -> dict:
    question = {
        "id": post_id + 100000,
        "title": f"{SECRET} title {post_id}",
        "description": f"{SECRET} text",
        "open_time": (NOW - timedelta(minutes=opened_min_ago)).isoformat(),
        "scheduled_close_time": (NOW + timedelta(minutes=close_in_min)).isoformat(),
        "actual_close_time": None,
        # As the API sends it (with_cp=true): start_time in Unix seconds; never forecast = empty history.
        "my_forecasts": {"history": [{"start_time": forecast_at.timestamp()}], "latest": {"start_time": forecast_at.timestamp()},
                         "score_data": {}}
        if forecast_at else {"history": [], "latest": None, "score_data": {}},
    }
    return {"id": post_id, "title": f"{SECRET} post", "projects": {"default_project": project or MB_PROJECT},
            "question": question}


def binary_question(post_id: int, forecast: bool = False, project_id: int = 33204,
                    slugs: list[str] | None = None) -> BinaryQuestion:
    return BinaryQuestion(
        question_text=f"{SECRET} title {post_id}",
        id_of_post=post_id,
        id_of_question=post_id + 100000,
        page_url=f"https://www.metaculus.com/questions/{post_id}",
        default_project_id=project_id,
        tournament_slugs=["minibench"] if slugs is None else slugs,
        already_forecasted=forecast,
        background_info=f"{SECRET} background",
    )


def real_bot() -> main.polypus:
    return main.polypus(
        publish_reports_to_metaculus=False,
        llms={
            "default": main.free_openrouter_llm(0.3),
            "summarizer": main.free_openrouter_llm(0.3),
            "researcher": "no_research",
            "parser": main.free_openrouter_llm(0.0),
        },
    )


# ------------------------------------------------------------------ fakes for run_minibench


class FakeClient:
    base_url = "http://127.0.0.1:9/api"
    timeout = 5

    def __init__(self, world: "FakeWorld") -> None:
        self.world = world

    def get_question_by_post_id(self, post_id: int) -> BinaryQuestion:
        self.world.requests.append(("GET", f"/posts/{post_id}/"))
        return binary_question(post_id, forecast=post_id in self.world.forecasts)

    def _get_auth_headers(self) -> dict:
        return {"headers": {}}


class FakeReport:
    def __init__(self, world: "FakeWorld", question: BinaryQuestion) -> None:
        self.world = world
        self.question = question
        self.explanation = f"# SUMMARY\n{SECRET} reasoning for {question.id_of_post}"

    async def publish_report_to_metaculus(self, metaculus_client: FakeClient) -> None:
        post = self.question.id_of_post
        failure = self.world.forecast_post_failures.get(post)
        if failure is not None:
            landed, error = failure
            if landed:
                self.world.forecasts[post] = NOW
            raise error
        self.world.forecasts[post] = NOW
        self.world.requests.append(("POST", "/questions/forecast/"))
        metaculus_client.post_question_comment(post, self.explanation)


class FakeBot:
    def __init__(self, world: "FakeWorld", guards: RunGuards) -> None:
        self.world = world
        self.run_guards = guards
        self.ensemble_models = [providers.AZURE_GPT5_MINI]
        self.draft_counts: dict = {}
        self.draft_providers: dict = {}
        self.draft_failures: dict = {}
        self.draft_targets: dict = {}
        self.minibench_outlook = None
        self.critique_log: list = []
        self.minibench_target = None
        self.minibench_project = None
        self.publish_reports_to_metaculus = True
        self.skip_previously_forecasted_questions = False
        self.min_update_age_days = 7
        self.forecast_calls: list[int] = []

    async def forecast_questions(self, questions, return_exceptions=True):
        question = questions[0]
        self.forecast_calls.append(question.id_of_post)
        if question.already_forecasted:
            return [main.MiniBenchAlreadyForecast("already")]
        outcome = self.world.bot_outcomes.get(question.id_of_post)
        if isinstance(outcome, BaseException):
            return [outcome]
        drafts = outcome or 2
        self.draft_counts[question.page_url] = drafts
        return [FakeReport(self.world, question)]


class FakeWorld:
    """Metaculus as the MiniBench path sees it, plus what was sent."""

    def __init__(self, posts: list[dict]) -> None:
        self.posts = {p["id"]: p for p in posts}
        self.forecasts: dict[int, datetime] = {
            p["id"]: NOW for p in posts if p["question"]["my_forecasts"]["history"]
        }
        self.comments: dict[int, list[str]] = {}
        self.comment_failures: dict[int, list[BaseException]] = {}
        self.forecast_post_failures: dict[int, tuple[bool, BaseException]] = {}
        self.bot_outcomes: dict[int, object] = {}
        self.requests: list[tuple[str, str]] = []
        self.usage_posts: list[dict] = []
        self.round_extra: list[dict] = []  # step 30: the round's closed posts, besides the open ones
        self.round_error: BaseException | None = None

    def round_listing(self) -> list[dict]:
        if self.round_error is not None:
            raise self.round_error
        return self.listing() + copy.deepcopy(self.round_extra)

    def listing(self) -> list[dict]:
        out = []
        for post_id, post in self.posts.items():
            fresh = copy.deepcopy(post)
            when = self.forecasts.get(post_id)
            fresh["question"]["my_forecasts"] = (
                {"history": [{"start_time": when.timestamp()}], "latest": {"start_time": when.timestamp()}}
                if when else {"history": [], "latest": None}
            )
            out.append(fresh)
        return out

    def get(self, client, path, params=None):
        self.requests.append(("GET", path))
        if path == "/users/me":
            return {"id": 7}
        if path == "/posts/" and params and "forecaster_id" in params:
            assert params.get("with_cp") == "true"
            return {"results": self.usage_posts, "next": None}
        if path == "/posts/" and params and isinstance(params.get("statuses"), list):
            # Step 30: the round's timing (open, closed and resolved questions), ids and times only.
            return {"results": self.round_listing(), "next": None}
        if path == "/posts/":
            assert params.get("with_cp") == "true", "my_forecasts is null without with_cp"
            return {"results": self.listing(), "next": None}
        if path == "/comments/":
            post = params["post"]
            return {"results": [{"on_post": post, "text": t} for t in self.comments.get(post, [])]}
        match = re.fullmatch(r"/posts/(\d+)/", path)
        if match:
            post_id = int(match.group(1))
            return post_json(post_id, forecast_at=self.forecasts.get(post_id))
        raise AssertionError(path)

    def post_comment(self, client, post_id, text):
        self.requests.append(("POST", "/comments/create/"))
        failures = self.comment_failures.get(post_id) or []
        if failures:
            raise failures.pop(0)
        self.comments.setdefault(post_id, []).append(text)


def make_guards(**env: str) -> RunGuards:
    base = {"AZURE_OPENAI_API_KEY": "k", "AZURE_OPENAI_ENDPOINT": "https://x.services.ai.azure.com/openai/v1"}
    base.update(env)
    return RunGuards(
        max_llm_calls=200, max_metaculus_requests=120, max_tavily_searches=45, max_exa_searches=14,
        max_market_requests=120, providers=providers.ProviderRegistry(env=base),
    )


class Clock:
    def __init__(self, start: datetime = NOW, step_min: float = 3.0) -> None:
        self.t = start
        self.step = timedelta(minutes=step_min)
        self.mono = 0.0

    def now(self) -> datetime:
        return self.t

    def monotonic(self) -> float:
        return self.mono

    def tick(self) -> None:
        self.t += self.step
        self.mono += self.step.total_seconds()


def run(world: FakeWorld, *, guards: RunGuards | None = None, clock: Clock | None = None, budget: float = 45,
        cup_active=lambda: False, pending_path: str | None = None, max_questions: int | None = None,
        target: str = "minibench", bot: FakeBot | None = None):
    guards = guards or make_guards()
    clock = clock or Clock()
    bot = bot or FakeBot(world, guards)
    log = minibench.SafeLog(clock=clock.now)
    pending = minibench.PendingComments(pending_path)
    searches = minibench.SearchLedger(None)
    original = bot.forecast_questions

    async def timed(questions, return_exceptions=True):
        clock.tick()
        return await original(questions, return_exceptions)

    bot.forecast_questions = timed
    with mock.patch.object(main, "_metaculus_get", world.get), \
            mock.patch.object(main, "_post_comment_once", world.post_comment):
        stats = asyncio.run(main.run_minibench(
            bot, FakeClient(world), guards, target, budget, log, pending, searches,
            now=clock.now, clock=clock.monotonic, sleep=lambda s: None, cup_active=cup_active,
            max_questions=max_questions,
        ))
    return stats, log, bot, pending


# ------------------------------------------------------------------ 1. the lock


class LockTest(unittest.TestCase):
    def setUp(self) -> None:
        patcher = mock.patch.dict(os.environ)
        patcher.start()
        self.addCleanup(patcher.stop)
        os.environ.pop("ALLOW_SCORED_TOURNAMENTS", None)

    def test_minibench_question_allowed_on_the_minibench_path_only(self) -> None:
        require_minibench_question("q", 33204, ["minibench"], "minibench", 33204)
        require_minibench_question("q", 33204, [], "minibench", 33204)
        for env in ("", "1"):
            os.environ["ALLOW_SCORED_TOURNAMENTS"] = env
            with self.subTest(env=env), self.assertRaises(ScoredTournamentRefused):
                require_allowed_question("q", 33204, ["minibench"])  # --post-id, research-only, no-post, Cup, tests
        os.environ.pop("ALLOW_SCORED_TOURNAMENTS")
        with self.assertRaises(ScoredTournamentRefused):
            require_allowed_project("minibench")

    def test_futureeval_and_other_scored_projects_refused_everywhere(self) -> None:
        cases = [
            (33121, ["fall-futureeval-2026"]),
            (33204, ["minibench", "fall-futureeval-2026"]),  # cross-listed into FutureEval
            (33204, ["market-pulse-26q4"]),
            (33108, ["metaculus-cup-fall-2026"]),  # the Cup is not MiniBench
            (32977, ["bot-testing-area"]),  # not on target "minibench"
            (33169, ["minibench-2026-11-16"]),  # a past round
            (None, []),
        ]
        for project, slugs in cases:
            with self.subTest(project=project, slugs=slugs), self.assertRaises(ScoredTournamentRefused):
                require_minibench_question("q", project, slugs, "minibench", 33204)
        with self.assertRaises(ScoredTournamentRefused):
            require_minibench_question("q", 33121, ["fall-futureeval-2026"], "minibench", 33121)
        with self.assertRaises(ScoredTournamentRefused):
            require_minibench_question("q", 33204, ["minibench"], "minibench", None)  # round unknown: closed
        with self.assertRaises(ScoredTournamentRefused):
            require_minibench_question("q", 33204, ["minibench"], "fall-futureeval-2026", 33204)
        # The test target accepts bot-testing-area only.
        require_minibench_question("q", 32977, ["bot-testing-area"], "bot-testing-area", None)
        for project, slugs in [(33204, ["minibench"]), (33121, []), (32977, ["bot-testing-area", "minibench"])]:
            with self.assertRaises(ScoredTournamentRefused):
                require_minibench_question("q", project, slugs, "bot-testing-area", None)
        # Every scored project id or slug also stays refused by the allowlist.
        for target in [33121, "fall-futureeval-2026", "minibench", "market-pulse-26q4", 33022, 33204]:
            with self.assertRaises(ScoredTournamentRefused):
                require_allowed_project(target)

    def test_the_round_is_checked_before_it_is_trusted(self) -> None:
        self.assertEqual(minibench_project_id(MB_PROJECT), 33204)
        bad = [
            {**MB_PROJECT, "slug": "minibench-2026-11-16"},
            {**MB_PROJECT, "name": "Fall 2026 FutureEval Bot Tournament"},
            {**MB_PROJECT, "id": 33121},
            {**MB_PROJECT, "id": 32977},
            {**MB_PROJECT, "id": 33108},
            {**MB_PROJECT, "type": "site_main"},
            {**MB_PROJECT, "id": None},
            None,
        ]
        for project in bad:
            with self.subTest(project=project), self.assertRaises(MiniBenchProjectRefused):
                minibench_project_id(project)

    def test_bot_on_the_minibench_path_refuses_futureeval_before_any_work(self) -> None:
        bot = real_bot()
        bot.minibench_target, bot.minibench_project = "minibench", 33204
        os.environ["ALLOW_SCORED_TOURNAMENTS"] = "1"
        bot.scored_override_allowed = True  # even then
        with mock.patch.object(ForecastBot, "_run_individual_question", side_effect=AssertionError("ran")) as parent:
            reports = asyncio.run(bot.forecast_questions(
                [binary_question(1, project_id=33121, slugs=["fall-futureeval-2026"])], return_exceptions=True))
        self.assertIsInstance(reports[0], ScoredTournamentRefused)
        parent.assert_not_called()

    def test_bot_off_the_minibench_path_refuses_minibench(self) -> None:
        bot = real_bot()
        os.environ["ALLOW_SCORED_TOURNAMENTS"] = "1"
        with mock.patch.object(ForecastBot, "_run_individual_question", side_effect=AssertionError("ran")) as parent:
            reports = asyncio.run(bot.forecast_questions([binary_question(1)], return_exceptions=True))
        self.assertIsInstance(reports[0], ScoredTournamentRefused)
        parent.assert_not_called()

    def test_bot_on_the_minibench_path_runs_a_minibench_question(self) -> None:
        bot = real_bot()
        bot.minibench_target, bot.minibench_project = "minibench", 33204
        with mock.patch.object(ForecastBot, "_run_individual_question", return_value="report") as parent:
            reports = asyncio.run(bot.forecast_questions([binary_question(1)], return_exceptions=True))
        self.assertEqual(reports, ["report"])
        parent.assert_called_once()

    def test_tournament_mode_no_longer_targets_minibench(self) -> None:
        source = (REPO_ROOT / "main.py").read_text()
        self.assertNotIn("CURRENT_MINIBENCH_ID", source)
        self.assertEqual(main.scored_override_allowed("minibench", None, False), False)

    def test_command_line(self) -> None:
        env = {k: v for k, v in os.environ.items() if k != "ALLOW_SCORED_TOURNAMENTS"}
        env.update(HTTP_PROXY="http://127.0.0.1:9", HTTPS_PROXY="http://127.0.0.1:9", NO_PROXY="")
        for args in (["--mode", "minibench", "--post-id", "46879"],
                     ["--mode", "minibench", "--research-only", "--post-id", "46879"],
                     ["--mode", "minibench", "--no-post"],
                     ["--minibench-target", "bot-testing-area"],
                     ["--mode", "minibench", "--minibench-target", "fall-futureeval-2026"]):
            with self.subTest(args=args):
                result = subprocess.run([sys.executable, "main.py", *args], cwd=REPO_ROOT, env=env,
                                        capture_output=True, text=True, timeout=120)
                self.assertEqual(result.returncode, 2, result.stderr[-300:])

    def test_workflows(self) -> None:
        for path in WORKFLOWS.glob("*.yaml"):
            text = path.read_text()
            with self.subTest(workflow=path.name):
                self.assertNotIn("ALLOW_SCORED_TOURNAMENTS:", text)
                if path.name != "run_bot_on_minibench.yaml":
                    self.assertNotIn("minibench", text.replace("run_bot_on_minibench.yaml", "").replace(
                        "MiniBench left this workflow", ""))
        mb = (WORKFLOWS / "run_bot_on_minibench.yaml").read_text()
        for flag in ("--post-id", "--no-post", "--research-only"):
            self.assertNotIn(flag, mb)


# ------------------------------------------------------------------ 2. one forecast per question


class OneForecastTest(unittest.TestCase):
    def test_selection_never_takes_a_forecast_question(self) -> None:
        posts = [post_json(1, close_in_min=100, forecast_at=NOW - timedelta(days=8)),
                 post_json(2, close_in_min=150), post_json(3, close_in_min=40), post_json(4, close_in_min=11)]
        questions = minibench.open_questions(posts, NOW)
        self.assertEqual([q.post_id for q in minibench.to_forecast(questions, NOW)], [3, 2])  # soonest first; 4 closes too soon

    def test_run_forecasts_each_open_question_once_and_never_updates(self) -> None:
        world = FakeWorld([post_json(1, forecast_at=NOW - timedelta(days=9)), post_json(2, close_in_min=150),
                           post_json(3, close_in_min=60)])
        stats, log, bot, _ = run(world)
        self.assertEqual(bot.forecast_calls, [3, 2])
        self.assertEqual(stats.forecast_now, [3, 2])
        self.assertEqual(stats.already_forecast, 3)  # 1 before, then 3 and 2
        self.assertEqual(sorted(world.comments), [2, 3])
        self.assertEqual(bot.min_update_age_days, None)
        self.assertEqual(bot.minibench_target, "minibench")
        self.assertEqual(bot.minibench_project, 33204)
        self.assertNotIn(1, bot.forecast_calls)

    def test_no_forecast_state_in_the_listing_means_never_selected(self) -> None:
        unknown = post_json(1)
        unknown["question"]["my_forecasts"] = None  # what the listing gives without with_cp
        questions = minibench.open_questions([unknown, post_json(2)], NOW)
        self.assertEqual([q.post_id for q in minibench.to_forecast(questions, NOW)], [2])
        world = FakeWorld([post_json(1), post_json(2)])
        listing = world.listing

        def without_state():
            posts = listing()
            posts[0]["question"]["my_forecasts"] = None
            return posts

        world.listing = without_state
        stats, _, bot, _ = run(world)
        self.assertEqual(bot.forecast_calls, [2])
        self.assertEqual(stats.state_unknown, 1)

    def test_unix_seconds_and_iso_times(self) -> None:
        self.assertEqual(minibench._parse_time(NOW.timestamp()), NOW)
        self.assertEqual(minibench._parse_time("2026-12-01T12:00:00Z"), NOW)
        self.assertIsNone(minibench._parse_time(None))

    def test_a_group_post_is_never_selected(self) -> None:
        # Step 29: forecasting-tools fetches single-question posts only (a group raised ValueError on every run).
        group = {"id": 9, "projects": {"default_project": MB_PROJECT}, "group_of_questions": {"questions": [
            post_json(9, close_in_min=60)["question"], {**post_json(9, close_in_min=90)["question"], "id": 2}]}}
        todo = minibench.to_forecast(minibench.open_questions([group], NOW), NOW)
        self.assertEqual(todo, [])
        group["group_of_questions"]["questions"][1] = post_json(9, close_in_min=90, forecast_at=NOW)["question"]
        self.assertEqual(minibench.to_forecast(minibench.open_questions([group], NOW), NOW), [])

    def test_drafts_and_critic_survive_the_comment_header(self) -> None:
        bot = real_bot()
        self.assertEqual(bot.draft_counts, {})
        source = (REPO_ROOT / "main.py").read_text()
        self.assertIn("self.draft_counts[question.page_url] = len(succeeded)", source)
        self.assertIn("bot.draft_counts.get(question.page_url, 0)", source)

    def test_already_forecast_by_the_time_it_is_fetched(self) -> None:
        world = FakeWorld([post_json(5)])
        original = world.listing
        world.listing = lambda: [post_json(5)]  # the listing is stale: Metaculus already has a forecast
        world.forecasts[5] = NOW
        stats, _, bot, _ = run(world)
        self.assertEqual(bot.forecast_calls, [])
        self.assertEqual(stats.forecast_now, [])
        world.listing = original

    def test_bot_refuses_an_already_forecast_question(self) -> None:
        bot = real_bot()
        bot.minibench_target, bot.minibench_project = "minibench", 33204
        with mock.patch.object(ForecastBot, "_run_individual_question", side_effect=AssertionError("ran")) as parent:
            reports = asyncio.run(bot.forecast_questions([binary_question(1, forecast=True)], return_exceptions=True))
        self.assertIsInstance(reports[0], main.MiniBenchAlreadyForecast)
        parent.assert_not_called()

    def test_a_failed_question_is_not_retried_in_the_same_run_but_later(self) -> None:
        world = FakeWorld([post_json(1)])
        # A draft that answered with an error (step 29: one whose share ran out is postponed instead).
        world.bot_outcomes[1] = main.EnsembleTooSmall(
            "x", page_url="u", failures=[("azure/gpt-5-mini", providers.ProviderHttpError("azure", 500, "x"))])
        stats, _, bot, _ = run(world)
        self.assertEqual(bot.forecast_calls, [1])
        self.assertEqual(stats.failed, {"EnsembleTooSmall": 1})
        self.assertNotIn(1, world.forecasts)
        world.bot_outcomes.clear()  # next run: no forecast was posted, so it may be retried
        stats, _, bot, _ = run(world)
        self.assertEqual(stats.forecast_now, [1])

    def test_a_forecast_post_error_that_did_land_is_not_retried(self) -> None:
        world = FakeWorld([post_json(1)])
        world.forecast_post_failures[1] = (True, TimeoutError("timed out"))
        stats, _, bot, _ = run(world)
        self.assertEqual(bot.forecast_calls, [1])
        self.assertEqual(world.comments[1][0].count(SECRET), 1)
        stats2, _, bot2, _ = run(world)
        self.assertEqual(bot2.forecast_calls, [])

    def test_a_forecast_post_error_that_did_not_land(self) -> None:
        world = FakeWorld([post_json(1)])
        world.forecast_post_failures[1] = (False, ConnectionError("down"))
        stats, _, _, _ = run(world)
        self.assertEqual(stats.failed, {"MiniBenchForecastNotPosted": 1})
        self.assertNotIn(1, world.comments)


# ------------------------------------------------------------------ 3. the comment


class CommentTest(unittest.TestCase):
    def test_comment_after_every_forecast(self) -> None:
        world = FakeWorld([post_json(1), post_json(2)])
        stats, _, _, _ = run(world)
        self.assertEqual(stats.comments_posted, 2)
        order = [r for r in world.requests if r[0] == "POST"]
        self.assertEqual(order, [("POST", "/questions/forecast/"), ("POST", "/comments/create/")] * 2)

    def test_retries_after_429_and_5xx_without_double_posting(self) -> None:
        world = FakeWorld([post_json(1)])
        world.comment_failures[1] = [bot_helpers.MetaculusRateLimited("429"), RuntimeError("502")]
        guards = make_guards()
        stats, log, _, _ = run(world, guards=guards)
        self.assertEqual(len(world.comments[1]), 1)
        self.assertEqual(stats.comments_posted, 1)
        self.assertFalse(guards.metaculus_rate_limited)
        self.assertEqual(sum(1 for line in log.lines if "comment-retry" in line), 2)

    def test_a_comment_that_arrived_despite_an_error_is_not_posted_again(self) -> None:
        world = FakeWorld([post_json(1)])

        def flaky(client, post_id, text):
            world.comments.setdefault(post_id, []).append(text)  # arrives ...
            if len(world.comments[post_id]) == 1:
                raise TimeoutError("... but the answer is lost")

        with mock.patch.object(FakeWorld, "post_comment", lambda self, c, p, t: flaky(c, p, t)):
            stats, _, _, _ = run(world)
        self.assertEqual(len(world.comments[1]), 1)
        self.assertEqual(stats.comments_posted, 1)

    def test_a_comment_that_keeps_failing_is_kept_and_posted_by_the_next_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "pending.json")
            world = FakeWorld([post_json(1)])
            world.comment_failures[1] = [RuntimeError("503")] * 4
            stats, _, _, pending = run(world, pending_path=path)
            self.assertEqual(stats.comments_pending, [1])
            self.assertIn("1", pending.items)
            self.assertEqual(oct(os.stat(path).st_mode & 0o777), "0o600")
            self.assertNotIn(1, world.comments)
            stats2, _, bot2, pending2 = run(world, pending_path=path)
            self.assertEqual(stats2.pending_posted, 1)
            self.assertEqual(len(world.comments[1]), 1)
            self.assertEqual(pending2.items, {})
            self.assertEqual(bot2.forecast_calls, [])  # and no second forecast

    def test_the_exit_code_flags_a_pending_comment(self) -> None:
        source = (REPO_ROOT / "main.py").read_text()
        self.assertIn("problems = bool(crashed or mb_stats.comments_pending or guards.providers.billing_flags)", source)

    def test_the_comment_is_the_reports_explanation(self) -> None:
        world = FakeWorld([post_json(1)])
        run(world)
        self.assertTrue(world.comments[1][0].startswith("# SUMMARY"))


# ------------------------------------------------------------------ 4. the Cup comes first


class CupGuardTest(unittest.TestCase):
    def test_the_0850_0940_window_winter_and_summer(self) -> None:
        for day in ("2026-12-01", "2027-07-01"):
            sofia = minibench.SOFIA
            at = lambda hm: datetime.fromisoformat(f"{day}T{hm}").replace(tzinfo=sofia)  # noqa: E731
            self.assertFalse(minibench.in_cup_block(at("08:49:59")))
            self.assertTrue(minibench.in_cup_block(at("08:50:00")))
            self.assertTrue(minibench.in_cup_block(at("09:07:00")))
            self.assertTrue(minibench.in_cup_block(at("09:39:59")))
            self.assertFalse(minibench.in_cup_block(at("09:40:00")))

    def test_cup_run_states(self) -> None:
        self.assertFalse(minibench.cup_run_active([{"status": "completed"}]))
        for status in ("queued", "in_progress", "waiting", "requested", "pending"):
            self.assertTrue(minibench.cup_run_active([{"status": "completed"}, {"status": status}]))

    def test_a_run_takes_no_new_question_from_0850(self) -> None:
        world = FakeWorld([post_json(i) for i in range(1, 6)])
        start = datetime(2026, 12, 1, 6, 41, tzinfo=timezone.utc)  # 08:41 Sofia
        for p in world.posts.values():  # open from 06:30 to 09:30 UTC
            p["question"]["open_time"] = (start - timedelta(minutes=11)).isoformat()
            p["question"]["scheduled_close_time"] = (start + timedelta(minutes=169)).isoformat()
        stats, _, bot, _ = run(world, clock=Clock(start=start, step_min=4))
        self.assertEqual(stats.stopped, "cup-window-0850")
        self.assertEqual(len(bot.forecast_calls), 3)  # 08:41, 08:45, 08:49

    def test_a_cup_run_stops_new_questions(self) -> None:
        world = FakeWorld([post_json(i) for i in range(1, 5)])
        calls = iter([False, False, True])
        stats, _, bot, _ = run(world, cup_active=lambda: next(calls, True))
        self.assertEqual(stats.stopped, "cup-run-queued-or-running")
        self.assertEqual(len(bot.forecast_calls), 2)

    def test_the_check_starts_nothing_in_the_window_or_while_the_cup_runs(self) -> None:
        mc = FakeMetaculus([post_json(1)])
        log = minibench.SafeLog()
        out = minibench_check.decide(datetime(2026, 12, 1, 7, 0, tzinfo=timezone.utc), "minibench", None, mc, log)
        self.assertEqual((out["run"], out["reason"]), ("false", "cup-window-0850-0940-sofia"))
        self.assertEqual(mc.requests, 0)
        gh = FakeGitHub(cup=[{"status": "queued"}])
        out = minibench_check.decide(NOW, "minibench", gh, mc, log)
        self.assertEqual((out["run"], out["reason"]), ("false", "cup-run-queued-or-running"))
        self.assertEqual(mc.requests, 0)

    def test_own_concurrency_group_and_no_schedule(self) -> None:
        mb = yaml.safe_load((WORKFLOWS / "run_bot_on_minibench.yaml").read_text())
        cup = yaml.safe_load((WORKFLOWS / "run_bot_on_metaculus_cup.yaml").read_text())
        self.assertEqual(mb["concurrency"], {"group": "minibench", "cancel-in-progress": False})
        self.assertEqual(cup["concurrency"]["group"], "${{ github.workflow }}")
        self.assertNotEqual(mb["name"], cup["name"])
        triggers = mb[True] if True in mb else mb["on"]
        self.assertEqual(set(triggers), {"workflow_dispatch"})


# ------------------------------------------------------------------ 5. quotas and fewer models


class QuotaTest(unittest.TestCase):
    def test_shares_leave_the_cup_and_the_reserve_their_part(self) -> None:
        workflow = (REPO_ROOT / ".github" / "workflows" / "run_bot_on_metaculus_cup.yaml").read_text(encoding="utf-8")
        cup_caps = {n: int(v) for n, v in re.findall(r"^\s*(MAX_[A-Z_]+):\s*\"(\d+)\"", workflow, re.M)}
        reserve_requests = {"gemini-3.6-flash": 1, "gemini-3.8-flash": 1, "gemini-3.5-flash-lite": 50,
                          "gemini-3.1-flash-lite": 50, "openrouter": 0}
        for name, share in minibench.SHARES.items():
            quota = providers.QUOTAS[name]
            with self.subTest(quota=name):
                self.assertIn(name, minibench.QUOTA_ZONES)
                if quota.free_per_day is None or name.startswith("groq"):
                    continue
                self.assertLessEqual(share + quota.per_day + reserve_requests[name], quota.free_per_day)
        # Groq: tokens a day (200K): the Cup's 12 requests at 7,500 tokens, MiniBench's token share and a margin
        # of one request (step 30: the owner's other local use, 42,500 before, is over, so MiniBench has it).
        groq = providers.MODELS[providers.GROQ_QWEN]
        per_request = groq.max_input_tokens + groq.max_output_tokens
        self.assertEqual(per_request, minibench.GROQ_TOKENS_PER_DRAFT_WORST)
        self.assertLessEqual(providers.QUOTAS["groq-qwen3.8-27b"].per_day * per_request + minibench.GROQ_TOKENS_PER_DAY
                             + per_request, 200_000)
        self.assertLessEqual(providers.QUOTAS["groq-qwen3.8-27b"].per_day + minibench.SHARES["groq-qwen3.8-27b"], 1000)
        # Exa and Tavily, with the Cup's caps read from its workflow and the reserve.
        caps = cup_caps
        reserve_exa = 0
        self.assertLessEqual(31 * (caps["MAX_EXA_SEARCHES_PER_RUN"] + reserve_exa) + minibench.EXA_SEARCHES_PER_MONTH, 2500)
        self.assertLessEqual(minibench.TAVILY_SEARCHES_PER_MONTH + 31 * (caps["MAX_TAVILY_SEARCHES_PER_RUN"] + 8) + 20, 1000)
        self.assertEqual((minibench.AZURE_USD_PER_RUN, minibench.AZURE_USD_PER_DAY, minibench.AZURE_USD_PER_MONTH),
                         (0.75, 2.00, 12.00))

    def test_quota_days(self) -> None:
        self.assertEqual(str(minibench.QUOTA_ZONES["gemini-3.6-flash"]), "America/Los_Angeles")
        self.assertEqual(str(minibench.QUOTA_ZONES["openrouter"]), "UTC")
        # A MiniBench forecast at 10:20 Sofia and the next morning's 09:07 Cup run share Gemini's day.
        mb = datetime(2026, 12, 1, 8, 20, tzinfo=timezone.utc)
        cup_next = datetime(2026, 12, 2, 7, 7, tzinfo=timezone.utc)
        usage = minibench.stateless_usage([mb], cup_next)
        self.assertEqual(usage.requests["gemini-3.6-flash"], 1)
        self.assertEqual(usage.requests["openrouter"], 0)  # new UTC day
        self.assertEqual(minibench.stateless_usage([mb], datetime(2026, 12, 2, 8, 1, tzinfo=timezone.utc)).requests["gemini-3.6-flash"], 0)

    def test_stateless_counting_from_the_bots_forecasts(self) -> None:
        posts = [post_json(1, forecast_at=NOW - timedelta(hours=1)), post_json(2, forecast_at=NOW - timedelta(hours=2)),
                 post_json(3, forecast_at=NOW - timedelta(hours=2), project={"id": 33108, "slug": "metaculus-cup-fall-2026"}),
                 post_json(4, forecast_at=NOW - timedelta(days=3), project={"id": 33169, "slug": "minibench-2026-11-16"})]
        times = minibench.my_minibench_forecast_times(posts)
        self.assertEqual(len(times), 3)  # the Cup's is not MiniBench's
        usage = minibench.stateless_usage(times, NOW)
        self.assertEqual(usage.requests["openrouter"], 6)
        self.assertEqual(usage.exa_today, 8)
        self.assertEqual(usage.tavily_month, 3 * 3 if times[2].month == 12 else 6)
        self.assertAlmostEqual(usage.azure_usd, 2 * minibench.AZURE_USD_PER_FORECAST)

    def test_registry_shares_floors_and_azure_day_cap(self) -> None:
        registry = providers.ProviderRegistry(env={"GEMINI_API_KEY": "k"}, day_caps={"gemini-3.6-flash": 10},
                                              day_floors={"gemini-3.6-flash": 9})
        self.assertIsNone(registry.unavailable_reason(providers.GEMINI_FLASH))
        registry.calls["gemini-3.6-flash"] = 1
        self.assertIn("per-day cap reached (10/10)", registry.unavailable_reason(providers.GEMINI_FLASH))
        azure = providers.ProviderRegistry(
            env={"AZURE_OPENAI_API_KEY": "k", "AZURE_OPENAI_ENDPOINT": "https://x.services.ai.azure.com/openai/v1"},
            azure_usd_day_cap=0.50, azure_usd_day_floor=0.48)
        self.assertIn("Azure day cap", azure.unavailable_reason(providers.AZURE_GPT5_MINI, 1000))
        # The Cup's registry: no shares, per_day as before.
        cup = providers.ProviderRegistry(env={"GEMINI_API_KEY": "k"})
        self.assertEqual(cup.day_cap(providers.QUOTAS["gemini-3.6-flash"]), 5)

    def test_configure_sets_the_remaining_search_shares(self) -> None:
        guards = make_guards()
        usage = minibench.stateless_usage([NOW - timedelta(hours=1)] * 5, NOW)
        searches = minibench.SearchLedger(None)
        searches.exa_months = {"2026-12": 2050}
        main.configure_minibench_quotas(guards, usage, searches, NOW)
        self.assertEqual(guards.max_exa_searches, 10)  # 2,060 a month - max(2,050, 20)
        self.assertEqual(guards.max_tavily_searches, 45)  # min(run cap 45, 450 - 15)
        self.assertEqual(guards.providers.day_floors["gemini-3.6-flash"], 5)
        self.assertEqual(guards.providers.azure_usd_cap, 0.15)

    def test_one_draft_is_enough_on_minibench_and_the_cup_rule_is_unchanged(self) -> None:
        bot = real_bot()
        bot.run_guards = make_guards()
        bot.ensemble_models = [providers.AZURE_GPT5_MINI, providers.GEMINI_FLASH]
        self.assertIsNotNone(bot._draft_shortfall([providers.AZURE_GPT5_MINI]))  # Cup: 3 drafts from 2 providers
        bot.minibench_target = "minibench"
        self.assertIsNone(bot._draft_shortfall([providers.AZURE_GPT5_MINI]))
        self.assertEqual(bot._draft_shortfall([]), "no draft model answered")

    def test_no_draft_model_left_postpones_without_skipping_for_good(self) -> None:
        world = FakeWorld([post_json(1), post_json(2)])
        guards = make_guards()
        guards.providers.off["azure"] = "share used"
        stats, _, bot, _ = run(world, guards=guards)
        self.assertEqual(bot.forecast_calls, [])
        self.assertEqual(sorted(stats.postponed), [1, 2])
        self.assertEqual(stats.stopped, "no-draft-model-left")
        # Later, with a model back, the same questions are forecast.
        stats2, _, bot2, _ = run(world)
        self.assertEqual(sorted(stats2.forecast_now), [1, 2])

    def test_drafts_per_forecast_in_the_summary(self) -> None:
        world = FakeWorld([post_json(1), post_json(2)])
        world.bot_outcomes = {1: 1, 2: 4}
        stats, _, _, _ = run(world)
        self.assertEqual(stats.drafts_per_forecast, {1: 1, 4: 1})


# ------------------------------------------------------------------ 6. the cheap check


class FakeMetaculus(minibench.Metaculus):
    def __init__(self, posts, comments=(), fail: str | None = None) -> None:
        super().__init__("t", get=self._get, sleep=lambda s: None)
        self.posts, self.comments, self.fail = posts, list(comments), fail

    def _get(self, url, headers):
        if self.fail:
            raise minibench.HttpFailure(self.fail)
        if "/users/me" in url:
            return {"id": 7}
        if "/posts/" in url:
            assert "with_cp=true" in url, "my_forecasts is null without with_cp"
        if "/comments/" in url:
            return {"results": [{"on_post": p, "text": f"{SECRET}"} for p in self.comments]}
        return {"results": self.posts, "next": None}


class FakeGitHub:
    def __init__(self, cup=(), month=()) -> None:
        self._cup, self._month = list(cup), list(month)

    def cup_runs(self):
        return self._cup

    def month_runs(self, now):
        return self._month

    def is_public(self):
        return False


class CheapCheckTest(unittest.TestCase):
    def decide(self, mc, gh=None, now=NOW):
        log = minibench.SafeLog()
        return minibench_check.decide(now, "minibench", gh, mc, log), log

    def test_nothing_to_do(self) -> None:
        out, _ = self.decide(FakeMetaculus([post_json(1, forecast_at=NOW - timedelta(minutes=30))], comments=[1]))
        self.assertEqual((out["run"], out["reason"]), ("false", "nothing-to-do"))

    def test_an_open_question_without_a_forecast(self) -> None:
        out, log = self.decide(FakeMetaculus([post_json(1), post_json(2, forecast_at=NOW)], comments=[2]), FakeGitHub())
        self.assertEqual(out["run"], "true")
        self.assertEqual(int(out["budget_minutes"]), minibench.MAX_RUN_MINUTES)
        self.assertTrue(any("to_forecast_posts=1 " in line for line in log.lines))

    def test_a_recent_forecast_without_its_comment(self) -> None:
        out, log = self.decide(FakeMetaculus([post_json(1, forecast_at=NOW - timedelta(hours=1))]))
        self.assertEqual(out["run"], "true")
        self.assertTrue(any("forecast_without_comment=1" in line for line in log.lines))

    def test_minutes_budget(self) -> None:
        busy = [{"conclusion": "success", "status": "completed", "run_started_at": "2026-12-01T00:00:00Z",
                 "updated_at": "2026-12-01T20:00:00Z"}]  # 1,200 minutes used
        out, _ = self.decide(FakeMetaculus([post_json(1)]), FakeGitHub(month=busy))
        self.assertEqual((out["run"], out["reason"]), ("false", "actions-minutes-budget"))

    def test_metaculus_error(self) -> None:
        out, _ = self.decide(FakeMetaculus([], fail="HTTP429"))
        self.assertEqual((out["run"], out["reason"]), ("false", "metaculus-HTTP429"))

    def test_minutes_accounting(self) -> None:
        self.assertEqual(minibench.billed_minutes({"conclusion": "skipped"}, NOW), 0)
        self.assertEqual(minibench.billed_minutes({"status": "completed", "run_started_at": "2026-12-01T10:00:00Z",
                                                   "updated_at": "2026-12-01T10:00:15Z"}, NOW), 1)
        self.assertEqual(minibench.billed_minutes({"status": "completed", "run_started_at": "2026-12-01T10:00:00Z",
                                                   "updated_at": "2026-12-01T10:06:01Z"}, NOW), 7)
        week = datetime(2026, 12, 7, 0, 0, tzinfo=minibench.SOFIA)  # a Monday
        self.assertEqual(minibench.check_ticks(week, week + timedelta(days=7)), 2 * 24 + 5 * 12)
        start = datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc)
        left = minibench.forecasting_minutes_left(0, start)
        self.assertEqual(left, 1600 - 31 * minibench.CUP_RESERVE_PER_DAY - 30 - minibench.check_ticks(start, minibench.month_end(start)))
        self.assertGreaterEqual(minibench.CUP_RESERVE_PER_DAY, 9)  # the Cup's measured average incl. its backup no-op
        self.assertGreater(left, 600)

    def test_standard_library_only(self) -> None:
        # Step 33: tournament.py (imported by the check) and asknews_budget.py are standard library only too.
        for name in ("minibench.py", "minibench_check.py", "tournament.py", "asknews_budget.py"):
            tree = ast.parse((REPO_ROOT / name).read_text())
            modules = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
            modules |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
            self.assertLessEqual(modules - {"minibench", "tournament"}, set(sys.stdlib_module_names), name)

    def test_the_check_comes_before_any_setup(self) -> None:
        mb = yaml.safe_load((WORKFLOWS / "run_bot_on_minibench.yaml").read_text())
        job = mb["jobs"]["minibench_job"]
        steps = job["steps"]
        check = next(i for i, s in enumerate(steps) if s.get("id") == "check")
        self.assertEqual(steps[check]["run"], "python3 minibench_check.py")
        self.assertEqual(set(steps[check]["env"]), {"GITHUB_TOKEN", "METACULUS_TOKEN", "TARGET", "MINIBENCH_ENABLED",
                                                     "TOURNAMENT_ENABLED", "TOURNAMENT_PROJECT",  # step 33: variables only
                                                     "CUP_REPO", "CUP_GUARD_TOKEN", "MINIBENCH_MINUTES_FILE"})  # step 34
        # Step 34: the checkout, then the small cache with the measured minutes (numbers only).
        self.assertEqual([step["uses"].split("@")[0] for step in steps[:check]], ["actions/checkout", "actions/cache/restore"])
        self.assertEqual(steps[check - 1]["with"]["path"], ".minibench_minutes.json")
        for step in steps[check + 1:]:
            if step.get("name") == "Data check":  # step 37: fetches four fixed examples, forecasts nothing
                self.assertEqual(step["if"], "inputs.data_check")
                continue
            if step.get("name") == "Source check":  # step 38: opens ten fixed pages, forecasts nothing
                self.assertEqual(step["if"], "inputs.source_check")
                continue
            self.assertIn("steps.check.outputs.run == 'true'", step.get("if", ""))
        self.assertEqual(job["if"], "vars.BOT_WORKFLOW_HOME == github.repository && ("
                                    "vars.MINIBENCH_ENABLED == 'true' || vars.TOURNAMENT_ENABLED == 'true' || "
                                    "inputs.target == 'bot-testing-area' || inputs.target == 'tournament-test' || inputs.check_only || inputs.data_check || inputs.source_check)")
        for step in steps[check + 1:]:
            if step.get("name") not in ("Data check", "Source check"):
                self.assertIn("!inputs.check_only", step["if"])
        self.assertEqual(job["permissions"], {"actions": "read", "contents": "read"})


# ------------------------------------------------------------------ 7. content-free logs


class SafeLogTest(unittest.TestCase):
    def test_only_counts_ids_times_and_error_types(self) -> None:
        line = minibench.safe_line("question-done", post=46879, drafts=3, comment=True, error="EnsembleTooSmall",
                                   closes=NOW, posts=[1, 2], failed={"HTTP429": 2}, minutes=2.5)
        self.assertEqual(line, "question-done post=46879 drafts=3 comment=true error=EnsembleTooSmall "
                               "closes=2026-12-01T12:00:00Z posts=1,2 failed=HTTP429:2 minutes=2.5")
        for bad in ("Will X happen?", "two words", "x" * 65, f"{SECRET} title", "a\nb", ""):
            with self.subTest(bad=bad), self.assertRaises(minibench.UnsafeLogValue):
                minibench.safe_line("e", value=bad)
        with self.assertRaises(minibench.UnsafeLogValue):
            minibench.safe_line("e", value=object())

    def test_a_whole_run_logs_no_content(self) -> None:
        world = FakeWorld([post_json(1), post_json(2, forecast_at=NOW), post_json(3)])
        world.bot_outcomes[3] = ValueError(f"{SECRET} parse error with model text")
        world.comment_failures[1] = [RuntimeError(f"{SECRET} 502 body")]
        stats, log, _, _ = run(world)
        text = "\n".join(log.lines) + stats.markdown()
        self.assertNotIn(SECRET, text)
        for line in log.lines:
            self.assertRegex(line, r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ [a-z0-9-]+( [a-z_0-9]+=[A-Za-z0-9_.:+,\-]+)*$")
        self.assertIn("ValueError", stats.markdown())

    def test_the_check_logs_no_content(self) -> None:
        log = minibench.SafeLog()
        mc = FakeMetaculus([post_json(1), post_json(2, forecast_at=NOW)], comments=[2])
        minibench_check.decide(NOW, "minibench", FakeGitHub(), mc, log)
        self.assertNotIn(SECRET, "\n".join(log.lines))

    def test_the_process_prints_nothing_but_safe_lines(self) -> None:
        """main.py --mode minibench, offline: stdout and stderr silent, fd 3 only safe lines."""
        with tempfile.TemporaryDirectory() as tmp:
            env = {k: v for k, v in os.environ.items() if k not in ("ALLOW_SCORED_TOURNAMENTS", "GITHUB_TOKEN")}
            env.update(METACULUS_TOKEN="offline-test", OPENROUTER_API_KEY="offline-test",
                       HTTP_PROXY="http://127.0.0.1:9", HTTPS_PROXY="http://127.0.0.1:9", NO_PROXY="",
                       METACULUS_API_BASE_URL="http://127.0.0.1:9/api",
                       PROVIDER_LEDGER_FILE=os.path.join(tmp, "l.json"),
                       MINIBENCH_PENDING_FILE=os.path.join(tmp, "p.json"),
                       MINIBENCH_SEARCH_LEDGER=os.path.join(tmp, "s.json"),
                       GITHUB_STEP_SUMMARY=os.path.join(tmp, "summary.md"))
            read_fd, write_fd = os.pipe()
            result = subprocess.run(
                [sys.executable, "-c",
                 "import os,runpy,sys; os.dup2(int(sys.argv[1]), 3); sys.argv=['main.py','--mode','minibench'];"
                 "runpy.run_path('main.py', run_name='__main__')", str(write_fd)],
                cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=180, pass_fds=(write_fd,))
            os.close(write_fd)
            safe = os.read(read_fd, 100000).decode()
            os.close(read_fd)
            summary = Path(env["GITHUB_STEP_SUMMARY"]).read_text()
        self.assertEqual(result.returncode, 1)  # nothing reachable offline: a crash, by type only
        lines = safe.strip().splitlines()
        self.assertTrue(lines[0].endswith("run-start target=minibench"), lines)
        self.assertTrue(any(" run-crashed error=" in line for line in lines), lines)
        for line in lines:
            self.assertRegex(line, r"^\S+Z [a-z0-9-]+( [a-z_0-9]+=[A-Za-z0-9_.:+,\-]+)*$")
        self.assertNotIn("Run guards", result.stdout + result.stderr)
        self.assertNotIn("Traceback", result.stdout + result.stderr)
        self.assertIn("### MiniBench run (minibench)", summary)

    def test_the_workflow_sends_everything_else_to_dev_null(self) -> None:
        mb = (WORKFLOWS / "run_bot_on_minibench.yaml").read_text()
        self.assertIn('uv run python main.py --mode minibench --minibench-target "$TARGET" 3>&1 >/dev/null 2>&1', mb)
        self.assertNotIn("upload-artifact", mb)


# ------------------------------------------------------------------ 8. the Cup as it was


class CupUnchangedByStep26Test(unittest.TestCase):
    def test_the_cup_workflow_file_is_byte_identical(self) -> None:
        digest = hashlib.sha256((WORKFLOWS / "run_bot_on_metaculus_cup.yaml").read_bytes()).hexdigest()
        self.assertEqual(digest, CUP_WORKFLOW_SHA256)

    def test_the_cup_chain_quotas_and_ledger(self) -> None:
        chain = [llm.model for llm in main.utility_llm(0.3).chain]
        self.assertEqual(chain[:2], [providers.GEMINI_LITE, providers.GEMINI_LITE_FALLBACK])
        self.assertEqual({q.name: q.per_day for q in providers.QUOTAS.values()},
                         {"openrouter": 35, "gemini-3.6-flash": 5, "gemini-3.5-flash-lite": 80, "gemini-3.1-flash-lite": 40,
                          "gemini-3.8-flash": 6, "groq-qwen3.8-27b": 12, "azure-gpt-5-mini": 12})
        ledger = providers.ProviderLedger(None)
        ledger.add_usd("azure", 0.01)
        self.assertNotIn("usd_days", ledger.data)
        self.assertEqual(main.PIPELINE_VERSION, "v5.5")
        self.assertEqual(main.UPDATE_MIN_AGE_DAYS, 7)
        self.assertEqual(main.MIN_DRAFTS, 3)

    def test_the_daily_guard_and_schedule(self) -> None:
        cup = yaml.safe_load((WORKFLOWS / "run_bot_on_metaculus_cup.yaml").read_text())
        triggers = cup[True] if True in cup else cup["on"]
        self.assertEqual(triggers["schedule"], [{"cron": "17 10 * * *"}])
        self.assertEqual(cup["jobs"]["forecast_job"]["timeout-minutes"], 35)


# sha256 of the Cup workflow file in this repository.
CUP_WORKFLOW_SHA256 = "1f27f9370f4e274fb5453f9a1f0c23d55dcb194a77547360fed484ac3ea67e47"


if __name__ == "__main__":
    unittest.main()
