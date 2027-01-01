"""
Step 30: two small MiniBench changes before the round that starts around 2026-12-14. Offline tests for
- how the free providers' drafts follow their shares (since step 36: the target is always 4, and the shares
  decide how many of those drafts are theirs), over the questions still to forecast in each quota day (open now
  plus those expected to open, from the measured round timing);
- the timing of a round (profile of the five closed rounds, quota day ends, expected openings);
- MiniBench's Groq token share (102,500; the owner's other local use of the key is over);
- group posts: skipped on the MiniBench path only, the Cup forecasts them as before.

Run: uv run python -m unittest discover -s tests
"""
import ast
import sys
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock
from zoneinfo import ZoneInfo

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import offline_env  # noqa: E402, F401  (before main)

import main  # noqa: E402
import minibench  # noqa: E402
import providers  # noqa: E402
from forecasting_tools import BinaryQuestion  # noqa: E402

import test_minibench_step29 as s29  # noqa: E402

UTC = timezone.utc
PACIFIC = ZoneInfo("America/Los_Angeles")
NOW = s29.NOW  # 2026-12-01 16:49 UTC
AZ, GF, GQ, OR = "azure-gpt-5-mini", "gemini-3.6-flash", "groq-qwen3.8-27b", "openrouter"
MODELS = [("or1", "openrouter", OR), ("or2", "openrouter", OR), ("az", "azure", AZ), ("gf", "gemini", GF), ("gq", "groq", GQ)]


class TimingTest(unittest.TestCase):
    def test_profile_is_a_cumulative_share_of_a_round(self) -> None:
        profile = minibench.ROUND_OPEN_PROFILE
        self.assertEqual(profile[-1], 1.0)
        self.assertTrue(all(a <= b for a, b in zip(profile, profile[1:])))
        # Measured on the five closed rounds: about two thirds on day 1, nearly all by day 3.
        self.assertAlmostEqual(minibench.round_opened_fraction(24), 0.713, places=3)
        self.assertAlmostEqual(minibench.round_opened_fraction(48), 0.94, places=3)
        self.assertGreater(minibench.round_opened_fraction(72), 0.98)
        self.assertEqual(minibench.round_opened_fraction(500), 1.0)
        self.assertEqual(minibench.round_opened_fraction(-3), profile[0])
        # linear between the 6-hour points
        mid = (profile[1] + profile[2]) / 2
        self.assertAlmostEqual(minibench.round_opened_fraction(9), mid)

    def test_quota_days_end_at_their_own_midnight(self) -> None:
        winter = datetime(2026, 12, 2, 3, 0, tzinfo=UTC)
        self.assertEqual(minibench.quota_day_end(winter, ZoneInfo("UTC")), datetime(2026, 12, 3, 0, 0, tzinfo=UTC))
        self.assertEqual(minibench.quota_day_end(winter, PACIFIC), datetime(2026, 12, 2, 8, 0, tzinfo=UTC))  # 10:00 Sofia
        summer = datetime(2026, 7, 2, 3, 0, tzinfo=UTC)
        self.assertEqual(minibench.quota_day_end(summer, PACIFIC), datetime(2026, 7, 2, 7, 0, tzinfo=UTC))
        # just after a Pacific midnight, the next one is a day away
        self.assertEqual(minibench.quota_day_end(datetime(2026, 12, 2, 8, 1, tzinfo=UTC), PACIFIC),
                         datetime(2026, 12, 3, 8, 0, tzinfo=UTC))

    def test_expected_openings_follow_the_profile_less_what_has_opened(self) -> None:
        first = datetime(2026, 12, 14, 0, 10, tzinfo=UTC)
        now = first + timedelta(hours=12)
        end = first + timedelta(hours=24)
        # 60 x 0.713 by the end of hour 24, 25 opened already
        self.assertAlmostEqual(minibench.expected_openings(now, end, first, 25), 60 * 0.713 - 25, places=2)
        self.assertEqual(minibench.expected_openings(now, end, first, 50), 0.0)  # ahead of the profile: none
        self.assertEqual(minibench.expected_openings(now, first + timedelta(days=9), first, 55), 5.0)  # at most what is left
        self.assertEqual(minibench.expected_openings(now, end, first, 80), 0.0)
        self.assertAlmostEqual(minibench.expected_openings(now, end, first, 5, total=12), 12 * 0.713 - 5, places=2)

    def test_without_the_first_opening_every_question_of_the_round_not_seen_is_to_come(self) -> None:
        now = datetime(2026, 12, 14, 12, 0, tzinfo=UTC)
        self.assertEqual(minibench.expected_openings(now, now + timedelta(hours=3), None, 7), 53.0)
        self.assertEqual(minibench.expected_openings(now, now + timedelta(hours=3), None, 70), 0.0)

    def test_total_is_read_when_called(self) -> None:
        now = datetime(2026, 12, 14, 12, 0, tzinfo=UTC)
        with mock.patch.object(minibench, "ROUND_QUESTIONS", 9):
            self.assertEqual(minibench.expected_openings(now, now + timedelta(hours=3), None, 7), 2.0)

    def test_outlook_counts_the_open_questions_and_those_to_come_in_each_quota_day(self) -> None:
        first = datetime(2026, 12, 14, 0, 10, tzinfo=UTC)
        now = first + timedelta(hours=3)
        outlook = minibench.Outlook(todo=4, now=now, opened=6, first_open=first)
        utc_day = outlook.remaining(ZoneInfo("UTC"))  # to the end of Dec 14: 24 h after midnight, 23.8 after the first
        pacific_day = outlook.remaining(PACIFIC)  # to 08:00 UTC: shorter
        self.assertAlmostEqual(utc_day, 4 + 60 * minibench.round_opened_fraction(23 + 50 / 60) - 6, places=2)
        self.assertLess(pacific_day, utc_day)
        self.assertGreater(pacific_day, 4)
        # bot-testing-area has no timing: only the open questions
        self.assertEqual(minibench.Outlook(todo=4, now=now, expects_more=False).remaining(ZoneInfo("UTC")), 4.0)


class PartnerDraftsTest(unittest.TestCase):
    """Step 36: the target is fixed; how many of the drafts come from the free providers follows their shares."""

    ROOM = {OR: 12, AZ: 80, GF: 10, GQ: 20}
    PARTNERS = [m for m in MODELS if m[0] != "az"]

    def drafts(self, questions: float, room: dict | None = None, one_each: bool = True) -> int:
        return minibench.partner_drafts(self.PARTNERS, room or self.ROOM, dict.fromkeys((OR, GF, GQ), questions), one_each)

    def test_one_of_each_while_every_share_covers_every_question_left(self) -> None:
        self.assertEqual(self.drafts(1), 3)
        self.assertEqual(self.drafts(10), 3)

    def test_fewer_as_the_shares_get_tight(self) -> None:
        self.assertEqual(self.drafts(11), 2)  # Gemini's 10 no longer cover 11 questions
        self.assertEqual(self.drafts(21), 2)  # 42 drafts for 21 questions
        self.assertEqual(self.drafts(22), 1)
        self.assertEqual(self.drafts(60), 0)  # plan_question still asks one while any is left

    def test_a_provider_with_no_room_does_not_hold_the_others_back(self) -> None:
        self.assertEqual(self.drafts(5, {**self.ROOM, GF: 0}), 2)

    def test_second_models_count_only_when_asked_for(self) -> None:
        self.assertEqual(self.drafts(1, one_each=False), 4)
        self.assertEqual(self.drafts(6, one_each=False), 4)  # OpenRouter's 12 cover two drafts for 6
        self.assertEqual(self.drafts(12, one_each=False), 2)

    def test_constants(self) -> None:
        self.assertEqual((minibench.DRAFT_TARGET, minibench.TOURNAMENT_DRAFT_TARGET), (4, 6))
        self.assertEqual(minibench.REPEAT_DRAFTS, 3)


class RoomTest(unittest.TestCase):
    def setUp(self) -> None:
        s29.restore_patches(self)

    def test_groq_room_counts_expected_tokens_once_the_worst_case_fits(self) -> None:
        _, guards = s29.build_bot(s29.FakeProviders(), forecasts=[])
        registry = guards.providers
        self.assertEqual(minibench.GROQ_TOKENS_PER_DAY, 102_500)
        self.assertEqual(main.minibench_room(registry)[GQ], 1 + (102_500 - 7_500) // 5_000)  # 20
        registry.day_token_floors[GQ] = 102_500 - 7_500
        self.assertEqual(main.minibench_room(registry)[GQ], 1)  # the worst case just fits
        registry.day_token_floors[GQ] = 102_500 - 7_499
        self.assertEqual(main.minibench_room(registry)[GQ], 0)  # not even one: the registry would refuse it
        self.assertIn("per-day token share reached", registry.unavailable_reason(providers.GROQ_QWEN) or "")

    def test_the_day_room_leaves_out_the_runs_own_caps(self) -> None:
        _, guards = s29.build_bot(s29.FakeProviders(), forecasts=[])
        registry = guards.providers
        per_run = main.minibench_room(registry)
        day = main.minibench_room(registry, per_run=False)
        self.assertAlmostEqual(per_run[AZ], 1 + (0.75 - 0.038) / minibench.AZURE_USD_PER_DRAFT)  # the run's $0.75
        self.assertAlmostEqual(day[AZ], 1 + (2.00 - 0.038) / minibench.AZURE_USD_PER_DRAFT)  # the day's $2.00
        self.assertEqual(day[GF], 10.0)
        registry.per_run[GF] = 2  # a run cap of 2 limits this run's plan, not the day's room
        self.assertEqual(main.minibench_room(registry)[GF], 2.0)
        self.assertEqual(main.minibench_room(registry, per_run=False)[GF], 10.0)


class BotTargetTest(unittest.TestCase):
    """The real bot's choice of draft models (Azure, Gemini 3.6 Flash and Groq configured here)."""

    def setUp(self) -> None:
        s29.restore_patches(self)

    def plan(self, outlook, **kwargs):
        bot, guards = s29.build_bot(s29.FakeProviders(), **kwargs)
        guards.providers.off["openrouter"] = "test"  # offline, OpenRouter can only fail: Azure, Gemini and Groq remain
        bot.minibench_outlook = outlook
        question = s29.mb_question()
        return bot, bot._draft_models_for(question), question

    def providers_of(self, planned) -> dict[str, int]:
        return main.provider_counts(planned)

    def test_a_busy_day_gets_one_partner_and_three_gpt_5_mini(self) -> None:
        # 30 questions open now: Gemini's share (10) and Groq's (20) give each of them one draft.
        bot, planned, question = self.plan(minibench.Outlook(todo=30, now=NOW, expects_more=False), forecasts=[])
        self.assertEqual(bot.draft_targets[question.page_url], 4)
        self.assertEqual(self.providers_of(planned), {"azure": 3, "groq": 1})

    def test_a_quiet_day_gets_every_provider(self) -> None:
        bot, planned, question = self.plan(minibench.Outlook(todo=3, now=NOW, expects_more=False), forecasts=[])
        self.assertEqual(bot.draft_targets[question.page_url], 4)
        self.assertEqual(self.providers_of(planned), {"azure": 2, "gemini": 1, "groq": 1})

    def test_the_partners_follow_what_is_left_of_the_shares_not_of_the_run(self) -> None:
        # Nine Gemini calls used: one left for 3 questions. Groq alone covers them.
        outlook = minibench.Outlook(todo=3, now=NOW, expects_more=False)
        _, planned, _ = self.plan(outlook, ledger=s29.ledger_with({GF: 9}), forecasts=[])
        self.assertEqual(self.providers_of(planned), {"azure": 3, "groq": 1})
        _, planned, _ = self.plan(minibench.Outlook(todo=1, now=NOW, expects_more=False), ledger=s29.ledger_with({GF: 9}),
                                  forecasts=[])
        self.assertEqual(self.providers_of(planned), {"azure": 2, "gemini": 1, "groq": 1})

    def test_the_cup_is_untouched(self) -> None:
        bot, _, _ = self.plan(minibench.Outlook(todo=30, now=NOW, expects_more=False), forecasts=[])
        bot.minibench_target = None
        question = s29.mb_question()
        self.assertEqual(bot._draft_models_for(question), bot.ensemble_models)  # every model, no target


class WholeRunTest(unittest.TestCase):
    """run_minibench with the real bot: the target as the log and the summary show it."""

    def setUp(self) -> None:
        # The step-29 round harness (fake Metaculus and providers, the 2026-12-01 quota state), used as a helper.
        self.helper = s29.WholeRunTest("run_round")
        self.helper.setUp()
        self.addCleanup(self.helper.doCleanups)

    def run_round(self, *args, **kwargs):
        # Offline, OpenRouter (litellm) can only fail: keep it out of the plan; Azure, Gemini and Groq remain.
        return self.helper.run_round(*args, openrouter_off=True, **kwargs)

    def old_post(self) -> dict:
        """A closed question of the same round that opened three days earlier (the round timing sees it)."""
        post = s29.listing_post(40001)
        post["question"]["open_time"] = (NOW - timedelta(days=3)).isoformat()
        post["question"]["scheduled_close_time"] = (NOW - timedelta(days=3) + timedelta(hours=3)).isoformat()
        return post

    def done_lines(self, log) -> list[str]:
        return [line for line in log.lines if " question-done " in line]

    def test_the_first_day_of_a_round_gets_four_drafts_one_of_them_a_partners(self) -> None:
        posts = [s29.listing_post(46900 + i) for i in range(4)]  # opened 20 minutes ago: the round has just begun
        stats, log, _, _ = self.run_round(posts, [], round_total=60)
        done = self.done_lines(log)
        self.assertEqual(len(done), 4)
        self.assertIn("drafts=4 target=4 by_provider=azure:3,groq:1", done[0])
        self.assertEqual(stats.draft_targets, {4: 4})
        self.assertIn("Draft target chosen (target:forecasts): 4:4", stats.markdown())
        start = next(line for line in log.lines if " question-start " in line)
        self.assertRegex(start, r"question-start post=\d+ closes=\S+ todo=4 opened=4")
        timing = next(line for line in log.lines if " round-timing " in line)
        self.assertRegex(timing, r"round-timing ok=true opened=4 first_open=2026-12-01T16:29:00Z")

    def test_late_in_a_round_the_partners_give_one_each(self) -> None:
        posts = [self.old_post()] + [s29.listing_post(46900 + i) for i in range(3)]
        stats, log, _, _ = self.run_round(posts, [], round_total=4)  # the whole round: 4 questions, 3 still to forecast
        done = self.done_lines(log)
        self.assertEqual(len(done), 3)
        for line in done:
            self.assertIn("drafts=4 target=4 by_provider=azure:2,gemini:1,groq:1", line)  # OpenRouter is not configured here
        self.assertEqual(stats.draft_targets, {4: 3})

    def test_questions_still_to_come_keep_the_partners_at_one(self) -> None:
        # Same three open questions, but the round has 60 and has opened 4: many more are expected today.
        posts = [self.old_post()] + [s29.listing_post(46900 + i) for i in range(3)]
        stats, log, _, _ = self.run_round(posts, [], round_total=60)
        # three days in, the profile says everything is open: 60 x ~1.0 - 4 opened, capped by what is left (56)
        self.assertEqual(stats.draft_targets, {4: 3})
        self.assertEqual(stats.drafts_by_provider["azure"], 9)

    def test_a_round_that_cannot_be_read_is_planned_for_the_worst(self) -> None:
        self.helper.round_error = requests_error()
        posts = [s29.listing_post(46900 + i) for i in range(2)]
        stats, log, _, _ = self.run_round(posts, [], round_total=60)
        timing = next(line for line in log.lines if " round-timing " in line)
        self.assertIn("round-timing ok=false error=HTTPError", timing)
        self.assertEqual(stats.drafts_by_provider["azure"], 6)  # the whole round to come: one partner a question
        self.assertEqual(stats.draft_targets, {4: 2})
        self.assertEqual(stats.failed, {})
        self.assertEqual(len(stats.forecast_now), 2)

    def test_log_and_summary_hold_no_content(self) -> None:
        posts = [s29.listing_post(46900 + i) for i in range(2)]
        stats, log, _, _ = self.run_round(posts, [], round_total=60)
        for line in log.lines:
            self.assertNotIn(s29.SECRET, line)
        self.assertNotIn(s29.SECRET, stats.markdown())


def requests_error() -> BaseException:
    import requests

    return requests.HTTPError("503 Server Error")


class SharesTest(unittest.TestCase):
    def test_groq_tokens_fit_next_to_the_cup(self) -> None:
        worst = minibench.GROQ_TOKENS_PER_DRAFT_WORST
        cup_day = providers.QUOTAS[GQ].per_day * worst  # the Cup's day cap at the worst case
        self.assertEqual(cup_day, 90_000)
        self.assertEqual(minibench.GROQ_TOKENS_PER_DAY, 200_000 - cup_day - worst)  # one request of margin

    def test_groq_pacing_and_free_limits_hold(self) -> None:
        groq = providers.QUOTAS[GQ]
        self.assertGreaterEqual(groq.min_interval, 60.0)  # 8,000 tokens a minute: a request up to 7,500 a minute
        # 1,000 requests a day and 30 a minute are not near: the share is at most 102,500 / 3,367 ~ 30 drafts
        self.assertLessEqual(groq.per_day + minibench.SHARES[GQ], 1000)
        self.assertLessEqual(minibench.GROQ_TOKENS_PER_DAY // minibench.GROQ_TOKENS_PER_DRAFT_EXPECTED, minibench.SHARES[GQ])
        self.assertEqual(providers.MODELS[providers.GROQ_QWEN].max_input_tokens + providers.MODELS[providers.GROQ_QWEN].max_output_tokens,
                         minibench.GROQ_TOKENS_PER_DRAFT_WORST)

    def test_the_other_shares_and_the_cup_are_as_before(self) -> None:
        self.assertEqual(minibench.SHARES["openrouter"], 12)
        self.assertEqual(minibench.SHARES["gemini-3.6-flash"], 10)
        self.assertEqual((minibench.AZURE_USD_PER_RUN, minibench.AZURE_USD_PER_DAY), (0.75, 2.00))  # step 36
        self.assertEqual(minibench.EXA_SEARCHES_PER_MONTH, 2_250)
        self.assertEqual(main.PIPELINE_VERSION, "v5.3")


class GroupPostsTest(unittest.TestCase):
    """Step 29 skips group posts on the MiniBench path only; the Cup forecasts them as before."""

    def test_minibench_selection_skips_a_group_post(self) -> None:
        group = {"id": 43325, "group_of_questions": {"questions": [
            {"id": 1, "scheduled_close_time": (NOW + timedelta(days=9)).isoformat(), "my_forecasts": {"history": []}}]}}
        questions = minibench.open_questions([group, s29.listing_post(46893)], NOW)
        self.assertEqual([q.post_id for q in minibench.to_forecast(questions, NOW)], [46893])

    def test_the_cup_selection_keeps_the_subquestions_of_a_group(self) -> None:
        def sub(question_id: int, option: str) -> BinaryQuestion:
            return BinaryQuestion(
                question_text="q", id_of_post=777, id_of_question=question_id, page_url="https://www.metaculus.com/questions/777",
                group_question_option=option, close_time=NOW + timedelta(days=2), already_forecasted=False,
            )

        a, b, c = sub(1, "A"), sub(2, "B"), sub(3, "C")
        selection = main.select_cup_questions([a, b, c], 3, NOW, llm_calls_left=500, metaculus_requests_left=500)
        self.assertEqual([q.id_of_question for q in selection.new], [1, 2, 3])

    def test_only_the_minibench_path_uses_the_group_skip(self) -> None:
        # Static: minibench.open_questions / minibench.to_forecast are called from run_minibench (and the MiniBench
        # check) and nowhere else in main.py; the Cup path (select_cup_questions, main's Cup branch) never names them.
        tree = ast.parse((REPO_ROOT / "main.py").read_text(encoding="utf-8"))
        users = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for inner in ast.walk(node):
                    if (isinstance(inner, ast.Attribute) and isinstance(inner.value, ast.Name) and inner.value.id == "minibench"
                            and inner.attr in {"to_forecast", "open_questions", "OpenQuestion"}):
                        users.add(node.name)
        self.assertEqual(users, {"run_minibench"})
        source = (REPO_ROOT / "main.py").read_text(encoding="utf-8")
        cup = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "select_cup_questions")
        self.assertNotIn("minibench", ast.get_source_segment(source, cup))
        # the cheap check belongs to MiniBench's workflow, not the Cup's
        cup_workflow = (REPO_ROOT / ".github" / "workflows" / "run_bot_on_metaculus_cup.yaml").read_text()
        self.assertNotIn("minibench", cup_workflow)


if __name__ == "__main__":
    unittest.main()
