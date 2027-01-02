"""
Step 29: MiniBench before its next round. Offline tests for
- the ValueError of 2026-12-01 (OpenRouter's share used up by six forecasts in the UTC day, Exa's
  share used up, Gemini 3.6 Flash and Groq out): one draft is enough, a share that runs out never
  fails a question, a question with no draft model left is postponed, a failure names its function;
- the safe log: drafts by provider per forecast, each share used and left per run, the ledger line;
- counting from the ledger, with the stateless count only for forecasts the ledger does not know;
- the shares: Groq in tokens, Exa per month, the four-draft plan, Azure drafts before the Azure critic;
- the Cup's chain, caps and schedule unchanged.

Run: uv run python -m unittest discover -s tests
"""
import asyncio
import json
import os
import re
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

import httpx
import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import offline_env  # noqa: E402, F401  (before main)

import yaml  # noqa: E402

import main  # noqa: E402
import minibench  # noqa: E402
import providers  # noqa: E402
from bot_helpers import RunGuards  # noqa: E402
from forecasting_tools import BinaryQuestion, GeneralLlm  # noqa: E402
from exa_news import ExaResearcher  # noqa: E402
from tavily_news import TavilyResearcher  # noqa: E402

NOW = datetime(2026, 12, 1, 16, 49, tzinfo=timezone.utc)  # the first failure of 2026-12-01
SECRET = "ZQX-SECRET"  # stands for any title, text or reasoning: must never reach a log
MB_PROJECT = {"id": 33204, "slug": "minibench", "name": "MiniBench", "type": "question_series"}
KEYS = {
    "GEMINI_API_KEY": "g", "GROQ_API_KEY": "q", "AZURE_OPENAI_API_KEY": "a",
    "AZURE_OPENAI_ENDPOINT": "https://x.services.ai.azure.com/openai/v1", "TAVILY_API_KEY": "t", "EXA_API_KEY": "e",
}
WORKFLOW_CAPS = {  # run_bot_on_minibench.yaml
    "MAX_OPENROUTER_CALLS_PER_RUN": "12", "MAX_GEMINI_FLASH_CALLS_PER_RUN": "10",
    "MAX_GEMINI_LITE_CALLS_PER_RUN": "175", "MAX_GEMINI_LITE_FALLBACK_CALLS_PER_RUN": "240",
    "MAX_GEMINI_CRITIC_CALLS_PER_RUN": "9", "MAX_GROQ_CALLS_PER_RUN": "20", "MAX_AZURE_CALLS_PER_RUN": "150",
    "AZURE_MAX_USD_PER_RUN": "0.75",
}
GROQ = providers.QUOTAS["groq-qwen3.8-27b"]


def restore_patches(test: unittest.TestCase) -> None:
    """RunGuards.install() patches these process-wide; put them back after the test."""
    for owner, name in [(httpx.AsyncClient, "send"), (httpx.Client, "send"), (requests.Session, "request"),
                        (GeneralLlm, "_mockable_direct_call_to_model")]:
        patcher = mock.patch.object(owner, name, getattr(owner, name))
        patcher.start()
        test.addCleanup(patcher.stop)
    test.addCleanup(setattr, providers, "ACTIVE", None)


class FakeProviders:
    """Azure, Gemini and Groq as the registry sees them, and Tavily. Records models and hosts only."""

    def __init__(self) -> None:
        self.calls: dict[str, int] = {}
        self.fail: set[str] = set()  # api model names answering 503
        self.usage_tokens: dict[str, int] = {}  # api model name -> total tokens reported
        self.answers: dict[str, str] = {}  # api model name -> draft answer

    def llm(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        model = body["model"]
        self.calls[model] = self.calls.get(model, 0) + 1
        if model in self.fail:
            return httpx.Response(503, json={"error": {"message": "overloaded"}})
        prompt = body["messages"][0]["content"].lstrip()
        if prompt.startswith("You write news search queries"):
            text = "LATEST: a\nARCHIVE: b\nMARKET: c\nEXA_NEWS: d\nEXA_BACKGROUND: e\nKEYWORDS: f"
        elif prompt.startswith("You extract dated facts"):
            text = "Dated facts:\n- [2026-11-30] a fact (source: example.org)"
        elif prompt.startswith("Please summarize"):
            text = "As of 2026-12-01: a summary."
        elif prompt.startswith("You are the reviewer"):
            n = len(re.findall(r"^=== Draft \d+ ===$", prompt, re.M))
            text = ("VERDICTS:\n" + "\n".join(f"Draft {i}: keep | error: none | fine." for i in range(1, n + 1))
                    + "\n\nOWN FORECAST:\nfine\nProbability: 40%")
        else:
            text = self.answers.get(model, f"(a) {SECRET} reasoning.\nProbability: 35%")
        total = self.usage_tokens.get(model, 1500)
        return httpx.Response(200, json={"choices": [{"message": {"content": text}, "finish_reason": "stop"}],
                                         "usage": {"prompt_tokens": total - 500, "completion_tokens": 500,
                                                   "total_tokens": total}})

    def search(self, request: httpx.Request) -> httpx.Response:
        self.calls[request.url.host] = self.calls.get(request.url.host, 0) + 1
        if request.url.host == "api.exa.ai":
            return httpx.Response(200, json={"results": [{"title": "e", "url": "https://news.example.org/b",
                                                          "highlights": ["h"], "publishedDate": "2026-11-29T08:00:00Z"}],
                                             "costDollars": {"total": 0.004}})
        return httpx.Response(200, json={"results": [{"title": "t", "url": "https://news.example.org/a",
                                                      "content": "c", "published_date": "2026-11-30T08:00:00Z"}]})


async def no_sleep(_seconds: float) -> None:
    return None


def mb_question(post_id: int = 46893, target: str = "minibench") -> BinaryQuestion:
    project, slugs = (33204, ["minibench"]) if target == "minibench" else (32977, ["bot-testing-area"])
    return BinaryQuestion(
        question_text=f"{SECRET} title {post_id}?", id_of_post=post_id, id_of_question=post_id + 100000,
        page_url=f"https://www.metaculus.com/questions/{post_id}", default_project_id=project,
        tournament_slugs=slugs, resolution_criteria=f"{SECRET} rc", fine_print="fp",
    )


def forecast_times(n: int, now: datetime = NOW) -> list[tuple[int, datetime]]:
    """n MiniBench forecasts earlier today (UTC and Pacific day), posts 46880 + i."""
    return [(46880 + i, now - timedelta(minutes=12 * (i + 1))) for i in range(n)]


def build_bot(fake: FakeProviders, ledger: providers.ProviderLedger | None = None, target: str = "minibench",
              forecasts: list[tuple[int, datetime]] | None = None, exa_used: int = 0,
              searches: minibench.SearchLedger | None = None):
    """The bot as main.py builds it for --mode minibench, with fake endpoints and the given quota state."""
    ledger = ledger or providers.ProviderLedger(None, now=lambda: NOW, track_day_usd=True, track_minibench=True)
    env = {**KEYS, **WORKFLOW_CAPS}
    registry = providers.ProviderRegistry(ledger=ledger, env=env, transport=httpx.MockTransport(fake.llm), sleep=no_sleep)
    guards = RunGuards(
        providers=registry, max_exa_searches=30, max_exa_searches_per_question=main.MAX_EXA_SEARCHES_PER_QUESTION,
        max_market_requests=0, max_llm_calls=200, max_metaculus_requests=120, max_asknews_calls=0,
        max_news_requests=48, max_tavily_searches=45, max_tavily_searches_per_question=main.MAX_TAVILY_SEARCHES_PER_QUESTION,
    ).install()
    draft_models = main.ENSEMBLE_MODELS + [m for m in main.EXTRA_DRAFT_MODELS if registry.configured(providers.provider_of(m))]
    bot = main.polypus(
        research_reports_per_question=1, predictions_per_research_report=len(draft_models),
        required_successful_predictions=main.MIN_ENSEMBLE_MODELS / len(draft_models),
        use_research_summary_to_forecast=False, publish_reports_to_metaculus=False, folder_to_save_reports_to=None,
        skip_previously_forecasted_questions=True, extra_metadata_in_explanation=True,
        llms={"default": main.ensemble_llm(main.ENSEMBLE_MODELS[0]), "summarizer": main.utility_llm(0.3),
              "researcher": main.NEWS_RESEARCHER, "parser": main.utility_llm(0.0)},
    )
    bot.ensemble_models = draft_models
    bot.critic_llms = main.critic_llms()
    bot.run_guards = guards
    bot.tavily = TavilyResearcher("t", guards.try_charge_tavily_search, transport=httpx.MockTransport(fake.search))
    bot.exa = ExaResearcher("e", guards.try_charge_exa_search, transport=httpx.MockTransport(fake.search))
    bot.minibench_target = target
    bot.minibench_project = 33204
    searches = searches or minibench.SearchLedger(None)
    if exa_used:
        searches.add(NOW, exa_used, 0)
    counted = main.count_minibench_usage(registry, searches, forecasts or [], NOW)
    main.configure_minibench_quotas(guards, counted, searches, NOW)
    return bot, guards


def ledger_with(calls: dict[str, int] | None = None) -> providers.ProviderLedger:
    ledger = providers.ProviderLedger(None, now=lambda: NOW, track_day_usd=True, track_minibench=True)
    ledger.has_forecast_record = True
    for quota, n in (calls or {}).items():
        for _ in range(n):
            ledger.add_call(providers.QUOTAS[quota])
    return ledger


def run_forecast(bot: main.polypus, question: BinaryQuestion):
    return asyncio.run(bot.forecast_questions([question], return_exceptions=True))[0]


# ------------------------------------------------------------------ 1. the ValueError of 2026-12-01


class OneDraftIsEnoughTest(unittest.TestCase):
    def setUp(self) -> None:
        restore_patches(self)
        env = mock.patch.dict(os.environ, KEYS)
        env.start()
        self.addCleanup(env.stop)
        self.fake = FakeProviders()

    def test_the_quota_state_of_2026_12_01_now_posts_with_azure_alone(self) -> None:
        # Six forecasts in the UTC day (OpenRouter 18 of 12 counted), Exa's month used up, and Gemini 3.6
        # Flash and Groq answering 503: only Azure drafts, three times (step 36; it was once, and forecasting-tools
        # raised ValueError).
        searches = minibench.SearchLedger(None)
        searches.exa_months = {"2026-12": minibench.EXA_SEARCHES_PER_MONTH}
        bot, guards = build_bot(self.fake, ledger=ledger_with(), forecasts=forecast_times(6), searches=searches)
        self.fake.fail = {"gemini-3.6-flash", "qwen/qwen3.8-27b"}
        self.assertEqual(guards.max_exa_searches, 0)
        self.assertIn("per-day cap", guards.providers.unavailable_reason(main.registry_name(main.ENSEMBLE_MODELS[0])))
        report = run_forecast(bot, mb_question())
        self.assertNotIsInstance(report, BaseException, msg=main._error_type(report) if isinstance(report, BaseException) else "")
        self.assertEqual(bot.draft_counts[mb_question().page_url], 3)
        self.assertEqual(bot.draft_providers[mb_question().page_url], {"azure": 3})
        self.assertEqual(bot.draft_failures[mb_question().page_url], {"gemini": 1, "groq": 1})
        self.assertNotIn("api.exa.ai", self.fake.calls)  # the used-up source is left out, not failed
        self.assertEqual(self.fake.calls["api.tavily.com"], 3)
        self.assertAlmostEqual(report.prediction, 0.35)

    def test_without_the_fix_forecasting_tools_raises_valueerror_in_its_count_check(self) -> None:
        bot, _ = build_bot(self.fake, ledger=ledger_with(), forecasts=forecast_times(6))
        self.fake.fail = {"gemini-3.6-flash", "qwen/qwen3.8-27b"}
        original = main.ForecastBot._handle_errors_in__run_individual_question
        with mock.patch.object(main.polypus, "_handle_errors_in__run_individual_question", original), \
                mock.patch.object(minibench, "REPEAT_DRAFTS", 1):  # one draft, as it was before step 36
            report = run_forecast(bot, mb_question())
        self.assertIsInstance(report, BaseException)  # wrapped by forecasting-tools; the log reads the innermost
        self.assertEqual(main._error_type(report), "ValueError")
        self.assertEqual(main._error_where(report), "ForecastBot._handle_errors_in__run_individual_question")

    def test_the_check_still_holds_off_minibench(self) -> None:
        bot, _ = build_bot(self.fake)
        bot.minibench_target = None
        with self.assertRaises(ValueError):
            asyncio.run(bot._handle_errors_in__run_individual_question([object()], [], [], None))
        bot.minibench_target = "minibench"
        asyncio.run(bot._handle_errors_in__run_individual_question([object()], [], [], None))  # no error

    def test_shares_used_up_mid_question_postpone_it(self) -> None:
        # Every share ran out between the run's check and the drafts: nothing can be planned, no request is
        # sent, and run_minibench postpones the question. The same when every planned model refuses before a
        # request (ProviderUnavailable); a model that answered with an error makes it a failure.
        bot, guards = build_bot(self.fake, ledger=ledger_with(), forecasts=forecast_times(6))
        for provider in ("azure", "gemini", "groq"):
            guards.providers.off[provider] = "share used"
        report = run_forecast(bot, mb_question())
        self.assertIsInstance(report, BaseException)
        self.assertTrue(main.only_share_shortfalls(report))
        self.assertFalse(any(m in self.fake.calls for m in ("gpt-5-mini", "gemini-3.6-flash", "qwen/qwen3.8-27b")))
        refused = main.EnsembleTooSmall("x", failures=[("azure/gpt-5-mini", providers.ProviderUnavailable("day cap"))])
        self.assertTrue(main.only_share_shortfalls(refused))
        failed = main.EnsembleTooSmall("x", failures=[("azure/gpt-5-mini", providers.ProviderHttpError("azure", 500, "x"))])
        self.assertFalse(main.only_share_shortfalls(failed))
        self.assertFalse(main.only_share_shortfalls(ValueError("x")))

    def test_a_used_up_utility_or_critic_share_never_fails_the_question(self) -> None:
        ledger = ledger_with({"gemini-3.5-flash-lite": 325, "gemini-3.1-flash-lite": 390, "gemini-3.8-flash": 9})
        bot, _ = build_bot(self.fake, ledger=ledger, forecasts=forecast_times(6))
        report = run_forecast(bot, mb_question())
        self.assertNotIsInstance(report, BaseException)
        self.assertNotIn("gemini-3.5-flash-lite", self.fake.calls)
        self.assertNotIn("gemini-3.8-flash", self.fake.calls)
        self.assertGreaterEqual(bot.draft_counts[mb_question().page_url], 2)


class ErrorWhereTest(unittest.TestCase):
    def test_the_raising_function_by_qualified_name(self) -> None:
        class Thing:
            def explode(self) -> None:
                raise ValueError(f"{SECRET} text")

        try:
            Thing().explode()
        except ValueError as e:
            where = main._error_where(e)
        self.assertTrue(where.endswith("Thing.explode"))
        self.assertNotIn("<", where)
        self.assertEqual(minibench.safe_line("x", where=where).split("=")[1], where)  # a log word
        self.assertNotIn(SECRET, where)

    def test_inside_forecasting_tools_wrappers(self) -> None:
        def inner() -> None:
            raise KeyError("k")

        try:
            try:
                inner()
            except KeyError as e:
                raise RuntimeError(f"{SECRET} wrapped") from e
        except RuntimeError as outer:
            self.assertTrue(main._error_where(ExceptionGroup("g", [outer])).endswith("inner"))
            self.assertEqual(main._error_type(ExceptionGroup("g", [outer])), "KeyError")


# ------------------------------------------------------------------ 2. the safe log of a whole run


def listing_post(post_id: int, close_in_min: int = 150) -> dict:
    return {"id": post_id, "title": f"{SECRET} post", "projects": {"default_project": MB_PROJECT},
            "question": {"id": post_id + 100000, "title": f"{SECRET} q", "open_time": (NOW - timedelta(minutes=20)).isoformat(),
                         "scheduled_close_time": (NOW + timedelta(minutes=close_in_min)).isoformat(),
                         "actual_close_time": None, "my_forecasts": {"history": [], "latest": None}}}


class WholeRunTest(unittest.TestCase):
    """run_minibench with the real bot: fake Metaculus, fake providers, the 2026-12-01 quota state."""

    def setUp(self) -> None:
        restore_patches(self)
        env = mock.patch.dict(os.environ, KEYS)
        env.start()
        self.addCleanup(env.stop)
        self.fake = FakeProviders()
        self.posted: list[int] = []

    round_error: BaseException | None = None  # step 30: make the round-timing listing fail

    def run_round(self, posts: list[dict], forecasts_today: list[tuple[int, datetime]], ledger=None, fail=(),
                  openrouter_off: bool = False, round_total: int | None = None):
        self.fake.fail = set(fail)
        bot, guards = build_bot(self.fake, ledger=ledger or ledger_with(), forecasts=[])
        if openrouter_off:  # offline, OpenRouter (litellm) can only fail; keep it out of the plan
            guards.providers.off["openrouter"] = "test"
        mine = {"results": [
            {"id": post, "projects": {"default_project": MB_PROJECT},
             "question": {"id": post + 100000, "my_forecasts": {"history": [{"start_time": when.timestamp()}]}}}
            for post, when in forecasts_today], "next": None}

        def get(client, path, params=None):
            if path == "/users/me":
                return {"id": 7}
            if path == "/posts/" and "forecaster_id" in (params or {}):
                return mine
            if path == "/posts/" and isinstance((params or {}).get("statuses"), list) and self.round_error is not None:
                raise self.round_error
            if path == "/posts/":
                return {"results": [p for p in posts if p["id"] not in self.posted], "next": None}
            raise AssertionError(path)

        async def publish(report, client, guards_, me, pending, log, sleep=None):
            self.posted.append(report.question.id_of_post)
            return True

        class Client:
            def get_question_by_post_id(self, post_id):
                return mb_question(post_id)

        log = minibench.SafeLog(clock=lambda: NOW)
        clock = iter(range(0, 10_000, 60))
        # Step 30: these tests are about the plan's models and failures, not the adaptive target: the round
        # is taken to be just these questions, so nothing more is expected to open and 4 drafts are chosen.
        with mock.patch.object(main, "_metaculus_get", get), mock.patch.object(main, "publish_minibench_forecast", publish), \
                mock.patch.object(minibench, "ROUND_QUESTIONS", len(posts) if round_total is None else round_total):
            stats = asyncio.run(main.run_minibench(
                bot, Client(), guards, "minibench", 45, log, minibench.PendingComments(None),
                minibench.SearchLedger(None), now=lambda: NOW, clock=lambda: float(next(clock)),
                sleep=lambda s: None, cup_active=lambda: False,
            ))
        return stats, log, bot, guards

    def test_failures_of_2026_12_01_become_forecasts_and_the_log_names_providers(self) -> None:
        stats, log, _, guards = self.run_round([listing_post(46893), listing_post(46894)], forecast_times(6),
                                               fail={"gemini-3.6-flash", "qwen/qwen3.8-27b"})
        self.assertEqual(stats.failed, {})
        self.assertEqual(sorted(stats.forecast_now), [46893, 46894])
        done = [line for line in log.lines if " question-done " in line]
        self.assertEqual(len(done), 2)
        # The first asks Gemini and Groq too (both 503, then off for the run); the second only Azure.
        self.assertIn("drafts=3 target=4 by_provider=azure:3 failed_by_provider=gemini:1,groq:1", done[0])
        self.assertIn("drafts=3 target=4 by_provider=azure:3 failed_by_provider=- ", done[1])
        self.assertEqual(stats.drafts_by_provider, {"azure": 6})
        self.assertIn("Drafts by provider (all forecasts): azure:6", stats.markdown())
        start = next(line for line in log.lines if " shares-start " in line)
        end = next(line for line in log.lines if " shares-end " in line)
        for line in (start, end):
            self.assertRegex(line, r"used=azure-gpt-5-mini:\d+,azure-usd:[\d.]+,azure-usd-month:[\d.]+,exa-month:\d+,"
                                   r"gemini-3\.1-flash-lite:\d+")
            self.assertIn("groq-tokens:", line)
            self.assertIn("left=azure-gpt-5-mini:", line)
            self.assertIn("openrouter:0", line.split(" left=")[1])  # 18 of 12: none left
        # The six forecasts the ledger does not know: 4 Exa and 3 Tavily searches each (the run cap is not the share).
        self.assertIn("exa-month:24,", start)
        self.assertIn("exa-month:2036,", start.split(" left=")[1])
        self.assertIn("groq-tokens:45000,", start)  # 6 x 7,500
        self.assertRegex(end, r"tavily-month:24 left=")  # + this run's two questions, 3 searches each
        ledger_line = next(line for line in log.lines if " ledger " in line)
        self.assertIn("mode=ledger known=0 unknown=6", ledger_line)
        # The forecasts are now in the ledger: a later run counts them by their actual calls.
        self.assertEqual(set(guards.providers.ledger.known_forecasts()), {46893, 46894})
        for line in log.lines:
            self.assertNotIn(SECRET, line)
            self.assertNotIn("Probability", line)

    def test_a_failure_line_names_the_function(self) -> None:
        with mock.patch.object(main.polypus, "_digest_research", side_effect=ValueError(f"{SECRET} boom")):
            stats, log, _, _ = self.run_round([listing_post(46895)], [])
        failed = [line for line in log.lines if " question-failed " in line]
        self.assertEqual(len(failed), 1)
        self.assertRegex(failed[0], r"question-failed post=46895 error=ValueError where=\S+ minutes=")
        self.assertNotIn(SECRET, failed[0])
        self.assertEqual(stats.failed, {"ValueError": 1})

    def test_no_draft_model_left_postpones_the_rest(self) -> None:
        ledger = ledger_with()
        ledger.add_usd("azure", minibench.AZURE_USD_PER_DAY)  # Azure's day used up
        ledger.add_tokens(GROQ, minibench.GROQ_TOKENS_PER_DAY)
        for _ in range(10):
            ledger.add_call(providers.QUOTAS["gemini-3.6-flash"])
        stats, log, _, _ = self.run_round([listing_post(46896), listing_post(46897)], forecast_times(6), ledger=ledger)
        self.assertEqual(stats.failed, {})
        self.assertEqual(sorted(stats.postponed), [46896, 46897])
        self.assertEqual(stats.stopped, "no-draft-model-left")
        self.assertEqual(self.fake.calls, {})  # nothing was paid for

    def test_the_draft_plan_spreads_the_shares(self) -> None:
        stats, log, bot, _ = self.run_round([listing_post(46898)], [], openrouter_off=True)
        done = [line for line in log.lines if " question-done " in line]
        self.assertEqual(len(done), 1, msg=[line.split(" ", 2)[1] for line in log.lines])
        # Two partners (OpenRouter is out here), and gpt-5-mini fills up to the target (step 36).
        self.assertIn("drafts=4 target=4 by_provider=azure:2,gemini:1,groq:1 failed_by_provider=- ", done[0])
        self.assertEqual(self.fake.calls.get("gemini-3.6-flash"), 1)
        self.assertEqual(self.fake.calls.get("qwen/qwen3.8-27b"), 1)
        self.assertEqual(self.fake.calls.get("api.exa.ai"), 2)  # Exa's monthly share has room


class GroupPostTest(unittest.TestCase):
    def test_a_group_post_is_never_selected(self) -> None:
        # Live check 2026-12-06: bot-testing-area post 43325 is a group; forecasting-tools' get_question_by_post_id
        # raises ValueError for it, so every run failed on it. No MiniBench post of the five closed rounds was a group.
        group = {"id": 43325, "group_of_questions": {"questions": [
            {"id": 1, "scheduled_close_time": (NOW + timedelta(days=9)).isoformat(), "my_forecasts": {"history": []}},
            {"id": 2, "scheduled_close_time": (NOW + timedelta(days=9)).isoformat(), "my_forecasts": {"history": []}}]}}
        single = listing_post(46893)
        questions = minibench.open_questions([group, single], NOW)
        self.assertEqual(len(questions), 3)
        self.assertEqual([q.post_id for q in minibench.to_forecast(questions, NOW)], [46893])


# ------------------------------------------------------------------ 3. counting


class CountingTest(unittest.TestCase):
    def test_ledger_counts_known_forecasts_and_stateless_only_the_unknown(self) -> None:
        forecasts = forecast_times(4)
        counted = minibench.count_usage(
            forecasts, NOW, known_posts=[46880, 46881, 46882], ledger_requests={"gemini-3.6-flash": 2, "openrouter": 3},
            ledger_groq_tokens=9000, ledger_azure_usd=0.02, ledger_exa_month=5, ledger_tavily_month=7)
        self.assertEqual((counted.known, counted.unknown, counted.mode), (3, 1, "ledger"))
        self.assertEqual(counted.requests["openrouter"], 3 + 3)  # one unknown forecast: 3 OpenRouter calls
        self.assertEqual(counted.requests["gemini-3.6-flash"], 2 + 1)
        self.assertEqual(counted.groq_tokens, 9000 + 7500)
        self.assertAlmostEqual(counted.azure_usd, 0.02 + minibench.AZURE_USD_PER_FORECAST)
        self.assertEqual((counted.exa_month, counted.tavily_month), (5 + 4, 7 + 3))

    def test_every_forecast_known_means_the_ledger_alone(self) -> None:
        counted = minibench.count_usage(forecast_times(6), NOW, known_posts=range(46880, 46886),
                                        ledger_requests={"openrouter": 6}, ledger_groq_tokens=20_000,
                                        ledger_azure_usd=0.04, ledger_exa_month=12, ledger_tavily_month=18)
        self.assertEqual(counted.requests["openrouter"], 6)  # not 18 as the stateless count had it
        self.assertEqual(counted.groq_tokens, 20_000)

    def test_no_record_of_forecasts_falls_back_to_the_larger_of_both(self) -> None:
        counted = minibench.count_usage(forecast_times(6), NOW, known_posts=None, ledger_requests={"openrouter": 6},
                                        ledger_groq_tokens=0, ledger_azure_usd=0.40, ledger_exa_month=1, ledger_tavily_month=40)
        self.assertEqual(counted.mode, "stateless")
        self.assertEqual(counted.requests["openrouter"], 18)
        self.assertAlmostEqual(counted.azure_usd, 0.40)
        self.assertEqual((counted.exa_month, counted.tavily_month), (24, 40))

    def test_a_missing_search_ledger_counts_every_forecasts_searches(self) -> None:
        counted = minibench.count_usage(forecast_times(3), NOW, known_posts=[46880, 46881, 46882], ledger_requests={},
                                        ledger_groq_tokens=0, ledger_azure_usd=0.0, ledger_exa_month=0,
                                        ledger_tavily_month=0, searches_known=False)
        self.assertEqual((counted.exa_month, counted.tavily_month), (12, 9))

    def test_the_ledger_survives_a_run_and_keeps_forecasts_and_tokens(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / ".provider_usage_minibench.json"
            first = providers.ProviderLedger(path, now=lambda: NOW, track_day_usd=True, track_minibench=True)
            self.assertFalse(first.loaded or first.has_forecast_record)
            first.add_call(GROQ)
            first.add_tokens(GROQ, 4321)
            first.add_forecast(46893, NOW)
            second = providers.ProviderLedger(path, now=lambda: NOW, track_day_usd=True, track_minibench=True)
            self.assertTrue(second.loaded and second.has_forecast_record)
            self.assertEqual((second.day_count(GROQ), second.day_tokens(GROQ)), (1, 4321))
            self.assertEqual(second.known_forecasts(), {46893: NOW})
            # Days are kept 3 days, forecasts 40 (the month's searches are reconciled against them).
            later = providers.ProviderLedger(path, now=lambda: NOW + timedelta(days=5), track_day_usd=True,
                                             track_minibench=True)
            later.save()
            self.assertEqual(later.data["token_days"][GROQ.name], {})
            self.assertIn("46893", later.data["forecasts"])
            gone = providers.ProviderLedger(path, now=lambda: NOW + timedelta(days=41), track_day_usd=True,
                                            track_minibench=True)
            gone.save()
            self.assertEqual(gone.data["forecasts"], {})

    def test_a_ledger_from_before_this_step_has_no_record(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "old.json"
            path.write_text(json.dumps({"days": {"openrouter": {"2026-12-01": 9}}, "usd": {}, "holds": {}, "usd_days": {}}))
            ledger = providers.ProviderLedger(path, now=lambda: NOW, track_day_usd=True, track_minibench=True)
            self.assertTrue(ledger.loaded)
            self.assertFalse(ledger.has_forecast_record)
            registry = providers.ProviderRegistry(ledger=ledger, env=KEYS)
            counted = main.count_minibench_usage(registry, minibench.SearchLedger(None), forecast_times(6), NOW)
            self.assertEqual(counted.mode, "stateless")
            self.assertEqual(counted.requests["openrouter"], 18)

    def test_the_cup_ledger_is_unchanged(self) -> None:
        ledger = providers.ProviderLedger(None)
        ledger.add_tokens(GROQ, 100)
        ledger.add_forecast(1, NOW)
        self.assertEqual(set(ledger.data), {"days", "usd", "holds"})

    def test_search_ledger_counts_exa_per_month(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "s.json")
            old = {"exa": {"2026-12-01": 12, "2026-11-30": 4}, "tavily": {"2026-12": 9}}
            Path(path).write_text(json.dumps(old))
            ledger = minibench.SearchLedger(path)
            self.assertTrue(ledger.loaded)
            self.assertEqual(ledger.exa_month(NOW), 12)  # a file from before: the days it still has
            ledger.add(NOW, 2, 3)
            again = minibench.SearchLedger(path)
            self.assertEqual((again.exa_month(NOW), again.tavily_month(NOW)), (14, 12))
            self.assertEqual(again.exa_month(datetime(2027, 1, 1, tzinfo=timezone.utc)), 0)
            # Live 2026-12-06: a run with no search, days later, pruned the old file's days before the month was kept.
            Path(path).write_text(json.dumps(old))
            late = minibench.SearchLedger(path)
            late.add(NOW + timedelta(days=5), 0, 0)
            self.assertEqual(minibench.SearchLedger(path).exa_month(NOW + timedelta(days=5)), 12)
        self.assertFalse(minibench.SearchLedger(None).loaded)


# ------------------------------------------------------------------ 4. shares and the plan


class SharesTest(unittest.TestCase):
    def test_groq_share_in_tokens_fits_the_free_limit_next_to_the_cup(self) -> None:
        groq = providers.MODELS[providers.GROQ_QWEN]
        worst = groq.max_input_tokens + groq.max_output_tokens
        self.assertEqual(worst, minibench.GROQ_TOKENS_PER_DRAFT_WORST)
        # 200,000 a day: the Cup's day cap at the worst case, MiniBench's share, a margin of one request
        # (step 30: the 42,500 the owner's other local use had went to MiniBench).
        self.assertLessEqual(GROQ.per_day * worst + minibench.GROQ_TOKENS_PER_DAY + worst, 200_000)
        self.assertEqual(minibench.GROQ_TOKENS_PER_DAY, 102_500)
        self.assertGreaterEqual(GROQ.min_interval, 60.0)  # 8,000 tokens a minute: one request a minute

    def test_exa_month_fits_next_to_the_cup(self) -> None:
        cup = yaml.safe_load((REPO_ROOT / ".github" / "workflows" / "run_bot_on_metaculus_cup.yaml").read_text())
        cup_env = cup["jobs"]["forecast_job"]["steps"]
        caps = {k: v for step in cup_env for k, v in (step.get("env") or {}).items()}
        self.assertLessEqual(31 * int(caps["MAX_EXA_SEARCHES_PER_RUN"]) + minibench.EXA_SEARCHES_PER_MONTH, 2500)
        self.assertFalse(hasattr(minibench, "EXA_SEARCHES_PER_DAY"))

    def test_registry_token_share(self) -> None:
        registry = providers.ProviderRegistry(env=KEYS, day_token_caps={GROQ.name: 10_000},
                                              day_token_floors={GROQ.name: 2_000})
        self.assertIsNone(registry.unavailable_reason(providers.GROQ_QWEN))  # 2,000 + 7,500 fits
        self.assertIsNone(registry.unavailable_reason(providers.GROQ_QWEN, 1_000))
        registry.run_tokens[GROQ.name] = 1_000
        self.assertIn("per-day token share reached", registry.unavailable_reason(providers.GROQ_QWEN))
        self.assertIsNone(registry.unavailable_reason(providers.GROQ_QWEN, 3_000))  # 3,000 + 3,200 still fits
        cup = providers.ProviderRegistry(env=KEYS)
        self.assertEqual(cup.day_token_caps, {})
        self.assertIsNone(cup.unavailable_reason(providers.GROQ_QWEN))

    def test_actual_tokens_replace_the_worst_case_and_a_failure_keeps_it(self) -> None:
        restore_patches(self)
        fake = FakeProviders()
        fake.usage_tokens["qwen/qwen3.8-27b"] = 4_200
        ledger = providers.ProviderLedger(None, now=lambda: NOW, track_day_usd=True, track_minibench=True)
        registry = providers.ProviderRegistry(ledger=ledger, env=KEYS, transport=httpx.MockTransport(fake.llm),
                                              sleep=no_sleep, day_token_caps={GROQ.name: 60_000})
        RunGuards(providers=registry, max_llm_calls=10, max_metaculus_requests=0).install()
        llm = GeneralLlm(model=providers.GROQ_QWEN, temperature=0.3, timeout=120, allowed_tries=1)
        asyncio.run(llm.invoke("a short prompt"))
        self.assertEqual(ledger.day_tokens(GROQ), 4_200)
        self.assertEqual(registry.day_tokens_used(GROQ), 4_200)
        fake.fail = {"qwen/qwen3.8-27b"}
        with self.assertRaises(Exception):
            asyncio.run(llm.invoke("a short prompt"))
        worst = providers.estimate_tokens("a short prompt") + providers.MODELS[providers.GROQ_QWEN].max_output_tokens
        self.assertEqual(ledger.day_tokens(GROQ), 4_200 + 2 * worst)  # two attempts, each kept at its worst case

    def test_plan_one_per_provider_most_room_first_at_most_four(self) -> None:
        models = [("or1", "openrouter", "openrouter"), ("or2", "openrouter", "openrouter"),
                  ("az", "azure", "azure-gpt-5-mini"), ("gf", "gemini", "gemini-3.6-flash"), ("gq", "groq", "groq-qwen3.8-27b")]
        room = {"openrouter": 12, "azure-gpt-5-mini": 50, "gemini-3.6-flash": 10, "groq-qwen3.8-27b": 8}
        self.assertEqual(minibench.DRAFT_TARGET, 4)
        self.assertEqual(minibench.plan_drafts(models, room), ["or1", "az", "gf", "gq"])  # bot order kept
        self.assertEqual(minibench.plan_drafts(models, room, target=2), ["or1", "az"])  # the two with most room
        self.assertEqual(minibench.plan_drafts(models, {**room, "gemini-3.6-flash": 0}), ["or1", "or2", "az", "gq"])
        self.assertEqual(minibench.plan_drafts(models, {**room, "openrouter": 1, "gemini-3.6-flash": 0, "groq-qwen3.8-27b": 0}),
                         ["or1", "az"])
        self.assertEqual(minibench.plan_drafts(models, {"azure-gpt-5-mini": 0.5}), [])

    def test_the_plan_is_used_on_minibench_only(self) -> None:
        restore_patches(self)
        bot, guards = build_bot(FakeProviders())
        question = mb_question()
        planned = bot._draft_models_for(question)
        self.assertEqual(len(planned), minibench.DRAFT_TARGET)
        self.assertEqual(len({providers.provider_of(main.registry_name(m)) for m in planned}), len(planned))
        bot.minibench_target = None
        self.assertEqual(bot._draft_models_for(question), bot.ensemble_models)

    def test_room_counts_shares_tokens_and_dollars(self) -> None:
        restore_patches(self)
        _, guards = build_bot(FakeProviders(), forecasts=[])
        room = main.minibench_room(guards.providers)
        self.assertEqual(room["openrouter"], 12)
        self.assertEqual(room["gemini-3.6-flash"], 10)
        # Step 30: 102,500 tokens, a draft counted at 5,000 once its worst case (7,500) fits: 1 + 95,000 // 5,000.
        self.assertEqual(room["groq-qwen3.8-27b"], 20)
        # The run's $0.75 binds: one draft at its worst case, the rest at what a draft costs (step 36).
        self.assertAlmostEqual(room["azure-gpt-5-mini"], 1 + (0.75 - 0.038) / minibench.AZURE_USD_PER_DRAFT)

    def test_azure_critic_only_with_the_draft_reserve_left(self) -> None:
        registry = providers.ProviderRegistry(env=KEYS, azure_usd_day_cap=2.00, azure_usd_day_floor=1.50)
        self.assertIsNone(main.minibench_azure_critic_refusal(registry, providers.AZURE_GPT5_MINI, 5_000))
        registry.azure_usd_day_floor = 1.58
        self.assertIn("kept for drafts", main.minibench_azure_critic_refusal(registry, providers.AZURE_GPT5_MINI, 5_000))
        self.assertIsNone(main.minibench_azure_critic_refusal(registry, providers.GEMINI_CRITIC, 5_000))
        cup = providers.ProviderRegistry(env=KEYS)  # no day cap: the Cup's critic is unchanged
        self.assertIsNone(main.minibench_azure_critic_refusal(cup, providers.AZURE_GPT5_MINI, 5_000))

    def test_workflow_caps(self) -> None:
        flow = yaml.safe_load((REPO_ROOT / ".github" / "workflows" / "run_bot_on_minibench.yaml").read_text())
        env = next(step["env"] for step in flow["jobs"]["minibench_job"]["steps"] if step.get("name") == "Run MiniBench")
        self.assertEqual((env["MAX_EXA_SEARCHES_PER_RUN"], env["MAX_GROQ_CALLS_PER_RUN"]), ("60", "20"))
        self.assertEqual((env["AZURE_MAX_USD_PER_RUN"], env["MAX_AZURE_CALLS_PER_RUN"]), ("0.75", "150"))  # step 36
        self.assertEqual(env["MAX_LLM_CALLS_PER_RUN"], "400")
        self.assertEqual(env["MAX_OPENROUTER_CALLS_PER_RUN"], "12")
        self.assertEqual(env["MAX_GEMINI_FLASH_CALLS_PER_RUN"], "10")
        self.assertNotIn("OPENROUTER", " ".join(k for k in env if k.startswith("ALLOW")))


# ------------------------------------------------------------------ 5. the Cup as it was


class CupUnchangedByStep29Test(unittest.TestCase):
    def test_cup_quotas_chain_and_version(self) -> None:
        self.assertEqual({q.name: (q.per_day, q.per_run) for q in providers.QUOTAS.values()},
                         {"openrouter": (35, 30), "gemini-3.6-flash": (5, 4), "gemini-3.5-flash-lite": (80, 45),
                          "gemini-3.1-flash-lite": (40, 20), "gemini-3.8-flash": (6, 4), "groq-qwen3.8-27b": (12, 6),
                          "azure-gpt-5-mini": (12, 6)})
        self.assertEqual([llm.model for llm in main.utility_llm(0.3).chain][:2],
                         [providers.GEMINI_LITE, providers.GEMINI_LITE_FALLBACK])
        self.assertEqual(main.CRITIC_MODELS, [providers.GEMINI_CRITIC, providers.AZURE_GPT5_MINI])
        self.assertEqual((main.MIN_DRAFTS, main.MIN_DRAFT_PROVIDERS), (3, 2))
        self.assertEqual(main.PIPELINE_VERSION, "v5.5")

    def test_cup_bot_asks_every_draft_model_and_keeps_three_from_two(self) -> None:
        bot = main.polypus(publish_reports_to_metaculus=False, llms={
            "default": main.free_openrouter_llm(0.3), "summarizer": main.free_openrouter_llm(0.3),
            "researcher": "no_research", "parser": main.free_openrouter_llm(0.0)})
        bot.ensemble_models = main.ENSEMBLE_MODELS + main.EXTRA_DRAFT_MODELS
        self.assertEqual(bot._draft_models_for(mb_question()), bot.ensemble_models)
        bot.run_guards = RunGuards(providers=providers.ProviderRegistry(env=KEYS), max_llm_calls=10,
                                   max_metaculus_requests=0)
        self.assertIn("minimum 3 drafts", bot._draft_shortfall([providers.AZURE_GPT5_MINI]))


if __name__ == "__main__":
    unittest.main()
