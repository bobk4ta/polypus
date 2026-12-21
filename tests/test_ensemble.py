"""
Offline tests for the ensemble in main.py with the default OpenRouter models
(median aggregation, the v4.3 minimum-2-models rule, the comment) and the
per-run caps the workflows are budgeted against. The multi-provider drafts
are in test_pipeline.py. No network: forecasts and research are mocked.

Run: uv run python -m unittest discover -s tests -v
"""
import asyncio
import re
import sys
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import offline_env  # noqa: E402, F401  (before main: keeps the real Tavily key out)
import critic  # noqa: E402
import exa_news  # noqa: E402
import asknews_budget  # noqa: E402
import main  # noqa: E402
import providers  # noqa: E402
from bot_helpers import (  # noqa: E402
    LlmCallBudgetExceeded,
    NonFreeModelRefused,
    RunGuards,
)
from forecasting_tools import (  # noqa: E402
    BinaryQuestion,
    BinaryReport,
    GeneralLlm,
    MultipleChoiceQuestion,
    PredictedOption,
    PredictedOptionList,
    ReasonedPrediction,
)


def make_bot(publish: bool = False) -> main.polypus:
    return main.polypus(
        publish_reports_to_metaculus=publish,
        predictions_per_research_report=len(main.ENSEMBLE_MODELS),
        required_successful_predictions=main.MIN_ENSEMBLE_MODELS / len(main.ENSEMBLE_MODELS),
        llms={
            "default": main.ensemble_llm(main.ENSEMBLE_MODELS[0]),
            "summarizer": main.free_openrouter_llm(0.3),
            "researcher": "no_research",
            "parser": main.free_openrouter_llm(0.0),
        },
    )


def binary_question() -> BinaryQuestion:
    return BinaryQuestion(
        question_text="Test question?",
        id_of_post=1,
        page_url="https://www.metaculus.com/questions/1",
        default_project_id=32977,
        tournament_slugs=["bot-testing-area"],
    )


def option_list(**probabilities: float) -> PredictedOptionList:
    return PredictedOptionList(
        predicted_options=[
            PredictedOption(option_name=name, probability=p) for name, p in probabilities.items()
        ]
    )


class MedianTest(unittest.TestCase):
    def test_binary_median(self) -> None:
        bot = make_bot()
        q = binary_question()
        self.assertAlmostEqual(asyncio.run(bot._aggregate_predictions([0.1, 0.3, 0.9], q)), 0.3)
        # Two models (one failed): the median is their midpoint.
        self.assertAlmostEqual(asyncio.run(bot._aggregate_predictions([0.1, 0.3], q)), 0.2)

    def test_multiple_choice_median(self) -> None:
        bot = make_bot()
        q = MultipleChoiceQuestion(
            question_text="Which?", options=["A", "B", "C"], id_of_post=2, page_url="u"
        )
        result = asyncio.run(
            bot._aggregate_predictions(
                [
                    option_list(A=0.6, B=0.3, C=0.1),
                    option_list(A=0.5, B=0.4, C=0.1),
                    option_list(A=0.1, B=0.1, C=0.8),
                ],
                q,
            )
        )
        got = {o.option_name: o.probability for o in result.predicted_options}
        # Medians 0.5, 0.3, 0.1 renormalized (the mean would give A=0.4).
        self.assertAlmostEqual(got["A"], 0.5 / 0.9)
        self.assertAlmostEqual(got["B"], 0.3 / 0.9)
        self.assertAlmostEqual(got["C"], 0.1 / 0.9)
        self.assertAlmostEqual(sum(got.values()), 1.0)

    def test_multiple_choice_all_zero_medians_fall_back_to_mean(self) -> None:
        result = main.median_option_list(
            [option_list(A=1, B=0, C=0), option_list(A=0, B=1, C=0), option_list(A=0, B=0, C=1)]
        )
        for option in result.predicted_options:
            self.assertAlmostEqual(option.probability, 1 / 3)


class EnsembleRuleTest(unittest.TestCase):
    """Forecasts each question once per model; posts the median of >= 2."""

    def run_bot(self, forecasts: dict[str, float | Exception]):
        bot = make_bot(publish=True)

        async def fake_prediction(question, research):
            outcome = forecasts[main._current_forecaster.get().model.removeprefix("openrouter/")]
            if isinstance(outcome, BaseException):
                raise outcome
            return ReasonedPrediction(prediction_value=outcome, reasoning="because")

        with mock.patch.object(bot, "_make_prediction", side_effect=fake_prediction), mock.patch.object(
            bot, "summarize_research", mock.AsyncMock(return_value="summary")
        ), mock.patch.object(
            BinaryReport, "publish_report_to_metaculus", mock.AsyncMock()
        ) as publish:
            reports = asyncio.run(bot.forecast_questions([binary_question()], return_exceptions=True))
        return reports[0], publish

    def test_three_models_median_and_comment(self) -> None:
        first, second, third = main.ENSEMBLE_MODELS
        report, publish = self.run_bot({first: 0.2, second: 0.35, third: 0.6})
        self.assertIsInstance(report, BinaryReport)
        self.assertAlmostEqual(report.prediction, 0.35)
        publish.assert_awaited_once()
        comment = report.explanation
        self.assertTrue(comment.startswith(f"# SUMMARY\nBot version: {main.BOT_VERSION}\n"))
        self.assertIn("Bot version: v5.2 (multi-provider ensemble + critic, weekly updates, news: Tavily + Exa + market APIs)", comment)
        # forecasting-tools still finds its SUMMARY / RESEARCH / FORECASTS sections.
        self.assertIn("Posted median", report.summary)
        report.research
        report.first_rationale
        self.assertIn("median of 3 of 3 models", comment)
        for model, readable in [(first, "20.0%"), (second, "35.0%"), (third, "60.0%")]:
            self.assertIn(f"- {main.model_label(model)}: {readable}", comment)
        self.assertIn("**Posted median**: 35.0%", comment)
        self.assertIn(f"*Model*: {main.model_label(third)}", comment)

    def test_one_model_fails_uses_the_other_two(self) -> None:
        first, second, third = main.ENSEMBLE_MODELS
        report, publish = self.run_bot({first: 0.2, second: TimeoutError("slow"), third: 0.4})
        self.assertIsInstance(report, BinaryReport)
        self.assertAlmostEqual(report.prediction, 0.3)
        publish.assert_awaited_once()
        self.assertIn("median of 2 of 3 models", report.explanation)
        self.assertIn(f"- {main.model_label(second)}: failed (TimeoutError)", report.explanation)

    def test_fewer_than_two_models_skips_question(self) -> None:
        first, second, third = main.ENSEMBLE_MODELS
        report, publish = self.run_bot(
            {first: 0.2, second: TimeoutError("slow"), third: ValueError("unparseable")}
        )
        self.assertIsInstance(report, BaseException)
        self.assertIn("EnsembleTooSmall", repr(report) + str(report))
        publish.assert_not_awaited()

    def test_run_guard_abort_is_not_a_model_failure(self) -> None:
        with self.assertRaises(LlmCallBudgetExceeded):
            main.split_ensemble_outcomes(["a", "b"], [0.5, LlmCallBudgetExceeded("cap")])
        ok, failed = main.split_ensemble_outcomes(["a", "b"], [0.5, TimeoutError()])
        self.assertEqual([m for m, _ in ok], ["a"])
        self.assertEqual([m for m, _ in failed], ["b"])


class ModelChoiceTest(unittest.TestCase):
    def test_ensemble_is_free_and_without_fallbacks(self) -> None:
        self.assertEqual(len(main.ENSEMBLE_MODELS), 3)
        for model in main.ENSEMBLE_MODELS + main.FREE_OPENROUTER_MODELS:
            self.assertTrue(model.endswith(":free"), model)
        for model in main.ENSEMBLE_MODELS:
            llm = main.ensemble_llm(model)
            RunGuards._check_free_model(llm.model, llm.litellm_kwargs)
            # A failed member must not be silently replaced by another member.
            self.assertNotIn("models", llm.litellm_kwargs.get("extra_body") or {})
        llm = main.free_openrouter_llm(0.0)
        RunGuards._check_free_model(llm.model, llm.litellm_kwargs)

    def test_paid_model_refused(self) -> None:
        with self.assertRaises(NonFreeModelRefused):
            RunGuards._check_free_model("openrouter/openai/gpt-5.2", {})


class LlmCapTest(unittest.TestCase):
    def test_llm_cap_refuses_before_calling(self) -> None:
        # install() patches these process-wide; restore them afterwards.
        import httpx
        import requests

        for owner, name in [
            (httpx.AsyncClient, "send"),
            (httpx.Client, "send"),
            (requests.Session, "request"),
        ]:
            patcher = mock.patch.object(owner, name, getattr(owner, name))
            patcher.start()
            self.addCleanup(patcher.stop)
        sent = mock.AsyncMock(return_value="ok")
        patcher = mock.patch.object(GeneralLlm, "_mockable_direct_call_to_model", sent)
        patcher.start()
        self.addCleanup(patcher.stop)
        guards = RunGuards(max_llm_calls=2, max_metaculus_requests=0).install()
        llm = main.ensemble_llm(main.ENSEMBLE_MODELS[0])

        async def run() -> None:
            await GeneralLlm._mockable_direct_call_to_model(llm, "p")
            await GeneralLlm._mockable_direct_call_to_model(llm, "p")
            with self.assertRaises(LlmCallBudgetExceeded):
                await GeneralLlm._mockable_direct_call_to_model(llm, "p")

        asyncio.run(run())
        self.assertEqual(sent.await_count, 2)
        self.assertEqual(guards.llm_calls, 2)


class BudgetTest(unittest.TestCase):
    """The scheduled Cup run's caps fit the ensemble within every free tier, with 15 requests a day to spare."""

    HEADROOM = 15
    ASKNEWS_PER_MONTH = 1000
    EXA_USD_PER_MONTH = 10.0
    # Per question, no retries and no parser fallback: the query plan, two source
    # digests, the synthesis, and one draft per model; v5.1: one critique and at
    # most two revisions.
    UTILITY_CALLS_PER_QUESTION = 4
    DRAFTS_PER_QUESTION = len(main.ENSEMBLE_MODELS) + len(main.EXTRA_DRAFT_MODELS)
    CRITIQUE_CALLS_PER_QUESTION = 1 + critic.MAX_REVISIONS_PER_QUESTION
    # The critic's caps are the user's (step 16): 4 per run, 6 per day of Gemini 3.8 Flash's 20.
    CRITIC_QUOTA = "gemini-3.8-flash"

    def workflow_env(self, name: str) -> dict[str, int]:
        text = (REPO_ROOT / ".github" / "workflows" / name).read_text()
        return {k: int(v) for k, v in re.findall(r'^\s+(MAX_\w+): "(\d+)"', text, re.M)}

    def test_cup_caps(self) -> None:
        env = self.workflow_env("run_bot_on_metaculus_cup.yaml")
        questions = env["MAX_QUESTIONS_PER_RUN"]
        self.assertEqual(questions, 3)
        # The total across providers: room for every draft retried once, or every parse by the LLM.
        per_question = self.UTILITY_CALLS_PER_QUESTION + self.DRAFTS_PER_QUESTION + self.CRITIQUE_CALLS_PER_QUESTION
        self.assertEqual(per_question, 13)
        self.assertEqual(env["MAX_LLM_CALLS_PER_RUN"], 60)
        self.assertGreaterEqual(env["MAX_LLM_CALLS_PER_RUN"], questions * (per_question + self.DRAFTS_PER_QUESTION))
        # Step 33: the Cup searches AskNews latest news only (1 call a question), under its share of the plan.
        self.assertEqual(env["MAX_ASKNEWS_CALLS_PER_RUN"], questions * asknews_budget.PER_QUESTION["cup"])
        self.assertLessEqual(main.ASKNEWS_CALLS_PER_QUESTION, main.MAX_ASKNEWS_CALLS_PER_QUESTION)
        self.assertLessEqual(main.MAX_ASKNEWS_CALLS_PER_QUESTION, 7)
        self.assertLessEqual(env["MAX_ASKNEWS_CALLS_PER_RUN"] * 31, self.ASKNEWS_PER_MONTH)

    def test_every_provider_keeps_15_requests_a_day_of_headroom(self) -> None:
        cup = self.workflow_env("run_bot_on_metaculus_cup.yaml")
        test = self.workflow_env("test_bot.yaml")
        questions = cup["MAX_QUESTIONS_PER_RUN"]
        normal_use = {  # per Cup run, nothing retried
            "openrouter": questions * len(main.ENSEMBLE_MODELS),
            "gemini-3.6-flash": questions,
            "gemini-3.5-flash-lite": questions * self.UTILITY_CALLS_PER_QUESTION,
            "gemini-3.1-flash-lite": 0,
            self.CRITIC_QUOTA: questions,
            "groq-qwen3.8-27b": questions,
            "azure-gpt-5-mini": questions,
        }
        self.assertEqual(set(normal_use), set(providers.QUOTAS))
        for quota in providers.QUOTAS.values():
            with self.subTest(quota=quota.name):
                self.assertIn(quota.env, cup)
                self.assertIn(quota.env, test)
                self.assertEqual(cup[quota.env], quota.per_run)  # the code default is the Cup's value
                self.assertGreaterEqual(cup[quota.env], normal_use[quota.name])
                # The ledger's per-day cap covers the Cup run and stops a Cup + Test Bot day in time.
                self.assertLessEqual(cup[quota.env], quota.per_day)
                if quota.free_per_day is None:
                    continue
                headroom = 14 if quota.name == self.CRITIC_QUOTA else self.HEADROOM
                self.assertLessEqual(quota.per_day, quota.free_per_day - headroom)
                self.assertLessEqual(cup[quota.env], quota.free_per_day - self.HEADROOM)
                # Even with no ledger (a cache miss), a Cup run plus a Test Bot run stay inside the free limit.
                self.assertLessEqual(cup[quota.env] + test[quota.env], quota.free_per_day)

    def test_search_caps(self) -> None:
        cup = self.workflow_env("run_bot_on_metaculus_cup.yaml")
        test = self.workflow_env("test_bot.yaml")
        questions = cup["MAX_QUESTIONS_PER_RUN"]
        self.assertEqual(cup["MAX_EXA_SEARCHES_PER_RUN"], questions * main.MAX_EXA_SEARCHES_PER_QUESTION)
        self.assertEqual(test["MAX_EXA_SEARCHES_PER_RUN"], main.MAX_EXA_SEARCHES_PER_QUESTION)
        self.assertEqual(cup["MAX_MARKET_REQUESTS_PER_RUN"], questions * main.MAX_MARKET_REQUESTS_PER_QUESTION)
        self.assertEqual(test["MAX_MARKET_REQUESTS_PER_RUN"], main.MAX_MARKET_REQUESTS_PER_QUESTION)
        # Exa: a month of Cup runs plus 15 more searches every day stays inside the free $10.
        monthly = 31 * (cup["MAX_EXA_SEARCHES_PER_RUN"] + self.HEADROOM) * exa_news.USD_PER_SEARCH
        self.assertLessEqual(monthly, self.EXA_USD_PER_MONTH)

    def test_azure_spend_cap(self) -> None:
        for name, cap in (("run_bot_on_metaculus_cup.yaml", "0.15"), ("test_bot.yaml", "0.06")):
            text = (REPO_ROOT / ".github" / "workflows" / name).read_text()
            self.assertIn(f'AZURE_MAX_USD_PER_RUN: "{cap}"', text)
        self.assertEqual(providers.DEFAULT_AZURE_USD_PER_RUN, 0.15)
        self.assertLessEqual(31 * 0.15, 5.0)  # a month of daily Cup runs stays under about $5
        # One draft per question fits the Cup's cap even at the worst case for each call.
        spec = providers.MODELS[providers.AZURE_GPT5_MINI]
        worst = providers.azure_cost(12_000, spec.max_output_tokens)
        self.assertLessEqual(3 * worst, 0.15)

    def test_workflows_pass_the_new_keys_and_timeout(self) -> None:
        import yaml

        for name in ("run_bot_on_metaculus_cup.yaml", "test_bot.yaml", "run_bot_on_tournament.yaml"):
            text = (REPO_ROOT / ".github" / "workflows" / name).read_text()
            for key in ("GEMINI_API_KEY", "GROQ_API_KEY", "EXA_API_KEY", "AZURE_OPENAI_API_KEY", "AZURE_OPENAI_ENDPOINT"):
                with self.subTest(name=name, key=key):
                    self.assertIn(f"{key}: ${{{{ secrets.{key} }}}}", text)
            self.assertIn('PROVIDER_LEDGER_FILE: ".provider_usage.json"', text)
            job = yaml.safe_load(text)["jobs"]["forecast_job"]
            uses = [step.get("uses", "").split("@")[0] for step in job["steps"]]  # versions: test_step34
            self.assertIn("actions/cache/restore", uses)
            self.assertEqual(uses[-1], "actions/cache/save")
            for step in job["steps"]:
                if str(step.get("uses", "")).startswith("actions/cache/"):
                    self.assertTrue(step["continue-on-error"])  # a cache problem never fails the run
        cup = yaml.safe_load((REPO_ROOT / ".github" / "workflows" / "run_bot_on_metaculus_cup.yaml").read_text())
        self.assertEqual(cup["jobs"]["forecast_job"]["timeout-minutes"], 35)
        # 31 runs at the timeout stay inside the free 2,000 Actions minutes a month.
        self.assertLessEqual(31 * 35, 2000)

    def test_news_request_caps(self) -> None:
        cup = self.workflow_env("run_bot_on_metaculus_cup.yaml")
        test = self.workflow_env("test_bot.yaml")
        self.assertEqual(
            cup["MAX_NEWS_REQUESTS_PER_RUN"],
            cup["MAX_QUESTIONS_PER_RUN"] * main.MAX_NEWS_REQUESTS_PER_QUESTION,
        )
        self.assertEqual(test["MAX_NEWS_REQUESTS_PER_RUN"], main.MAX_NEWS_REQUESTS_PER_QUESTION)
        self.assertEqual(self.workflow_env("run_bot_on_tournament.yaml")["MAX_NEWS_REQUESTS_PER_RUN"], 24)
        # Normal use (2 searches + 3 x robots.txt + page) fits with room for retries.
        self.assertGreaterEqual(main.MAX_NEWS_REQUESTS_PER_QUESTION, 2 + 2 * 3 + 2)

    def test_test_bot_fits_one_question(self) -> None:
        test = self.workflow_env("test_bot.yaml")
        self.assertGreaterEqual(
            test["MAX_LLM_CALLS_PER_RUN"],
            self.UTILITY_CALLS_PER_QUESTION + 2 * self.DRAFTS_PER_QUESTION + self.CRITIQUE_CALLS_PER_QUESTION,
        )
        self.assertGreaterEqual(test["MAX_OPENROUTER_CALLS_PER_RUN"], 2 * len(main.ENSEMBLE_MODELS))


if __name__ == "__main__":
    unittest.main()
