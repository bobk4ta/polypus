"""
Offline tests for the v5.1 critique step: critic.py (verdict parsing, vote
weights, revision order, the weighted median, the binary clamp) and its use in
main.py (the critic chain and its fallback, the caps, revisions, aggregation
with the floor logic, the comment and the job summary). No network.

Run: uv run python -m unittest discover -s tests -v
"""
import asyncio
import json
import statistics
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import httpx

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import offline_env  # noqa: E402, F401  (before main: keeps real keys out)
import critic  # noqa: E402
import main  # noqa: E402
import providers  # noqa: E402
import test_numeric_floor as floor  # noqa: E402  (helpers only)
import test_pipeline as tp  # noqa: E402  (helpers only)
import test_providers as tpv  # noqa: E402  (helpers only)
from bot_helpers import RunGuards  # noqa: E402
from critic import DISCARD, DOWN_WEIGHT, KEEP, Verdict  # noqa: E402
from forecasting_tools import (  # noqa: E402
    BinaryReport, GeneralLlm, MultipleChoiceQuestion, MultipleChoiceReport, NumericReport, PredictedOption,
    PredictedOptionList, ReasonedPrediction,
)
from numeric_floor import ExactBoundsDistribution, StatusQuo, status_quo_share  # noqa: E402
from providers import AZURE_GPT5_MINI, GEMINI_CRITIC, GEMINI_FLASH, GROQ_QWEN, ProviderLedger, ProviderRegistry  # noqa: E402

OR1, OR2 = main.ENSEMBLE_MODELS
# The critic's voting rules are tested on six drafts. The real line-up has five since step 35, so the
# third is a made-up free model, allowed only while these tests run.
OR3 = "test/third-draft:free"
ALL_MODELS = [OR1, OR2, OR3, *main.EXTRA_DRAFT_MODELS]
THIRD_SPEC = providers.ModelSpec(f"openrouter/{OR3}", "openrouter", OR3, 60_000, 0, token_param="")


def review(*lines: str, own: str = "The criteria require a strike on the mainland.\nProbability: 40%") -> str:
    """A critic answer: one verdict line per draft, then its own forecast."""
    verdicts = "\n".join(f"Draft {n}: {line}" for n, line in enumerate(lines, 1))
    return f"VERDICTS:\n{verdicts}\n\nOWN FORECAST:\n{own}"


ALL_KEEP = ["keep | error: none | Consistent with the research."] * 6


############################## critic.py ##############################


class VerdictParsingTest(unittest.TestCase):
    def test_plain_answer(self) -> None:
        text = review(
            "keep | error: none | Uses the Nov 7 strikes correctly.",
            "down-weight | error: factual | Says the last strike was Nov 3; the research has Nov 7.",
            "discard | error: criteria | Counts strikes on islands; the criteria require the mainland.",
        )
        self.assertEqual(critic.parse_verdicts(text, 3), [
            Verdict(KEEP, "none", "Uses the Nov 7 strikes correctly."),
            Verdict(DOWN_WEIGHT, "factual", "Says the last strike was Nov 3; the research has Nov 7."),
            Verdict(DISCARD, "criteria", "Counts strikes on islands; the criteria require the mainland."),
        ])
        verdicts, own = critic.split_answer(text)
        self.assertIn("Draft 3: discard", verdicts)
        self.assertEqual(own, "The criteria require a strike on the mainland.\nProbability: 40%")

    def test_markdown_and_spelling_variants(self) -> None:
        text = (
            "**VERDICTS:**\n"
            "- **Draft 1:** Keep | error: none | fine\n"
            "* Draft 2 - downweight | **error:** Criteria | wrong deadline\n"
            "Draft 3: down weight | error: none\n"
            "Draft 4: DISCARDED | error: factual | invented a market price\n"
            "Draft 5: keep\n"
            "## OWN FORECAST\nProbability: 12%"
        )
        verdicts = critic.parse_verdicts(text, 5)
        self.assertEqual([v.verdict for v in verdicts], [KEEP, DOWN_WEIGHT, DOWN_WEIGHT, DISCARD, KEEP])
        self.assertEqual([v.error for v in verdicts], ["none", "criteria", "none", "factual", "none"])
        self.assertEqual(verdicts[1].reason, "wrong deadline")
        labelled = critic.parse_verdicts("Draft 1: keep | error: none | Reason: Uses the Nov 7 strikes.", 1)[0]
        self.assertEqual(labelled.reason, "Uses the Nov 7 strikes.")
        self.assertEqual(critic.split_answer(text)[1], "Probability: 12%")

    def test_incomplete_review_is_not_used(self) -> None:
        self.assertIsNone(critic.parse_verdicts(review("keep | error: none | ok", "keep | error: none | ok"), 3))
        self.assertIsNone(critic.parse_verdicts("I cannot review these drafts.", 2))
        self.assertIsNone(critic.parse_verdicts("", 1))
        # A verdict word that is none of the three leaves that draft without a verdict.
        self.assertIsNone(critic.parse_verdicts("Draft 1: keep\nDraft 2: maybe | error: none | hm", 2))

    def test_odd_lines(self) -> None:
        text = (
            "Draft 1: keep | error: none | first thought\n"
            "Draft 1: discard | error: weird | second thought\n"   # the last line for a draft wins
            "Draft 2: keep | error: none | ok\n"
            "Draft 9: discard | error: factual | no such draft\n"
            "OWN FORECAST:\nDraft 2: discard | error: factual | text in the forecast part is not a verdict\nProbability: 5%"
        )
        verdicts = critic.parse_verdicts(text, 2)
        self.assertEqual(verdicts[0], Verdict(DISCARD, "none", "second thought"))  # unknown error word: none
        self.assertEqual(verdicts[1].verdict, KEEP)
        long_reason = "word " * 200
        cut = critic.parse_verdicts(f"Draft 1: keep | error: none | {long_reason}", 1)[0].reason
        self.assertLessEqual(len(cut), critic.MAX_REASON_CHARS + 2)
        self.assertTrue(cut.endswith("…"))

    def test_no_marker_means_no_own_forecast(self) -> None:
        self.assertEqual(critic.split_answer("Draft 1: keep | error: none | ok\nProbability: 30%")[1], "")

    def test_flagged_and_text(self) -> None:
        self.assertTrue(Verdict(DISCARD, "criteria", "r").flagged)
        self.assertTrue(Verdict(DOWN_WEIGHT, "factual", "r").flagged)
        self.assertFalse(Verdict(DOWN_WEIGHT, "none", "r").flagged)   # a weakness, not an error
        self.assertFalse(Verdict(KEEP, "factual", "r").flagged)       # the error did not cost it votes
        self.assertEqual(Verdict(DISCARD, "criteria", "Wrong deadline.").text(), "discard, criteria error. Wrong deadline.")
        self.assertEqual(Verdict(KEEP).text(), "keep.")


class VoteTest(unittest.TestCase):
    def verdicts(self, *names: str) -> list[Verdict]:
        return [Verdict(name) for name in names]

    def test_weights_in_half_votes(self) -> None:
        weights, note = critic.vote_weights(self.verdicts(KEEP, DOWN_WEIGHT, DISCARD, KEEP, KEEP))
        self.assertEqual((weights, note), ([2, 1, 0, 2, 2], ""))
        self.assertEqual(critic.CRITIC_WEIGHT, critic.VOTE_WEIGHTS[KEEP])  # the critic is one vote, like a kept draft

    def test_a_critic_that_discards_most_drafts_only_halves_them(self) -> None:
        weights, note = critic.vote_weights(self.verdicts(DISCARD, DISCARD, DISCARD, DISCARD, KEEP, DOWN_WEIGHT))
        self.assertEqual(weights, [1, 1, 1, 1, 2, 1])
        self.assertIn("discarded 4 of 6 drafts; its discards count as half votes", note)
        # Exactly half is allowed.
        self.assertEqual(critic.vote_weights(self.verdicts(DISCARD, DISCARD, DISCARD, KEEP, KEEP, KEEP))[0], [0, 0, 0, 2, 2, 2])
        # At least two drafts survive.
        self.assertEqual(critic.vote_weights(self.verdicts(DISCARD, KEEP))[0], [1, 2])
        self.assertEqual(critic.vote_weights(self.verdicts(DISCARD, KEEP, KEEP))[0], [0, 2, 2])

    def test_weighted_median_is_the_median_of_repeated_votes(self) -> None:
        values = [0.30, 0.55, 0.55, 0.68, 0.95]
        # Every draft kept and no critic: exactly the plain median (v5.0).
        self.assertEqual(statistics.median(critic.expand_votes(values, [2] * 5)), statistics.median(values))
        self.assertEqual(statistics.median(critic.expand_votes(values[:4], [2] * 4)), statistics.median(values[:4]))
        # 0.95 discarded, 0.68 at half a vote, the critic's 0.40 as one vote.
        votes = critic.expand_votes(values + [0.40], [2, 2, 2, 1, 0, 2])
        self.assertEqual(votes, [0.30, 0.30, 0.55, 0.55, 0.55, 0.55, 0.68, 0.40, 0.40])
        self.assertEqual(statistics.median(votes), 0.55)
        with self.assertRaises(ValueError):
            critic.expand_votes(values, [2, 2])

    def test_revision_order(self) -> None:
        verdicts = [
            Verdict(DOWN_WEIGHT, "factual"), Verdict(KEEP, "factual"), Verdict(DISCARD, "criteria"),
            Verdict(DOWN_WEIGHT, "none"), Verdict(DISCARD, "none"), Verdict(DISCARD, "factual"),
        ]
        # Only drafts that lost votes to a factual or criteria error; discards first.
        self.assertEqual(critic.revision_order(verdicts), [2, 5, 0])
        self.assertEqual(critic.MAX_REVISIONS_PER_QUESTION, 2)

    def test_binary_clamp(self) -> None:
        self.assertEqual(critic.BINARY_CLAMP, (0.02, 0.98))
        self.assertEqual([critic.clamp_binary(p) for p in (0.0, 0.01, 0.02, 0.5, 0.98, 0.99, 1.0)],
                         [0.02, 0.02, 0.02, 0.5, 0.98, 0.98, 0.98])


############################## the critic's caps ##############################


class CriticCapTest(unittest.TestCase):
    def test_quota_is_4_per_run_and_6_per_day_of_20(self) -> None:
        quota = providers.QUOTAS[providers.MODELS[GEMINI_CRITIC].quota]
        self.assertEqual((quota.name, quota.provider, quota.free_per_day, quota.per_run, quota.per_day),
                         ("gemini-3.8-flash", "gemini", 20, 4, 6))
        self.assertEqual(quota.env, "MAX_GEMINI_CRITIC_CALLS_PER_RUN")
        self.assertEqual(quota.day_zone, "America/Los_Angeles")
        self.assertEqual(providers.MODELS[GEMINI_CRITIC].api_model, "gemini-3.8-flash")
        self.assertEqual(providers.MODELS[GEMINI_CRITIC].timeout, 120)  # a silent model costs a run 4 minutes at most
        self.assertEqual(main.critic_llms()[0].litellm_kwargs["timeout"], 120)
        self.assertEqual(main.CRITIC_MODELS, [GEMINI_CRITIC, AZURE_GPT5_MINI])  # Azure is the only fallback
        self.assertEqual([llm.model for llm in main.critic_llms()], main.CRITIC_MODELS)
        for llm in main.critic_llms():
            self.assertEqual(llm.allowed_tries, 1)  # the registry does the one retry
        # Gemma is gone from the drafts and from the allowlist.
        self.assertNotIn("gemini/gemma-4-31b-it", providers.MODELS)
        self.assertNotIn("gemma-4-31b", providers.QUOTAS)

    def test_workflow_caps(self) -> None:
        for name, cap in (("run_bot_on_metaculus_cup.yaml", 4), ("run_bot_on_tournament.yaml", 4), ("test_bot.yaml", 1)):
            text = (REPO_ROOT / ".github" / "workflows" / name).read_text()
            self.assertIn(f'MAX_GEMINI_CRITIC_CALLS_PER_RUN: "{cap}"', text)
            self.assertNotIn("GEMMA", text)
            self.assertLessEqual(cap, 4)

    def test_fifth_call_of_a_run_is_refused_before_sending(self) -> None:
        h = tpv.Harness(tpv.chat_response(review("keep | error: none | ok")))
        for _ in range(4):
            h.call(GEMINI_CRITIC)
        with self.assertRaises(providers.ProviderUnavailable) as raised:
            h.call(GEMINI_CRITIC)
        self.assertIn("per-run cap reached (4/4)", str(raised.exception))
        self.assertEqual(len(h.api.requests), 4)
        body = h.api.bodies[0]
        self.assertEqual((body["model"], body["max_tokens"]), ("gemini-3.8-flash", 16000))
        self.assertFalse(set(body) & set(providers.FORBIDDEN_BODY_KEYS))  # no tools, no grounding
        self.assertEqual(h.api.requests[0].url.host, "generativelanguage.googleapis.com")
        # A 5xx gets the one retry after 20 s (3 s for the other models), then the fallback takes over.
        h2 = tpv.Harness(tpv.error_response(503))
        with self.assertRaises(providers.ProviderHttpError):
            h2.call(GEMINI_CRITIC)
        self.assertEqual((h2.sleeps, len(h2.api.requests)), ([20.0], 2))
        self.assertIn("off for this run", h2.registry.unavailable_reason(GEMINI_CRITIC))
        self.assertIsNone(h.registry.unavailable_reason(AZURE_GPT5_MINI))  # the fallback is still there
        # A lower cap from the workflow (Test Bot: 1).
        h = tpv.Harness(env={**tpv.ENV, "MAX_GEMINI_CRITIC_CALLS_PER_RUN": "1"})
        h.call(GEMINI_CRITIC)
        self.assertIn("per-run cap reached (1/1)", h.registry.unavailable_reason(GEMINI_CRITIC))

    def test_seventh_call_of_a_day_is_refused_across_runs(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "ledger.json"
            for calls in (4, 2):  # two runs on the same day
                h = tpv.Harness(ledger=ProviderLedger(path))
                for _ in range(calls):
                    h.call(GEMINI_CRITIC)
            h = tpv.Harness(ledger=ProviderLedger(path))
            self.assertIn("per-day cap reached (6/6)", h.registry.unavailable_reason(GEMINI_CRITIC))
            with self.assertRaises(providers.ProviderUnavailable):
                h.call(GEMINI_CRITIC)
            self.assertEqual(len(h.api.requests), 0)
            self.assertEqual(json.loads(path.read_text())["days"]["gemini-3.8-flash"].popitem()[1], 6)

    def test_azure_fallback_stays_inside_the_cost_cap(self) -> None:
        h = tpv.Harness()
        h.registry.azure_usd = h.registry.azure_usd_cap - 0.001
        self.assertIn("Azure cost cap", h.registry.unavailable_reason(AZURE_GPT5_MINI, 20_000))


############################## the critique step in main.py ##############################


class CritiqueTestCase(unittest.TestCase):
    def setUp(self) -> None:
        patcher = mock.patch.dict(providers.MODELS, {THIRD_SPEC.name: THIRD_SPEC})
        patcher.start()
        self.addCleanup(patcher.stop)
        tp.patch_send(self)
        self.guards = tp.make_guards()
        self.bot = tp.make_bot(self.guards, models=ALL_MODELS)
        self.bot.critic_llms = main.critic_llms()
        # Critic answers by model: text, or an exception to raise.
        self.answers: dict[str, object] = {GEMINI_CRITIC: review(*ALL_KEEP), AZURE_GPT5_MINI: review(*ALL_KEEP)}
        self.critic_calls: list[tuple[str, str]] = []
        self.revisions: dict[str, object] = {}  # draft model -> revised forecast, or an exception
        self.revision_research: dict[str, str] = {}

    def make_prediction(self, question_, outcome) -> ReasonedPrediction:
        return ReasonedPrediction(prediction_value=outcome, reasoning="(a) 19 days left.\nMy reasons.")

    def run_bot(self, forecasts: dict, question_=None, report_type=BinaryReport):
        async def fake_prediction(q, research_):
            model = main._current_forecaster.get().model.removeprefix("openrouter/")
            revision = "REVIEW OF YOUR FIRST DRAFT" in research_
            if revision:
                self.revision_research[model] = research_
                name = main.registry_name(model)  # as if the request had been sent
                self.guards.providers.model_calls[name] = self.guards.providers.model_calls.get(name, 0) + 1
            outcome = self.revisions[model] if revision else forecasts[model]
            if isinstance(outcome, BaseException):
                raise outcome
            made = self.make_prediction(q, outcome)
            return await made if asyncio.iscoroutine(made) else made

        async def fake_invoke(llm: GeneralLlm, prompt: str, system_prompt=None) -> str:
            self.critic_calls.append((llm.model, prompt))
            outcome = self.answers[llm.model]
            if isinstance(outcome, BaseException):
                raise outcome
            return outcome

        with mock.patch.object(self.bot, "_make_prediction", side_effect=fake_prediction), \
                mock.patch.object(GeneralLlm, "invoke", fake_invoke), \
                mock.patch.object(self.bot, "run_research", mock.AsyncMock(return_value="raw research")), \
                mock.patch.object(self.bot, "summarize_research", mock.AsyncMock(return_value="As of 2026-11-10: summary")), \
                mock.patch.object(report_type, "publish_report_to_metaculus", mock.AsyncMock()):
            return asyncio.run(self.bot.forecast_questions([question_ or tp.question()], return_exceptions=True))[0]

    @property
    def record(self) -> critic.CritiqueRecord:
        return self.bot.critique_log[-1]


DRAFTS = dict(zip(ALL_MODELS, (0.30, 0.55, 0.55, 0.68, 0.95, 0.50)))  # Azure 68%, Gemini 3.6 Flash 95%, Groq 50%
ISLANDS = "Counts strikes on islands; the criteria require the mainland."
VERDICTS = [
    "keep | error: none | Matches the criteria.",
    "keep | error: none | Matches the criteria.",
    "keep | error: none | Matches the criteria.",
    "down-weight | error: none | Ignores the 18 days left.",
    f"discard | error: criteria | {ISLANDS}",
    "keep | error: none | Short but consistent.",
]


class CritiqueTest(CritiqueTestCase):
    def test_verdicts_revision_critic_vote_and_comment(self) -> None:
        self.answers[GEMINI_CRITIC] = review(*VERDICTS)
        self.revisions[GEMINI_FLASH] = 0.60
        report = self.run_bot(DRAFTS)
        self.assertIsInstance(report, BinaryReport)
        # Votes: 30 30, 55 55, 55 55, 68 (half), revised 60 (half), 50 50, critic 40 40 -> median (50 + 55) / 2.
        self.assertAlmostEqual(report.prediction, 0.525)
        self.assertEqual([model for model, _ in self.critic_calls], [GEMINI_CRITIC])  # one critic call
        self.assertEqual(list(self.revision_research), [GEMINI_FLASH])  # only the flagged draft; Azure's has no error
        comment = report.explanation
        for part in (
            "Bot version: v5.5 (multi-provider ensemble + critic, own CDF tails, repeated gpt-5-mini drafts, weekly updates, measured weather and price data, source page, news: Tavily + Exa + follow-up search + market APIs)",
            "*Ensemble*: 6 of 6 models answered; posted: median of the surviving drafts with the critic as one vote",
            "- gemini/gemini-3.6-flash: 95.0%",  # the first drafts are listed
            "- **Posted median**: 52.5%",
            "*Critic* (gemini-3.8-flash): verdict for each draft",
            "- nvidia/nemotron-3-ultra-550b-a55b (30.0%): keep. Matches the criteria.",
            "- azure/gpt-5-mini (68.0%): down-weight. Ignores the 18 days left.",
            f"- gemini/gemini-3.6-flash (95.0%): discard, criteria error. {ISLANDS} "
            "Revised by its model to 60.0%; counts as half a vote.",
            "- Critic's own forecast (one vote): 40.0%",
            "- Plain median of the drafts: 55.0%",
            "- Posted (median of the surviving drafts and the critic): 52.5%",
            "*Model*: critic (gemini-3.8-flash)",
            f"*Revised after the critic's review (discard, criteria error. {ISLANDS}) First draft: 95.0%*",
            "*Forecaster 7*: 40.0%",  # the critic's forecast is in the report's list
        ):
            self.assertIn(part, comment)
        self.assertEqual(self.record.revisions, 1)
        # The same lines go to the job summary.
        summary = main.run_summary_markdown(main.classify_run([report], self.guards), self.guards, None,
                                            critiques=self.bot.critique_log)
        self.assertIn("**Critic** (verdict per draft; plain median of the drafts against what was posted)", summary)
        self.assertIn("- https://www.metaculus.com/questions/1: *Critic* (gemini-3.8-flash): verdict for each draft", summary)
        self.assertIn("  - azure/gpt-5-mini (68.0%): down-weight. Ignores the 18 days left.", summary)
        self.assertIn("  - Posted (median of the surviving drafts and the critic): 52.5%", summary)
        self.assertNotIn("**Critic**", main.run_summary_markdown(main.classify_run([], self.guards), self.guards, None))

    def test_critic_prompt_is_blind_and_complete(self) -> None:
        self.run_bot(DRAFTS)
        prompt = self.critic_calls[0][1]
        for part in ("Question 1?", "rc", "fp", "raw research", "=== Draft 1 ===", "=== Draft 6 ===", "Its forecast:\n95.0%",
                     "(a) 19 days left.", "Judge facts only against the research above",
                     "Factual error:", "Criteria error:", "A draft is not wrong because it disagrees",
                     "Draft 6: <keep, down-weight or discard> | error: <none, factual or criteria> | <reason>",
                     "OWN FORECAST:", 'The last line is your final answer as: "Probability: ZZ%"',
                     "How to use public forecasts and figures in the research"):
            self.assertIn(part, prompt)
        self.assertNotIn("Draft 7", prompt)
        for name in ("nemotron", "gpt-5", "gemini", "qwen", "*Model*"):  # no model names
            self.assertNotIn(name, prompt)

    def test_revision_request(self) -> None:
        self.answers[GEMINI_CRITIC] = review(*VERDICTS)
        self.revisions[GEMINI_FLASH] = 0.60
        self.run_bot(DRAFTS)
        research = self.revision_research[GEMINI_FLASH]
        self.assertTrue(research.startswith("raw research\n\n---\nREVIEW OF YOUR FIRST DRAFT (this part is not research)"))
        for part in ("Your first forecast was:\n95.0%", f"reported a criteria error:\n{ISLANDS}",
                     "If the reviewer is right, correct the error", "keep your forecast",
                     "do not simply split the difference", "Your first draft's reasoning:\n(a) 19 days left."):
            self.assertIn(part, research)

    def test_all_kept_is_the_plain_median_plus_the_critics_vote(self) -> None:
        report = self.run_bot(DRAFTS)
        votes = sorted([*DRAFTS.values(), 0.40])
        self.assertAlmostEqual(report.prediction, statistics.median(votes))  # 0.55
        self.assertEqual(self.revision_research, {})
        self.assertEqual(self.record.revisions, 0)

    def test_at_most_two_revisions_discards_first(self) -> None:
        self.answers[GEMINI_CRITIC] = review(
            "down-weight | error: factual | Old price.",
            "keep | error: none | ok",
            "discard | error: criteria | Wrong deadline.",
            "keep | error: none | ok",
            "discard | error: factual | Invented a market price.",
            "keep | error: none | ok",
        )
        self.revisions = {OR3: 0.50, GEMINI_FLASH: 0.52, OR1: AssertionError("a third revision was requested")}
        report = self.run_bot(DRAFTS)
        self.assertEqual(list(self.revision_research), [OR3, GEMINI_FLASH])  # the two discards, in draft order
        self.assertEqual(self.record.revisions, 2)
        self.assertIn("(30.0%): down-weight, factual error. Old price. Not revised (at most 2 revisions per question).",
                      report.explanation)
        # Votes: 30 (half), 55 55, revised 50 (half), 68 68, revised 52 (half), 50 50, critic 40 40.
        votes = [0.30, 0.55, 0.55, 0.50, 0.68, 0.68, 0.52, 0.50, 0.50, 0.40, 0.40]
        self.assertAlmostEqual(report.prediction, statistics.median(votes))

    def test_failed_revision_leaves_the_verdict(self) -> None:
        self.answers[GEMINI_CRITIC] = review(*VERDICTS)
        self.revisions[GEMINI_FLASH] = ValueError("no final answer")
        report = self.run_bot(DRAFTS)
        self.assertIn(f"discard, criteria error. {ISLANDS} Not revised (ValueError); the verdict stands.", report.explanation)
        self.assertEqual(self.record.revisions, 1)  # the request was sent, so it used one of the two
        # 95% stays discarded: 30 30, 55 55, 55 55, 68, 50 50, critic 40 40.
        votes = [0.30, 0.30, 0.55, 0.55, 0.55, 0.55, 0.68, 0.50, 0.50, 0.40, 0.40]
        self.assertAlmostEqual(report.prediction, statistics.median(votes))
        self.assertIsInstance(report, BinaryReport)  # a failed revision never fails the question

    def test_revision_model_unavailable_uses_no_slot(self) -> None:
        self.answers[GEMINI_CRITIC] = review(*VERDICTS)

        async def unavailable(model, question_, research_, note=""):
            raise providers.ProviderUnavailable(f"{model}: per-run cap reached (4/4)")  # nothing was sent

        with mock.patch.object(self.bot, "_forecast_with_model", side_effect=unavailable) as forecast:
            predictions = asyncio.run(self.critique(DRAFTS))
        forecast.assert_awaited_once()
        self.assertEqual(self.record.revisions, 0)
        self.assertIn("Not revised (its model could not be called); the verdict stands.", self.record.draft_lines[4])
        self.assertEqual(len(predictions), 7)
        self.assertEqual(self.bot._vote_weights[tp.question().page_url], [2, 2, 2, 1, 0, 2, 2])

    def critique(self, forecasts: dict):
        """_critique_and_revise on its own (drafts already made)."""
        drafts = [(m, ReasonedPrediction(prediction_value=v, reasoning=f"*Model*: {main.model_label(m)}\n\nreasons"))
                  for m, v in forecasts.items()]

        async def fake_invoke(llm: GeneralLlm, prompt: str, system_prompt=None) -> str:
            self.critic_calls.append((llm.model, prompt))
            outcome = self.answers[llm.model]
            if isinstance(outcome, BaseException):
                raise outcome
            return outcome

        async def run():
            with mock.patch.object(GeneralLlm, "invoke", fake_invoke):
                return await self.bot._critique_and_revise(tp.question(), "raw research", drafts)

        return run()

    def test_discarding_most_drafts_only_halves_them(self) -> None:
        self.answers[GEMINI_CRITIC] = review(*["discard | error: none | Weak."] * 4, "keep | error: none | ok",
                                             "keep | error: none | ok")
        asyncio.run(self.critique(DRAFTS))
        self.assertEqual(self.bot._vote_weights[tp.question().page_url], [1, 1, 1, 1, 2, 2, 2])
        self.assertIn("the critic discarded 4 of 6 drafts; its discards count as half votes", self.record.notes)

    def test_unreadable_own_forecast_keeps_the_verdicts_without_a_vote(self) -> None:
        self.answers[GEMINI_CRITIC] = review(*VERDICTS, own="I would rather not give a number.")
        self.revisions[GEMINI_FLASH] = 0.60
        with mock.patch.object(main, "structure_output", mock.AsyncMock(side_effect=ValueError("no answer in the text"))):
            report = self.run_bot(DRAFTS)
        self.assertIn("- Critic's own forecast (one vote): none (it could not be read)", report.explanation)
        self.assertIn("- Note: the critic's own forecast could not be read; it has no vote", report.explanation)
        votes = [0.30, 0.30, 0.55, 0.55, 0.55, 0.55, 0.68, 0.60, 0.50, 0.50]
        self.assertAlmostEqual(report.prediction, statistics.median(votes))
        self.assertNotIn("*Model*: critic", report.explanation)

    def test_binary_forecast_is_clamped_to_2_98(self) -> None:
        self.answers[GEMINI_CRITIC] = review(*ALL_KEEP, own="Certain.\nProbability: 99.9%")
        report = self.run_bot(dict.fromkeys(ALL_MODELS, 0.99))
        self.assertEqual(report.prediction, 0.98)
        self.assertIn("- **Posted median**: 98.0%", report.explanation)
        self.answers[GEMINI_CRITIC] = review(*ALL_KEEP, own="Impossible.\nProbability: 0%")
        self.assertEqual(self.run_bot(dict.fromkeys(ALL_MODELS, 0.01)).prediction, 0.02)
        # Also without a critic (v4.3 / v5.0 configurations).
        plain = tp.make_bot(None, models=ALL_MODELS, utility=False)
        self.assertEqual(asyncio.run(plain._aggregate_predictions([0.99, 0.99, 0.5], tp.question())), 0.98)
        self.assertEqual(asyncio.run(plain._aggregate_predictions([0.01, 0.01], tp.question())), 0.02)
        self.assertEqual(asyncio.run(plain._aggregate_predictions([0.1, 0.3, 0.9], tp.question())), 0.3)


class CriticFallbackTest(CritiqueTestCase):
    def test_gemini_error_falls_back_to_azure(self) -> None:
        self.answers[GEMINI_CRITIC] = providers.ProviderHttpError("gemini", 500, "HTTP 500 (server error)")
        self.answers[AZURE_GPT5_MINI] = review(*VERDICTS, own="Reasons.\nProbability: 45%")
        self.revisions[GEMINI_FLASH] = 0.60
        report = self.run_bot(DRAFTS)
        self.assertEqual([model for model, _ in self.critic_calls], [GEMINI_CRITIC, AZURE_GPT5_MINI])
        self.assertEqual(self.record.critic, "gpt-5-mini, fallback")
        self.assertIn("*Critic* (gpt-5-mini, fallback): verdict for each draft", report.explanation)
        self.assertIn("- Note: gemini-3.8-flash failed (HTTP 500 (server error))", report.explanation)
        self.assertIn("- Critic's own forecast (one vote): 45.0%", report.explanation)
        self.assertEqual(self.critic_calls[0][1], self.critic_calls[1][1])  # the same prompt
        # One model, one vote: gpt-5-mini's own draft (68%) is replaced by its forecast as the critic.
        self.assertIn("- azure/gpt-5-mini (68.0%): down-weight. Ignores the 18 days left. Not counted: this model is also "
                      "the critic, and its forecast as the critic is its one vote.", report.explanation)
        votes = [0.30, 0.30, 0.55, 0.55, 0.55, 0.55, 0.60, 0.50, 0.50, 0.45, 0.45]
        self.assertAlmostEqual(report.prediction, statistics.median(votes))  # 0.50

    def test_fallback_critic_on_the_2026_11_12_run_of_46325(self) -> None:
        """The check run's drafts and verdicts (gpt-5-mini reviewed, one revision): 52.5%, not gpt-5-mini's 40% twice."""
        self.answers[GEMINI_CRITIC] = providers.ProviderHttpError("gemini", 503, "HTTP 503 (server error)")
        self.answers[AZURE_GPT5_MINI] = review(
            "keep | error: none | Reason: Accurately represents the research.",
            "down-weight | error: factual | Reason: Says the strikes did not hit the mainland; the research has Bandar Abbas.",
            "discard | error: factual | Reason: Asserts a lethal mainland strike has already occurred.",
            "keep | error: none | Reason: Careful.",
            "discard | error: factual | Reason: Treats the reports as confirmed fatalities.",
            "discard | error: factual | Reason: Claims lethal mainland strikes have already occurred.",
            own="No confirmed death yet.\nProbability: 40%",
        )
        self.revisions = {OR3: 0.75, GEMINI_FLASH: providers.ProviderUnavailable("too few calls"),
                          GROQ_QWEN: providers.ProviderUnavailable("prompt too large")}
        report = self.run_bot(dict(zip(ALL_MODELS, (0.65, 0.20, 0.99, 0.40, 0.88, 0.99))))
        self.assertIn("- Plain median of the drafts: 76.5%", report.explanation)
        self.assertIn("(20.0%): down-weight, factual error. Says the strikes did not hit the mainland", report.explanation)
        self.assertIn("(65.0%): keep. Accurately represents the research.", report.explanation)  # no "Reason:" label
        # Votes: 65 65, 20 (half), revised 75 (half), critic 40 40; gpt-5-mini's own draft is not counted twice.
        self.assertAlmostEqual(report.prediction, statistics.median([0.65, 0.65, 0.20, 0.75, 0.40, 0.40]))  # 0.525

    def test_unreadable_fallback_forecast_keeps_its_draft(self) -> None:
        self.answers[GEMINI_CRITIC] = review(*ALL_KEEP[:5])  # incomplete
        self.answers[AZURE_GPT5_MINI] = review(*ALL_KEEP, own="No number.")
        with mock.patch.object(main, "structure_output", mock.AsyncMock(side_effect=ValueError("no answer"))):
            report = self.run_bot(DRAFTS)
        self.assertAlmostEqual(report.prediction, 0.55)  # all six drafts, no critic vote
        self.assertNotIn("Not counted", report.explanation)

    def test_gemini_at_its_cap_is_not_called(self) -> None:
        registry = self.guards.providers
        registry.calls["gemini-3.8-flash"] = registry.per_run["gemini-3.8-flash"]
        report = self.run_bot(DRAFTS)
        self.assertEqual([model for model, _ in self.critic_calls], [AZURE_GPT5_MINI])
        self.assertIn("- Note: gemini-3.8-flash not called (per-run cap reached (4/4))", report.explanation)
        self.assertIn("*Critic* (gpt-5-mini, fallback)", report.explanation)

    def test_gemini_at_its_daily_cap_is_not_called(self) -> None:
        quota = providers.QUOTAS["gemini-3.8-flash"]
        for _ in range(quota.per_day):
            self.guards.providers.ledger.add_call(quota)
        self.run_bot(DRAFTS)
        self.assertEqual([model for model, _ in self.critic_calls], [AZURE_GPT5_MINI])
        self.assertIn("gemini-3.8-flash not called (per-day cap reached (6/6))", self.record.notes)

    def test_incomplete_review_falls_back_then_plain_median(self) -> None:
        self.answers[GEMINI_CRITIC] = review(*VERDICTS[:5])  # no verdict for draft 6
        self.run_bot(DRAFTS)
        self.assertEqual(self.record.critic, "gpt-5-mini, fallback")
        self.assertIn("gemini-3.8-flash did not give a verdict for every draft; its review was not used", self.record.notes)
        self.answers[AZURE_GPT5_MINI] = "Sorry, I can't review these."
        report = self.run_bot(DRAFTS)
        self.assertEqual(self.record.critic, "")
        self.assertAlmostEqual(report.prediction, 0.55)  # the plain median of the six drafts
        self.assertIn("*Ensemble*: median of 6 of 6 models", report.explanation)
        self.assertIn("*Critic*: none (gemini-3.8-flash did not give a verdict for every draft; its review was not used; "
                      "gpt-5-mini did not give a verdict for every draft; its review was not used); "
                      "plain median of the drafts", report.explanation)

    def test_no_critic_available_is_the_plain_median_and_never_fails(self) -> None:
        registry = self.guards.providers
        registry.off["gemini"] = "HTTP 403 (forbidden)"
        registry.azure_usd = registry.azure_usd_cap  # Azure's cost cap is used up
        forecasts = {**DRAFTS, GEMINI_FLASH: providers.ProviderUnavailable("off")}
        report = self.run_bot(forecasts)
        self.assertEqual(self.critic_calls, [])
        self.assertIsInstance(report, BinaryReport)
        self.assertAlmostEqual(report.prediction, 0.55)
        self.assertIn("*Ensemble*: median of 5 of 6 models", report.explanation)
        self.assertIn("gemini-3.8-flash not called (off for this run: HTTP 403 (forbidden))", self.record.notes)
        self.assertTrue(any(note.startswith("gpt-5-mini not called (Azure cost cap") for note in self.record.notes))
        self.assertEqual(main.classify_run([report], self.guards).exit_code, 0)

    def test_too_few_llm_calls_left_skips_the_critic(self) -> None:
        self.guards.llm_calls = self.guards.max_llm_calls - (main.CRITIC_MIN_CALLS_LEFT - 1)
        report = self.run_bot(DRAFTS)
        self.assertEqual(self.critic_calls, [])
        self.assertAlmostEqual(report.prediction, 0.55)
        self.assertIn("too few LLM calls left in this run for the critic", self.record.notes)
        self.assertFalse(self.guards.budget_exceeded)

    def test_too_few_llm_calls_left_skips_revisions(self) -> None:
        self.answers[GEMINI_CRITIC] = review(*VERDICTS)

        async def fake_invoke(llm: GeneralLlm, prompt: str, system_prompt=None) -> str:
            self.guards.llm_calls = self.guards.max_llm_calls - 1  # the critic's call left one
            return self.answers[llm.model]

        drafts = [(m, ReasonedPrediction(prediction_value=v, reasoning="r")) for m, v in DRAFTS.items()]
        with mock.patch.object(GeneralLlm, "invoke", fake_invoke), \
                mock.patch.object(self.bot, "_forecast_with_model", mock.AsyncMock()) as forecast:
            asyncio.run(self.bot._critique_and_revise(tp.question(), "raw research", drafts))
        forecast.assert_not_awaited()
        self.assertIn("Not revised (too few LLM calls left in this run).", self.record.draft_lines[4])

    def test_a_bug_in_the_critique_step_posts_the_plain_median(self) -> None:
        with mock.patch.object(self.bot, "_run_critique", mock.AsyncMock(side_effect=RuntimeError("bug"))):
            report = self.run_bot(DRAFTS)
        self.assertIsInstance(report, BinaryReport)
        self.assertAlmostEqual(report.prediction, 0.55)
        self.assertIn("*Critic*: none (the critique step failed (RuntimeError)); plain median of the drafts", report.explanation)

    def test_run_guard_abort_is_not_swallowed(self) -> None:
        from bot_helpers import LlmCallBudgetExceeded

        self.answers[GEMINI_CRITIC] = LlmCallBudgetExceeded("cap")
        report = self.run_bot(DRAFTS)
        self.assertIsInstance(report, BaseException)
        self.assertNotIsInstance(report, BinaryReport)

    def test_configurations_without_a_critic_are_unchanged(self) -> None:
        self.bot.critic_llms = None
        report = self.run_bot(DRAFTS)
        self.assertAlmostEqual(report.prediction, 0.55)
        self.assertEqual((self.critic_calls, self.bot.critique_log), ([], []))
        self.assertNotIn("Critic", report.explanation)
        source = (REPO_ROOT / "main.py").read_text()
        self.assertIn("template_bot.critic_llms = critic_llms()", source)  # the entry point turns it on
        self.assertIn("template_bot.critique_log,", source)  # and the job summary gets the verdicts


def nvda():
    """test_numeric_floor's question (record close 239.24), in an allowlisted project."""
    return floor.nvda().model_copy(update={"default_project_id": 32977, "tournament_slugs": ["bot-testing-area"]})


class NumericCritiqueTest(CritiqueTestCase):
    """The floor logic stays: status-quo shares are applied to every vote, the critic's included."""

    def make_prediction(self, question_, outcome):
        chance, pairs = outcome
        return self.bot._numeric_reasoning_to_forecast(question_, floor.reasoning("239.24", f"{chance:.0%}", *pairs))

    def test_weighted_median_keeps_the_status_quo_share(self) -> None:
        record_value = floor.RECORD
        base = ((10, record_value), (20, record_value), (40, record_value), (60, record_value), (80, 250), (90, 262))
        low = ((10, record_value), (20, 241), (40, 246), (60, 252), (80, 262), (90, 275))
        forecasts = dict(zip(ALL_MODELS, [(0.65, base), (0.70, base), (0.60, base), (0.65, base), (0.10, low), (0.75, base)]))
        own = floor.reasoning("239.24", "70%", *base)
        self.answers[GEMINI_CRITIC] = review(
            *ALL_KEEP[:4], "discard | error: factual | Uses the Nov 6 close; the research has Nov 10.", ALL_KEEP[0], own=own)
        self.revisions[GEMINI_FLASH] = ValueError("no final answer")
        q = nvda()
        report = self.run_bot(forecasts, question_=q, report_type=NumericReport)
        self.assertIsInstance(report, NumericReport)
        self.assertIsInstance(report.prediction, ExactBoundsDistribution)
        # Chances that vote: 65, 70, 60, 65, 75 and the critic's 70 -> median 67.5%; the discarded 10% does not count.
        # Step 36: 90% of it, with 10% on the side the models call impossible.
        at, impossible = status_quo_share(report.prediction, StatusQuo(record_value, 0.675), "floor")
        self.assertAlmostEqual(at, 0.9 * 0.675, delta=0.03)
        self.assertAlmostEqual(impossible, 0.10, delta=0.01)
        comment = report.explanation
        self.assertIn("- Status quo (answer if nothing happens):", comment)
        self.assertIn("critic 239.24 (floor), 70%", comment)
        self.assertNotIn("gemini/gemini-3.6-flash 239.24 (floor), 10%", comment)  # discarded
        self.assertIn("- gemini/gemini-3.6-flash (percentiles 10%: ", comment)
        self.assertRegex(comment, r"- Critic's own forecast \(one vote\): percentiles 10%: 239\.\d+, 20%: .*, 90%: 26[01]")
        self.assertIn("discard, factual error. Uses the Nov 6 close; the research has Nov 10. Not revised (ValueError)", comment)
        self.assertIn("- Critic's own forecast (one vote): percentiles ", comment)
        prompt = self.critic_calls[0][1]
        for part in ("Status quo value: XX", "Chance of no change: XX%", "Percentile 10: XX", "Percentile 90: XX",
                     "put exactly your estimated chance of no change", "Units for answer:"):
            self.assertIn(part, prompt)

    def test_plain_median_without_verdict_changes_matches_v50(self) -> None:
        record_value = floor.RECORD
        base = ((10, record_value), (20, record_value), (40, record_value), (60, record_value), (80, 250), (90, 262))
        forecasts = dict(zip(ALL_MODELS, [(c, base) for c in (0.65, 0.70, 0.60, 0.65, 0.62, 0.75)]))
        self.answers = {GEMINI_CRITIC: "no verdicts", AZURE_GPT5_MINI: "no verdicts"}
        with_critic = self.run_bot(forecasts, question_=nvda(), report_type=NumericReport)
        self.bot.critic_llms = None
        without = self.run_bot(forecasts, question_=nvda(), report_type=NumericReport)
        self.assertEqual([p.percentile for p in with_critic.prediction.get_cdf()],
                         [p.percentile for p in without.prediction.get_cdf()])


class MultipleChoiceCritiqueTest(CritiqueTestCase):
    def make_prediction(self, question_, outcome) -> ReasonedPrediction:
        options = PredictedOptionList(predicted_options=[
            PredictedOption(option_name=name, probability=p) for name, p in zip(("0", "1", "2 or more"), outcome)])
        return ReasonedPrediction(prediction_value=options, reasoning="reasons")

    def test_weighted_median_per_option(self) -> None:
        q = MultipleChoiceQuestion(question_text="How many?", options=["0", "1", "2 or more"], id_of_post=3,
                                   page_url="https://www.metaculus.com/questions/3", default_project_id=32977,
                                   tournament_slugs=["bot-testing-area"], resolution_criteria="rc", fine_print="fp")
        forecasts = dict(zip(ALL_MODELS, [(0.70, 0.20, 0.10), (0.50, 0.30, 0.20), (0.68, 0.22, 0.10),
                                          (0.48, 0.32, 0.20), (0.10, 0.30, 0.60), (0.45, 0.35, 0.20)]))
        self.answers[GEMINI_CRITIC] = review(
            *ALL_KEEP[:4], "discard | error: criteria | Counts junior ministers.", "down-weight | error: none | Thin.",
            own="Reasons.\n0: 60%\n1: 28%\n2 or more: 12%")
        self.revisions[GEMINI_FLASH] = ValueError("no final answer")
        report = self.run_bot(forecasts, question_=q, report_type=MultipleChoiceReport)
        got = {o.option_name: o.probability for o in report.prediction.predicted_options}
        zero = statistics.median([0.70, 0.70, 0.50, 0.50, 0.68, 0.68, 0.48, 0.48, 0.45, 0.60, 0.60])
        one = statistics.median([0.20, 0.20, 0.30, 0.30, 0.22, 0.22, 0.32, 0.32, 0.35, 0.28, 0.28])
        two = statistics.median([0.10, 0.10, 0.20, 0.20, 0.10, 0.10, 0.20, 0.20, 0.20, 0.12, 0.12])
        total = zero + one + two
        self.assertAlmostEqual(got["0"], zero / total)
        self.assertAlmostEqual(got["1"], one / total)
        self.assertAlmostEqual(sum(got.values()), 1.0)
        self.assertIn("- Critic's own forecast (one vote): 0: 60.0%, 1: 28.0%, 2 or more: 12.0%", report.explanation)
        self.assertIn("- gemini/gemini-3.6-flash (0: 10.0%, 1: 30.0%, 2 or more: 60.0%): discard, criteria error. "
                      "Counts junior ministers.", report.explanation)
        self.assertIn("The options are: ['0', '1', '2 or more']", self.critic_calls[0][1])
        self.assertIn("The last lines are your final probabilities for the options", self.critic_calls[0][1])


class GuardedCriticCallTest(unittest.TestCase):
    """The critic's request through the real guards: allowlisted, counted, and refused past its cap."""

    def test_end_to_end_request(self) -> None:
        tp.patch_send(self)
        api = tpv.FakeApi(tpv.chat_response(review("keep | error: none | ok", "keep | error: none | ok")))

        async def no_sleep(seconds: float) -> None:
            return None

        registry = ProviderRegistry(env=tp.ALL_KEYS, transport=httpx.MockTransport(api), sleep=no_sleep)
        guards = RunGuards(providers=registry, max_llm_calls=10, max_metaculus_requests=0).install()
        bot = tp.make_bot(guards, models=ALL_MODELS)
        bot.critic_llms = main.critic_llms()
        drafts = [(OR1, ReasonedPrediction(prediction_value=0.2, reasoning="a")),
                  (AZURE_GPT5_MINI, ReasonedPrediction(prediction_value=0.4, reasoning="b"))]
        predictions = asyncio.run(bot._critique_and_revise(tp.question(), "raw research", drafts))
        self.assertEqual(len(predictions), 3)  # two drafts and the critic
        self.assertEqual((guards.llm_calls, registry.calls["gemini-3.8-flash"]), (1, 1))
        self.assertEqual(len(api.requests), 1)
        body = api.bodies[0]
        self.assertEqual(body["model"], "gemini-3.8-flash")
        self.assertIn("=== Draft 2 ===", body["messages"][0]["content"])
        self.assertEqual(bot._vote_weights[tp.question().page_url], [2, 2, 2])
        self.assertEqual(bot.critique_log[0].critic, "gemini-3.8-flash")


if __name__ == "__main__":
    unittest.main()
