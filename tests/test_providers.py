"""
Offline tests for providers.py: the exact host and model allowlists, per-run
and per-day caps, pacing, tokens per request, the Azure cost cap, the failure
rules (429, 401/403, 404, 402 / billing, 5xx) and the ledger. No network:
direct providers answer from an httpx.MockTransport, OpenRouter from a mock of
the litellm call.

Run: uv run python -m unittest discover -s tests -v
"""
import asyncio
import json
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

import httpx
import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import offline_env  # noqa: E402, F401  (before main: keeps real keys out)
import main  # noqa: E402
import providers  # noqa: E402
from bot_helpers import LlmCallBudgetExceeded, NonFreeModelRefused, RunGuards  # noqa: E402
from forecasting_tools import GeneralLlm  # noqa: E402
from providers import (  # noqa: E402
    AZURE_GPT5_MINI, GEMINI_FLASH, GEMINI_LITE, GEMINI_CRITIC, GEMINI_LITE_FALLBACK, GROQ_QWEN,
    ModelNotAllowed, ProviderHttpError, ProviderLedger, ProviderRegistry, ProviderRequestRefused,
    ProviderUnavailable,
)

AZURE_HOST = "example-resource.services.ai.azure.com"
ENV = {
    "GEMINI_API_KEY": "gemini-test-key",
    "GROQ_API_KEY": "groq-test-key",
    "AZURE_OPENAI_API_KEY": "azure-test-key",
    "AZURE_OPENAI_ENDPOINT": f"https://{AZURE_HOST}/openai/v1/",
    "OPENROUTER_API_KEY": "or-test-key",
}
OPENROUTER_ULTRA = f"openrouter/{providers.OPENROUTER_FREE_MODELS[0]}"


def chat_response(text: str = "Probability: 40%", prompt_tokens: int = 1000, completion_tokens: int = 500,
                  total_tokens: int | None = None, finish: str = "stop", status: int = 200,
                  headers: dict | None = None) -> httpx.Response:
    body = {
        "model": "m",
        "choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": finish}],
        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                  "total_tokens": total_tokens or prompt_tokens + completion_tokens},
    }
    return httpx.Response(status, json=body, headers=headers or {})


def error_response(status: int, message: str = "nope", headers: dict | None = None) -> httpx.Response:
    return httpx.Response(status, json={"error": {"message": message}}, headers=headers or {})


class FakeApi:
    """MockTransport handler: answers from a queue (the last answer repeats), records requests."""

    def __init__(self, *responses: httpx.Response) -> None:
        self.responses = list(responses) or [chat_response()]
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]

    @property
    def bodies(self) -> list[dict]:
        return [json.loads(r.content) for r in self.requests]


class Harness:
    """A registry with a fake API, fake clock and recorded sleeps."""

    def __init__(self, *responses: httpx.Response, env: dict | None = None, ledger: ProviderLedger | None = None) -> None:
        self.api = FakeApi(*responses)
        self.sleeps: list[float] = []
        self.now = 1000.0
        self.total = 0
        self.litellm = mock.AsyncMock(return_value="litellm answer")

        async def sleep(seconds: float) -> None:
            self.sleeps.append(seconds)
            self.now += seconds

        self.registry = ProviderRegistry(
            ledger=ledger, env=ENV if env is None else env, transport=httpx.MockTransport(self.api),
            sleep=sleep, clock=lambda: self.now,
        )

    def charge(self) -> None:
        self.total += 1

    def call(self, model: str, prompt: str = "question") -> object:
        llm = main.ensemble_llm(model.removeprefix("openrouter/")) if model.startswith("openrouter/") else main.ensemble_llm(model)
        return asyncio.run(self.registry.call(llm, prompt, self.litellm, self.charge))


class AllowlistTest(unittest.TestCase):
    def test_exact_models(self) -> None:
        self.assertEqual(
            set(providers.MODELS),
            {*(f"openrouter/{m}" for m in main.ENSEMBLE_MODELS), GEMINI_FLASH, GEMINI_LITE,
             GEMINI_LITE_FALLBACK, GEMINI_CRITIC, GROQ_QWEN, AZURE_GPT5_MINI},
        )
        api_models = {m.api_model for m in providers.MODELS.values()}
        self.assertEqual(
            {m for m in api_models if not m.endswith(":free")},
            {"gemini-3.6-flash", "gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-3.8-flash",
             "qwen/qwen3.8-27b", "gpt-5-mini"},
        )
        for name in api_models:  # free quota is 0 for every Pro and Gemini 4 model
            self.assertNotIn("pro", name)
            self.assertNotIn("gemini-4", name)
        for spec in providers.MODELS.values():
            if providers.provider_of(spec.name) == "openrouter":
                self.assertTrue(spec.api_model.endswith(":free"))
            for key in providers.FORBIDDEN_BODY_KEYS:
                self.assertNotIn(key, spec.body)

    def test_fixed_hosts(self) -> None:
        hosts = {p.name: p.host for p in providers.PROVIDERS.values()}
        self.assertEqual(hosts, {
            "openrouter": "openrouter.ai", "gemini": "generativelanguage.googleapis.com",
            "groq": "api.groq.com", "azure": None,
        })
        registry = ProviderRegistry(env=ENV)
        self.assertEqual(registry.host(providers.PROVIDERS["azure"]), AZURE_HOST)
        self.assertEqual(registry.azure_base_url(), f"https://{AZURE_HOST}/openai/v1")

    def test_azure_endpoint_must_be_an_azure_v1_base(self) -> None:
        for endpoint in (
            f"http://{AZURE_HOST}/openai/v1/", "https://evil.example.com/openai/v1/",
            f"https://{AZURE_HOST}/openai/deployments/gpt-5/", f"https://{AZURE_HOST}/openai/v1/?x=1",
            f"https://user@{AZURE_HOST}/openai/v1/", "", "not a url",
        ):
            with self.subTest(endpoint=endpoint):
                registry = ProviderRegistry(env={**ENV, "AZURE_OPENAI_ENDPOINT": endpoint})
                self.assertIsNone(registry.azure_base_url())
                self.assertFalse(registry.configured("azure"))
                self.assertIn("not configured", registry.unavailable_reason(AZURE_GPT5_MINI))

    def test_unknown_models_refused_before_any_request(self) -> None:
        h = Harness()
        for model in ("gemini/gemini-4-argon", "gemini/gemini-3.1-pro-preview", "azure/gpt-5", "groq/openai/gpt-oss-120b",
                      "openai/gpt-5-mini", "openrouter/openai/gpt-5.2"):
            with self.subTest(model=model), self.assertRaises(ModelNotAllowed):
                asyncio.run(h.registry.call(GeneralLlm(model=model), "p", h.litellm, h.charge))
        with self.assertRaises(ModelNotAllowed):  # a paid server-side fallback
            h.registry.spec(OPENROUTER_ULTRA, {"extra_body": {"models": ["openai/gpt-5.2"]}})
        self.assertEqual((h.api.requests, h.total, h.litellm.await_count), ([], 0, 0))

    def test_no_key_means_not_configured(self) -> None:
        h = Harness(env={})
        for model in (GEMINI_FLASH, GROQ_QWEN, AZURE_GPT5_MINI):
            with self.assertRaises(ProviderUnavailable):
                h.call(model)
        self.assertEqual(h.api.requests, [])
        self.assertTrue(h.registry.configured("openrouter"))  # checked by check_environment instead


class GuardedCallTest(unittest.TestCase):
    """Through RunGuards.install(), as in a run."""

    def setUp(self) -> None:
        for owner, name in [(httpx.AsyncClient, "send"), (httpx.Client, "send"), (requests.Session, "request")]:
            patcher = mock.patch.object(owner, name, getattr(owner, name))
            patcher.start()
            self.addCleanup(patcher.stop)
        self.litellm = mock.AsyncMock(return_value="ok")
        patcher = mock.patch.object(GeneralLlm, "_mockable_direct_call_to_model", self.litellm)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.h = Harness()
        self.guards = RunGuards(max_llm_calls=3, max_metaculus_requests=0, providers=self.h.registry).install()
        self.addCleanup(setattr, providers, "ACTIVE", None)

    def invoke(self, llm: GeneralLlm) -> object:
        return asyncio.run(GeneralLlm._mockable_direct_call_to_model(llm, "prompt"))

    def test_paid_or_unknown_model_refused(self) -> None:
        for model in ("openai/gpt-5-mini", "anthropic/claude-opus-5-5", "gemini/gemini-4-argon", "openrouter/openai/gpt-5.2"):
            with self.subTest(model=model), self.assertRaises((NonFreeModelRefused, ModelNotAllowed)):
                self.invoke(GeneralLlm(model=model))
        self.assertEqual((self.guards.llm_calls, self.litellm.await_count, self.h.api.requests), (0, 0, []))

    def test_direct_provider_goes_to_its_fixed_url_not_litellm(self) -> None:
        answer = self.invoke(main.ensemble_llm(GEMINI_FLASH))
        self.assertEqual(answer.data, "Probability: 40%")
        self.litellm.assert_not_awaited()
        request = self.h.api.requests[0]
        self.assertEqual(str(request.url), "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions")
        self.assertEqual(self.guards.llm_calls, 1)
        self.assertIs(providers.ACTIVE, self.h.registry)

    def test_openrouter_still_goes_through_litellm(self) -> None:
        self.assertEqual(self.invoke(main.free_openrouter_llm(0.0)), "ok")
        self.litellm.assert_awaited_once()
        self.assertEqual(self.h.api.requests, [])
        self.assertEqual(self.h.registry.calls["openrouter"], 1)

    def test_total_cap_counts_every_attempt_and_aborts(self) -> None:
        self.h.api.responses = [error_response(429, headers={"retry-after": "2"}), chat_response(), chat_response()]
        self.invoke(main.ensemble_llm(GROQ_QWEN))  # 429, then the retry: 2 of the 3
        self.invoke(main.ensemble_llm(AZURE_GPT5_MINI))
        with self.assertRaises(LlmCallBudgetExceeded):
            self.invoke(main.ensemble_llm(GEMINI_FLASH))
        self.assertEqual(self.guards.llm_calls, 3)
        self.assertTrue(self.guards.budget_exceeded)
        self.assertEqual(len(self.h.api.requests), 3)

    def test_http_layer_checks_requests_from_any_client(self) -> None:
        async def post(url: str, body: dict) -> None:
            async with httpx.AsyncClient(transport=httpx.MockTransport(self.h.api)) as client:
                await client.post(url, json=body)

        with self.assertRaises(ProviderRequestRefused):
            asyncio.run(post("https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
                             {"model": "gemini-4-argon", "messages": [], "max_tokens": 10}))
        with self.assertRaises(ProviderRequestRefused):
            asyncio.run(post("https://api.openai.com/v1/chat/completions", {"model": "gpt-5-mini"}))
        self.assertEqual(self.h.api.requests, [])


class HttpCheckTest(unittest.TestCase):
    def setUp(self) -> None:
        self.registry = ProviderRegistry(env=ENV)

    def check(self, method: str, url: str, body: dict | None = None) -> None:
        self.registry.check_http_request(httpx.Request(method, url, json=body))

    def refused(self, method: str, url: str, body: dict | None = None) -> None:
        with self.assertRaises(ProviderRequestRefused):
            self.check(method, url, body)

    def test_allowed_chat_requests(self) -> None:
        self.check("POST", "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
                   {"model": "gemini-3.6-flash", "messages": [], "max_tokens": 16000})
        self.check("POST", "https://api.groq.com/openai/v1/chat/completions",
                   {"model": "qwen/qwen3.8-27b", "messages": [], "max_completion_tokens": 3200, "reasoning_effort": "none"})
        self.check("POST", f"https://{AZURE_HOST}/openai/v1/chat/completions",
                   {"model": "gpt-5-mini", "messages": [], "max_completion_tokens": 14000})
        self.check("POST", "https://openrouter.ai/api/v1/chat/completions",
                   {"model": main.ENSEMBLE_MODELS[0], "models": list(main.FREE_OPENROUTER_MODELS), "messages": [],
                    "reasoning": {"enabled": True}})
        self.check("GET", "https://openrouter.ai/api/v1/models")
        # Not LLM hosts: untouched.
        self.check("POST", "https://api.tavily.com/search", {"query": "q"})
        self.check("GET", "https://api.manifold.markets/v0/search-markets")

    def test_other_models_and_deployments_refused(self) -> None:
        gemini = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
        for model in ("gemini-3.1-pro-preview", "gemini-4-argon", "gemini-2.5-pro", "gemini-3.7-flash", "gemma-4-31b-it", None):
            self.refused("POST", gemini, {"model": model, "messages": [], "max_tokens": 10})
        azure = f"https://{AZURE_HOST}/openai/v1/chat/completions"
        for model in ("gpt-5", "gpt-6.1-sol", "gpt-5-mini-2"):
            self.refused("POST", azure, {"model": model, "messages": [], "max_completion_tokens": 10})
        self.refused("POST", "https://api.groq.com/openai/v1/chat/completions",
                     {"model": "openai/gpt-oss-120b", "messages": [], "max_completion_tokens": 10})
        openrouter = "https://openrouter.ai/api/v1/chat/completions"
        self.refused("POST", openrouter, {"model": "openai/gpt-5.2", "messages": []})
        self.refused("POST", openrouter, {"model": main.ENSEMBLE_MODELS[0], "models": ["openai/gpt-5.2"], "messages": []})
        self.refused("POST", openrouter, {"model": main.ENSEMBLE_MODELS[0] + ":online", "messages": []})

    def test_tools_grounding_and_other_endpoints_refused(self) -> None:
        gemini = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
        base = {"model": "gemini-3.6-flash", "messages": [], "max_tokens": 100}
        for extra in ({"tools": [{"google_search": {}}]}, {"tool_choice": "auto"}, {"web_search_options": {"x": 1}},
                      {"functions": [{"name": "f"}]}, {"plugins": [{"id": "web"}]}):
            with self.subTest(extra=extra):
                self.refused("POST", gemini, {**base, **extra})
        # Azure: web search (Bing grounding) is a tool of the Responses API; that endpoint is never called.
        self.refused("POST", f"https://{AZURE_HOST}/openai/v1/responses",
                     {"model": "gpt-5-mini", "input": "x", "tools": [{"type": "web_search"}]})
        self.refused("POST", f"https://{AZURE_HOST}/openai/deployments/gpt-5-mini/chat/completions",
                     {"model": "gpt-5-mini", "messages": [], "max_completion_tokens": 10})
        self.refused("POST", "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.6-flash:generateContent",
                     {"contents": []})
        self.refused("GET", "https://api.groq.com/openai/v1/models")
        self.refused("POST", gemini, None)

    def test_output_token_limit_enforced(self) -> None:
        gemini = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
        self.refused("POST", gemini, {"model": "gemini-3.6-flash", "messages": [], "max_tokens": 16001})
        self.refused("POST", gemini, {"model": "gemini-3.6-flash", "messages": []})  # no limit at all
        self.refused("POST", f"https://{AZURE_HOST}/openai/v1/chat/completions",
                     {"model": "gpt-5-mini", "messages": [], "max_completion_tokens": 50000})

    def test_paid_llm_hosts_refused(self) -> None:
        for host in ("api.openai.com", "api.anthropic.com", "api.perplexity.ai", "llm-proxy.metaculus.com"):
            self.refused("POST", f"https://{host}/v1/chat/completions", {"model": "x"})


class DirectCallTest(unittest.TestCase):
    def test_request_body_and_answer(self) -> None:
        h = Harness(chat_response("<thought>secret reasoning</thought>Answer.\nProbability: 12%", 800, 60, total_tokens=2000))
        answer = h.call(GEMINI_CRITIC, "the prompt")
        self.assertEqual(answer.data, "Answer.\nProbability: 12%")
        self.assertEqual((answer.prompt_tokens_used, answer.completion_tokens_used), (800, 1200))  # thinking counted
        body = h.api.bodies[0]
        self.assertEqual(body, {"model": "gemini-3.8-flash", "messages": [{"role": "user", "content": "the prompt"}],
                                "max_tokens": 16000})
        self.assertEqual(h.api.requests[0].headers["authorization"], "Bearer gemini-test-key")

    def test_each_provider_body(self) -> None:
        h = Harness()
        h.call(GROQ_QWEN)
        h.call(AZURE_GPT5_MINI)
        h.call(GEMINI_LITE)
        groq, azure, lite = h.api.bodies
        self.assertEqual((groq["model"], groq["max_completion_tokens"], groq["reasoning_effort"], groq["temperature"]),
                         ("qwen/qwen3.8-27b", 3200, "none", 0.3))
        self.assertEqual((azure["model"], azure["max_completion_tokens"], azure["reasoning_effort"]),
                         ("gpt-5-mini", 14000, "medium"))
        self.assertNotIn("temperature", azure)  # a reasoning model: the default only
        self.assertNotIn("temperature", lite)
        self.assertEqual(str(h.api.requests[1].url), f"https://{AZURE_HOST}/openai/v1/chat/completions")
        self.assertEqual(str(h.api.requests[0].url), "https://api.groq.com/openai/v1/chat/completions")
        for body in h.api.bodies:
            for key in providers.FORBIDDEN_BODY_KEYS:
                self.assertNotIn(key, body)
        # 8,000 tokens a minute on Groq: the estimated input limit plus the output limit fits.
        spec = providers.MODELS[GROQ_QWEN]
        self.assertLessEqual(spec.max_input_tokens * 3 / 2.7 + spec.max_output_tokens, 8000)

    def test_prompt_too_large_is_not_sent(self) -> None:
        h = Harness()
        limit = providers.MODELS[GROQ_QWEN].max_input_tokens
        with self.assertRaises(ProviderUnavailable) as raised:
            h.call(GROQ_QWEN, "x" * (3 * limit + 30))
        self.assertIn("prompt too large", str(raised.exception))
        self.assertEqual((h.api.requests, h.total), ([], 0))
        h.call(GROQ_QWEN, "x" * (3 * limit - 30))  # just under: sent
        self.assertEqual(len(h.api.requests), 1)

    def test_cut_off_answers(self) -> None:
        h = Harness(chat_response("Partial reasoning", finish="length"))
        self.assertTrue(h.call(GROQ_QWEN).data.endswith(providers.TRUNCATED_MARKER))
        # All output tokens went to reasoning: no retry (it would spend them again), model not turned off.
        h = Harness(chat_response("", 5000, 14000, finish="length"))
        with self.assertRaises(ProviderHttpError) as raised:
            h.call(AZURE_GPT5_MINI)
        self.assertIn("no answer within the output limit", str(raised.exception))
        self.assertEqual((len(h.api.requests), h.registry.off), (1, {}))
        self.assertGreater(h.registry.azure_usd, 0.028)  # still counted as spent

    def test_strip_thoughts(self) -> None:
        self.assertEqual(providers.strip_thoughts("<think>a\nb</think>\nFinal"), "Final")
        self.assertEqual(providers.strip_thoughts("<thought>cut off without an answer"), "")
        self.assertEqual(providers.strip_thoughts("No tags"), "No tags")


class CapsAndPacingTest(unittest.TestCase):
    def test_per_run_cap(self) -> None:
        h = Harness(env={**ENV, "MAX_GEMINI_FLASH_CALLS_PER_RUN": "2"})
        h.call(GEMINI_FLASH)
        h.call(GEMINI_FLASH)
        with self.assertRaises(ProviderUnavailable) as raised:
            h.call(GEMINI_FLASH)
        self.assertIn("per-run cap reached (2/2)", str(raised.exception))
        self.assertEqual((len(h.api.requests), h.total), (2, 2))
        h.call(GEMINI_LITE)  # another quota of the same provider is unaffected
        self.assertTrue(h.registry.provider_off(GEMINI_FLASH))
        self.assertFalse(h.registry.provider_off(GEMINI_LITE))

    def test_env_overrides_and_defaults(self) -> None:
        registry = ProviderRegistry(env={**ENV, "MAX_OPENROUTER_CALLS_PER_RUN": "12", "AZURE_MAX_USD_PER_RUN": "0.06"})
        self.assertEqual(registry.per_run["openrouter"], 12)
        self.assertEqual(registry.azure_usd_cap, 0.06)
        defaults = ProviderRegistry(env=ENV)
        self.assertEqual(defaults.per_run, {q.name: q.per_run for q in providers.QUOTAS.values()})
        self.assertEqual(defaults.azure_usd_cap, 0.15)

    def test_per_day_cap_is_shared_through_the_ledger(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "ledger.json"
            day = [datetime(2026, 11, 11, 12, 0, tzinfo=timezone.utc)]
            cap = providers.QUOTAS["gemini-3.6-flash"].per_day
            for run in range(2):  # two runs on one day, 4 allowed per run, 5 per day
                h = Harness(ledger=ProviderLedger(path, now=lambda: day[0]))
                for _ in range(4 if run == 0 else cap - 4):
                    h.call(GEMINI_FLASH)
            with self.assertRaises(ProviderUnavailable) as raised:
                h.call(GEMINI_FLASH)
            self.assertIn(f"per-day cap reached ({cap}/{cap})", str(raised.exception))
            # Gemini's day is the Pacific day: 07:30 UTC the next morning is still the same day there.
            day[0] = datetime(2026, 11, 12, 7, 30, tzinfo=timezone.utc)
            self.assertIn("per-day cap", Harness(ledger=ProviderLedger(path, now=lambda: day[0])).registry.unavailable_reason(GEMINI_FLASH))
            day[0] = datetime(2026, 11, 12, 8, 30, tzinfo=timezone.utc)  # past midnight Pacific
            self.assertIsNone(Harness(ledger=ProviderLedger(path, now=lambda: day[0])).registry.unavailable_reason(GEMINI_FLASH))

    def test_daily_caps_leave_15_requests_of_every_free_limit(self) -> None:
        for quota in providers.QUOTAS.values():
            # The critic's caps are the user's (step 16): 4 per run and 6 per day of 20, so 14 to spare.
            spare = 14 if quota.name == "gemini-3.8-flash" else 15
            if quota.free_per_day is not None:
                self.assertLessEqual(quota.per_day, quota.free_per_day - spare, quota.name)
            self.assertLessEqual(quota.per_run, quota.per_day, quota.name)

    def test_pacing(self) -> None:
        h = Harness()
        h.call(GEMINI_FLASH)
        h.call(GEMINI_FLASH)  # 5 requests a minute: 13 s after the first
        h.call(GEMINI_LITE)   # another quota: no wait
        self.assertEqual(h.sleeps, [13.0])
        h.now += 100
        h.call(GEMINI_FLASH)  # long after: no wait
        self.assertEqual(h.sleeps, [13.0])
        h = Harness()
        h.call(GROQ_QWEN)
        h.call(GROQ_QWEN)  # tokens per minute: one request a minute
        self.assertEqual(h.sleeps, [61.0])
        for name, rpm in (("openrouter", 20), ("gemini-3.6-flash", 5), ("gemini-3.5-flash-lite", 15)):
            self.assertGreaterEqual(providers.QUOTAS[name].min_interval, 60 / rpm)

    def test_ledger_survives_bad_files_and_prunes(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "ledger.json"
            path.write_text("{not json")
            ledger = ProviderLedger(path, now=lambda: datetime(2026, 11, 11, tzinfo=timezone.utc))
            self.assertEqual(ledger.day_count(providers.QUOTAS["openrouter"]), 0)
            ledger.data["days"]["openrouter"] = {"2026-11-01": 9, "2026-11-10": 3}
            ledger.add_call(providers.QUOTAS["openrouter"])
            saved = json.loads(path.read_text())
            self.assertEqual(saved["days"]["openrouter"], {"2026-11-10": 3, "2026-11-11": 1})
        # An unwritable path only loses the per-day count.
        ledger = ProviderLedger("/nonexistent-folder/ledger.json")
        ledger.add_call(providers.QUOTAS["openrouter"])
        self.assertEqual(ledger.day_count(providers.QUOTAS["openrouter"]), 1)


class AzureCostTest(unittest.TestCase):
    def test_price(self) -> None:
        # Azure pricing page, GPT-5-mini Global: $0.25 per 1M input, $2 per 1M output.
        self.assertAlmostEqual(providers.azure_cost(1_000_000, 0), 0.25)
        self.assertAlmostEqual(providers.azure_cost(0, 1_000_000), 2.00)
        self.assertAlmostEqual(providers.azure_cost(8088, 5334), 0.01269, places=5)

    def test_reasoning_tokens_are_counted(self) -> None:
        # completion_tokens includes reasoning on Azure; if an API leaves it out, total - prompt is used.
        h = Harness(chat_response(prompt_tokens=10_000, completion_tokens=400, total_tokens=14_400))
        answer = h.call(AZURE_GPT5_MINI)
        self.assertAlmostEqual(h.registry.azure_usd, 10_000 * 0.25e-6 + 4_400 * 2e-6)
        self.assertAlmostEqual(answer.cost, h.registry.azure_usd)
        self.assertEqual(h.registry.azure_tokens, [10_000, 4_400])

    def test_stops_at_the_run_cap(self) -> None:
        # Each call: 10,000 in + 20,000 out = $0.0425; the cap is $0.15.
        h = Harness(chat_response(prompt_tokens=10_000, completion_tokens=20_000))
        for _ in range(3):
            h.call(AZURE_GPT5_MINI)
        self.assertAlmostEqual(h.registry.azure_usd, 0.1275)
        # A fourth could cost up to its input + 14,000 output tokens: over the cap, so it is not sent.
        with self.assertRaises(ProviderUnavailable) as raised:
            h.call(AZURE_GPT5_MINI)
        self.assertIn("Azure cost cap", str(raised.exception))
        self.assertEqual(len(h.api.requests), 3)
        self.assertLessEqual(h.registry.azure_usd, h.registry.azure_usd_cap)
        self.assertTrue(h.registry.provider_off(AZURE_GPT5_MINI))
        h.call(GEMINI_FLASH)  # only Azure stops

    def test_never_exceeds_the_cap_even_with_expensive_calls(self) -> None:
        h = Harness(chat_response(prompt_tokens=30_000, completion_tokens=14_000), env={**ENV, "AZURE_MAX_USD_PER_RUN": "0.06"})
        h.call(AZURE_GPT5_MINI, "x" * 90_000)  # $0.0355
        with self.assertRaises(ProviderUnavailable):
            h.call(AZURE_GPT5_MINI, "x" * 90_000)
        self.assertLessEqual(h.registry.azure_usd, 0.06)
        zero = Harness(env={**ENV, "AZURE_MAX_USD_PER_RUN": "0"})
        with self.assertRaises(ProviderUnavailable):
            zero.call(AZURE_GPT5_MINI)
        self.assertEqual(zero.api.requests, [])

    def test_summary_shows_the_estimate_and_the_month(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "ledger.json"
            for _ in range(2):  # two runs
                h = Harness(chat_response(prompt_tokens=8_000, completion_tokens=5_000), ledger=ProviderLedger(path))
                h.call(AZURE_GPT5_MINI)
            text = "\n".join(h.registry.summary_lines())
        self.assertIn("**Azure estimated spend**: $0.0120 this run (cap $0.15; 8000 input + 5000 output tokens", text)
        self.assertIn("$0.0240 this month in this ledger", text)
        self.assertIn("- azure-gpt-5-mini: 1/6; 2/12; student credit; ok", text)
        self.assertIn("Azure estimate $0.0120/$0.15", h.registry.summary())


class FailureRuleTest(unittest.TestCase):
    def test_429_waits_retry_after_once_then_succeeds(self) -> None:
        h = Harness(error_response(429, headers={"retry-after": "7"}), chat_response())
        self.assertEqual(h.call(GEMINI_LITE).data, "Probability: 40%")
        self.assertEqual((h.sleeps, len(h.api.requests), h.total, h.registry.off), ([7.0], 2, 2, {}))

    def test_429_twice_turns_the_model_off_for_the_run(self) -> None:
        h = Harness(error_response(429, headers={"retry-after": "600"}))
        with self.assertRaises(ProviderHttpError):
            h.call(GEMINI_FLASH)
        self.assertEqual(h.sleeps, [60.0])  # Retry-After is honoured up to 60 s
        self.assertEqual(len(h.api.requests), 2)
        self.assertEqual(h.registry.off, {GEMINI_FLASH: "HTTP 429 (rate limited) twice"})
        with self.assertRaises(ProviderUnavailable):
            h.call(GEMINI_FLASH)
        self.assertEqual(len(h.api.requests), 2)  # nothing more is sent
        self.assertIsNone(h.registry.unavailable_reason(GEMINI_LITE))  # quotas are per model
        no_header = Harness(error_response(429), chat_response())
        no_header.call(GROQ_QWEN)
        # No Retry-After header: 15 s, then the rest of Groq's one-request-a-minute pacing.
        self.assertEqual(no_header.sleeps, [providers.DEFAULT_RETRY_AFTER, 61.0 - providers.DEFAULT_RETRY_AFTER])

    def test_429_is_never_a_billing_problem(self) -> None:
        message = "You exceeded your current quota, please check your plan and billing details."
        h = Harness(error_response(429, message))
        with self.assertRaises(ProviderHttpError):
            h.call(GEMINI_FLASH)
        self.assertEqual(h.registry.billing_flags, [])
        self.assertIsNone(h.registry.ledger.hold("gemini"))

    def test_401_and_403_turn_the_provider_off(self) -> None:
        for status in (401, 403):
            h = Harness(error_response(status))
            with self.assertRaises(ProviderHttpError):
                h.call(GEMINI_LITE)
            self.assertEqual(len(h.api.requests), 1)  # no retry
            for model in (GEMINI_LITE, GEMINI_FLASH, GEMINI_CRITIC):
                self.assertIn("off for this run", h.registry.unavailable_reason(model))
            self.assertIsNone(h.registry.unavailable_reason(GROQ_QWEN))
            self.assertEqual(h.registry.billing_flags, [])

    def test_404_turns_only_that_model_off(self) -> None:
        h = Harness(error_response(404))
        with self.assertRaises(ProviderHttpError):
            h.call(GEMINI_LITE)
        self.assertEqual(h.registry.off, {GEMINI_LITE: "HTTP 404 (model not found)"})
        self.assertIsNone(h.registry.unavailable_reason(GEMINI_LITE_FALLBACK))

    def test_402_or_billing_message_holds_the_provider(self) -> None:
        cases = [
            (402, "Payment required"),
            (403, "This API requires a billing account. Enable billing to continue."),
            (400, "Free tier is not available. Please add a payment method."),
        ]
        for status, message in cases:
            with self.subTest(status=status), tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "ledger.json"
                h = Harness(error_response(status, message), ledger=ProviderLedger(path))
                with self.assertRaises(ProviderHttpError):
                    h.call(GROQ_QWEN)
                self.assertEqual(len(h.api.requests), 1)
                self.assertEqual(len(h.registry.billing_flags), 1)
                self.assertIn("free tier may have changed", h.registry.billing_flags[0])
                self.assertNotIn(message, h.registry.billing_flags[0])  # our wording, not the provider's
                self.assertIn("BILLING / PAYMENT MESSAGE", "\n".join(h.registry.summary_lines()))
                # The hold outlives the run: the next run doesn't call the provider at all.
                later = Harness(ledger=ProviderLedger(path))
                with self.assertRaises(ProviderUnavailable) as raised:
                    later.call(GROQ_QWEN)
                self.assertIn("billing hold", str(raised.exception))
                self.assertEqual(later.api.requests, [])
                self.assertIn("BILLING HOLD", "\n".join(later.registry.summary_lines()))
                self.assertTrue(ProviderLedger(path).clear_hold("groq"))
                Harness(ledger=ProviderLedger(path)).call(GROQ_QWEN)

    def test_server_errors_get_one_retry_then_the_model_is_off(self) -> None:
        h = Harness(error_response(503), chat_response())
        h.call(GEMINI_LITE)
        self.assertEqual((h.sleeps[0], len(h.api.requests), h.registry.off), (providers.TRANSIENT_RETRY_WAIT, 2, {}))
        h = Harness(error_response(500))
        with self.assertRaises(ProviderHttpError):
            h.call(GEMINI_CRITIC)
        self.assertEqual(len(h.api.requests), 2)
        self.assertEqual(h.registry.off, {GEMINI_CRITIC: "HTTP 500 (server error) twice in a row"})

    def test_network_error_and_bad_json(self) -> None:
        def broken(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("no route")

        h = Harness()
        h.registry.transport = httpx.MockTransport(broken)
        with self.assertRaises(ProviderHttpError) as raised:
            h.call(GROQ_QWEN)
        self.assertIn("no response (ConnectError)", str(raised.exception))
        h = Harness(httpx.Response(200, text="<html>"))
        with self.assertRaises(ProviderHttpError):
            h.call(GROQ_QWEN)

    def test_openrouter_failures(self) -> None:
        class LitellmError(Exception):
            def __init__(self, status_code: int, message: str = "") -> None:
                super().__init__(message)
                self.status_code = status_code

        h = Harness()
        h.litellm.side_effect = [LitellmError(429, "rate-limited upstream"), "answer"]
        self.assertEqual(h.call(OPENROUTER_ULTRA), "answer")
        self.assertEqual(h.sleeps, [providers.DEFAULT_RETRY_AFTER])
        # 403 ("only available on agentic harnesses" / region): only that model is off.
        h = Harness()
        h.litellm.side_effect = LitellmError(403)
        with self.assertRaises(LitellmError):
            h.call(OPENROUTER_ULTRA)
        self.assertEqual(list(h.registry.off), [OPENROUTER_ULTRA])
        self.assertIsNone(h.registry.unavailable_reason(f"openrouter/{main.ENSEMBLE_MODELS[1]}"))
        # 402 "insufficient credits": the free key must never need credits.
        h = Harness()
        h.litellm.side_effect = LitellmError(402, "Insufficient credits")
        with self.assertRaises(LitellmError):
            h.call(OPENROUTER_ULTRA)
        self.assertEqual(len(h.registry.billing_flags), 1)
        self.assertIn("billing hold", h.registry.unavailable_reason(f"openrouter/{main.ENSEMBLE_MODELS[1]}"))
        # An empty answer (forecasting-tools raises AssertionError / RuntimeError): one retry, then off.
        h = Harness()
        h.litellm.side_effect = AssertionError("Answer is not a string")
        with self.assertRaises(AssertionError):
            h.call(OPENROUTER_ULTRA)
        self.assertEqual(h.litellm.await_count, 2)
        self.assertEqual(h.registry.off, {OPENROUTER_ULTRA: "AssertionError twice in a row"})

    def test_billing_words(self) -> None:
        self.assertTrue(providers.is_billing_error(402, ""))
        self.assertTrue(providers.is_billing_error(403, "Your subscription has been disabled"))
        self.assertFalse(providers.is_billing_error(403, "Model not available in your region"))
        self.assertFalse(providers.is_billing_error(429, "check your plan and billing details"))
        self.assertFalse(providers.is_billing_error(500, "billing service unavailable"))
        self.assertFalse(providers.is_billing_error(None, "billing"))


class OpenRouterFreeListTest(unittest.TestCase):
    def listing(self, **prices: dict) -> dict:
        return {"data": [{"id": model, "pricing": pricing} for model, pricing in prices.items()]}

    def test_models_no_longer_free_are_found(self) -> None:
        a, b, c = providers.OPENROUTER_FREE_MODELS
        free = {"prompt": "0", "completion": "0", "request": "0"}
        self.assertEqual(providers.openrouter_models_not_free(self.listing(**{a: free, b: free, c: free})), {})
        problems = providers.openrouter_models_not_free(
            self.listing(**{a: free, b: {"prompt": "0.0000002", "completion": "0"}})
        )
        self.assertEqual(problems, {b: "no longer priced at 0", c: "no longer listed"})
        for unreadable in (None, {}, {"data": "x"}, []):
            self.assertEqual(providers.openrouter_models_not_free(unreadable), {})

    def test_main_turns_them_off_before_any_call(self) -> None:
        a, b, c = providers.OPENROUTER_FREE_MODELS
        free = {"prompt": "0", "completion": "0"}
        registry = ProviderRegistry(env=ENV)
        response = mock.Mock(status_code=200, json=lambda: self.listing(**{a: free, c: free}))
        with mock.patch("httpx.get", return_value=response) as get:
            main.drop_openrouter_models_no_longer_free(registry)
        self.assertEqual(get.call_args.args[0], "https://openrouter.ai/api/v1/models")
        self.assertEqual(registry.off, {f"openrouter/{b}": "no longer listed"})
        with mock.patch("httpx.get", side_effect=httpx.ConnectError("down")):
            main.drop_openrouter_models_no_longer_free(registry)  # unreadable: the run goes on


if __name__ == "__main__":
    unittest.main()
