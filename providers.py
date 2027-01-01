"""
Provider registry and guards for every LLM call (v5.0; Gemma 4 31B was removed
in step 16; v5.1 adds the critic model).

Every GeneralLlm call goes through ProviderRegistry.call (installed by
RunGuards), which:
- resolves the model against an exact allowlist (MODELS); anything else raises
  ModelNotAllowed before a request exists;
- refuses the call (ProviderUnavailable, an ordinary Exception: the caller
  drops that model or falls back) when the provider has no key, was turned off
  earlier in the run, is on a billing hold, has used its per-run or per-day
  cap, would exceed its tokens-per-request limit, or (Azure) would take the
  run's estimated spend past the cap;
- paces requests per quota (requests per minute, or one per minute where the
  free limit is tokens per minute);
- sends OpenRouter calls through litellm as before and every other provider as
  one plain OpenAI-compatible chat request to a fixed URL, with no tools and a
  fixed maximum number of output tokens;
- on failure: 429 -> one wait (Retry-After, at most 60 s) and one retry, then
  that model is off for the run; 401/403 -> provider off for the run (403 on
  OpenRouter: only that model); 404/410 -> model off; 402 or a billing message
  -> provider off, flagged in the job summary and held in the ledger until the
  hold is cleared; 5xx, timeouts and empty answers -> one retry.

check_http_request is the second layer, called for every httpx request of the
process: a request to an LLM host must be a chat request for an allowlisted
model without tools; hosts of paid LLM APIs we never use are refused outright.

Per-day counts live in a small JSON ledger (ProviderLedger) so several runs on
one day share the daily caps; without a ledger file the per-run caps are the
only limit, and they are sized so the Cup run plus one Test Bot run stay under
every free limit.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable, Mapping
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

import httpx

logger = logging.getLogger(__name__)


class ModelNotAllowed(BaseException):
    """A model outside the allowlist. BaseException: nothing retries or swallows it."""


class ProviderRequestRefused(BaseException):
    """An HTTP request to an LLM host that isn't an allowed chat request. Only a bug can cause it."""


class ProviderUnavailable(Exception):
    """The provider or model can't be called now (off, capped, no key, too large). No request was sent."""


class ProviderHttpError(Exception):
    """A provider answered with an error (or not at all). `label` is our own wording, never the response text."""

    def __init__(
        self, provider: str, status: int | None, label: str,
        retry_after: float | None = None, billing: bool = False, retry: bool = True,
    ) -> None:
        super().__init__(f"{provider}: {label}")
        self.retry = retry  # False: the same request would fail the same way
        self.provider = provider
        self.status = status
        self.label = label
        self.retry_after = retry_after
        self.billing = billing


@dataclass(frozen=True)
class Provider:
    name: str
    host: str | None  # None: taken from AZURE_OPENAI_ENDPOINT
    path: str
    key_env: str
    litellm: bool = False  # OpenRouter keeps forecasting-tools' litellm transport


@dataclass(frozen=True)
class Quota:
    """One rate-limit bucket: a provider's key (OpenRouter) or one model (everything else)."""

    name: str
    provider: str
    free_per_day: int | None  # the provider's free limit in requests per day; None: no request limit
    per_day: int  # our cap per day across runs (ledger), at least 15 under the free limit
    per_run: int  # default per-run cap (the Cup run's value); `env` overrides it
    env: str
    min_interval: float  # seconds between two requests
    day_zone: str = "UTC"  # the day the free limit resets in


@dataclass(frozen=True)
class ModelSpec:
    name: str  # as given to GeneralLlm
    quota: str
    api_model: str  # as sent in the request body
    max_input_tokens: int  # estimated (characters / 3), per request
    max_output_tokens: int
    token_param: str = "max_completion_tokens"
    body: Mapping[str, Any] = field(default_factory=dict)
    send_temperature: bool = False
    timeout: float = 240.0
    retry_wait: float | None = None  # seconds before the one retry after a 5xx / timeout; None: TRANSIENT_RETRY_WAIT


PROVIDERS: dict[str, Provider] = {
    p.name: p
    for p in (
        Provider("openrouter", "openrouter.ai", "/api/v1/chat/completions", "OPENROUTER_API_KEY", litellm=True),
        Provider("gemini", "generativelanguage.googleapis.com", "/v1beta/openai/chat/completions", "GEMINI_API_KEY"),
        Provider("groq", "api.groq.com", "/openai/v1/chat/completions", "GROQ_API_KEY"),
        Provider("azure", None, "/openai/v1/chat/completions", "AZURE_OPENAI_API_KEY"),
    )
}
AZURE_ENDPOINT_ENV = "AZURE_OPENAI_ENDPOINT"
AZURE_HOST_SUFFIXES = (".services.ai.azure.com", ".openai.azure.com", ".cognitiveservices.azure.com")
AZURE_BASE_PATH = "/openai/v1"

# Free limits as shown in each provider's console on 2026-11-11 (step 15).
# Gemini's requests-per-day reset at midnight Pacific.
QUOTAS: dict[str, Quota] = {
    q.name: q
    for q in (
        # 50 requests/day and 20/min across all :free models of the key.
        Quota("openrouter", "openrouter", 50, 35, 30, "MAX_OPENROUTER_CALLS_PER_RUN", 3.1),
        # 5 RPM, 250K TPM, 20 RPD.
        Quota("gemini-3.6-flash", "gemini", 20, 5, 4, "MAX_GEMINI_FLASH_CALLS_PER_RUN", 13.0, "America/Los_Angeles"),
        # 15 RPM, 250K TPM, 500 RPD each.
        Quota("gemini-3.5-flash-lite", "gemini", 500, 80, 45, "MAX_GEMINI_LITE_CALLS_PER_RUN", 4.5, "America/Los_Angeles"),
        Quota("gemini-3.1-flash-lite", "gemini", 500, 40, 20, "MAX_GEMINI_LITE_FALLBACK_CALLS_PER_RUN", 4.5, "America/Los_Angeles"),
        # The critic (v5.1): 20 RPD. 4 per run and 6 per day are the user's caps (step 16), so this
        # quota keeps 14 requests a day of headroom, not the 15 of the others. Paced like 3.6 Flash.
        Quota("gemini-3.8-flash", "gemini", 20, 6, 4, "MAX_GEMINI_CRITIC_CALLS_PER_RUN", 13.0, "America/Los_Angeles"),
        # 30 RPM, 1,000 RPD, 8,000 tokens/min, 200K tokens/day: one request a minute.
        Quota("groq-qwen3.8-27b", "groq", 1000, 12, 6, "MAX_GROQ_CALLS_PER_RUN", 61.0),
        # No free limit: paid from the student credit, capped in dollars per run (AZURE_MAX_USD_PER_RUN).
        Quota("azure-gpt-5-mini", "azure", None, 12, 6, "MAX_AZURE_CALLS_PER_RUN", 1.0),
    )
}

OPENROUTER_FREE_MODELS = (
    "nvidia/nemotron-3-ultra-550b-a55b:free",
    "nvidia/nemotron-3.5-super-vl:free",
)
GEMINI_FLASH = "gemini/gemini-3.6-flash"
GEMINI_LITE = "gemini/gemini-3.5-flash-lite"
GEMINI_LITE_FALLBACK = "gemini/gemini-3.1-flash-lite"
GEMINI_CRITIC = "gemini/gemini-3.8-flash"
GROQ_QWEN = "groq/qwen/qwen3.8-27b"
AZURE_GPT5_MINI = "azure/gpt-5-mini"

MODELS: dict[str, ModelSpec] = {
    m.name: m
    for m in (
        *(
            ModelSpec(f"openrouter/{name}", "openrouter", name, 60_000, 0, token_param="")
            for name in OPENROUTER_FREE_MODELS
        ),
        # Gemini 3: thinking tokens count toward the output limit; temperature stays at Google's default.
        ModelSpec(GEMINI_FLASH, "gemini-3.6-flash", "gemini-3.6-flash", 60_000, 16_000, token_param="max_tokens"),
        ModelSpec(GEMINI_LITE, "gemini-3.5-flash-lite", "gemini-3.5-flash-lite", 60_000, 6_000, token_param="max_tokens", timeout=120),
        ModelSpec(GEMINI_LITE_FALLBACK, "gemini-3.1-flash-lite", "gemini-3.1-flash-lite", 60_000, 6_000, token_param="max_tokens", timeout=120),
        # The critic: the research brief plus every draft in, verdicts and its own forecast out. One call per
        # question out of 6 a day, so its one retry waits longer; a 120 s timeout, so a model that does not
        # answer costs a run about 4 minutes before the fallback critic takes over (2026-11-12: HTTP 503 four
        # times, then no response for 240 s).
        ModelSpec(GEMINI_CRITIC, "gemini-3.8-flash", "gemini-3.8-flash", 60_000, 16_000, token_param="max_tokens",
                  timeout=120, retry_wait=20.0),
        # 8,000 tokens/min counts prompt + max_completion_tokens of the request: an estimated 4,300
        # input tokens (12,900 characters; at most ~4,700 real tokens for number-heavy text) + 3,200.
        # Reasoning off and a short-answer note in the prompt, so the answer fits (on 2026-11-11 a
        # 3,000-token answer was cut off without the note, and 4,000 was refused with HTTP 429).
        ModelSpec(GROQ_QWEN, "groq-qwen3.8-27b", "qwen/qwen3.8-27b", 4_300, 3_200,
                  body={"reasoning_effort": "none"}, send_temperature=True, timeout=120),
        # Deployment "gpt-5-mini" (Global Standard). A reasoning model: no temperature; reasoning tokens
        # are billed as output and count toward the limit. Effort "high" spent all 12,000 tokens on
        # reasoning twice on a numeric question (2026-11-11, no answer), hence "medium".
        ModelSpec(AZURE_GPT5_MINI, "azure-gpt-5-mini", "gpt-5-mini", 40_000, 14_000,
                  body={"reasoning_effort": "medium"}, timeout=420),
    )
}

# Azure pricing page (azure.microsoft.com/pricing/details/azure-openai, read
# 2026-11-11): "GPT-5-mini Global | Input: $0.25 Cached Input: $0.03 Output: $2"
# per 1M tokens. Cached input is charged here at the full input price.
AZURE_USD_PER_M_INPUT = 0.25
AZURE_USD_PER_M_OUTPUT = 2.00
DEFAULT_AZURE_USD_PER_RUN = 0.15

# Request-body keys that would turn a chat request into something else (tools,
# web search / grounding plugins); never sent, refused if present.
FORBIDDEN_BODY_KEYS = (
    "tools", "tool_choice", "functions", "function_call", "plugins", "web_search_options",
    "google_search", "tool_config", "search_parameters",
)
# Paid LLM APIs this bot never calls, whatever library or env var points at them.
FORBIDDEN_LLM_HOSTS = (
    "api.openai.com", "api.anthropic.com", "api.perplexity.ai", "api.x.ai", "api.mistral.ai",
    "api.cohere.com", "api.together.xyz", "api.deepseek.com", "api.cerebras.ai",
    "aiplatform.googleapis.com", "bedrock-runtime.amazonaws.com", "llm-proxy.metaculus.com",
)

# Appended to an answer the provider cut off at the output limit (the caller then
# doesn't spend parser calls looking for a final answer that isn't there).
TRUNCATED_MARKER = "[answer cut off at the output limit]"

MAX_RETRY_AFTER = 60.0
DEFAULT_RETRY_AFTER = 15.0
TRANSIENT_RETRY_WAIT = 3.0
_BILLING_WORDS = re.compile(
    r"billing|payment required|payment method|purchase|insufficient (credit|balance|funds)|"
    r"credit balance|upgrade your plan|pay-as-you-go|paid plan|subscription (is|has been) (disabled|suspended)",
    re.I,
)
_THOUGHT_BLOCK = re.compile(r"<(think|thought|thinking)>.*?</\1>", re.S | re.I)
_ERROR_LABELS = {
    400: "bad request", 401: "key rejected", 402: "payment required", 403: "forbidden",
    404: "model not found", 408: "timeout", 410: "model gone", 413: "request too large",
    422: "request rejected", 429: "rate limited",
}


def estimate_tokens(prompt: Any) -> int:
    """A deliberately high estimate (3 characters per token) for the per-request limits."""
    return len(str(prompt)) // 3 + 1


def strip_thoughts(text: str) -> str:
    """Remove <think>/<thought> blocks some models put in the answer (Gemma, Qwen)."""
    text = _THOUGHT_BLOCK.sub("", text)
    # An unclosed block (output cut off while thinking) has no answer after it.
    return re.sub(r"<(think|thought|thinking)>.*\Z", "", text, flags=re.S | re.I).strip()


def error_label(status: int | None) -> str:
    if status is None:
        return "no response"
    return f"HTTP {status} ({_ERROR_LABELS.get(status, 'server error' if status >= 500 else 'error')})"


def is_billing_error(status: int | None, text: str) -> bool:
    """
    402, or another 4xx whose message talks about billing or payment. 429 is
    never billing: free-tier rate-limit messages routinely say "check your
    plan and billing details".
    """
    if status == 402:
        return True
    return status is not None and 400 <= status < 500 and status != 429 and bool(_BILLING_WORDS.search(text))


def parse_retry_after(headers: Mapping[str, str]) -> float | None:
    value = headers.get("retry-after")
    try:
        return max(0.0, float(value)) if value is not None else None
    except ValueError:
        return None


def azure_cost(prompt_tokens: int, output_tokens: int) -> float:
    return prompt_tokens * AZURE_USD_PER_M_INPUT / 1e6 + output_tokens * AZURE_USD_PER_M_OUTPUT / 1e6


def provider_of(model: str) -> str:
    """The provider of an allowlisted model name ("" if it isn't one)."""
    spec = MODELS.get(model)
    return QUOTAS[spec.quota].provider if spec else ""


class ProviderLedger:
    """
    Per-day request counts, per-month dollar estimates and billing holds, in a
    JSON file so runs on the same day share the daily caps. With no path it
    only lives in memory. A missing or unreadable file starts empty; a failed
    write is logged and ignored (the per-run caps still hold).
    """

    def __init__(
        self,
        path: str | os.PathLike[str] | None = None,
        now: Callable[[], datetime] | None = None,
        track_day_usd: bool = False,
        track_minibench: bool = False,
    ) -> None:
        self.path = Path(path) if path else None
        self._now = now or (lambda: datetime.now(timezone.utc))
        self.data: dict[str, Any] = {"days": {}, "usd": {}, "holds": {}}
        # Step 26, MiniBench only: dollars per UTC day as well (its $0.50 a day for Azure).
        # The Cup's ledger never gets this key, so its file is as before.
        self.track_day_usd = track_day_usd
        if track_day_usd:
            self.data["usd_days"] = {}
        # Step 29, MiniBench only: tokens per quota day (Groq's share is in tokens) and the posts
        # whose forecast this ledger has counted (post id -> time), so a forecast it does not know
        # (a lost or older ledger) is counted the stateless way and the others by their actual calls.
        self.track_minibench = track_minibench
        if track_minibench:
            self.data["token_days"] = {}
            self.data["forecasts"] = {}
        # True when a ledger file was read (False: none yet, or unreadable); has_forecast_record: that
        # file already records forecasts (a MiniBench ledger written from step 29 on).
        self.loaded = False
        self.has_forecast_record = False
        if self.path is not None and self.path.exists():
            try:
                loaded = json.loads(self.path.read_text(encoding="utf-8"))
                for key in self.data:
                    if isinstance(loaded.get(key), dict):
                        self.data[key] = loaded[key]
                self.loaded = isinstance(loaded, dict)
                self.has_forecast_record = self.loaded and isinstance(loaded.get("forecasts"), dict)
            except (OSError, ValueError, AttributeError) as e:
                logger.warning(f"Provider ledger unreadable ({e.__class__.__name__}); starting empty")

    def _day(self, zone: str) -> str:
        return self._now().astimezone(ZoneInfo(zone)).strftime("%Y-%m-%d")

    def _month(self) -> str:
        return self._now().strftime("%Y-%m")

    def day_count(self, quota: Quota) -> int:
        return int(self.data["days"].get(quota.name, {}).get(self._day(quota.day_zone), 0))

    def add_call(self, quota: Quota) -> None:
        days = self.data["days"].setdefault(quota.name, {})
        day = self._day(quota.day_zone)
        days[day] = int(days.get(day, 0)) + 1
        self.save()

    def named_day_count(self, name: str) -> int:
        """Requests counted today (UTC) under a name that is not a model quota (step 37: "alphavantage")."""
        return int(self.data["days"].get(name, {}).get(self._day("UTC"), 0))

    def add_named_call(self, name: str) -> None:
        days = self.data["days"].setdefault(name, {})
        days[self._day("UTC")] = self.named_day_count(name) + 1
        self.save()

    def month_usd(self, name: str) -> float:
        return float(self.data["usd"].get(name, {}).get(self._month(), 0.0))

    def add_usd(self, name: str, amount: float) -> None:
        months = self.data["usd"].setdefault(name, {})
        months[self._month()] = round(float(months.get(self._month(), 0.0)) + amount, 6)
        if self.track_day_usd:
            days = self.data["usd_days"].setdefault(name, {})
            day = self._day("UTC")
            days[day] = round(float(days.get(day, 0.0)) + amount, 6)
        self.save()

    def add_month_usd(self, name: str, amount: float) -> None:
        """Dollars of this month that belong to no day (step 36: what a lost ledger may have held)."""
        months = self.data["usd"].setdefault(name, {})
        months[self._month()] = round(float(months.get(self._month(), 0.0)) + amount, 6)
        self.save()

    def day_usd(self, name: str) -> float:
        """Dollars recorded today (UTC); 0 unless the ledger tracks days (MiniBench)."""
        return float(self.data.get("usd_days", {}).get(name, {}).get(self._day("UTC"), 0.0))

    def day_tokens(self, quota: Quota) -> int:
        """Tokens recorded in the quota's day; 0 unless the ledger tracks them (MiniBench)."""
        return int(self.data.get("token_days", {}).get(quota.name, {}).get(self._day(quota.day_zone), 0))

    def add_tokens(self, quota: Quota, tokens: int) -> None:
        if not self.track_minibench or not tokens:
            return
        days = self.data["token_days"].setdefault(quota.name, {})
        day = self._day(quota.day_zone)
        days[day] = max(0, int(days.get(day, 0)) + int(tokens))
        self.save()

    def known_forecasts(self) -> dict[int, datetime]:
        """The MiniBench forecasts whose calls this ledger counted (post id -> when)."""
        out = {}
        for key, when in (self.data.get("forecasts") or {}).items():
            try:
                out[int(key)] = datetime.fromisoformat(str(when))
            except ValueError:
                continue
        return out

    def add_forecast(self, post_id: int, when: datetime) -> None:
        if not self.track_minibench:
            return
        self.data["forecasts"][str(int(post_id))] = when.astimezone(timezone.utc).isoformat()
        self.save()

    def hold(self, provider: str) -> str | None:
        return self.data["holds"].get(provider)

    def set_hold(self, provider: str, reason: str) -> None:
        self.data["holds"][provider] = f"{self._now().strftime('%Y-%m-%d')}: {reason}"
        self.save()

    def clear_hold(self, provider: str) -> bool:
        cleared = self.data["holds"].pop(provider, None) is not None
        self.save()
        return cleared

    def save(self) -> None:
        if self.path is None:
            return
        keep_from = (self._now() - timedelta(days=3)).strftime("%Y-%m-%d")
        for days in [*self.data["days"].values(), *self.data.get("usd_days", {}).values(),
                     *self.data.get("token_days", {}).values()]:
            for day in [d for d in days if d < keep_from]:
                del days[day]
        if "forecasts" in self.data:
            # Kept 40 days: the month's searches are reconciled against them too.
            forecasts_from = (self._now() - timedelta(days=40)).isoformat()
            self.data["forecasts"] = {k: v for k, v in self.data["forecasts"].items() if str(v) >= forecasts_from}
        try:
            tmp = self.path.with_suffix(self.path.suffix + ".tmp")
            tmp.write_text(json.dumps(self.data, indent=1, sort_keys=True), encoding="utf-8")
            tmp.replace(self.path)
        except OSError as e:
            logger.warning(f"Provider ledger not saved ({e.__class__.__name__})")


class ProviderRegistry:
    """One per run. See the module docstring."""

    def __init__(
        self,
        ledger: ProviderLedger | None = None,
        env: Mapping[str, str] | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        clock: Callable[[], float] = time.monotonic,
        day_caps: Mapping[str, int] | None = None,
        day_floors: Mapping[str, int] | None = None,
        azure_usd_day_cap: float | None = None,
        azure_usd_day_floor: float = 0.0,
        azure_usd_month_cap: float | None = None,
        azure_usd_month_floor: float = 0.0,
        day_token_caps: Mapping[str, int] | None = None,
        day_token_floors: Mapping[str, int] | None = None,
    ) -> None:
        self._env = os.environ if env is None else env
        # Step 26, MiniBench only (None/empty everywhere else, so the Cup's caps are QUOTAS' per_day):
        # its share of each quota per provider day, a floor for what MiniBench already used that day
        # counted from its forecasts on Metaculus (stateless; the ledger may be lost), and its Azure
        # dollars per UTC day.
        self.day_caps: dict[str, int] = dict(day_caps or {})
        self.day_floors: dict[str, int] = dict(day_floors or {})
        self.azure_usd_day_cap = azure_usd_day_cap
        self.azure_usd_day_floor = azure_usd_day_floor
        # Step 36, MiniBench only: a hard stop per calendar month (UTC), and a floor for what this month used.
        self.azure_usd_month_cap = azure_usd_month_cap
        self.azure_usd_month_floor = azure_usd_month_floor
        # Worst case of the Azure calls in flight (several drafts of one question run at once), so that
        # together they can't pass a cap that each of them alone would still fit under.
        self.azure_usd_in_flight = 0.0
        # Step 29, MiniBench only (empty for the Cup): a share in tokens per quota day (Groq's free
        # limit that binds is 200,000 tokens a day), and a floor for what was used before this run.
        # A call is sent only if its worst case (estimated prompt + maximum output) fits; afterwards
        # the provider's reported usage replaces the worst case.
        self.day_token_caps: dict[str, int] = dict(day_token_caps or {})
        self.day_token_floors: dict[str, int] = dict(day_token_floors or {})
        self.run_tokens: dict[str, int] = {}
        self.ledger = ledger or ProviderLedger()
        self.transport = transport
        self._sleep = sleep
        self._clock = clock
        self.per_run: dict[str, int] = {
            q.name: int(self._env.get(q.env) or q.per_run) for q in QUOTAS.values()
        }
        self.azure_usd_cap = float(self._env.get("AZURE_MAX_USD_PER_RUN") or DEFAULT_AZURE_USD_PER_RUN)
        self.calls: dict[str, int] = {q: 0 for q in QUOTAS}
        self.model_calls: dict[str, int] = {}
        # Provider name or model name -> why it is off for the rest of the run.
        self.off: dict[str, str] = {}
        self.billing_flags: list[str] = []
        self.azure_usd = 0.0
        self.azure_tokens = [0, 0]  # input, output (reasoning included)
        self._next_ok: dict[str, float] = {}

    # ---- configuration ----

    def _key(self, provider: Provider) -> str:
        return (self._env.get(provider.key_env) or "").strip()

    def azure_base_url(self) -> str | None:
        """The validated Azure endpoint (https://<resource>.<azure suffix>/openai/v1), or None."""
        parts = urlsplit((self._env.get(AZURE_ENDPOINT_ENV) or "").strip())
        host = parts.hostname or ""
        if parts.scheme != "https" or not host.endswith(AZURE_HOST_SUFFIXES):
            return None
        if parts.path.rstrip("/") != AZURE_BASE_PATH or parts.query or parts.username:
            return None
        return f"https://{host}{AZURE_BASE_PATH}"

    def host(self, provider: Provider) -> str | None:
        if provider.host is not None:
            return provider.host
        base = self.azure_base_url()
        return urlsplit(base).hostname if base else None

    def configured(self, provider_name: str) -> bool:
        provider = PROVIDERS[provider_name]
        if provider.litellm:
            # OpenRouter: check_environment requires its key; a rejected key (401) fails the run as before.
            return True
        return bool(self._key(provider)) and self.host(provider) is not None

    def spec(self, model: str, litellm_kwargs: Mapping[str, Any] | None = None) -> ModelSpec:
        spec = MODELS.get(model)
        if spec is None:
            raise ModelNotAllowed(f"Refusing LLM call: '{model}' is not in the model allowlist")
        fallbacks = ((litellm_kwargs or {}).get("extra_body") or {}).get("models") or []
        for name in fallbacks:
            if QUOTAS[spec.quota].provider != "openrouter" or f"openrouter/{name}" not in MODELS:
                raise ModelNotAllowed(f"Refusing LLM call: fallback '{name}' is not in the model allowlist")
        return spec

    # ---- availability ----

    def unavailable_reason(self, model: str, input_tokens: int = 0) -> str | None:
        """Why this model can't be called now, or None. Sends nothing."""
        spec = self.spec(model)
        quota = QUOTAS[spec.quota]
        if not self.configured(quota.provider):
            return f"{quota.provider} not configured"
        hold = self.ledger.hold(quota.provider)
        if hold:
            return f"{quota.provider} is on a billing hold ({hold})"
        for key in (quota.provider, model):
            if key in self.off:
                return f"off for this run: {self.off[key]}"
        if self.calls[quota.name] >= self.per_run[quota.name]:
            return f"per-run cap reached ({self.calls[quota.name]}/{self.per_run[quota.name]})"
        if self.day_used(quota) >= self.day_cap(quota):
            return f"per-day cap reached ({self.day_used(quota)}/{self.day_cap(quota)})"
        if quota.name in self.day_token_caps:
            need = (input_tokens or spec.max_input_tokens) + spec.max_output_tokens
            used, cap = self.day_tokens_used(quota), self.day_token_caps[quota.name]
            if used + need > cap:
                return f"per-day token share reached ({used} + up to {need} > {cap})"
        if input_tokens > spec.max_input_tokens:
            return f"prompt too large (~{input_tokens} tokens, limit {spec.max_input_tokens})"
        if quota.provider == "azure":
            worst = azure_cost(max(input_tokens, 1), spec.max_output_tokens) + self.azure_usd_in_flight
            if self.azure_usd >= self.azure_usd_cap or self.azure_usd + worst > self.azure_usd_cap:
                return (
                    f"Azure cost cap: ${self.azure_usd:.4f} estimated this run, cap "
                    f"${self.azure_usd_cap:.2f} (next call could cost ${worst:.4f})"
                )
            if self.azure_usd_day_cap is not None:
                today = self.azure_day_usd()
                if today >= self.azure_usd_day_cap or today + worst > self.azure_usd_day_cap:
                    return (
                        f"Azure day cap: ${today:.4f} today, cap ${self.azure_usd_day_cap:.2f} "
                        f"(next call could cost ${worst:.4f})"
                    )
            if self.azure_usd_month_cap is not None:
                month = self.azure_month_usd()
                if month >= self.azure_usd_month_cap or month + worst > self.azure_usd_month_cap:
                    return (
                        f"Azure month cap: ${month:.4f} this month, cap ${self.azure_usd_month_cap:.2f} "
                        f"(next call could cost ${worst:.4f})"
                    )
        return None

    def day_cap(self, quota: Quota) -> int:
        return self.day_caps.get(quota.name, quota.per_day)

    def day_used(self, quota: Quota) -> int:
        # The floor was counted before this run started; this run's own calls come on top of it.
        floor = self.day_floors.get(quota.name)
        ledger = self.ledger.day_count(quota)
        return ledger if floor is None else max(ledger, floor + self.calls[quota.name])

    def day_tokens_used(self, quota: Quota) -> int:
        floor = self.day_token_floors.get(quota.name)
        ledger = self.ledger.day_tokens(quota)
        run = self.run_tokens.get(quota.name, 0)
        return max(ledger, run) if floor is None else max(ledger, floor + run)

    def _add_tokens(self, quota: Quota, tokens: int) -> None:
        self.run_tokens[quota.name] = max(0, self.run_tokens.get(quota.name, 0) + tokens)
        self.ledger.add_tokens(quota, tokens)

    def azure_day_usd(self) -> float:
        return max(self.ledger.day_usd("azure"), self.azure_usd_day_floor + self.azure_usd)

    def azure_month_usd(self) -> float:
        return max(self.ledger.month_usd("azure"), self.azure_usd_month_floor + self.azure_usd)

    def provider_off(self, model: str) -> bool:
        """True when the model can't be used at all in this run (not just for one oversized prompt)."""
        reason = self.unavailable_reason(model)
        return reason is not None

    # ---- the call ----

    async def call(
        self,
        llm: Any,
        prompt: Any,
        litellm_call: Callable[[Any, Any], Awaitable[Any]],
        charge_total: Callable[[], None],
    ) -> Any:
        spec = self.spec(llm.model, getattr(llm, "litellm_kwargs", None))
        quota = QUOTAS[spec.quota]
        provider = PROVIDERS[quota.provider]
        tokens = estimate_tokens(prompt)
        for attempt in (1, 2):
            reason = self.unavailable_reason(llm.model, tokens)
            if reason is not None:
                raise ProviderUnavailable(f"{llm.model}: {reason}")
            if await self._pace(quota):
                # Step 36: other calls of this quota were sent while this one waited; the caps are read again.
                reason = self.unavailable_reason(llm.model, tokens)
                if reason is not None:
                    raise ProviderUnavailable(f"{llm.model}: {reason}")
            charge_total()  # the run's total LLM cap; raises LlmCallBudgetExceeded
            in_flight = azure_cost(tokens, spec.max_output_tokens) if quota.provider == "azure" else 0.0
            self.azure_usd_in_flight += in_flight
            self.calls[quota.name] += 1
            self.model_calls[llm.model] = self.model_calls.get(llm.model, 0) + 1
            self.ledger.add_call(quota)
            # A token share counts the worst case first; a failed request keeps it (it may have counted).
            reserved = tokens + spec.max_output_tokens if quota.name in self.day_token_caps else 0
            if reserved:
                self._add_tokens(quota, reserved)
            started = self._clock()
            try:
                if provider.litellm:
                    response = await litellm_call(llm, prompt)
                else:
                    response = await self._direct_call(spec, provider, llm, prompt, tokens)
                    used = getattr(response, "total_tokens_used", None)
                    if reserved and isinstance(used, int) and used > 0:
                        self._add_tokens(quota, used - reserved)
            except Exception as e:
                logger.info(f"{llm.model}: failed after {self._clock() - started:.1f} s ({self._describe(e)})")
                wait = self._after_failure(spec, quota, e, attempt)
                if wait is None:
                    raise
                logger.warning(f"{llm.model}: {self._describe(e)}; one retry in {wait:.0f} s")
                self.azure_usd_in_flight -= in_flight
                in_flight = 0.0
                await self._sleep(wait)
                continue
            finally:
                self.azure_usd_in_flight -= in_flight
            logger.info(f"{llm.model}: answered in {self._clock() - started:.1f} s")
            return response
        raise AssertionError("unreachable")

    async def _pace(self, quota: Quota) -> bool:
        """Wait for the quota's next slot; True if it had to wait."""
        now = self._clock()
        start = max(now, self._next_ok.get(quota.name, 0.0))
        self._next_ok[quota.name] = start + quota.min_interval
        if start > now:
            await self._sleep(start - now)
        return start > now

    @staticmethod
    def _describe(error: Exception) -> str:
        if isinstance(error, ProviderHttpError):
            return error.label
        status = getattr(error, "status_code", None)
        return error_label(status) if isinstance(status, int) else error.__class__.__name__

    def _after_failure(self, spec: ModelSpec, quota: Quota, error: Exception, attempt: int) -> float | None:
        """Record what the failure turns off; return seconds to wait before the one retry, or None."""
        if isinstance(error, ProviderHttpError):
            status, billing, retry_after = error.status, error.billing, error.retry_after
            transient = error.retry and (status is None or status in (200, 408) or status >= 500)
        else:  # litellm (OpenRouter) or anything unexpected
            status = getattr(error, "status_code", None)
            status = status if isinstance(status, int) else None
            billing = is_billing_error(status, str(error))
            retry_after = None
            transient = (
                status in (408, 500, 502, 503, 504)
                or isinstance(error, (asyncio.TimeoutError, TimeoutError, httpx.HTTPError))
                # forecasting-tools: an empty answer (RuntimeError) or none at all (AssertionError)
                or (status is None and isinstance(error, (RuntimeError, AssertionError)))
            )
        label = self._describe(error)
        if billing:
            self.off[quota.provider] = f"{label}: billing / payment"
            flag = (
                f"{quota.provider}: {label} mentions billing or payment. The free tier may have changed; "
                "the provider is off and held until you check the account and clear the hold"
            )
            self.billing_flags.append(flag)
            self.ledger.set_hold(quota.provider, label)
            logger.error(flag)
            return None
        if status == 429:
            if attempt == 1:
                return min(retry_after if retry_after is not None else DEFAULT_RETRY_AFTER, MAX_RETRY_AFTER)
            self.off[spec.name] = f"{label} twice"
        elif status == 401 or (status == 403 and quota.provider != "openrouter"):
            self.off[quota.provider] = label
        elif status in (403, 404, 410):
            self.off[spec.name] = label
        elif transient and attempt == 1:
            return TRANSIENT_RETRY_WAIT if spec.retry_wait is None else spec.retry_wait
        elif transient:
            # Failed twice in a row the same way: don't spend more of the run's requests on it.
            self.off[spec.name] = f"{label} twice in a row"
        if spec.name in self.off or quota.provider in self.off:
            logger.warning(f"{spec.name} is off for the rest of this run: {label}")
        return None

    def _url(self, provider: Provider) -> str:
        if provider.host is None:
            base = self.azure_base_url()
            assert base is not None  # configured() was checked
            return f"{base}/chat/completions"
        return f"https://{provider.host}{provider.path}"

    async def _direct_call(self, spec: ModelSpec, provider: Provider, llm: Any, prompt: Any, tokens: int) -> Any:
        messages = (
            [{"role": "user", "content": prompt}]
            if isinstance(prompt, str)
            else llm.model_input_to_message(prompt)
        )
        body: dict[str, Any] = {
            "model": spec.api_model,
            "messages": messages,
            spec.token_param: spec.max_output_tokens,
            **spec.body,
        }
        temperature = (getattr(llm, "litellm_kwargs", None) or {}).get("temperature")
        if spec.send_temperature and temperature is not None:
            body["temperature"] = temperature
        try:
            async with httpx.AsyncClient(
                transport=self.transport, timeout=spec.timeout, follow_redirects=False
            ) as client:
                response = await client.post(
                    self._url(provider), json=body,
                    headers={"Authorization": f"Bearer {self._key(provider)}"},
                )
        except httpx.HTTPError as e:
            raise ProviderHttpError(provider.name, None, f"no response ({e.__class__.__name__})") from None
        status = response.status_code
        if status != 200:
            raise ProviderHttpError(
                provider.name, status, error_label(status),
                retry_after=parse_retry_after(response.headers),
                billing=is_billing_error(status, response.text),
            )
        try:
            data = response.json()
            choice = data["choices"][0]
            text = strip_thoughts(str(choice["message"].get("content") or ""))
            truncated = choice.get("finish_reason") == "length"
            usage = data.get("usage") or {}
        except (ValueError, KeyError, IndexError, TypeError, AttributeError):
            raise ProviderHttpError(provider.name, 200, "unreadable response") from None
        prompt_tokens = int(usage.get("prompt_tokens") or tokens)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        total_tokens = int(usage.get("total_tokens") or prompt_tokens + completion_tokens)
        # Reasoning tokens are billed as output; some APIs leave them out of completion_tokens.
        output_tokens = max(completion_tokens, total_tokens - prompt_tokens)
        cost = 0.0
        if provider.name == "azure":
            cost = azure_cost(prompt_tokens, output_tokens)
            self.azure_usd += cost
            self.azure_tokens[0] += prompt_tokens
            self.azure_tokens[1] += output_tokens
            self.ledger.add_usd("azure", cost)
            logger.info(
                f"Azure gpt-5-mini: {prompt_tokens} in / {output_tokens} out tokens, about ${cost:.4f}; "
                f"run estimate ${self.azure_usd:.4f} of ${self.azure_usd_cap:.2f}"
            )
        if not text:
            if truncated:  # all output tokens went to reasoning; a retry would spend them again
                raise ProviderHttpError(provider.name, 200, "no answer within the output limit", retry=False)
            raise ProviderHttpError(provider.name, 200, "empty answer")
        if truncated:
            logger.warning(f"{spec.name}: answer cut off at {spec.max_output_tokens} output tokens")
            text = f"{text}\n\n{TRUNCATED_MARKER}"
        from forecasting_tools.ai_models.ai_utils.response_types import TextTokenCostResponse

        return TextTokenCostResponse(
            data=text,
            prompt_tokens_used=prompt_tokens,
            completion_tokens_used=output_tokens,
            total_tokens_used=prompt_tokens + output_tokens,
            model=spec.name,
            cost=cost,
        )

    # ---- second layer: every httpx request ----

    def check_http_request(self, request: httpx.Request) -> None:
        host = request.url.host
        if host in FORBIDDEN_LLM_HOSTS:
            raise ProviderRequestRefused(f"Refusing a request to {host}: not an allowed LLM provider")
        provider = next((p for p in PROVIDERS.values() if self.host(p) == host), None)
        if provider is None:
            return
        path = request.url.path
        if provider.name == "openrouter" and request.method == "GET" and path == "/api/v1/models":
            return  # the public model list (free-price check)
        expected = f"{AZURE_BASE_PATH}/chat/completions" if provider.host is None else provider.path
        if request.method != "POST" or path != expected:
            raise ProviderRequestRefused(f"Refusing {request.method} {host}{path}: only chat requests are allowed")
        try:
            body = json.loads(request.content or b"null")
        except Exception:
            body = None
        if not isinstance(body, dict):
            raise ProviderRequestRefused(f"Refusing a request to {host}: the body is not a JSON object")
        allowed = {
            m.api_model: m for m in MODELS.values() if QUOTAS[m.quota].provider == provider.name
        }
        names = [body.get("model"), *(body.get("models") or [])]
        for name in names:
            if name not in allowed:
                raise ProviderRequestRefused(f"Refusing a request to {host}: model {name!r} is not allowlisted")
        used = [key for key in FORBIDDEN_BODY_KEYS if body.get(key)]
        if used:
            raise ProviderRequestRefused(f"Refusing a request to {host}: {used} (tools / search) are never used")
        spec = allowed[body["model"]]
        if spec.token_param:
            limit = body.get(spec.token_param)
            if type(limit) is not int or limit > spec.max_output_tokens:
                raise ProviderRequestRefused(
                    f"Refusing a request to {host}: {spec.token_param} must be at most {spec.max_output_tokens}"
                )

    # ---- reporting ----

    def summary(self) -> str:
        parts = [f"{name} {self.calls[name]}/{self.per_run[name]}" for name in QUOTAS]
        return f"LLM calls by provider: {', '.join(parts)}; Azure estimate ${self.azure_usd:.4f}/${self.azure_usd_cap:.2f}"

    def summary_lines(self) -> list[str]:
        """Markdown lines for the job summary."""
        lines = ["**LLM providers** (calls this run / run cap; today / day cap; free limit)"]
        for quota in QUOTAS.values():
            free = f"free limit {quota.free_per_day}/day" if quota.free_per_day else "student credit"
            state = "ok"
            if not self.configured(quota.provider):
                state = "not configured"
            elif self.ledger.hold(quota.provider):
                state = f"BILLING HOLD ({self.ledger.hold(quota.provider)})"
            else:
                reasons = [self.off[quota.provider]] if quota.provider in self.off else []
                reasons += [
                    f"{m.api_model}: {self.off[m.name]}"
                    for m in MODELS.values() if m.quota == quota.name and m.name in self.off
                ]
                if quota.provider in self.off:
                    state = "OFF for this run (" + "; ".join(reasons) + ")"
                elif reasons:
                    state = "model off for this run (" + "; ".join(reasons) + ")"
            lines.append(
                f"- {quota.name}: {self.calls[quota.name]}/{self.per_run[quota.name]}; "
                f"{self.day_used(quota)}/{self.day_cap(quota)}; {free}; {state}"
            )
        lines.append(
            f"- **Azure estimated spend**: ${self.azure_usd:.4f} this run (cap ${self.azure_usd_cap:.2f}; "
            f"{self.azure_tokens[0]} input + {self.azure_tokens[1]} output tokens at "
            f"${AZURE_USD_PER_M_INPUT}/${AZURE_USD_PER_M_OUTPUT:g} per 1M); "
            f"${self.ledger.month_usd('azure'):.4f} this month in this ledger"
        )
        for flag in self.billing_flags:
            lines.append(f"- **BILLING / PAYMENT MESSAGE**: {flag}")
        return lines


# The registry of the run in progress (set by RunGuards.install); None in code
# that runs without guards (some unit tests).
ACTIVE: ProviderRegistry | None = None


def openrouter_models_not_free(listing: Any, models: tuple[str, ...] = OPENROUTER_FREE_MODELS) -> dict[str, str]:
    """
    From OpenRouter's public model list (GET /api/v1/models): each configured
    model that is missing or no longer priced at 0, with why. An unreadable
    listing returns {} (the ":free" suffix rule still holds).
    """
    try:
        entries = {m["id"]: m.get("pricing") or {} for m in listing["data"]}
    except (KeyError, TypeError):
        return {}
    problems = {}
    for model in models:
        pricing = entries.get(model)
        if pricing is None:
            problems[model] = "no longer listed"
            continue
        try:
            paid = any(float(pricing.get(k) or 0) != 0 for k in ("prompt", "completion", "request"))
        except (TypeError, ValueError):
            paid = True
        if paid:
            problems[model] = "no longer priced at 0"
    return problems


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Show the provider ledger or clear a billing hold")
    parser.add_argument("--ledger", default=os.getenv("PROVIDER_LEDGER_FILE", ".provider_usage.json"))
    parser.add_argument("--clear-hold", choices=sorted(PROVIDERS), help="provider whose billing hold to clear")
    args = parser.parse_args()
    ledger = ProviderLedger(args.ledger)
    if args.clear_hold:
        print("cleared" if ledger.clear_hold(args.clear_hold) else "no hold was set")
    print(json.dumps(ledger.data, indent=1, sort_keys=True))
