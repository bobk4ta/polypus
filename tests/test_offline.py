"""
The test suite can't reach OpenRouter, Tavily or Metaculus (or any other
host): offline_env.py blanks all three keys, points litellm and MetaculusClient
at a closed local port, and refuses every non-loopback socket connection. Each
check must fail fast (well under the litellm / requests timeouts).

Run: uv run python -m unittest discover -s tests -v
"""
import asyncio
import os
import sys
import time
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import offline_env  # noqa: E402, F401
import main  # noqa: E402
import httpx  # noqa: E402
import litellm  # noqa: E402
import requests  # noqa: E402
from forecasting_tools import MetaculusClient  # noqa: E402

FAST = 5.0  # seconds

URLS = [
    "https://www.metaculus.com/api/posts/45869/",
    "https://www.metaculus.com/api/questions/forecast/",
    "https://openrouter.ai/api/v1/chat/completions",
    "https://api.tavily.com/search",
]


class OfflineTest(unittest.TestCase):
    def test_keys_blank_after_main_loads_dotenv(self) -> None:
        for key in ("METACULUS_TOKEN", "OPENROUTER_API_KEY", "TAVILY_API_KEY"):
            self.assertEqual(os.environ[key], "", key)
        self.assertTrue(os.environ["OPENROUTER_API_BASE"].startswith("http://127.0.0.1:"))
        self.assertTrue(MetaculusClient().base_url.startswith("http://127.0.0.1:"))

    def test_requests_fail_fast(self) -> None:
        for url in URLS:
            with self.subTest(url=url):
                start = time.monotonic()
                with self.assertRaises(requests.ConnectionError):
                    requests.post(url, json={}, timeout=30)
                self.assertLess(time.monotonic() - start, FAST)

    def test_httpx_fails_fast(self) -> None:
        async def post_async(url: str) -> None:
            async with httpx.AsyncClient(timeout=30) as client:
                await client.post(url, json={})

        for url in URLS:
            with self.subTest(url=url):
                start = time.monotonic()
                with self.assertRaises(httpx.ConnectError):
                    httpx.post(url, json={}, timeout=30)
                with self.assertRaises(httpx.ConnectError):
                    asyncio.run(post_async(url))
                self.assertLess(time.monotonic() - start, FAST)

    def test_llm_call_fails_fast(self) -> None:
        # litellm directly (GeneralLlm may carry RunGuards another test installed).
        # Blank key: refused before any request. A key slipped in: the request goes
        # to the closed local port (or, without it, is refused by the socket guard).
        model = f"openrouter/{main.ENSEMBLE_MODELS[0]}"
        for env in ({}, {"OPENROUTER_API_KEY": "sk-offline-test"},
                    {"OPENROUTER_API_KEY": "sk-offline-test", "OPENROUTER_API_BASE": ""}):
            with self.subTest(env=env), mock.patch.dict(os.environ, env):
                if os.environ.get("OPENROUTER_API_BASE") == "":
                    del os.environ["OPENROUTER_API_BASE"]
                start = time.monotonic()
                with self.assertRaises(Exception):  # noqa: B017  (auth or connection error, either is fine)
                    asyncio.run(litellm.acompletion(
                        model=model, messages=[{"role": "user", "content": "ping"}],
                        num_retries=0, timeout=30))
                self.assertLess(time.monotonic() - start, FAST)


if __name__ == "__main__":
    unittest.main()
