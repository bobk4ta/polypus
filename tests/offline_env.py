"""
Import before main: main.py calls dotenv.load_dotenv() on import, which would
put the real TAVILY_API_KEY, OPENROUTER_API_KEY, METACULUS_TOKEN and the v5.0 provider keys from .env
into os.environ and let a test that slips past its mocks reach Tavily,
OpenRouter or Metaculus. load_dotenv never overrides a variable that is already
set, so empty keys keep the tests offline; OPENROUTER_API_BASE and
METACULUS_API_BASE_URL point litellm and forecasting-tools' MetaculusClient at
a closed local port. On top of that, every socket connection to anything but
loopback is refused (OSError) before it is made, so an unmocked request to any
host fails at once, whatever library sends it.
Tests that need Tavily patch the key in with mock.patch.dict and mock the transport.
"""
import ipaddress
import os
import socket

os.environ["TAVILY_API_KEY"] = ""
os.environ["OPENROUTER_API_KEY"] = ""
os.environ["METACULUS_TOKEN"] = ""
# v5.0 providers: no key, so none is "configured" and nothing can be called.
for _name in ("GEMINI_API_KEY", "GROQ_API_KEY", "EXA_API_KEY", "AZURE_OPENAI_API_KEY", "AZURE_OPENAI_ENDPOINT"):
    os.environ[_name] = ""
# main.py's ledger default is a file in the repo; tests never write it.
os.environ["PROVIDER_LEDGER_FILE"] = ""
# Polymarket is requested only on GitHub Actions (market_apis.polymarket_allowed); the tests
# decide that themselves, wherever they run.
os.environ.pop("GITHUB_ACTIONS", None)
os.environ["OPENROUTER_API_BASE"] = "http://127.0.0.1:9"
os.environ["METACULUS_API_BASE_URL"] = "http://127.0.0.1:9/api"
# litellm otherwise fetches its model price map from GitHub on import.
os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"


class OfflineTestNetworkRefused(OSError):
    pass


def _is_loopback(address: object) -> bool:
    if not isinstance(address, tuple):
        return True  # AF_UNIX path: local
    host = address[0]
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _guard(method):
    def guarded(sock, address, *args, **kwargs):
        if not _is_loopback(address):
            raise OfflineTestNetworkRefused(f"offline tests: refusing a connection to {address}")
        return method(sock, address, *args, **kwargs)

    return guarded


if not getattr(socket.socket, "_offline_guard", False):
    socket.socket.connect = _guard(socket.socket.connect)  # type: ignore[method-assign]
    socket.socket.connect_ex = _guard(socket.socket.connect_ex)  # type: ignore[method-assign]
    socket.socket._offline_guard = True  # type: ignore[attr-defined]
