"""Providers. `build_provider()` reads PROVIDERS and the API keys from the environment."""
import os
import sys

from . import models
from .base import Reply, ToolCall
from .fallback import FallbackProvider

# name -> (default base URL, API key variable, model variable)
OPENAI_COMPAT = {
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY", "GROQ_MODEL"),
    "cerebras": ("https://api.cerebras.ai/v1", "CEREBRAS_API_KEY", "CEREBRAS_MODEL"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY", "OPENROUTER_MODEL"),
    "ollama": ("http://localhost:11434/v1", None, "OLLAMA_MODEL"),  # local, no key needed
    # Anthropic's OpenAI-compatible endpoint. Anthropic describes it as meant for testing and
    # comparing models, not as a long-term production route; tools and max_tokens are supported.
    "anthropic": ("https://api.anthropic.com/v1/", "ANTHROPIC_API_KEY", "ANTHROPIC_MODEL"),
}


class ConfigError(Exception):
    pass


def _env(name: str) -> str:
    return (os.environ.get(name) or "").strip()


# Longest reply (in tokens) a provider may generate. Local small models can get stuck
# repeating themselves until the request times out; a cap stops that. Others: no cap.
DEFAULT_MAX_TOKENS = {"ollama": 4096, "anthropic": 8192}


def _stream(name: str) -> bool:
    """NAME_STREAM=off turns streaming off for one provider (default: on)."""
    return _env(f"{name.upper()}_STREAM").lower() not in ("off", "0", "false", "no")


def _max_tokens(name: str):
    """NAME_MAX_TOKENS from the environment: a number, or off/none/0 for no cap."""
    var = f"{name.upper()}_MAX_TOKENS"
    raw = _env(var).lower()
    if not raw:
        return DEFAULT_MAX_TOKENS.get(name)
    if raw in ("off", "none", "0", "unlimited"):
        return None
    try:
        value = int(raw)
    except ValueError:
        raise ConfigError(f"{var} must be a whole number (or off), not {raw!r}") from None
    if value < 1:
        raise ConfigError(f"{var} must be at least 1 (or off)")
    return value


# Most text (history + system prompt + tool descriptions, in characters, ~4 per token) sent in
# one request. Older conversation is shortened or left out beyond this. These are conservative
# guesses: small local models and free tiers have small windows. Change them in .env.
DEFAULT_CONTEXT_CHARS = {"ollama": 16_000, "groq": 40_000}
FALLBACK_CONTEXT_CHARS = 200_000
MIN_CONTEXT_CHARS = 4_000


def _context_chars(name: str):
    """<NAME>_CONTEXT_CHARS, else SLOP_CONTEXT_CHARS, else the default. off/0 = no limit."""
    for var in (f"{name.upper()}_CONTEXT_CHARS", "SLOP_CONTEXT_CHARS"):
        raw = _env(var).lower()
        if not raw:
            continue
        if raw in ("off", "none", "0", "unlimited"):
            return None
        try:
            value = int(raw)
        except ValueError:
            raise ConfigError(f"{var} must be a whole number (or off), not {raw!r}") from None
        if value < MIN_CONTEXT_CHARS:
            raise ConfigError(f"{var} must be at least {MIN_CONTEXT_CHARS} (or off)")
        return value
    return DEFAULT_CONTEXT_CHARS.get(name, FALLBACK_CONTEXT_CHARS)


def _keep_results(name: str):
    """<NAME>_KEEP_RESULTS, else SLOP_KEEP_RESULTS: how many of the newest tool results are sent in full
    (older long ones become a one-line stub). Unset, off or 0 = send everything."""
    for var in (f"{name.upper()}_KEEP_RESULTS", "SLOP_KEEP_RESULTS"):
        raw = _env(var).lower()
        if not raw:
            continue
        if raw in ("off", "none", "0"):
            return None
        try:
            value = int(raw)
        except ValueError:
            raise ConfigError(f"{var} must be a whole number from 1 to 50 (or off), not {raw!r}") from None
        if not 1 <= value <= 50:
            raise ConfigError(f"{var} must be from 1 to 50 (or off)")
        return value
    return None


# Seconds to wait for one reply. A local model on a CPU has to load itself and read the whole
# conversation before it answers, which takes minutes; hosted services answer or fail quickly.
DEFAULT_TIMEOUT = {"ollama": 300.0}
FALLBACK_TIMEOUT = 30.0


def _timeout(name: str) -> float:
    """<NAME>_TIMEOUT, else SLOP_TIMEOUT, else the default, in seconds."""
    for var in (f"{name.upper()}_TIMEOUT", "SLOP_TIMEOUT"):
        raw = _env(var)
        if not raw:
            continue
        try:
            value = float(raw)
        except ValueError:
            raise ConfigError(f"{var} must be a number of seconds, not {raw!r}") from None
        if value < 1:
            raise ConfigError(f"{var} must be at least 1 second")
        return value
    return DEFAULT_TIMEOUT.get(name, FALLBACK_TIMEOUT)


def _retries() -> int:
    """SLOP_RETRIES: extra attempts (1 s, 2 s, 4 s ... apart) on the last provider left after a 503/504."""
    raw = _env("SLOP_RETRIES")
    if not raw:
        return 3
    try:
        value = int(raw)
    except ValueError:
        raise ConfigError(f"SLOP_RETRIES must be a whole number, not {raw!r}") from None
    if not 0 <= value <= 8:
        raise ConfigError("SLOP_RETRIES must be between 0 and 8")
    return value


def _api_key(name: str, key_var):
    """The key a provider is called with. Local Ollama ignores it, so it needs none; Ollama's
    hosted service (https://ollama.com/v1) needs a real one, taken from OLLAMA_API_KEY."""
    if key_var:
        return _env(key_var)
    return _env(f"{name.upper()}_API_KEY") or "ollama"


def _extra_headers(name: str) -> dict:
    """Anthropic keys that are not tied to a workspace need this header (see their docs)."""
    workspace = _env("ANTHROPIC_WORKSPACE_ID") if name == "anthropic" else ""
    return {"anthropic-workspace-id": workspace} if workspace else {}


def _only_reliable() -> bool:
    return _env("SLOP_ONLY_RELIABLE").lower() in ("1", "true", "on", "yes")


def _build_one(name: str):
    if name == "gemini":
        key = _env("GEMINI_API_KEY") or _env("GOOGLE_API_KEY")
        if not key:
            raise ConfigError("GEMINI_API_KEY is not set")
        try:
            from .gemini import GeminiProvider
        except ImportError as e:
            raise ConfigError(f"missing package ({e}); run pip install -r requirements.txt")
        provider = GeminiProvider(model=_env("GEMINI_MODEL") or None, api_key=key, timeout=_timeout(name),
                                  stream=_stream(name))
        provider.context_chars = _context_chars(name)
        provider.keep_results = _keep_results(name)
        return provider

    if name == "mock":                       # offline stand-in for a model; see providers/mock.py
        from .mock import MockProvider

        provider = MockProvider()
        provider.context_chars = _context_chars(name)
        provider.keep_results = _keep_results(name)
        return provider

    if name in OPENAI_COMPAT:
        default_url, key_var, model_var = OPENAI_COMPAT[name]
        key = _api_key(name, key_var)
        model = _env(model_var)
        if not key:
            raise ConfigError(f"{key_var} is not set")
        if not model:
            raise ConfigError(f"{model_var} is not set (check the provider's docs for a current model)")
        try:
            from .openai_compat import OpenAICompatProvider

            provider = OpenAICompatProvider(
                name, _env(f"{name.upper()}_BASE_URL") or default_url, key, model,
                max_tokens=_max_tokens(name), headers=_extra_headers(name), timeout=_timeout(name),
                stream=_stream(name),
            )
            provider.context_chars = _context_chars(name)
            provider.keep_results = _keep_results(name)
            if name == "ollama":
                from .ollama import OllamaState

                provider.local = OllamaState(provider.base_url, model, key)
            return provider
        except ImportError as e:
            raise ConfigError(f"missing package ({e}); run pip install -r requirements.txt")

    raise ConfigError(f"unknown provider (known: gemini, {', '.join(OPENAI_COMPAT)}, mock)")


def _quota_cooldown() -> float:
    """Seconds to skip a provider whose daily quota is used up (SLOP_QUOTA_COOLDOWN, default 3600)."""
    try:
        value = float(os.environ.get("SLOP_QUOTA_COOLDOWN", "").strip() or 3600)
    except ValueError:
        value = 3600.0
    return min(max(value, 60.0), 86400.0)


def build_provider(names: list[str] | None = None) -> FallbackProvider:
    """Build the provider chain, in priority order. Always wrapped for retry/backoff."""
    if names is None:
        raw = os.environ.get("PROVIDERS") or "gemini"
        names = [n.strip().lower() for n in raw.split(",") if n.strip()]
    providers = []
    for n in names:
        try:
            built = _build_one(n)
        except ConfigError as e:
            print(f"warning: skipping {n}: {e}", file=sys.stderr)
            continue
        note = models.weak_note(built)
        if note and _only_reliable():
            print(f"warning: skipping {n}: {note} (SLOP_ONLY_RELIABLE is on)", file=sys.stderr)
            continue
        if note:
            print(f"warning: {n}: {note}", file=sys.stderr)
        providers.append(built)
    if not providers:
        raise SystemExit("No usable provider. Check PROVIDERS and your .env (see .env.example).")
    chain = FallbackProvider(providers, retries=_retries(), quota_cooldown=_quota_cooldown())
    chain.warm_up_first = _env("OLLAMA_WARMUP").lower() not in ("off", "0", "no", "false")
    return chain


def warm_up(chain) -> None:
    """Start loading the first provider's model if it is a local Ollama one (OLLAMA_WARMUP=off disables).
    Later providers are left alone: they may never be needed, and a loaded model holds memory."""
    first = chain.providers[0]
    local = getattr(first, "local", None)
    if local is not None and getattr(chain, "warm_up_first", True):
        local.start_warm_up()
