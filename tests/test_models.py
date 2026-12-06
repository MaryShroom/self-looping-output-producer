"""Tests for the model reliability notes, the Anthropic provider settings and the build rules.

Run:  python tests/test_models.py     (or: pytest)
"""
import contextlib
import io
import os
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from slop import providers  # noqa: E402
from slop.providers import models  # noqa: E402
from slop.providers.base import describe_error, is_payment_required  # noqa: E402


class Err(Exception):
    def __init__(self, code, message=""):
        super().__init__(message or f"{code} error")
        self.code = code


def fake(name, model):
    return SimpleNamespace(name=name, model=model, generate=lambda *a: None)


# ===== reading the size from a model name =============================================================

def test_parameter_size_is_read_from_the_name():
    f = models.parameter_billions
    assert f("qwen2.5:0.5b") == 0.5
    assert f("llama3.2:1b") == 1
    assert f("gemma:2b") == 2
    assert f("deepseek-r1:1.5b") == 1.5
    assert f("llama-3.1-8b-instruct") == 8
    assert f("gpt-oss-120b") == 120
    assert f("openai/gpt-oss-120b") == 120
    assert f("google/gemma-4-26b-a4b-it:free") == 26           # 'a4b' is the active part, not a size
    assert f("qwen3-coder-480b-a35b") == 480                   # the largest number wins
    assert f("smollm2:135m") == 0.135
    assert f("models/gemini-3.8-flash") is None
    assert f("claude-haiku-5-5") is None
    assert f("") is None and f(None) is None
    assert f("model-v2.5-base") is None                         # no 'b' directly after a number


def test_only_models_under_seven_billion_are_called_weak():
    note = models.weak_note(fake("ollama", "qwen2.5:0.5b"))
    assert note and "0.5B" in note and "not for real work" in note
    assert models.weak_note(fake("ollama", "gemma:2b"))
    assert models.weak_note(fake("ollama", "smollm2:135m"))
    assert models.weak_note(fake("ollama", "mistral-7b-instruct")) is None     # the boundary is not weak
    assert models.weak_note(fake("groq", "openai/gpt-oss-120b")) is None
    assert models.weak_note(fake("gemini", "models/gemini-3.8-flash")) is None
    assert models.weak_note(SimpleNamespace(name="mock")) is None              # no model attribute


# ===== the provider chain ===============================================================================

class Env:
    """Pretend _build_one built these providers; capture the warnings."""

    def __init__(self, *built, only_reliable=False):
        self.original = providers._build_one
        self.saved = os.environ.get("SLOP_ONLY_RELIABLE")
        table = {p.name: p for p in built}
        providers._build_one = lambda name: table[name]
        if only_reliable:
            os.environ["SLOP_ONLY_RELIABLE"] = "on"
        else:
            os.environ.pop("SLOP_ONLY_RELIABLE", None)
        self.names = [p.name for p in built]

    def build(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            try:
                chain = providers.build_provider(self.names)
            except SystemExit as e:
                chain = e
        return chain, err.getvalue()

    def close(self):
        providers._build_one = self.original
        if self.saved is None:
            os.environ.pop("SLOP_ONLY_RELIABLE", None)
        else:
            os.environ["SLOP_ONLY_RELIABLE"] = self.saved


def test_a_weak_model_is_kept_but_warned_about():
    env = Env(fake("gemini", "models/gemini-3.8-flash"), fake("ollama", "qwen2.5:0.5b"))
    try:
        chain, warnings = env.build()
    finally:
        env.close()
    assert [p.name for p in chain.providers] == ["gemini", "ollama"]
    assert "warning: ollama: qwen2.5:0.5b is a very small model" in warnings
    assert "gemini" not in warnings


def test_only_reliable_drops_weak_models_from_the_chain():
    env = Env(fake("gemini", "models/gemini-3.8-flash"), fake("ollama", "qwen2.5:0.5b"), only_reliable=True)
    try:
        chain, warnings = env.build()
    finally:
        env.close()
    assert [p.name for p in chain.providers] == ["gemini"]
    assert "skipping ollama" in warnings and "SLOP_ONLY_RELIABLE is on" in warnings


def test_only_reliable_with_nothing_left_stops_with_a_clear_message():
    env = Env(fake("ollama", "qwen2.5:0.5b"), only_reliable=True)
    try:
        chain, _ = env.build()
    finally:
        env.close()
    assert isinstance(chain, SystemExit) and "No usable provider" in str(chain)


# ===== Anthropic settings =================================================================================

def test_anthropic_is_registered_with_the_openai_compatible_endpoint():
    url, key_var, model_var = providers.OPENAI_COMPAT["anthropic"]
    assert url == "https://api.anthropic.com/v1/"
    assert (key_var, model_var) == ("ANTHROPIC_API_KEY", "ANTHROPIC_MODEL")
    saved = os.environ.pop("ANTHROPIC_MAX_TOKENS", None)
    try:
        assert providers._max_tokens("anthropic") == 8192       # the endpoint wants a reply cap
    finally:
        if saved is not None:
            os.environ["ANTHROPIC_MAX_TOKENS"] = saved


def test_workspace_header_is_sent_only_for_anthropic_and_only_when_set():
    os.environ.pop("ANTHROPIC_WORKSPACE_ID", None)
    assert providers._extra_headers("anthropic") == {}
    os.environ["ANTHROPIC_WORKSPACE_ID"] = "wrkspc_123"
    try:
        assert providers._extra_headers("anthropic") == {"anthropic-workspace-id": "wrkspc_123"}
        assert providers._extra_headers("groq") == {}
    finally:
        os.environ.pop("ANTHROPIC_WORKSPACE_ID", None)


# ===== what a server error means ===========================================================================

def test_billing_errors_are_recognised_including_anthropics_400():
    assert is_payment_required(Err(402, "402 Add usage credits"))
    assert is_payment_required(Err(400, "Your credit balance is too low to access the Anthropic API"))
    assert is_payment_required(Err(400, "Usage is blocked due to insufficient credits. Please visit Plans and Billing"))
    assert is_payment_required(Err(400, "{'type': 'account_billing_error'}"))
    assert is_payment_required(Err(400, "{'type': 'billing_error', 'message': 'problem with your payment'}"))
    assert not is_payment_required(Err(400, "400 INVALID_ARGUMENT: bad schema"))
    assert not is_payment_required(Err(401, "credit balance is too low"))          # only 402 / 400
    assert not is_payment_required(Err(503, "insufficient credits"))


def test_describe_error_says_whether_the_server_was_reached():
    assert describe_error(Err(402)) == (True, "the server was reached, but the account needs credits or a subscription")
    assert describe_error(Err(400, "credit balance is too low"))[1].endswith("needs credits or a subscription")
    assert "rejected the key" in describe_error(Err(401))[1]
    assert "rejected the key" in describe_error(Err(403))[1]
    assert "does not know the model" in describe_error(Err(404))[1]
    assert "rate limited" in describe_error(Err(429))[1]
    assert "overloaded or down" in describe_error(Err(503))[1]
    assert "HTTP 418" in describe_error(Err(418))[1]
    reached, text = describe_error(TimeoutError("timed out"))
    assert reached is False and "could not reach the server" in text


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    print(f"{len(tests)} passed")
