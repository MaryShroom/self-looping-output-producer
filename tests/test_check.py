"""Tests for `/providers` and `/providers test` (no network, fake providers).

Run:  python tests/test_check.py     (or: pytest)
"""
import contextlib
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from slop import commands  # noqa: E402
from slop.providers.base import Reply, ToolCall  # noqa: E402
from slop.providers.check import probe  # noqa: E402
from slop.providers.fallback import FallbackProvider  # noqa: E402


class Err(Exception):
    def __init__(self, code, message=""):
        super().__init__(message or f"{code} error")
        self.code = code


class Fake:
    def __init__(self, name, model="m", reply=None, error=None):
        self.name, self.model, self.reply, self.error, self.calls = name, model, reply, error, []

    def generate(self, system, history, tools):
        self.calls.append((system, history, tools))
        if self.error:
            raise self.error
        return self.reply or Reply(text="", tool_calls=[ToolCall("ping", {"note": "x"})], provider=self.name)


def run(line, chain):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        returned = commands.handle_slash(line, history=[], provider=chain)
    return out.getvalue() + (returned or "")


# ===== probe ==============================================================================================

def test_probe_ok_with_a_tool_call():
    p = Fake("a")
    r = probe(p)
    assert r["ok"] and r["reached"] and r["tool_call"] and r["detail"] == ""
    system, history, tools = p.calls[0]
    assert tools[0]["name"] == "ping" and history[0]["role"] == "user"       # tiny request, one tool


def test_probe_ok_but_the_model_answers_in_words():
    r = probe(Fake("a", reply=Reply(text="Sure! ping", tool_calls=[], provider="a")))
    assert r["ok"] and not r["tool_call"] and "answered in words" in r["detail"] and "Sure! ping" in r["detail"]


def test_probe_failures_say_what_happened():
    cases = [
        (Err(401), True, "rejected the key"),
        (Err(402), True, "needs credits"),
        (Err(400, "Your credit balance is too low to access the Anthropic API"), True, "needs credits"),
        (Err(429), True, "rate limited"),
        (Err(503), True, "overloaded"),
        (TimeoutError("timed out"), False, "could not reach the server"),
    ]
    for exc, reached, words in cases:
        r = probe(Fake("a", error=exc))
        assert not r["ok"] and r["reached"] is reached and words in r["detail"], (exc, r)


def test_probe_never_prints_control_characters_from_a_server_message():
    r = probe(Fake("a", error=Err(500, "boom\x1b[2J\x07 hidden")))
    assert "\x1b" not in r["detail"] and "\x07" not in r["detail"]


# ===== /providers ==========================================================================================

def chain_of(*providers, **kw):
    now = [1000.0]
    return FallbackProvider(list(providers), clock=lambda: now[0], notify=lambda s: None, **kw), now


def test_providers_lists_the_chain_with_each_state():
    a, b, c = Fake("gemini", "models/gemini-3.8-flash"), Fake("groq", "openai/gpt-oss-120b"), Fake("ollama", "qwen2.5:0.5b")
    chain, now = chain_of(a, b, c)
    chain._disabled["groq"] = "needs credits or a subscription"
    chain._down_until["gemini"] = now[0] + 42
    out = run("/providers", chain)
    assert "gemini" in out and "cooling down for 42s" in out
    assert "groq" in out and "skipped this session (needs credits or a subscription)" in out
    assert "ollama" in out and "ready" in out
    assert "very small model" in out.split("ollama")[1]
    assert "very small model" not in out.split("ollama")[0]


def test_providers_test_reports_every_provider():
    ok = Fake("gemini", "g")
    words = Fake("ollama", "o", reply=Reply(text="hi there", tool_calls=[], provider="ollama"))
    broke = Fake("anthropic", "claude-haiku-5-5",
                 error=Err(400, "Your credit balance is too low to access the Anthropic API"))
    chain, _ = chain_of(ok, words, broke)
    out = run("/providers test", chain)
    assert "gemini" in out and "tool call: yes" in out
    assert "tool call: NO" in out and "hi there" in out
    assert "anthropic" in out and "FAILED" in out and "the server was reached, but the account needs credits" in out
    assert "done: 3 of 3 reached, 1 made the tool call." in out


def test_a_provider_that_needs_credits_is_left_out_after_the_test():
    broke = Fake("anthropic", "claude-haiku-5-5", error=Err(400, "Your credit balance is too low to access the Anthropic API"))
    flaky = Fake("b", error=Err(503, "overloaded"))
    chain, _ = chain_of(Fake("a"), broke, flaky)
    out = run("/providers test", chain)
    assert "left out for the rest of this session" in out and out.count("left out for the rest") == 1
    listing = run("/providers", chain)
    assert "needs credits" in listing and "anthropic" in listing
    assert "ready" in listing                                   # the others are still in the chain


def test_providers_test_can_target_one_provider_and_ignores_cooldowns():
    a, b = Fake("a"), Fake("b")
    chain, now = chain_of(a, b)
    chain._disabled["b"] = "bad key"                            # a deliberate test ignores the skip list
    out = run("/providers test b", chain)
    assert "b " in out and len(b.calls) == 1 and len(a.calls) == 0
    assert "no provider named 'zzz'" in run("/providers test zzz", chain) and "a, b" in run("/providers test zzz", chain)


def test_providers_usage_and_listing_in_help():
    chain, _ = chain_of(Fake("a"))
    assert run("/providers nonsense", chain).startswith("usage:")
    assert run("/providers test a b", chain).startswith("usage:")
    assert "/providers test" in run("/help", chain)


def test_ctrl_c_during_the_test_returns_to_the_prompt():
    class Slow(Fake):
        def generate(self, *a):
            raise KeyboardInterrupt()
    chain, _ = chain_of(Slow("a"))
    assert "(interrupted)" in run("/providers test", chain)


def test_status_reports_disabled_and_cooldown():
    chain, now = chain_of(Fake("a", "m1"), Fake("b", "m2"))
    chain._disabled["a"] = "x"
    chain._down_until["b"] = now[0] + 10
    s = chain.status()
    assert s[0] == {"name": "a", "model": "m1", "disabled": "x", "cooldown": 0.0, "quota": False}
    assert s[1]["cooldown"] == 10 and s[1]["disabled"] is None


def test_providers_command_shows_quota_state_and_retry_clears_it():
    chain, now = chain_of(Fake("a", "m1"), Fake("b", "m2"))
    chain._quota.add("a")
    chain._down_until["a"] = now[0] + 2700
    out = run("/providers", chain)
    assert "daily quota used up; tried again in about 45 min (/providers retry a)" in out
    assert "will try again on the next request: a" in run("/providers retry a", chain)
    assert "ready" in run("/providers", chain).splitlines()[0]
    assert run("/providers retry", chain) == "nothing was being skipped."
    assert run("/providers retry a", chain) == "nothing was being skipped for a."
    assert "no provider named 'zzz'" in run("/providers retry zzz", chain)
    assert "retry [name]" in run("/providers nonsense", chain)
    chain._disabled["b"] = "needs credits or a subscription"
    assert "will try again on the next request: b" in run("/providers retry", chain)
    assert "/providers retry" in run("/help", chain)


def test_providers_why_shows_the_whole_last_error():
    chain, now = chain_of(Fake("a", "m1"), Fake("b", "m2"))
    assert "a: no error recorded" in run("/providers why", chain)
    chain._errors["a"] = (now[0] - 30, "RateLimitError 429: quota exceeded\nquotaId: GenerateRequestsPerDay... "
                                       "'retryDelay': '34s'")
    out = run("/providers why", chain)
    assert "a: last error 30s ago (server asks for 34s):" in out
    assert "  quotaId: GenerateRequestsPerDay" in out and "b: no error recorded" in out
    only = run("/providers why a", chain)
    assert "b:" not in only and "a: last error" in only
    assert "no provider named 'zzz'" in run("/providers why zzz", chain)
    assert run("/providers why a b", chain).startswith("usage:")
    assert "/providers why" in run("/help", chain)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    print(f"{len(tests)} passed")
