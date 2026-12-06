"""Tests for token counts and remaining limits (providers/usage.py), with fake replies and clients.

Run:  python tests/test_usage.py     (or: pytest)
"""
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from slop import agent  # noqa: E402
from slop import commands  # noqa: E402
from slop.providers import usage  # noqa: E402
from slop.providers.base import Reply, ToolCall  # noqa: E402
from slop.providers.fallback import FallbackProvider  # noqa: E402
from slop.providers.openai_compat import OpenAICompatProvider  # noqa: E402

GROQ = {"x-ratelimit-limit-requests": "14400", "x-ratelimit-limit-tokens": "6000",
        "x-ratelimit-remaining-requests": "14370", "x-ratelimit-remaining-tokens": "5994",
        "x-ratelimit-reset-requests": "2m59.56s", "x-ratelimit-reset-tokens": "7.66s", "content-type": "x"}
CEREBRAS = {"X-RateLimit-Limit-Requests-Day": "14400", "X-RateLimit-Remaining-Requests-Day": "14000",
            "X-RateLimit-Reset-Requests-Day": "3600.5", "X-RateLimit-Limit-Tokens-Minute": "60000",
            "X-RateLimit-Remaining-Tokens-Minute": "9000", "X-RateLimit-Reset-Tokens-Minute": "12"}


def test_durations():
    assert usage.parse_duration("7.66s") == 7.66
    assert usage.parse_duration("2m59.56s") == 179.56
    assert usage.parse_duration("420ms") == 0.42
    assert usage.parse_duration("86400") == 86400.0
    assert usage.parse_duration("1d2h") == 93600.0
    assert usage.parse_duration("soon") is None


def test_limit_headers_from_groq_and_cerebras_are_read():
    g = usage.parse_limits(GROQ)
    assert g["tokens"] == {"limit": 6000, "remaining": 5994, "reset": 7.66}
    assert g["requests"]["remaining"] == 14370 and g["requests"]["reset"] == 179.56
    c = usage.parse_limits(CEREBRAS)                                   # different casing and kinds
    assert c["tokens-minute"]["remaining"] == 9000 and c["requests-day"]["reset"] == 3600.5
    assert usage.parse_limits({"content-type": "x"}) == {} and usage.parse_limits(None) == {}


def test_a_nearly_used_up_limit_is_called_out():
    low = usage.parse_limits({**GROQ, "x-ratelimit-remaining-tokens": "800"})
    assert usage.low_note(low) == "only 800 of 6,000 tokens left"
    assert usage.low_note(usage.parse_limits(GROQ)) == ""
    cer = usage.parse_limits({**CEREBRAS, "X-RateLimit-Remaining-Tokens-Minute": "100"})
    assert usage.low_note(cer) == "only 100 of 60,000 tokens per minute left"
    reply = Reply(text="x", usage=(5200, 310), limits=low)
    assert usage.reply_suffix(reply) == ", 5,200 in / 310 out tokens, only 800 of 6,000 tokens left"
    assert usage.reply_suffix(Reply(text="x")) == ""


def _client(with_raw, headers=None):
    msg = SimpleNamespace(content="hi", tool_calls=None)
    resp = SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")],
                           usage=SimpleNamespace(prompt_tokens=1200, completion_tokens=34))
    if not with_raw:
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: resp)))
    raw = SimpleNamespace(headers=headers or {}, parse=lambda: resp)
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
        with_raw_response=SimpleNamespace(create=lambda **kw: raw))))


def test_openai_compatible_replies_carry_token_counts_and_limits():
    p = OpenAICompatProvider("groq", "http://x", "k", "m", client=_client(True, GROQ))
    r = p.generate("s", [{"role": "user", "text": "hi"}], [])
    assert r.text == "hi" and r.usage == (1200, 34) and r.limits["tokens"]["remaining"] == 5994
    plain = OpenAICompatProvider("ollama", "http://x", "k", "m", client=_client(False))
    r = plain.generate("s", [{"role": "user", "text": "hi"}], [])
    assert r.usage == (1200, 34) and r.limits is None                    # a client without header access
    nousage = _client(False)
    nousage.chat.completions.create = lambda **kw: SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="x", tool_calls=None), finish_reason="stop")])
    assert OpenAICompatProvider("x", "http://x", "k", "m", client=nousage).generate("s", [], []).usage is None


class Fake:
    def __init__(self, name, reply):
        self.name, self.model, self._reply = name, "m", reply

    def generate(self, *a):
        return self._reply


def test_the_report_adds_up_what_each_provider_used_and_what_is_left():
    now = [100.0]
    led = usage.Ledger(lambda: now[0])
    led.record("groq", Reply(text="a", usage=(1000, 50), limits=usage.parse_limits(GROQ)), 900)
    led.record("gemini", Reply(text="b", usage=(3000, 200)), 900)
    led.record("gemini", Reply(text="b", usage=(4000, 200)), 900)
    led.record("ollama", Reply(text="c"), 900)
    now[0] = 105.0
    out = led.report({"ollama": ["extra line"]})
    assert "(back to full in 3s)" in out and "[as of 5s ago]" in out
    now[0] = 130.0
    assert "(should have reset by now)" in led.report()
    now[0] = 105.0
    out = led.report({"ollama": ["extra line"]})
    lines = {}
    for x in out.splitlines():
        if x.startswith("  ") and " requests" in x:
            lines.setdefault(x.split()[0], x)
    assert "1,000 in" in lines["groq"] and "50 out" in lines["groq"]
    assert "7,000 in" in lines["gemini"] and "400 out" in lines["gemini"] and "2 requests" in lines["gemini"]
    assert "8,000 in" in lines["all"] and "450 out" in lines["all"]
    assert "gives no token counts" in out
    assert "tokens: 5,994 of 6,000 left" in out
    assert "the Gemini API does not say how much quota is left" in out
    assert "extra line" in out                                          # ollama's extra lines are shown when no limits
    # the smallest request of the session (groq's 1,000) stands for the fixed part: 1,000 x 3 requests of 8,000 in
    assert "at most about 1,000 tokens" in out and "roughly 37%" in out
    assert usage.Ledger().report() == "No requests yet this session."


def test_one_request_gives_no_fixed_prompt_share():
    led = usage.Ledger(lambda: 0.0)
    led.record("groq", Reply(text="a", usage=(806, 750)), 900)
    assert "roughly" not in led.report() and "at most" not in led.report()
    led.record("groq", Reply(text="a", usage=(1600, 20)), 900)
    assert "at most about 806 tokens" in led.report() and "roughly 66%" in led.report()


def test_a_provider_that_joins_mid_task_does_not_inflate_the_fixed_share():
    led = usage.Ledger(lambda: 0.0)
    for tokens_in in (1165, 3255, 5043, 14332, 30000):
        led.record("gemini", Reply(text="a", usage=(tokens_in, 100)), 900)
    for tokens_in in (30832, 31290, 34000):       # openrouter's first request already carried the history
        led.record("openrouter", Reply(text="a", usage=(tokens_in, 100)), 900)
    out = led.report()
    assert "at most about 1,165 tokens" in out and "roughly 6%" in out, out


def test_the_chain_records_every_answered_request():
    chain = FallbackProvider([Fake("groq", Reply(text="a", provider="groq", usage=(10, 2)))])
    chain.generate("s", [], [])
    chain.generate("s", [], [])
    assert chain.ledger.rows["groq"]["calls"] == 2 and chain.ledger.rows["groq"]["in"] == 20


def test_openrouter_key_status():
    import json as _json

    class Resp:
        def __init__(self, data):
            self.data = data

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return _json.dumps(self.data).encode()

    data = {"data": {"free_model_daily_requests": {"limit": 50, "used": 12, "remaining": 38},
                     "limit_remaining": 4.5, "usage_daily": 0.0123}}
    seen = {}

    def opener(req, timeout):
        seen["url"], seen["auth"] = req.full_url, req.get_header("Authorization")
        return Resp(data)

    lines = usage.openrouter_status("sk-1", "https://openrouter.ai/api/v1", opener=opener)
    assert seen == {"url": "https://openrouter.ai/api/v1/key", "auth": "Bearer sk-1"}
    assert lines == ["free-model requests today (UTC): 38 of 50 left", "this key's spending cap left (set in the OpenRouter console): $4.50",
                     "spent today: $0.0123"]

    def broken(req, timeout):
        raise OSError("offline")

    assert "could not ask OpenRouter" in usage.openrouter_status("k", opener=broken)[0]
    assert usage.openrouter_status(None) == []


def test_each_reply_line_shows_the_tokens_and_the_usage_command_the_totals():
    class P:
        name = "fake"

        def __init__(self):
            self.n = 0

        def generate(self, system, history, tools):
            self.n += 1
            if self.n == 1:
                return Reply(text="", provider="fake", tool_calls=[ToolCall("list_files", {})], usage=(900, 20))
            return Reply(text="done", provider="fake", usage=(1100, 5))

    out = []
    agent.run_turn(P(), [{"role": "user", "text": "go"}], "system", say=out.append)
    lines = [x for x in out if x.startswith("  (fake,")]
    assert lines[0].endswith(", 900 in / 20 out tokens)") and lines[1].endswith(", 1,100 in / 5 out tokens)")
    chain = FallbackProvider([Fake("groq", Reply(text="a", provider="groq", usage=(10, 2)))])
    chain.generate("s", [], [])
    text = commands.handle_slash("/usage", history=[], provider=chain)
    assert text.startswith("Tokens used this session") and "10 in" in text
    assert "/usage" in commands.handle_slash("/help", history=[], provider=chain)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    print(f"{len(tests)} passed")
