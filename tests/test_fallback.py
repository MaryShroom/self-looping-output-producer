"""Tests for failover logic and the OpenAI-compatible adapter (no network, no SDKs needed).

Run:  python tests/test_fallback.py     (or: pytest)
"""
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from providers.base import Reply  # noqa: E402
from providers.fallback import FallbackProvider  # noqa: E402
from providers.openai_compat import OpenAICompatProvider  # noqa: E402


class FakeErr(Exception):
    def __init__(self, code, message=None):
        super().__init__(message or f"{code} error from fake provider")
        self.code = code


SIGNATURE_400 = ("400 INVALID_ARGUMENT. Function call is missing a thought_signature in "
                 "functionCall parts. This is required for tools to work correctly")


class Fake:
    """Provider whose responses follow a script: an Exception to raise, or anything else = success."""

    def __init__(self, name, script=()):
        self.name = name
        self.script = list(script)
        self.calls = 0

    def generate(self, system, history, tools):
        self.calls += 1
        item = self.script.pop(0) if self.script else "ok"
        if isinstance(item, Exception):
            raise item
        return Reply(text=f"from {self.name}", provider=self.name)


def make(providers, **kw):
    log, sleeps, now = [], [], [0.0]
    fb = FallbackProvider(
        providers, notify=log.append, sleep=sleeps.append, clock=lambda: now[0], **kw
    )
    return fb, log, sleeps, now


def test_primary_ok():
    a, b = Fake("a"), Fake("b")
    fb, log, sleeps, _ = make([a, b])
    assert fb.generate("s", [], []).provider == "a"
    assert sleeps == [] and log == [] and b.calls == 0


def test_last_provider_is_retried_with_backoff():
    a = Fake("a", [FakeErr(503), FakeErr(503)])  # fails twice, then succeeds
    fb, log, sleeps, _ = make([a])
    assert fb.generate("s", [], []).provider == "a"
    assert a.calls == 3 and sleeps == [1.0, 2.0]


def test_transient_error_fails_over_immediately_when_another_provider_exists():
    a, b = Fake("a", [FakeErr(503)]), Fake("b")
    fb, log, sleeps, _ = make([a, b])
    assert fb.generate("s", [], []).provider == "b"
    assert a.calls == 1 and sleeps == []   # no waiting on the struggling provider


def test_cooldown_doubles_on_repeat_failures():
    a, b = Fake("a", [FakeErr(503), FakeErr(503)]), Fake("b")
    fb, log, sleeps, now = make([a, b])
    fb.generate("s", [], [])               # a fails (1st): down for 60s
    now[0] = 61.0
    fb.generate("s", [], [])               # a retried, fails again (2nd): down for 120s
    assert a.calls == 2
    now[0] = 130.0                         # 130 < 61 + 120: still cooling down
    fb.generate("s", [], [])
    assert a.calls == 2
    now[0] = 182.0                         # past the doubled cooldown: tried again, recovers
    assert fb.generate("s", [], []).provider == "a"


def test_rate_limit_switches_immediately():
    a, b = Fake("a", [FakeErr(429)]), Fake("b")
    fb, log, sleeps, _ = make([a, b])
    assert fb.generate("s", [], []).provider == "b"
    assert a.calls == 1 and sleeps == []


def test_failover_message_includes_reason():
    a, b = Fake("a", [FakeErr(429)]), Fake("b")
    fb, log, *_ = make([a, b])
    fb.generate("s", [], [])
    assert any("429" in line and "trying b" in line for line in log), log


def test_bad_key_fails_over_and_provider_is_disabled_for_session():
    a, b = Fake("a", [FakeErr(401)]), Fake("b")
    fb, log, sleeps, now = make([a, b])
    assert fb.generate("s", [], []).provider == "b"
    assert a.calls == 1 and sleeps == []          # no retries on a bad key
    assert any("disabled for this session" in line and "401" in line for line in log), log
    now[0] = 10_000.0                             # even much later, a is not tried again
    assert fb.generate("s", [], []).provider == "b"
    assert a.calls == 1


def test_unknown_model_404_fails_over():
    a, b = Fake("a", [FakeErr(404)]), Fake("b")
    fb, *_ = make([a, b])
    assert fb.generate("s", [], []).provider == "b"


def test_bad_request_400_fails_over_without_retry_or_disable():
    a, b = Fake("a", [FakeErr(400)]), Fake("b")
    fb, log, sleeps, _ = make([a, b])
    assert fb.generate("s", [], []).provider == "b"
    assert a.calls == 1 and sleeps == []
    assert "a" not in fb._disabled                # may work next time (e.g. different request)


def test_thought_signature_400_skips_that_provider_for_the_session():
    a, b = Fake("a", [FakeErr(400, SIGNATURE_400)]), Fake("b")
    fb, log, sleeps, now = make([a, b])
    assert fb.generate("s", [], []).provider == "b"
    assert a.calls == 1 and sleeps == []                      # no retry
    assert any("[a] can't continue this conversation" in line and "skipping it" in line
               for line in log), log
    now[0] = 10_000.0                                         # even long after any cooldown
    for _ in range(3):
        assert fb.generate("s", [], []).provider == "b"
    assert a.calls == 1                                       # never tried again


def test_a_plain_400_is_still_only_a_failover_not_a_skip():
    a, b = Fake("a", [FakeErr(400, "400 INVALID_ARGUMENT: bad schema")]), Fake("b")
    fb, log, *_ = make([a, b])
    fb.generate("s", [], [])
    assert "a" not in fb._disabled
    assert not any("skipping it for this session" in line for line in log)


def test_thought_signature_text_without_a_400_is_not_special():
    a, b = Fake("a", [FakeErr(503, "thought_signature overloaded")]), Fake("b")
    fb, *_ = make([a, b])
    fb.generate("s", [], [])
    assert "a" not in fb._disabled


def test_if_the_only_provider_cannot_continue_the_error_is_clear():
    a = Fake("a", [FakeErr(400, SIGNATURE_400)])
    fb, *_ = make([a])
    for _ in range(2):
        try:
            fb.generate("s", [], [])
        except RuntimeError as e:
            msg = str(e)
    assert "No usable providers left" in msg and "another provider's tool calls" in msg


def test_402_needs_credits_skips_that_provider_for_the_session():
    a, b = Fake("a", [FakeErr(402, "402 Add usage credits or subscribe")]), Fake("b")
    fb, log, sleeps, now = make([a, b])
    assert fb.generate("s", [], []).provider == "b"
    assert a.calls == 1 and sleeps == []                           # no retries
    assert any("[a] needs credits or a subscription" in line and "skipping it" in line
               for line in log), log
    now[0] = 10_000.0
    for _ in range(3):
        assert fb.generate("s", [], []).provider == "b"
    assert a.calls == 1                                            # never tried again


def test_anthropics_400_billing_error_is_treated_like_402():
    a = Fake("a", [FakeErr(400, "Your credit balance is too low to access the Anthropic API.")])
    b = Fake("b")
    fb, log, sleeps, now = make([a, b])
    assert fb.generate("s", [], []).provider == "b"
    assert any("[a] needs credits or a subscription" in line for line in log), log
    now[0] = 10_000.0
    fb.generate("s", [], [])
    assert a.calls == 1


def test_402_alone_gives_a_clear_final_error():
    a = Fake("a", [FakeErr(402, "402 Add usage credits")])
    fb, *_ = make([a])
    for _ in range(2):
        try:
            fb.generate("s", [], [])
        except RuntimeError as e:
            msg = str(e)
    assert "No usable providers left" in msg and "needs credits or a subscription" in msg


def test_all_bad_keys_raises_clear_error():
    a, b = Fake("a", [FakeErr(401)]), Fake("b", [FakeErr(403)])
    fb, *_ = make([a, b])
    for _ in range(2):                            # first call: both fail; second: none left
        try:
            fb.generate("s", [], [])
        except RuntimeError as e:
            msg = str(e)
        else:
            raise AssertionError("expected RuntimeError")
    assert "No usable providers left" in msg


def test_cooldown_skips_failed_provider_then_retries_it():
    a, b = Fake("a", [FakeErr(503)]), Fake("b")
    fb, log, sleeps, now = make([a, b])
    fb.generate("s", [], [])           # a fails, b answers
    assert a.calls == 1
    fb.generate("s", [], [])           # a is cooling down: straight to b
    assert a.calls == 1 and b.calls == 2
    now[0] = 61.0                      # cooldown over: a is tried again and recovers
    assert fb.generate("s", [], []).provider == "a"
    assert any("switched to a" in line for line in log)


def test_all_fail():
    a, b = Fake("a", [FakeErr(503)] * 3), Fake("b", [FakeErr(500)] * 3)
    fb, *_ = make([a, b])
    try:
        fb.generate("s", [], [])
    except RuntimeError as e:
        assert "All providers failed" in str(e)
    else:
        raise AssertionError("expected RuntimeError")


def test_openai_compat_roundtrip():
    captured = {}
    msg = SimpleNamespace(
        content=None,
        tool_calls=[
            SimpleNamespace(
                id="abc123",
                function=SimpleNamespace(name="read_file", arguments='{"path": "main.py"}'),
            )
        ],
    )

    def create(**kw):
        captured.update(kw)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    p = OpenAICompatProvider("groq", "http://x", "k", "some-model", client=client)

    history = [
        {"role": "user", "text": "hi"},
        # an assistant turn written by a different provider (raw is ignored here)
        {
            "role": "assistant",
            "text": "",
            "tool_calls": [{"id": "z9", "name": "list_files", "args": {}}],
            "raw": {"gemini": object()},
        },
        {"role": "tool", "id": "z9", "name": "list_files", "result": "main.py"},
    ]
    reply = p.generate("sys", history, [{"name": "read_file", "description": "d", "parameters": {}}])

    msgs = captured["messages"]
    assert msgs[0] == {"role": "system", "content": "sys"}
    assert msgs[2]["tool_calls"][0]["function"] == {"name": "list_files", "arguments": "{}"}
    assert msgs[3] == {"role": "tool", "tool_call_id": "z9", "content": "main.py"}
    assert captured["tools"][0]["function"]["name"] == "read_file"
    assert reply.tool_calls[0].name == "read_file"
    assert reply.tool_calls[0].args == {"path": "main.py"}
    assert reply.tool_calls[0].id == "abc123"
    assert reply.provider == "groq"


def test_provider_error_text_cannot_inject_terminal_codes():
    class Evil(Exception):
        code = 503

    a, b = Fake("a", [Evil("overloaded\x1b[2J\x1b]0;pwned\x07")]), Fake("b")
    fb, log, *_ = make([a, b])
    fb.generate("s", [], [])
    shown = "\n".join(log)
    assert "overloaded" in shown and "\x1b" not in shown and "\x07" not in shown


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    print(f"{len(tests)} passed")
