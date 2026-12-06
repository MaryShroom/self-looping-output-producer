"""Tests for the "still waiting" line (real threads, very short delays, no network).

Run:  python tests/test_waiting.py     (or: pytest)
"""
import io
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from slop import agent  # noqa: E402
from slop.providers import waiting  # noqa: E402
from slop.providers.base import Reply  # noqa: E402
from slop.providers.fallback import FallbackProvider  # noqa: E402


def waiter(out, tty, label=lambda: "gemini"):
    return waiting.Waiter(label, first=0.05, tty_every=0.02, plain_every=0.05, tty=tty, out=out)


def test_fast_calls_show_nothing():
    out = io.StringIO()
    with waiter(out, tty=True):
        pass
    assert out.getvalue() == ""


def test_terminal_shows_an_updating_line_and_clears_it():
    out = io.StringIO()
    with waiter(out, tty=True):
        time.sleep(0.25)
    text = out.getvalue()
    assert "waiting for gemini ... " in text and "Ctrl+C cancels" in text
    assert text.endswith(waiting.CLEAR) and "\n" not in text      # one line, redrawn in place
    assert not waiting._drawn


def test_not_a_terminal_prints_plain_lines_without_control_codes():
    out = io.StringIO()
    with waiter(out, tty=False):
        time.sleep(0.3)
    text = out.getvalue()
    assert "waiting for gemini" in text and "still waiting for gemini" in text
    assert "\x1b" not in text and "\r" not in text and "Ctrl+C" not in text


def test_label_follows_the_provider_that_is_being_asked():
    out = io.StringIO()
    who = ["gemini"]
    with waiter(out, tty=False, label=lambda: who[0]):
        time.sleep(0.12)
        who[0] = "openrouter"
        time.sleep(0.15)
    assert "gemini" in out.getvalue() and "openrouter" in out.getvalue()


def test_unknown_label_falls_back_to_the_model():
    out = io.StringIO()
    with waiter(out, tty=False, label=lambda: None):
        time.sleep(0.12)
    assert "waiting for the model" in out.getvalue()


def test_exceptions_pass_through_and_the_line_is_cleared():
    out = io.StringIO()
    try:
        with waiter(out, tty=True):
            time.sleep(0.15)
            raise KeyboardInterrupt
    except KeyboardInterrupt:
        pass
    assert out.getvalue().endswith(waiting.CLEAR) and not waiting._drawn


def test_notice_clears_a_visible_line_before_printing():
    buf = io.StringIO()
    old = sys.stdout
    sys.stdout = buf
    try:
        waiting._drawn = True
        waiting.notice("[gemini] unavailable, trying openrouter")
    finally:
        sys.stdout = old
        waiting._drawn = False
    assert buf.getvalue() == waiting.CLEAR + "[gemini] unavailable, trying openrouter\n"


def test_fallback_reports_who_is_being_asked():
    seen = []

    class P:
        def __init__(self, name):
            self.name = name

        def generate(self, system, history, tools):
            seen.append(fb.current)
            return Reply(text="x", provider=self.name)

    fb = FallbackProvider([P("a"), P("b")], notify=lambda *_: None)
    fb.generate("s", [], [])
    assert seen == ["a"]


def test_agent_turn_waits_with_the_provider_name():
    shown = []
    orig = waiting.Waiter

    class Quick(orig):
        def __init__(self, label=lambda: None, **kw):
            super().__init__(label, first=0.03, tty=False, out=_Sink(shown), plain_every=0.03)

    class _Sink:
        def __init__(self, store):
            self.store = store

        def write(self, s):
            self.store.append(s)

        def flush(self):
            pass

    class Slow:
        name = "slow"
        current = "slowpoke"

        def generate(self, system, history, tools):
            time.sleep(0.15)
            return Reply(text="done", provider="slowpoke")

    agent.Waiter = Quick
    try:
        history, out = [{"role": "user", "text": "go"}], []
        agent.run_turn(Slow(), history, "s", say=out.append)
    finally:
        agent.Waiter = orig
    assert any("waiting for slowpoke" in s for s in shown)
    assert history[-1]["text"] == "done"


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    print(f"{len(tests)} passed")
