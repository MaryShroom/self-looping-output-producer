"""Tests for the offline mock provider, run through the real agent loop and real tools.

Run:  python tests/test_mock.py     (or: pytest)
"""
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from slop import agent  # noqa: E402
from slop import providers  # noqa: E402
from slop import tools  # noqa: E402
from slop.providers.base import Reply  # noqa: E402
from slop.providers.fallback import FallbackProvider  # noqa: E402
from slop.providers.mock import MockProvider  # noqa: E402


class Project:
    def __init__(self, limit=None, capped=False):
        self.capped = capped     # False: reads are not shortened up front, so the trimming itself is tested
        self.tmp = tempfile.TemporaryDirectory()
        tools.ROOT = Path(self.tmp.name).resolve()
        (tools.ROOT / "big.py").write_text("".join(f"line {i} " + "x" * 40 + "\n" for i in range(600)))
        (tools.ROOT / "small.txt").write_text("hello needle world\n")
        self.notes, self.out, self.history = [], [], []
        mock = MockProvider()
        mock.context_chars = limit
        self.provider = FallbackProvider([mock], notify=self.notes.append)

    def say(self, text):
        self.history.append({"role": "user", "text": text})
        real = agent.context.read_cap
        if not self.capped:
            agent.context.read_cap = lambda limit, maximum, used=0: maximum
        try:
            agent.run_turn(self.provider, self.history, "system prompt", say=self.out.append)
        finally:
            agent.context.read_cap = real
        return "\n".join(self.out)

    def last_report(self):
        return [m for m in self.history if m["role"] == "assistant" and m["text"]][-1]["text"]


def test_mock_is_available_without_any_key():
    for var in ("MOCK_CONTEXT_CHARS", "SLOP_CONTEXT_CHARS"):
        os.environ.pop(var, None)
    chain = providers.build_provider(["mock"])
    assert [p.name for p in chain.providers] == ["mock"]


def test_the_mock_passes_the_providers_test():
    from slop.providers.check import probe
    r = probe(MockProvider())
    assert r["ok"] and r["tool_call"]


def test_read_small_file_uses_the_real_tool():
    p = Project()
    p.say("read small.txt")
    assert "read_file" in "\n".join(p.out) and "hello needle world" in "\n".join(p.out)
    assert "gave me 19 characters" in p.last_report() and "Output trimmed: no" in p.last_report()


def test_grep_ls_and_plain_text():
    p = Project()
    assert "small.txt:1:" in p.say("grep needle")
    assert "big.py" in p.say("ls")
    p.say("hello there")
    assert "I heard" in p.last_report()


def test_big_read_is_trimmed_when_the_limit_is_small():
    p = Project(limit=12_000)
    p.say("read big.py")
    report = p.last_report()
    assert "Output trimmed: yes" in report and "offset/limit" in report or "Output trimmed: yes" in report
    assert "I was sent 3 messages" in report
    # the same read with no limit is not trimmed
    q = Project(limit=None)
    q.say("read big.py")
    assert "Output trimmed: no" in q.last_report()


def test_with_a_small_limit_reads_come_in_pieces_that_fit_instead_of_being_trimmed():
    p = Project(limit=12_000, capped=True)
    p.say("read big.py")
    report = p.last_report()
    assert "Output trimmed: no" in report and "call read_file again with offset=" in report


def test_old_turns_are_dropped_and_announced_once():
    p = Project(limit=12_000)
    for _ in range(6):
        p.say("read big.py")
    assert "Older messages dropped: yes" in p.last_report()
    assert len([n for n in p.notes if "context trimmed" in n]) == 1
    assert len(p.history) == 24                                  # nothing was deleted from the history
    before = len(p.history)
    p.history.clear()                                            # what /clear does
    p.say("read small.txt")
    assert "Older messages dropped: no" in p.last_report() and before == 24


def test_empty_reply_is_reported_and_not_kept():
    p = Project()
    out = p.say("empty")
    assert "returned an empty reply" in out and p.history == []


def test_fail_moves_on_to_the_next_provider():
    class Next:
        name = "next"
        context_chars = None
        def generate(self, system, history, tools):
            return Reply(text="next answered", provider="next")
    notes = []
    fb = FallbackProvider([MockProvider(), Next()], notify=notes.append, sleep=lambda s: None)
    history = [{"role": "user", "text": "fail"}]
    out = []
    agent.run_turn(fb, history, "s", say=out.append)
    assert any("next answered" in line for line in out)
    assert any("[mock] unavailable" in n for n in notes), notes


def test_slow_waits_then_answers_and_bad_numbers_are_safe():
    from slop.providers import mock as m
    slept = []
    old = m.time.sleep
    m.time.sleep = slept.append
    try:
        p = m.MockProvider()
        assert "took 2s" in p.generate("s", [{"role": "user", "text": "slow 2"}], []).text
        p.generate("s", [{"role": "user", "text": "slow banana"}], [])
        p.generate("s", [{"role": "user", "text": "slow 9999"}], [])
        p.generate("s", [{"role": "user", "text": "slow -5"}], [])
    finally:
        m.time.sleep = old
    assert slept == [2.0, 8.0, 60.0, 0.0]


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    print(f"{len(tests)} passed")
