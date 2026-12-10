"""Tests for the agent loop, using a scripted fake provider (no network).

Run:  python tests/test_agent.py     (or: pytest)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from slop import agent  # noqa: E402
from slop.providers.base import Reply, ToolCall  # noqa: E402


class Scripted:
    """Provider that returns the given replies in order (the last one repeats)."""

    name = "fake"

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = 0

    def generate(self, system, history, tools):
        reply = self.replies[min(self.calls, len(self.replies) - 1)]
        self.calls += 1
        return Reply(text=reply.get("text", ""), provider="fake",
                     tool_calls=[ToolCall(n, a) for n, a in reply.get("calls", [])])


def run(provider, **kw):
    history, out = [{"role": "user", "text": "go"}], []
    agent.run_turn(provider, history, "system", say=out.append, **kw)
    return history, out


def assert_well_formed(history):
    """Every tool call has exactly one result, and the history does not end on a tool result."""
    asked = [c["id"] for m in history if m["role"] == "assistant" for c in m.get("tool_calls", [])]
    answered = [m["id"] for m in history if m["role"] == "tool"]
    assert sorted(asked) == sorted(answered), (asked, answered)
    assert history[-1]["role"] == "assistant", history[-1]


def test_plain_answer_returns_immediately():
    p = Scripted({"text": "hello"})
    history, out = run(p)
    assert p.calls == 1 and [m["role"] for m in history] == ["user", "assistant"]
    assert any("hello" in line for line in out) and any("(fake," in line for line in out)


def test_max_steps_setting_is_read_when_the_turn_starts():
    import os
    saved = os.environ.pop("SLOP_MAX_STEPS", None)
    try:
        assert agent.max_steps() == agent.MAX_STEPS == 15
        for raw, expected in (("7", 7), ("1", 1), ("50", 50), ("0", 1), ("-3", 1), ("51", 50),
                              ("abc", 15), ("", 15), (" 9 ", 9)):
            os.environ["SLOP_MAX_STEPS"] = raw
            assert agent.max_steps() == expected, raw
        os.environ["SLOP_MAX_STEPS"] = "3"          # set after import, as main() does with .env
        p = Scripted(*[{"calls": [("list_files", {"path": "."})]}] * 10)
        history, out = run(p)
        assert p.calls == 3 and any("too many tool steps (3)" in line for line in out)
    finally:
        os.environ.pop("SLOP_MAX_STEPS", None)
        if saved is not None:
            os.environ["SLOP_MAX_STEPS"] = saved


def test_files_changed_in_a_turn_are_listed_by_slop_itself():
    p = Scripted({"calls": [("edit_file", {"path": "a.py"}), ("edit_file", {"path": "a.py"}),
                            ("write_file", {"path": "b.py"}), ("edit_file", {"path": "c.py"}),
                            ("read_file", {"path": "d.py"})]}, {"text": "I also fixed context.py"})
    results = {"a.py": "edited a.py", "b.py": "wrote b.py (3 bytes)", "c.py": "error: old_text not found", "d.py": "x"}
    _, out = run(p, run=lambda name, args: results[args["path"]])
    line = [x for x in out if "changed this turn" in x]
    assert len(line) == 1 and "a.py (edited)" in line[0] and "b.py (wrote)" in line[0], out
    assert "c.py" not in line[0] and "d.py" not in line[0] and "context.py" not in line[0]
    _, out = run(Scripted({"text": "nothing to do"}))
    assert not any("changed this turn" in x for x in out)


def test_tool_call_then_answer_shows_args_and_result_preview():
    p = Scripted({"calls": [("list_files", {"path": "."})]}, {"text": "done"})
    history, out = run(p)
    assert p.calls == 2 and [m["role"] for m in history] == ["user", "assistant", "tool", "assistant"]
    assert any(line.startswith("  -> list_files(") for line in out)
    assert any("    | " in line for line in out)          # the raw result excerpt is shown
    assert_well_formed(history)


def test_long_arguments_are_shortened_when_printed():
    p = Scripted({"calls": [("write_file", {"path": "x", "content": "A" * 500})]}, {"text": "ok"})
    _, out = run(p, run=lambda name, args: "error: pretend")      # do not really write
    shown = next(line for line in out if line.startswith("  -> write_file("))
    assert "A" * 100 not in shown and "…" in shown


def test_loop_stops_after_repeated_tool_errors():
    bad = {"calls": [("read_file", {"path": "x", "invented": "1"})]}
    p = Scripted(bad)                                         # keeps making the same mistake
    history, out = run(p)
    assert p.calls == 4                                       # not 15
    assert any("4 tool errors in a row" in line for line in out)
    assert_well_formed(history)


def test_a_success_resets_the_error_count():
    bad = {"calls": [("read_file", {"nope": 1})]}
    good = {"calls": [("list_files", {})]}
    p = Scripted(bad, bad, bad, good, bad, bad, bad, {"text": "finished"})
    history, out = run(p)
    assert p.calls == 8 and not any("tool errors in a row" in line for line in out)
    assert_well_formed(history)


def test_every_call_in_one_reply_gets_a_result_even_when_stopping():
    bad = {"calls": [("read_file", {"x": 1})] * 3}            # 3 failing calls in one reply
    p = Scripted(bad)
    history, out = run(p)
    assert_well_formed(history)                               # no orphaned tool calls
    assert any("tool errors in a row" in line for line in out)


def test_step_limit_ends_cleanly():
    p = Scripted({"calls": [("list_files", {})]})             # succeeds forever
    history, out = run(p)
    assert p.calls == agent.MAX_STEPS
    assert any("too many tool steps" in line for line in out)
    assert_well_formed(history)


def test_terminal_codes_in_the_models_reply_are_shown_not_obeyed():
    reply = {"text": "safe\x1b[2Jhidden\rX\x07\nsecond line\twith tab"}
    history, out = run(Scripted(reply))
    printed = "\n".join(out)
    for raw in ("\x1b", "\r", "\x07"):
        assert raw not in printed, repr(raw)
    assert "\\x1b[2J" in printed
    assert "\nsecond line\twith tab" in printed       # line breaks and tabs are kept
    assert history[-1]["text"] == reply["text"]        # what the model said is stored unchanged


def test_an_empty_first_reply_is_reported_and_leaves_no_trace():
    history, out = run(Scripted({"text": ""}))
    assert history == []                                   # the user's message is not kept either
    assert any("returned an empty reply" in line and "not kept" in line for line in out), out


def test_an_empty_reply_after_tools_ends_the_turn_cleanly():
    history, out = run(Scripted({"calls": [("read_file", {"path": "x"})]}, {"text": ""}),
                       run=lambda name, args: "contents")
    assert_well_formed(history)
    assert "empty reply" in history[-1]["text"] and history[-1]["tool_calls"] == []
    assert any("empty reply" in line for line in out)


def test_an_empty_reply_is_never_stored_in_the_history():
    history = [{"role": "user", "text": "hi"}]
    agent.run_turn(Scripted({"text": ""}), history, "s", say=lambda *_: None)
    assert not any(m["role"] == "assistant" and not m["text"] and not m["tool_calls"] for m in history)


class Failing(Scripted):
    """Answers like Scripted, but raises `error` on call number `fail_on` (1-based)."""
    def __init__(self, fail_on, error, *replies):
        super().__init__(*replies)
        self.fail_on, self.error = fail_on, error

    def generate(self, system, history, tools):
        if self.calls + 1 == self.fail_on:
            self.calls += 1
            raise self.error
        return super().generate(system, history, tools)


def test_a_total_failure_before_anything_happened_forgets_the_message():
    history = [{"role": "user", "text": "go"}]
    try:
        agent.run_turn(Failing(1, RuntimeError("All providers failed")), history, "s", say=lambda *_: None)
    except RuntimeError:
        pass
    else:
        raise AssertionError("the error must still reach the caller")
    assert history == []


def test_a_failure_after_tools_ran_closes_the_turn_cleanly():
    history = [{"role": "user", "text": "go"}]
    provider = Failing(2, RuntimeError("down"), {"calls": [("read_file", {"path": "x"})]})
    try:
        agent.run_turn(provider, history, "s", say=lambda *_: None, run=lambda n, a: "contents")
    except RuntimeError:
        pass
    assert_well_formed(history)
    assert "stopped" in history[-1]["text"] and history[-1]["tool_calls"] == []


def test_ctrl_c_while_waiting_for_the_model_leaves_a_usable_history():
    history = [{"role": "user", "text": "go"}]
    try:
        agent.run_turn(Failing(1, KeyboardInterrupt()), history, "s", say=lambda *_: None)
    except KeyboardInterrupt:
        pass
    assert history == []


def test_after_a_failed_turn_the_next_one_starts_cleanly():
    history = [{"role": "user", "text": "first"}]
    agent.run_turn(Scripted({"text": "ok"}), history, "s", say=lambda *_: None)
    history.append({"role": "user", "text": "second"})
    try:
        agent.run_turn(Failing(1, RuntimeError("x")), history, "s", say=lambda *_: None)
    except RuntimeError:
        pass
    assert [m["text"] for m in history] == ["first", "ok"]


TEXT_CALL = "Let me read more:<tool_call>\n<function=read_file>\n<parameter=path>\nx.py\n</parameter>\n</function>"


def test_a_tool_call_written_as_text_gets_one_correction_and_is_never_run():
    ran = []
    p = Scripted({"text": TEXT_CALL}, {"calls": [("list_files", {"path": "."})]}, {"text": "done"})
    history, out = run(p, run=lambda n, a: ran.append(n) or "ok")
    assert ran == ["list_files"]                                   # only the real call ran
    assert [m["role"] for m in history] == ["user", "assistant", "user", "assistant", "tool", "assistant"]
    assert history[2]["text"] == agent.TEXT_CALL_NUDGE
    assert any("wrote a tool call as text" in line for line in out)
    assert not any("<function=" in line for line in out)           # the junk is not shown
    assert_well_formed(history)


def test_the_correction_is_sent_once_per_turn():
    p = Scripted({"text": TEXT_CALL})                              # the model keeps doing it
    history, out = run(p)
    assert p.calls == 2 and [m["role"] for m in history] == ["user", "assistant", "user", "assistant"]
    assert any("<function=" in line for line in out)               # the second time it is shown as it is


def test_ordinary_text_about_tools_is_not_mistaken_for_a_text_call():
    assert not agent.wrote_call_as_text(Reply(text="Use read_file with an offset."))
    assert not agent.wrote_call_as_text(Reply(text=TEXT_CALL, tool_calls=[ToolCall("x", {})]))


def test_reads_are_sized_for_the_answering_provider_and_reset_afterwards():
    from slop import tools
    seen = []

    class Sized(Scripted):
        context_chars = 16000

        def context_limit(self):
            return self.context_chars

    p = Sized({"calls": [("list_files", {"path": "."})]}, {"text": "done"})
    run(p, run=lambda n, a: seen.append(tools.read_chars) or "ok")
    assert len(seen) == 1 and 7000 < seen[0] < 8000          # 80% of what is left of a 16000 limit
    assert tools.read_chars == tools.MAX_CHARS


BIG = "".join(f"line {i:04d} " + "x" * 40 + "\n" for i in range(1, 601))      # 600 lines, ~29k characters


def _with_file(text=BIG):
    import tempfile
    from slop import tools
    d = tempfile.TemporaryDirectory()
    old = tools.ROOT
    tools.ROOT = Path(d.name).resolve()
    (tools.ROOT / "big.py").write_text(text)
    real_cleanup = d.cleanup

    def cleanup():
        tools.ROOT = old
        real_cleanup()
    d.cleanup = cleanup
    return d


def test_a_long_read_is_continued_for_a_model_with_room_to_spare():
    from slop import tools
    d = _with_file()
    try:
        tools.read_chars = 20000
        first = tools.run_tool("read_file", {"path": "big.py"})
        assert "the file continues" in first
        out, say = None, []
        out = agent.finish_read({"path": "big.py"}, first, tools.run_tool, 40000, say.append)
        assert out.endswith("[lines 1-600, end of file]")           # one note, for the whole result
        lines = [x for x in out.splitlines() if x.startswith("line ")]
        assert len(lines) == 600 and lines == sorted(set(lines))      # nothing missing, nothing repeated
        assert any("read on automatically" in x for x in say)
    finally:
        tools.read_chars = tools.MAX_CHARS
        d.cleanup()


def test_the_continuation_stops_when_the_room_is_used_and_says_where_to_go_on():
    from slop import tools
    d = _with_file()
    try:
        tools.read_chars = 20000
        first = tools.run_tool("read_file", {"path": "big.py"})
        out = agent.finish_read({"path": "big.py"}, first, tools.run_tool, 26000, lambda *_: None)
        assert len(out) <= 26000 + 200
        n = int(out.rsplit("offset=", 1)[1].split(" ")[0])
        assert f"line {n - 1:04d}" in out and f"line {n:04d}" not in out
        assert out.rstrip().endswith("before you answer]") and "Only lines 1-" in out
    finally:
        tools.read_chars = tools.MAX_CHARS
        d.cleanup()


def test_the_continuation_leaves_short_reads_ranges_and_errors_alone():
    from slop import tools
    d = _with_file()
    try:
        tools.read_chars = 20000
        first = tools.run_tool("read_file", {"path": "big.py"})
        said = []
        assert agent.finish_read({"path": "big.py", "limit": 100}, first, tools.run_tool, 40000, said.append) == first
        assert agent.finish_read({"path": "x"}, "plain text", tools.run_tool, 40000, said.append) == "plain text"
        assert agent.finish_read({"path": "x"}, first, lambda n, a: "error: nope", 40000, said.append) == first
        assert said == []
    finally:
        tools.read_chars = tools.MAX_CHARS
        d.cleanup()


def test_the_agent_gives_a_limited_model_the_joined_file_in_one_result():
    from slop import tools

    class Roomy(Scripted):
        context_chars = 40000

        def context_limit(self):
            return self.context_chars

    d = _with_file("".join(f"line {i:04d} " + "x" * 40 + "\n" for i in range(1, 501)))   # ~24.5k: two pieces
    try:
        p = Roomy({"calls": [("read_file", {"path": "big.py"})]}, {"text": "done"})
        history, out = run(p)
        result = [m for m in history if m["role"] == "tool"][0]["result"]
        assert "line 0001" in result and "line 0500" in result and result.endswith("[lines 1-500, end of file]")
    finally:
        d.cleanup()


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    print(f"{len(tests)} passed")
