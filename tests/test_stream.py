"""Tests for streamed replies: chunks put together, tool calls in pieces, failover half-way,
what the agent shows. Fake clients and providers only (no network, no SDK).

Run:  python tests/test_stream.py     (or: pytest)
"""
import contextlib
import io
import sys
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from slop import agent  # noqa: E402
from slop.providers.base import Reply  # noqa: E402
from slop.providers.fallback import FallbackProvider  # noqa: E402
from slop.providers.openai_compat import OpenAICompatProvider  # noqa: E402
from slop.providers.waiting import Waiter  # noqa: E402


def chunk(content=None, calls=None, finish=None, usage=None, choices=True):
    delta = NS(content=content, tool_calls=calls)
    return NS(choices=[NS(delta=delta, finish_reason=finish)] if choices else [], usage=usage)


def piece(index, id=None, name=None, args=None):
    return NS(index=index, id=id, function=NS(name=name, arguments=args))


class Stream:
    def __init__(self, chunks, fail_after=None):
        self.chunks, self.fail_after, self.closed = chunks, fail_after, False

    def __iter__(self):
        for n, c in enumerate(self.chunks):
            if self.fail_after is not None and n == self.fail_after:
                raise TimeoutError("no data")
            yield c

    def close(self):
        self.closed = True


def client(stream, raw_headers=None, seen=None):
    def create(**kw):
        if seen is not None:
            seen.append(kw)
        if isinstance(stream, Exception):
            raise stream
        return stream
    if raw_headers is None:
        return NS(chat=NS(completions=NS(create=create)))
    raw = lambda **kw: NS(headers=raw_headers, parse=lambda: create(**kw))   # noqa: E731
    return NS(chat=NS(completions=NS(with_raw_response=NS(create=raw))))


def provider(fake_client, **kw):
    return OpenAICompatProvider("groq", "http://x", "k", "m", client=fake_client, **kw)


def test_text_arrives_in_pieces_and_the_reply_has_all_of_it():
    got, seen, s = [], [], Stream([chunk("Hel"), chunk("lo"), chunk(None, finish="stop"),
                                    chunk(choices=False, usage=NS(prompt_tokens=50, completion_tokens=7))])
    r = provider(client(s, seen=seen)).generate("s", [{"role": "user", "text": "hi"}], [], on_text=got.append)
    assert got == ["Hel", "lo"] and r.text == "Hello" and r.usage == (50, 7) and r.provider == "groq"
    assert seen[0]["stream"] is True and seen[0]["stream_options"] == {"include_usage": True}
    assert s.closed


def test_no_callback_means_a_plain_request():
    seen = []
    plain = NS(choices=[NS(message=NS(content="x", tool_calls=None), finish_reason="stop")], usage=None)
    r = provider(client(plain, seen=seen)).generate("s", [], [])
    assert r.text == "x" and "stream" not in seen[0]


def test_tool_calls_are_put_together_from_pieces():
    s = Stream([chunk(calls=[piece(0, "c1", "read_file", '{"pa')]), chunk(calls=[piece(0, None, None, 'th": "a.py"}')]),
                chunk(calls=[piece(1, "c2", "grep", '{"pattern": "x"}')]), chunk(finish="tool_calls")])
    r = provider(client(s)).generate("s", [], [], on_text=lambda t: None)
    assert [(c.name, c.args, c.id) for c in r.tool_calls] == [
        ("read_file", {"path": "a.py"}, "c1"), ("grep", {"pattern": "x"}, "c2")]


def test_whole_calls_without_an_index_and_without_an_id():
    s = Stream([chunk(calls=[piece(None, "a", "list_files", "{}")]), chunk(calls=[piece(None, "b", "glob", '{"pattern": "*.py"}')])])
    r = provider(client(s)).generate("s", [], [], on_text=lambda t: None)
    assert [(c.name, c.id) for c in r.tool_calls] == [("list_files", "a"), ("glob", "b")]
    s = Stream([chunk(calls=[piece(0, None, "list_files", None)])])
    r = provider(client(s)).generate("s", [], [], on_text=lambda t: None)
    assert r.tool_calls[0].args == {} and r.tool_calls[0].id        # a call with no id still gets one


def test_broken_argument_json_gives_empty_arguments_like_a_plain_reply():
    s = Stream([chunk(calls=[piece(0, "c", "read_file", '{"path": ')])])
    assert provider(client(s)).generate("s", [], [], on_text=lambda t: None).tool_calls[0].args == {}


def test_a_cut_off_reply_says_so_after_the_streamed_text():
    r = provider(client(Stream([chunk("abc"), chunk(finish="length")]))).generate("s", [], [], on_text=lambda t: None)
    assert r.text == "abc\n[reply was cut off at the max_tokens limit]"


def test_rate_limit_headers_are_kept_while_streaming():
    headers = {"x-ratelimit-limit-tokens": "8000", "x-ratelimit-remaining-tokens": "1500"}
    r = provider(client(Stream([chunk("a")]), raw_headers=headers)).generate("s", [], [], on_text=lambda t: None)
    assert r.limits["tokens"]["remaining"] == 1500 and r.text == "a"


def test_a_stream_with_no_choices_is_an_error_and_a_broken_stream_closes():
    try:
        provider(client(Stream([chunk(choices=False)]))).generate("s", [], [], on_text=lambda t: None)
    except RuntimeError as e:
        assert "no choices" in str(e)
    else:
        raise AssertionError("expected an error")
    s = Stream([chunk("a"), chunk("b")], fail_after=1)
    got = []
    try:
        provider(client(s)).generate("s", [], [], on_text=got.append)
    except TimeoutError:
        pass
    else:
        raise AssertionError("the error must reach the caller")
    assert got == ["a"] and s.closed


def test_a_server_that_refuses_streaming_is_asked_plainly_from_then_on():
    class BadRequest(Exception):
        status_code = 400

    plain = NS(choices=[NS(message=NS(content="ok", tool_calls=None), finish_reason="stop")], usage=None)
    seen, calls = [], []

    def create(**kw):
        calls.append(kw)
        if kw.get("stream"):
            raise BadRequest("Error code: 400 - stream_options is not supported")
        return plain
    p = provider(NS(chat=NS(completions=NS(create=create))))
    assert p.streams
    assert p.generate("s", [], [], on_text=seen.append).text == "ok" and not p.streams
    p.generate("s", [], [], on_text=seen.append)
    assert [bool(c.get("stream")) for c in calls] == [True, False, False]     # asked once, then plain


def test_other_errors_while_streaming_are_not_taken_for_a_refusal():
    class Busy(Exception):
        status_code = 503
    p = provider(client(Busy("overloaded")))
    try:
        p.generate("s", [], [], on_text=lambda t: None)
    except Busy:
        pass
    else:
        raise AssertionError("expected the error")
    assert p.streams


def test_stream_can_be_turned_off_per_provider():
    assert not provider(client(Stream([])), stream=False).streams


# --- failover ----------------------------------------------------------------------------------

class Streaming:
    streams = True

    def __init__(self, name, pieces, error=None):
        self.name, self.model, self.pieces, self.error = name, "m", pieces, error

    def generate(self, system, history, tools, on_text=None):
        for p in self.pieces:
            on_text(p)
        if self.error:
            raise self.error
        return Reply(text="".join(self.pieces), provider=self.name)


class Plain:
    def __init__(self, name, text="plain"):
        self.name, self.model, self._text = name, "m", text

    def generate(self, system, history, tools):                # no on_text: must not be passed one
        return Reply(text=self._text, provider=self.name)


class Sink:
    def __init__(self):
        self.got, self.discarded = [], 0

    def __call__(self, piece):
        self.got.append(piece)

    def discard(self):
        self.discarded += 1


def chain(*providers):
    return FallbackProvider(list(providers), notify=lambda *_: None, sleep=lambda s: None)


def test_the_chain_streams_when_any_provider_can():
    assert chain(Plain("a"), Streaming("b", [])).streams and not chain(Plain("a")).streams


def test_a_failure_after_some_text_discards_it_and_the_next_provider_starts_over():
    sink = Sink()
    first = Streaming("a", ["par", "tial"], error=RuntimeError("503 overloaded"))
    r = chain(first, Streaming("b", ["whole ", "answer"])).generate("s", [], [], on_text=sink)
    assert r.text == "whole answer" and r.provider == "b"
    assert sink.got == ["par", "tial", "whole ", "answer"] and sink.discarded == 1


def test_a_failure_before_any_text_discards_nothing():
    sink = Sink()
    chain(Streaming("a", [], error=RuntimeError("503 overloaded")), Streaming("b", ["ok"])).generate(
        "s", [], [], on_text=sink)
    assert sink.got == ["ok"] and sink.discarded == 0


def test_switched_to_is_said_before_the_streamed_text_not_after():
    events = []
    fb = FallbackProvider([Streaming("a", ["a1"]), Streaming("b", ["x", "y"])],
                          notify=lambda m: events.append("note:" + m.strip()), sleep=lambda s: None)
    fb.generate("s", [], [], on_text=lambda p: events.append("text:" + p))
    assert events == ["text:a1"]                                  # the first provider to answer: nothing to say
    events.clear()
    fb.providers[0].error = RuntimeError("503 down")              # now a fails before any text and b answers
    fb.generate("s", [], [], on_text=lambda p: events.append("text:" + p))
    assert [e for e in events if "switched" in e] == ["note:[switched to b]"]      # said once
    assert events.index("note:[switched to b]") < events.index("text:x")


def test_a_provider_that_cannot_stream_is_called_the_old_way():
    sink = Sink()
    r = chain(Plain("a", "all at once")).generate("s", [], [], on_text=sink)
    assert r.text == "all at once" and sink.got == []


def test_without_a_callback_nothing_changes():
    assert chain(Plain("a")).generate("s", [], []).text == "plain"


# --- what the agent shows ----------------------------------------------------------------------

class Live:
    streams = True
    name = "live"

    def __init__(self, pieces, calls=None, text=None):
        self.pieces, self.calls, self.text = pieces, calls or [], text
        self.current = "live"

    def generate(self, system, history, tools, on_text=None):
        for p in self.pieces:
            on_text(p)
        text = "".join(self.pieces) if self.text is None else self.text
        return Reply(text=text, tool_calls=self.calls, provider="live")


def run(provider, **kw):
    out, lines = io.StringIO(), []
    history = [{"role": "user", "text": "hi"}]
    with contextlib.redirect_stdout(out):
        agent.run_turn(provider, history, "s", say=lines.append, **kw)
    return out.getvalue(), lines, history


def test_streamed_text_is_shown_once_as_it_arrives_and_stored_whole():
    shown, lines, history = run(Live(["Hel", "lo ", "there"]))
    assert shown == "\nHello there\n"                                 # not printed a second time by say()
    assert not any("Hello" in str(x) for x in lines) and any("(live," in str(x) for x in lines)
    assert history[-1]["text"] == "Hello there"


def test_streamed_text_is_made_safe_piece_by_piece():
    shown, _, _ = run(Live(["a\x1b[2Jb", "c d"]))
    assert "\x1b" not in shown and " " not in shown and "a" in shown and "c d" in shown


def test_the_cut_off_note_is_shown_after_the_streamed_text():
    shown, _, _ = run(Live(["abc"], text="abc\n[reply was cut off at the max_tokens limit]"))
    assert shown == "\nabc\n[reply was cut off at the max_tokens limit]\n"


def test_a_streaming_provider_that_sent_no_text_prints_the_reply_as_before():
    shown, lines, _ = run(Live([], text="whole reply"))
    assert shown == "" and any("whole reply" in str(x) for x in lines)


def test_the_waiting_line_is_hidden_when_text_starts():
    streamer = agent.Streamer(write=lambda s: None)
    w = Waiter(lambda: "x", first=0.0, tty=True, out=io.StringIO())
    streamer.on_first = w.quiet
    with w:
        assert not w._stop.is_set()
        streamer("a")
        assert w._stop.is_set()


def test_discard_and_interrupt_leave_the_line_in_order():
    out = []
    s = agent.Streamer(write=out.append)
    s("abc")
    s.discard()
    assert "dropped" in out[-1] and not s.started and s.shown == ""
    s("xyz")
    s.interrupted()
    assert out[-1] == "\n"
    idle = agent.Streamer(write=out.append)
    n = len(out)
    idle.discard()
    idle.interrupted()
    assert len(out) == n                                              # nothing was shown: nothing to tidy


class Dies(Live):
    def generate(self, system, history, tools, on_text=None):
        on_text("half a sent")
        raise KeyboardInterrupt


def test_ctrl_c_mid_stream_ends_the_line_and_forgets_the_message():
    out, history = io.StringIO(), [{"role": "user", "text": "hi"}]
    with contextlib.redirect_stdout(out):
        try:
            agent.run_turn(Dies([]), history, "s", say=lambda *_: None)
        except KeyboardInterrupt:
            pass
    assert out.getvalue().endswith("half a sent\n") and history == []


def test_the_mock_provider_streams_and_can_fail_half_way():
    from slop.providers.mock import MockProvider
    mock = MockProvider()
    sink = Sink()
    r = mock.generate("s", [{"role": "user", "text": "stream 0"}], [], on_text=sink)
    assert r.text == "".join(sink.got) and len(sink.got) > 5
    sink = Sink()
    first = FallbackProvider([MockProvider(), Plain("b", "second answer")], notify=lambda *_: None, sleep=lambda s: None)
    r = first.generate("s", [{"role": "user", "text": "halfway"}], [], on_text=sink)
    assert r.text == "second answer" and sink.discarded == 1 and sink.got        # some text was shown, then dropped
    plain = mock.generate("s", [{"role": "user", "text": "hello"}], [], on_text=sink)
    assert "I heard" in plain.text                                              # other commands are unchanged


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    print(f"{len(tests)} passed")
