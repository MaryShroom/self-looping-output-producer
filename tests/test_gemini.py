"""Tests for the Gemini adapter's placeholder thought signatures, with a stand-in for the Google SDK
(the real SDK is not needed, and nothing touches the network).

Run:  python tests/test_gemini.py     (or: pytest)
"""
import base64
import sys
import types as pytypes
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


# --- a minimal stand-in for google.genai -----------------------------------------------------

class _Obj:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class Part:
    def __init__(self, text=None, function_call=None, function_response=None,
                 thought_signature=None, thought=False):
        self.text, self.function_call, self.function_response = text, function_call, function_response
        self.thought_signature, self.thought = thought_signature, thought

    @classmethod
    def from_text(cls, text):
        return cls(text=text)

    @classmethod
    def from_function_call(cls, name, args):
        return cls(function_call=_Obj(name=name, args=args))

    @classmethod
    def from_function_response(cls, name, response):
        return cls(function_response=_Obj(name=name, response=response))


class Content:
    def __init__(self, role, parts):
        self.role, self.parts = role, parts


def _install_stub():
    types = pytypes.ModuleType("google.genai.types")
    for name in ("HttpOptions", "GenerateContentConfig", "Tool", "FunctionDeclaration",
                 "AutomaticFunctionCallingConfig"):
        setattr(types, name, lambda **kw: _Obj(**kw))
    types.Part, types.Content = Part, Content
    genai = pytypes.ModuleType("google.genai")
    genai.types = types
    genai.Client = lambda **kw: _Obj(models=_Obj(generate_content=None))
    google = pytypes.ModuleType("google")
    google.genai = genai
    sys.modules.update({"google": google, "google.genai": genai, "google.genai.types": types})


# Import the adapter against the stand-in, then put sys.modules back so other tests (and a real
# SDK, if installed) are not affected.
_NAMES = ("google", "google.genai", "google.genai.types", "slop.providers.gemini")
_saved = {n: sys.modules.get(n) for n in _NAMES}
_install_stub()
from slop.providers.gemini import GeminiProvider, PLACEHOLDER, placeholder_variants  # noqa: E402
for _n, _m in _saved.items():
    if _m is None:
        sys.modules.pop(_n, None)
    else:
        sys.modules[_n] = _m


class SignatureError(Exception):
    code = 400


class Server:
    """Stands in for Gemini: rejects tool calls lacking a signature the way the real API does."""

    def __init__(self, accept=None):
        self.accept = accept          # the placeholder bytes it accepts; None = accepts only none-needed
        self.sent = []

    def generate_content(self, model, contents, config):
        self.sent.append(contents)
        for c in contents:
            calls = [p for p in c.parts if p.function_call]
            if calls and c.role == "model" and not calls[0].thought_signature:
                raise SignatureError("400 INVALID_ARGUMENT. Function call is missing a thought_signature")
            if calls and calls[0].thought_signature not in (None, "real") and \
                    calls[0].thought_signature != self.accept:
                raise SignatureError("400 INVALID_ARGUMENT. Function call is missing a thought_signature")
        part = Part(text="ok")
        return _Obj(candidates=[_Obj(content=Content("model", [part]))], function_calls=[])


def provider(accept):
    p = GeminiProvider(api_key="k")
    p.client = _Obj(models=Server(accept))
    return p


FOREIGN = [
    {"role": "user", "text": "list"},
    {"role": "assistant", "text": "", "tool_calls": [
        {"id": "a", "name": "list_files", "args": {}}, {"id": "b", "name": "grep", "args": {"pattern": "x"}}],
     "raw": {"openrouter": object()}},
    {"role": "tool", "id": "a", "name": "list_files", "result": "x"},
    {"role": "tool", "id": "b", "name": "grep", "result": "y"},
]


def test_the_two_encodings_put_the_documented_text_on_the_wire_or_its_base64():
    plain, urlsafe = placeholder_variants()
    assert plain == PLACEHOLDER.encode()
    assert base64.urlsafe_b64encode(urlsafe).decode() == PLACEHOLDER      # wire string == docs string


def test_foreign_tool_calls_get_the_placeholder_on_the_first_call_only():
    p = provider(PLACEHOLDER.encode())
    contents = p._to_contents(FOREIGN, PLACEHOLDER.encode())
    calls = [x for c in contents for x in c.parts if x.function_call]
    assert [c.thought_signature for c in calls] == [PLACEHOLDER.encode(), None]
    assert len([c for c in contents if c.parts[0].function_response]) == 1   # results in one message


def test_without_a_placeholder_nothing_is_added():
    p = provider(None)
    calls = [x for c in p._to_contents(FOREIGN) for x in c.parts if x.function_call]
    assert all(c.thought_signature is None for c in calls)


def test_gemini_accepts_a_conversation_with_another_providers_tool_calls():
    p = provider(PLACEHOLDER.encode())
    assert p.generate("s", FOREIGN, []).text == "ok"
    assert len(p.client.models.sent) == 1 and p._variant == 0


def test_the_second_encoding_is_tried_and_remembered_when_the_first_is_refused():
    wire = placeholder_variants()[1]
    p = provider(wire)
    assert p.generate("s", FOREIGN, []).text == "ok"
    assert p._variant == 1 and len(p.client.models.sent) == 2
    p.generate("s", FOREIGN, [])                          # next request goes straight to the one that works
    assert len(p.client.models.sent) == 3


def test_if_neither_encoding_works_the_400_reaches_the_failover_logic():
    p = provider(b"something else")
    try:
        p.generate("s", FOREIGN, [])
    except Exception as e:
        from slop.providers.base import is_history_rejected
        assert is_history_rejected(e)
    else:
        raise AssertionError("expected the 400 to be raised")
    assert len(p.client.models.sent) == 2


def test_geminis_own_messages_are_sent_back_unchanged_with_no_placeholder():
    own = Content("model", [Part(function_call=_Obj(name="read_file", args={}), thought_signature="real")])
    history = [
        {"role": "user", "text": "read"},
        {"role": "assistant", "text": "", "tool_calls": [{"id": "a", "name": "read_file", "args": {}}],
         "raw": {"gemini": own}},
        {"role": "tool", "id": "a", "name": "read_file", "result": "x"},
    ]
    p = provider(None)
    assert not p._foreign_calls(history)
    p.generate("s", history, [])
    sent = p.client.models.sent[0]
    assert own in sent and own.parts[0].thought_signature == "real"


def test_text_only_history_and_a_mix_of_both_work():
    p = provider(PLACEHOLDER.encode())
    text_only = [{"role": "user", "text": "hi"}, {"role": "assistant", "text": "hello", "tool_calls": [], "raw": {}}]
    assert not p._foreign_calls(text_only) and p.generate("s", text_only, []).text == "ok"
    own = Content("model", [Part(function_call=_Obj(name="x", args={}), thought_signature="real")])
    mixed = FOREIGN + [{"role": "assistant", "text": "", "tool_calls": [{"id": "c", "name": "x", "args": {}}],
                        "raw": {"gemini": own}}, {"role": "tool", "id": "c", "name": "x", "result": "z"}]
    assert p._foreign_calls(mixed) and p.generate("s", mixed, []).text == "ok"
    assert own.parts[0].thought_signature == "real"


def test_a_resumed_session_with_lost_raw_data_is_treated_as_foreign():
    resumed = [dict(m, raw={}) if m["role"] == "assistant" else m for m in FOREIGN]
    assert provider(None)._foreign_calls(resumed)


def test_other_errors_are_not_swallowed():
    p = provider(PLACEHOLDER.encode())

    def boom(**kw):
        raise RuntimeError("network down")

    p.client.models.generate_content = boom
    try:
        p.generate("s", FOREIGN, [])
    except RuntimeError as e:
        assert "network down" in str(e)
    else:
        raise AssertionError("expected RuntimeError")


# --- streaming ---------------------------------------------------------------------------------------

def chunk(*parts, usage=None):
    return _Obj(candidates=[_Obj(content=Content("model", list(parts)))] if parts else [], usage_metadata=usage)


def usage(i, o, thoughts=0):
    return _Obj(prompt_token_count=i, candidates_token_count=o, thoughts_token_count=thoughts)


class StreamServer:
    """generate_content_stream: like the real SDK, nothing is sent (or refused) until the first read."""

    def __init__(self, chunks, accept=None, fail_after=None):
        self.chunks, self.accept, self.fail_after, self.sent = chunks, accept, fail_after, []

    def generate_content_stream(self, model, contents, config):
        self.sent.append(contents)

        def run():
            for c in contents:
                calls = [p for p in c.parts if p.function_call]
                if calls and c.role == "model" and calls[0].thought_signature not in (None, "real") \
                        and calls[0].thought_signature != self.accept:
                    raise SignatureError("400 INVALID_ARGUMENT. Function call is missing a thought_signature")
                if calls and c.role == "model" and not calls[0].thought_signature:
                    raise SignatureError("400 INVALID_ARGUMENT. Function call is missing a thought_signature")
            for n, ch in enumerate(self.chunks):
                if self.fail_after is not None and n == self.fail_after:
                    raise TimeoutError("no data")
                yield ch
        return run()


def streaming(chunks, **kw):
    p = GeminiProvider(api_key="k")
    p.client = _Obj(models=StreamServer(chunks, **kw))
    return p


def test_text_arrives_in_pieces_thoughts_stay_hidden_and_usage_comes_from_the_last_chunk():
    sig = Part(text="", thought_signature="real")
    chunks = [chunk(Part(text="thinking...", thought=True), usage=usage(10, 0)), chunk(Part(text="Hel")),
              chunk(Part(text="lo"), usage=usage(900, 12, thoughts=30)), chunk(sig, usage=usage(900, 12, thoughts=30))]
    got = []
    r = streaming(chunks).generate("s", [{"role": "user", "text": "hi"}], [], on_text=got.append)
    assert got == ["Hel", "lo"] and r.text == "Hello" and r.usage == (900, 42) and r.provider == "gemini"
    assert r.raw.role == "model" and len(r.raw.parts) == 4 and r.raw.parts[-1] is sig       # parts kept as received


def test_function_calls_are_collected_and_the_signature_part_is_kept_for_the_next_turn():
    call = Part.from_function_call("read_file", {"path": "a.py"})
    call.thought_signature = "real"
    r = streaming([chunk(Part(text="Reading it. ")), chunk(call, usage=usage(500, 20))]).generate(
        "s", [{"role": "user", "text": "hi"}], [], on_text=lambda t: None)
    assert [(c.name, c.args) for c in r.tool_calls] == [("read_file", {"path": "a.py"})]
    assert r.raw.parts[1] is call and r.raw.parts[1].thought_signature == "real" and r.text == "Reading it. "
    again = streaming([chunk(Part(text="done"))])
    history = [{"role": "user", "text": "hi"}, {"role": "assistant", "text": "", "tool_calls": [{"id": "x", "name": "read_file", "args": {}}], "raw": {"gemini": r.raw}},
               {"role": "tool", "id": "x", "name": "read_file", "result": "R"}]
    assert again.generate("s", history, [], on_text=lambda t: None).text == "done"
    assert again.client.models.sent[0][1] is r.raw                              # Gemini's own message goes back unchanged


def test_a_stream_with_no_candidates_is_an_error_and_a_broken_stream_reaches_the_caller():
    try:
        streaming([chunk(usage=usage(5, 0))]).generate("s", [{"role": "user", "text": "hi"}], [], on_text=lambda t: None)
    except RuntimeError as e:
        assert "no candidates" in str(e)
    else:
        raise AssertionError("expected an error")
    got = []
    try:
        streaming([chunk(Part(text="a")), chunk(Part(text="b"))], fail_after=1).generate(
            "s", [{"role": "user", "text": "hi"}], [], on_text=got.append)
    except TimeoutError:
        pass
    else:
        raise AssertionError("the error must reach the caller")
    assert got == ["a"]


def test_streaming_tries_the_second_placeholder_encoding_and_remembers_it():
    wire = placeholder_variants()[1]
    p = streaming([chunk(Part(text="ok"))], accept=wire)
    got = []
    assert p.generate("s", FOREIGN, [], on_text=got.append).text == "ok"
    assert p._variant == 1 and len(p.client.models.sent) == 2 and got == ["ok"]


def test_a_stream_that_is_refused_for_good_raises_and_nothing_is_shown():
    p = streaming([chunk(Part(text="ok"))], accept=b"neither")
    got = []
    try:
        p.generate("s", FOREIGN, [], on_text=got.append)
    except SignatureError:
        pass
    else:
        raise AssertionError("expected the refusal")
    assert got == []


def test_without_a_callback_or_with_streaming_off_the_plain_request_is_used():
    plain = provider(None)
    assert plain.streams and plain.generate("s", [{"role": "user", "text": "hi"}], []).text == "ok"
    off = GeminiProvider(api_key="k", stream=False)
    off.client = _Obj(models=Server(None))
    assert not off.streams
    got = []
    assert off.generate("s", [{"role": "user", "text": "hi"}], [], on_text=got.append).text == "ok" and got == []


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    print(f"{len(tests)} passed")
