"""Adapter for any OpenAI-compatible chat API (Groq, Cerebras, OpenRouter, Ollama, ...)."""
import json

from .base import Reply, ToolCall, _status
from .usage import parse_limits


def _stream_refused(exc) -> bool:
    """The server rejected the streaming request itself (a 400 that mentions streaming), so plain
    requests are used from then on."""
    return _status(exc) == 400 and "stream" in str(exc).lower()


class OpenAICompatProvider:
    def __init__(self, name, base_url, api_key, model, timeout=30, client=None, max_tokens=None,
                 headers=None, stream=True):
        self.name = name
        self.streams = bool(stream)   # reply text is handed over as it arrives (when the caller wants that)
        self.model = model
        self.base_url = base_url
        self.api_key = api_key
        self.max_tokens = max_tokens  # cap on one reply's length (stops runaway loops)
        if client is None:
            from openai import OpenAI  # imported here so the module loads without the SDK

            # max_retries=0: FallbackProvider owns the retry/backoff policy.
            client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=0,
                            default_headers=headers or None)
        self.client = client

    def _to_messages(self, system: str, history: list[dict]) -> list[dict]:
        msgs = [{"role": "system", "content": system}]
        for m in history:
            role = m["role"]
            if role == "user":
                msgs.append({"role": "user", "content": m["text"]})
            elif role == "tool":
                msgs.append({"role": "tool", "tool_call_id": m["id"], "content": m["result"]})
            else:  # assistant
                calls = m.get("tool_calls") or []
                text = m.get("text") or None
                if not calls and text is None:
                    continue
                msg = {"role": "assistant", "content": text}
                if calls:
                    msg["tool_calls"] = [
                        {
                            "id": c["id"],
                            "type": "function",
                            "function": {"name": c["name"], "arguments": json.dumps(c["args"])},
                        }
                        for c in calls
                    ]
                msgs.append(msg)
        return msgs

    def generate(self, system: str, history: list[dict], tools: list[dict], on_text=None) -> Reply:
        if on_text is not None and self.streams:
            try:
                return self._stream(system, history, tools, on_text)
            except Exception as exc:
                if not _stream_refused(exc):
                    raise
                self.streams = False          # this server cannot stream: plain requests from now on
        return self._plain(system, history, tools)

    def _stream(self, system, history, tools, on_text) -> Reply:
        """One streamed request: text goes to on_text piece by piece, tool calls and token counts are
        put together from the chunks. A pause between chunks is what the timeout measures."""
        extra = {"max_tokens": self.max_tokens} if self.max_tokens else {}
        completions = self.client.chat.completions
        raw_api = getattr(completions, "with_raw_response", None)
        send = raw_api.create if raw_api is not None else completions.create
        resp = send(
            model=self.model,
            messages=self._to_messages(system, history),
            tools=[{"type": "function", "function": t} for t in tools],
            stream=True,
            stream_options={"include_usage": True},
            **extra,
        )
        limits = None
        if raw_api is not None:
            limits = parse_limits(getattr(resp, "headers", None)) or None
            resp = resp.parse()
        parts, calls, counts, finish, seen = [], {}, None, None, False
        try:
            for chunk in resp:
                usage = getattr(chunk, "usage", None)
                if usage is not None and isinstance(getattr(usage, "prompt_tokens", None), int):
                    counts = (usage.prompt_tokens, int(getattr(usage, "completion_tokens", 0) or 0))
                choices = getattr(chunk, "choices", None) or []
                if not choices:
                    continue
                seen = True
                choice = choices[0]
                finish = getattr(choice, "finish_reason", None) or finish
                delta = getattr(choice, "delta", None)
                if delta is None:
                    continue
                piece = getattr(delta, "content", None)
                if piece:
                    parts.append(piece)
                    on_text(piece)
                for tc in getattr(delta, "tool_calls", None) or []:
                    _add_call_piece(calls, tc)
        finally:
            close = getattr(resp, "close", None)
            if callable(close):
                close()
        if not seen:
            raise RuntimeError("The model returned no choices.")
        text = "".join(parts)
        if finish == "length":
            text += "\n[reply was cut off at the max_tokens limit]"
        return Reply(text=text, tool_calls=_finish_calls(calls), provider=self.name, usage=counts,
                     limits=limits)

    def _plain(self, system: str, history: list[dict], tools: list[dict]) -> Reply:
        extra = {"max_tokens": self.max_tokens} if self.max_tokens else {}
        completions = self.client.chat.completions
        raw_api = getattr(completions, "with_raw_response", None)    # gives the headers (rate limits) too
        send = raw_api.create if raw_api is not None else completions.create
        resp = send(
            model=self.model,
            messages=self._to_messages(system, history),
            tools=[{"type": "function", "function": t} for t in tools],
            **extra,
        )
        limits = None
        if raw_api is not None:
            limits = parse_limits(getattr(resp, "headers", None)) or None
            resp = resp.parse()
        if not resp.choices:
            raise RuntimeError("The model returned no choices.")
        choice = resp.choices[0]
        msg = choice.message
        calls = []
        for tc in msg.tool_calls or []:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            calls.append(ToolCall(name=tc.function.name, args=args, id=tc.id))
        text = msg.content or ""
        if getattr(choice, "finish_reason", None) == "length":
            text += "\n[reply was cut off at the max_tokens limit]"
        usage = getattr(resp, "usage", None)
        counts = None
        if usage is not None and isinstance(getattr(usage, "prompt_tokens", None), int):
            counts = (usage.prompt_tokens, int(getattr(usage, "completion_tokens", 0) or 0))
        return Reply(text=text, tool_calls=calls, provider=self.name, usage=counts, limits=limits)


def _add_call_piece(calls: dict, tc) -> None:
    """Add one streamed tool-call fragment. Servers send a call in pieces (name first, then the
    arguments bit by bit) or whole; a new id at an index that already has a call starts another call."""
    fn = getattr(tc, "function", None)
    key = getattr(tc, "index", None)
    key = len(calls) if key is None else key
    call_id = getattr(tc, "id", None) or ""
    entry = calls.get(key)
    if entry and call_id and entry["id"] and call_id != entry["id"]:
        key = max(calls) + 1
        entry = None
    if entry is None:
        entry = calls[key] = {"id": "", "name": "", "args": ""}
    entry["id"] = entry["id"] or call_id
    name = getattr(fn, "name", None) if fn is not None else None
    if name and not entry["name"]:
        entry["name"] = name
    args = getattr(fn, "arguments", None) if fn is not None else None
    if args:
        entry["args"] += args


def _finish_calls(calls: dict) -> list:
    out = []
    for n, key in enumerate(sorted(calls)):
        entry = calls[key]
        if not entry["name"]:
            continue
        try:
            args = json.loads(entry["args"] or "{}")
        except json.JSONDecodeError:
            args = {}
        out.append(ToolCall(name=entry["name"], args=args, id=entry["id"] or f"call_{n}"))
    return out
