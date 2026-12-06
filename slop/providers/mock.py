"""An offline stand-in for a model, for trying SLOP without any API key or internet.

Use it with  PROVIDERS=mock  (optionally  MOCK_CONTEXT_CHARS=12000).  It is not smart: it
follows a few simple commands by making real tool calls, then tells you exactly how much of
the result it was sent. That makes it useful for checking the parts around the model:
context trimming, /context, /clear, approvals, the sandbox and failover.

    read <path>      -> read_file          grep <text>    -> grep (plain text)
    ls               -> list_files         run <command>  -> bash (asks you first)
    empty            -> an empty reply (what some small local models do)
    stream [seconds] -> a reply that arrives word by word over that time (default 3)
    halfway          -> starts a reply, then fails with a 503 (the next provider writes it again)
    slow [seconds]   -> waits (default 8, at most 60) before answering: to see the "waiting" line
    fail             -> raises a 503 error (to see failover to the next provider)
    anything else    -> a plain text answer
"""
from __future__ import annotations

import time

from . import context
from .base import Reply, ToolCall


class MockUnavailable(Exception):
    code = 503


class MockProvider:
    name = "mock"
    context_chars = None
    streams = True

    def generate(self, system: str, history: list[dict], tools: list[dict], on_text=None) -> Reply:
        last = history[-1] if history else {"role": "user", "text": ""}
        if last["role"] == "tool":
            return Reply(text=self._report(last, history), provider=self.name)
        text = (last.get("text") or "").replace(context.DROP_NOTE, "").strip()
        word, _, rest = text.partition(" ")
        word, rest = word.lower(), rest.strip()
        if text.lower().startswith("call the ping tool"):          # /providers test
            return self._call("ping", {"note": "pong"})
        if word == "fail":
            raise MockUnavailable("503 UNAVAILABLE (mock: you asked it to fail)")
        if word == "slow":
            try:
                wait = min(max(float(rest or 8), 0.0), 60.0)
            except ValueError:
                wait = 8.0
            time.sleep(wait)
            return Reply(text=f"(mock) that took {wait:g}s.", provider=self.name)
        if word in ("stream", "halfway"):
            return self._stream(word, rest, on_text)
        if word == "empty":
            return Reply(text="", provider=self.name)
        if word == "read" and rest:
            return self._call("read_file", {"path": rest})
        if word == "grep" and rest:
            return self._call("grep", {"pattern": rest, "literal": True})
        if word == "ls":
            return self._call("list_files", {})
        if word == "run" and rest:
            return self._call("bash", {"command": rest})
        return Reply(text=f"(mock) I heard: {text!r}. Try: read <file>, grep <text>, ls, "
                          "run <command>, slow, empty, fail.", provider=self.name)

    def _stream(self, word: str, rest: str, on_text) -> Reply:
        words = ("(mock) this reply arrives one word at a time, the way a real model "
                 "writes it, so you can watch it grow on the screen. ").split()
        try:
            total = min(max(float(rest or 3), 0.0), 60.0)
        except ValueError:
            total = 3.0
        sent = []
        for n, w in enumerate(words):
            if word == "halfway" and n == len(words) // 2:
                raise MockUnavailable("503 UNAVAILABLE (mock: the stream broke half-way)")
            piece = w + " "
            sent.append(piece)
            if on_text is not None:
                on_text(piece)
                time.sleep(total / len(words))
        return Reply(text="".join(sent), provider=self.name)

    def _call(self, name: str, args: dict) -> Reply:
        return Reply(text="", tool_calls=[ToolCall(name, args)], provider=self.name)

    def _report(self, tool_msg: dict, history: list[dict]) -> str:
        result = tool_msg.get("result") or ""
        trimmed = "yes" if "[output trimmed" in result else "no"
        dropped = "yes" if any(context.DROP_NOTE in (m.get("text") or "")
                               for m in history if m.get("role") == "user") else "no"
        tail = result[-70:].replace("\n", " ")
        return (f"(mock) {tool_msg.get('name')} gave me {len(result):,} characters. "
                f"Output trimmed: {trimmed}. Older messages dropped: {dropped}. "
                f"I was sent {len(history)} messages, {context.total(history):,} characters in all. "
                f"It ends: ...{tail}")
