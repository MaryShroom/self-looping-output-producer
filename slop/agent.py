"""The agent loop: model -> tools -> model ... until the model answers without a tool call."""
import os
import re
import sys
import time

from slop import tools
from slop.providers import context, usage
from slop.providers.waiting import Waiter
from slop.tools import TOOL_SPECS, FailureStreak, format_preview, run_tool, visible_text


MAX_STEPS = 15      # default cap on tool round-trips per user message (SLOP_MAX_STEPS changes it)
MAX_ARG_CHARS = 60  # long argument values (file contents) are shortened when printed


def max_steps() -> int:
    """SLOP_MAX_STEPS (1-50), read when a turn starts so a value in .env counts too (.env is loaded
    after this module is imported). Not a number: the default."""
    try:
        value = int(os.environ.get("SLOP_MAX_STEPS", "").strip() or MAX_STEPS)
    except ValueError:
        return MAX_STEPS
    return min(max(value, 1), 50)


def _short_args(args) -> dict:
    if not isinstance(args, dict):
        return {"arguments": args}
    return {
        k: (v[:MAX_ARG_CHARS] + "…" if isinstance(v, str) and len(v) > MAX_ARG_CHARS else v)
        for k, v in args.items()
    }


def _stop(history: list[dict], say, message: str) -> None:
    """End the turn cleanly. The assistant note keeps the history well-formed: it must not
    end on tool results, or the next user message would break some providers."""
    say(f"({message})")
    history.append(
        {"role": "assistant", "text": f"(I stopped: {message}.)", "tool_calls": [], "raw": {}}
    )


def _empty(history: list[dict], say, provider: str) -> None:
    """The model sent nothing at all (no text, no tool call). Small local models do this.
    An empty answer is not kept: if it stayed in the history, the model would copy it."""
    if history and history[-1].get("role") == "user":
        history.pop()                     # nothing happened this turn: leave no trace of it
        say(f"({provider} returned an empty reply. Your message was not kept; try again, "
            "rephrase it, or use a larger model.)")
    else:                                 # tools already ran this turn: close it cleanly
        _stop(history, say, f"{provider} returned an empty reply")


def _abandon(history: list[dict], start: int) -> None:
    """The turn failed (every provider down, or Ctrl+C). Leave the history usable.
    Nothing happened yet: forget the user's message. Tools already ran: close the turn with a
    note, so the model knows what was done and the history does not end on a tool result."""
    if len(history) <= start:
        if history and history[-1].get("role") == "user":
            history.pop()
    else:
        history.append({"role": "assistant", "text": "(I stopped: the request failed part-way.)",
                        "tool_calls": [], "raw": {}})


def _write(text: str) -> None:
    sys.stdout.write(text)
    sys.stdout.flush()


class Streamer:
    """Shows reply text while it arrives. Passed to providers that stream as `on_text`.
    The text is made safe piece by piece (terminal escapes show as text, as for a whole reply)."""

    def __init__(self, write=_write):
        self.write = write
        self.on_first = None        # called once, before the first piece (hides the waiting line)
        self.shown = ""
        self.started = False

    def __call__(self, piece: str) -> None:
        if not piece:
            return
        if not self.started:
            self.started = True
            if self.on_first:
                self.on_first()
            self.write("\n")
        self.shown += piece
        self.write(visible_text(piece))

    def discard(self) -> None:
        """The provider failed part-way: what was shown is dropped, the next provider starts over."""
        if self.started:
            self.write("\n  [the partial reply above is dropped; it will be written again]\n")
        self.shown, self.started = "", False

    def interrupted(self) -> None:
        if self.started:
            self.write("\n")

    def end(self, text: str) -> bool:
        """The reply is complete. Shows what the provider added at the end (a cut-off note) and
        closes the line. False if nothing was streamed, so the caller prints the whole text."""
        if not self.started:
            return False
        rest = text[len(self.shown):] if text.startswith(self.shown) else ""
        self.write((visible_text(rest) if rest else "") + "\n")
        return True


TEXT_CALL_MARKERS = ("<tool_call>", "<function=", "<|tool_call")   # how some local models spell a call as text
TEXT_CALL_NUDGE = ("Your last message wrote a tool call as plain text, so nothing was run. "
                   "Call the tool through the tool-calling interface instead of writing it out.")


_MORE = re.compile(r"\n?\[Only lines (\d+)-(\d+) are shown and the file continues: call read_file again with offset=(\d+) before you answer\]$")
_END = re.compile(r"\[lines (\d+)-(\d+), end of file\]$")
MAX_PIECES = 6


def finish_read(args, result, run, budget, say=print):
    """If a read_file result stops short of the end of the file and the model's room allows more,
    read the next pieces for it. A small model that is handed half a file tends to explain
    that half and stop, ignoring the note about the rest. Skipped when the model chose a `limit`
    itself."""
    more = _MORE.search(result) if isinstance(result, str) and "limit" not in args else None
    if not more:
        return result
    start, text, pieces, last = int(more.group(1)), result[:more.start()], 1, result
    while pieces < MAX_PIECES and budget - len(text) >= 1000:
        more = _MORE.search(last)
        if not more:
            break
        tools.read_chars = min(tools.MAX_CHARS, budget - len(text))
        nxt = run("read_file", {**args, "offset": int(more.group(3))})
        if not isinstance(nxt, str) or nxt.startswith("error"):
            break
        tail = _MORE.search(nxt) or _END.search(nxt)
        text += "" if text.endswith("\n") else "\n"
        text += nxt[:tail.start()] if tail else nxt
        pieces += 1
        last = nxt
    if pieces == 1:
        return result
    if _MORE.search(last):
        m = _MORE.search(last)
        marker = (f"[Only lines {start}-{m.group(2)} are shown and the file continues: call read_file again "
                  f"with offset={m.group(3)} before you answer]")
    else:
        m = _END.search(last)
        marker = f"[lines {start}-{m.group(2)}, end of file]" if m else ""
    say(f"  [read on automatically: {pieces} pieces of the file were put together]")
    return text + marker


def wrote_call_as_text(reply) -> bool:
    return not reply.tool_calls and any(m in (reply.text or "") for m in TEXT_CALL_MARKERS)


def run_turn(provider, history: list[dict], system: str,
             tool_specs=TOOL_SPECS, run=run_tool, say=print) -> None:
    """One user message -> model, run any requested tools, repeat until done."""
    changed: dict[str, str] = {}

    def tracked(name, args):
        result = run(name, args)
        if name in ("write_file", "edit_file") and isinstance(result, str) and result.startswith(("wrote ", "edited ")):
            changed[(args or {}).get("path", "?")] = "wrote" if result.startswith("wrote ") else "edited"
        return result

    try:
        _run_turn(provider, history, system, tool_specs, tracked, say)
    finally:
        tools.read_chars = tools.MAX_CHARS
        if changed:
            # SLOP's own record, not the model's: a model can claim a change it never made.
            say("  changed this turn: " + ", ".join(f"{path} ({how})" for path, how in changed.items())
                + "  (check with git diff)")


def _run_turn(provider, history, system, tool_specs, run, say) -> None:
    streak = FailureStreak()
    start = len(history)
    nudged = False
    limit_steps = max_steps()
    for _ in range(limit_steps):
        started = time.monotonic()
        streamer = Streamer() if getattr(provider, "streams", False) else None
        try:
            with Waiter(getattr(provider, "waiting_label", None) or (lambda: getattr(provider, "current", None))) as waiter:
                if streamer:
                    streamer.on_first = waiter.quiet
                    reply = provider.generate(system, history, tool_specs, on_text=streamer)
                else:
                    reply = provider.generate(system, history, tool_specs)
        except (Exception, KeyboardInterrupt):
            if streamer:
                streamer.interrupted()
            _abandon(history, start)
            raise
        streamed = bool(streamer and streamer.end(reply.text))     # the text is already on screen
        say(f"  ({reply.provider}, {time.monotonic() - started:.1f}s{usage.reply_suffix(reply)})")
        if not reply.text and not reply.tool_calls:
            _empty(history, say, reply.provider)
            return
        history.append(reply.to_message())
        if wrote_call_as_text(reply) and not nudged:
            nudged = True       # once per turn: ask the model to use the real interface, never run the text
            say("  [the model wrote a tool call as text instead of making it; asking it to try again]")
            history.append({"role": "user", "text": TEXT_CALL_NUDGE})
            continue
        if reply.text and not streamed:
            # The model can repeat file contents, including terminal escape codes: show them
            # as text instead of letting them clear or redraw your screen.
            say(f"\n{visible_text(reply.text)}\n")
        if not reply.tool_calls:
            return
        too_many_errors = False
        limit = getattr(provider, "context_limit", None)
        budget = context.read_cap(limit() if limit else None, tools.MAX_CHARS, context.total(history))
        tools.read_chars = min(budget, tools.MAX_CHARS)      # fits the answering model
        for call in reply.tool_calls:  # every call gets a result, even when we stop after
            say(f"  -> {call.name}({_short_args(call.args)})")
            result = run(call.name, call.args)
            if call.name == "read_file" and budget > tools.MAX_CHARS:    # only a limited provider needs help
                result = finish_read(call.args, result, run, budget, say)
            tools.read_chars = min(budget, tools.MAX_CHARS)
            preview = format_preview(result)
            if preview:
                say(preview)
            history.append(
                {"role": "tool", "id": call.id, "name": call.name, "result": result}
            )
            too_many_errors = streak.record(result) or too_many_errors
        if too_many_errors:
            _stop(history, say, f"{streak.limit} tool errors in a row")
            return
    _stop(history, say, f"too many tool steps ({limit_steps}); type /continue to let it go on")
