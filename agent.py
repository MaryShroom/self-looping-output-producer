"""The agent loop: model -> tools -> model ... until the model answers without a tool call."""
import time

from providers.waiting import Waiter
from tools import TOOL_SPECS, FailureStreak, format_preview, run_tool, visible_text

MAX_STEPS = 15      # safety cap on tool round-trips per user message
MAX_ARG_CHARS = 60  # long argument values (file contents) are shortened when printed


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


def run_turn(provider, history: list[dict], system: str,
             tool_specs=TOOL_SPECS, run=run_tool, say=print) -> None:
    """One user message -> model, run any requested tools, repeat until done."""
    streak = FailureStreak()
    start = len(history)
    for _ in range(MAX_STEPS):
        started = time.monotonic()
        try:
            with Waiter(lambda: getattr(provider, "current", None)):
                reply = provider.generate(system, history, tool_specs)
        except (Exception, KeyboardInterrupt):
            _abandon(history, start)
            raise
        say(f"  ({reply.provider}, {time.monotonic() - started:.1f}s)")
        if not reply.text and not reply.tool_calls:
            _empty(history, say, reply.provider)
            return
        history.append(reply.to_message())
        if reply.text:
            # The model can repeat file contents, including terminal escape codes: show them
            # as text instead of letting them clear or redraw your screen.
            say(f"\n{visible_text(reply.text)}\n")
        if not reply.tool_calls:
            return
        too_many_errors = False
        for call in reply.tool_calls:  # every call gets a result, even when we stop after
            say(f"  -> {call.name}({_short_args(call.args)})")
            result = run(call.name, call.args)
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
    _stop(history, say, "too many tool steps")
