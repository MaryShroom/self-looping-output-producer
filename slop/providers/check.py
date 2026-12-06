"""A tiny live request to one provider: can SLOP reach it, and does the model make a tool call?
Used by `/providers test`. It talks to the provider directly (no retries, no failover)."""
import time

from .base import describe_error, is_payment_required

PROBE_TOOL = {
    "name": "ping",
    "description": "Call this tool to confirm that tool calling works.",
    "parameters": {
        "type": "object",
        "properties": {"note": {"type": "string", "description": "any short text"}},
    },
}
PROBE_HISTORY = [{"role": "user", "text": "Call the ping tool now. Do not answer in words."}]
PROBE_SYSTEM = "You are a connection test. When asked, call the tool you are given."


def probe(provider) -> dict:
    """Returns {name, model, ok, reached, seconds, tool_call, detail, payment}."""
    started = time.monotonic()
    result = {"name": provider.name, "model": getattr(provider, "model", None), "ok": False,
              "reached": False, "seconds": 0.0, "tool_call": False, "detail": "", "payment": False}
    try:
        reply = provider.generate(PROBE_SYSTEM, list(PROBE_HISTORY), [PROBE_TOOL])
    except Exception as exc:                                  # whatever the SDK raises
        result["reached"], result["detail"] = describe_error(exc)
        result["payment"] = is_payment_required(exc)
        first = (str(exc).splitlines() or [""])[0]
        result["detail"] += ": " + "".join(c if c.isprintable() else "?" for c in first[:140])
    else:
        result["ok"] = result["reached"] = True
        result["tool_call"] = any(c.name == "ping" for c in reply.tool_calls)
        if not result["tool_call"]:
            text = "".join(c if c.isprintable() else "?" for c in (reply.text or "")[:60])
            result["detail"] = f"it answered in words instead of calling the tool: {text!r}"
    result["seconds"] = time.monotonic() - started
    return result
