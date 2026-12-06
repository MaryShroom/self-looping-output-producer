"""What SLOP knows about how well a model can drive tools (read files, edit, run commands).

The rule is deliberately modest: a model whose name says it has fewer than 7 billion parameters
(for example qwen2.5:0.5b or llama3.2:1b) is flagged as weak, because models that small usually
call tools with wrong arguments, skip the call, or invent results. Nothing is claimed about
other models: use `/providers test` to see whether yours makes a tool call, and MODELS.md for
what has been tried.
"""
import re

WEAK_BELOW_BILLIONS = 7.0
_SIZE = re.compile(r"(?<![0-9a-z.])(\d+(?:\.\d+)?)([bm])(?![a-z0-9])", re.IGNORECASE)


def parameter_billions(model):
    """Size in billions of parameters read from a model name ('qwen2.5:0.5b' -> 0.5), or None.
    For names with several sizes (mixture-of-experts, '480b-a35b') the largest is used."""
    sizes = []
    for number, unit in _SIZE.findall(model or ""):
        sizes.append(float(number) / (1000 if unit.lower() == "m" else 1))
    return max(sizes) if sizes else None


def weak_note(provider):
    """A one-line warning when the provider's model is too small to use tools reliably."""
    model = getattr(provider, "model", None)
    size = parameter_billions(model)
    if size is None or size >= WEAK_BELOW_BILLIONS:
        return None
    return (f"{model} is a very small model ({size:g}B parameters): tool calls are often wrong or "
            "missing and its summaries cannot be trusted. Fine for testing the guard rails, "
            "not for real work")
