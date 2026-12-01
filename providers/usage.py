"""Token counts and what is left of a provider's limits, as the providers report them.

Counts come from each reply (prompt tokens in, completion tokens out). "What is left" comes from
rate-limit headers where a provider sends them (Groq, Cerebras) and from OpenRouter's key endpoint.
Gemini and Ollama report no remaining quota at all, so SLOP says so instead of guessing.
"""
import json
import re
import time
import urllib.request

LOW_SHARE = 0.2          # warn after a reply when this little of a limit is left
_UNIT = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0}
_PART = re.compile(r"(\d+(?:\.\d+)?)(ms|d|h|m|s)(?![a-z])", re.I)


def parse_duration(text) -> float | None:
    """'7.66s', '2m59.56s', '420ms', '86400' (seconds) -> seconds."""
    text = str(text).strip()
    try:
        return float(text)
    except ValueError:
        pass
    parts = _PART.findall(text)
    return sum(float(n) * _UNIT[u.lower()] for n, u in parts) if parts else None


def parse_limits(headers) -> dict:
    """x-ratelimit-{limit,remaining,reset}-<kind> headers -> {kind: {"limit", "remaining", "reset"}}."""
    found: dict[str, dict] = {}
    try:
        items = list(headers.items())
    except AttributeError:
        return found
    for name, value in items:
        m = re.fullmatch(r"x-ratelimit-(limit|remaining|reset)(?:-(.+))?", str(name).lower())
        if not m:
            continue
        what, kind = m.group(1), m.group(2) or "requests"
        if what == "reset":
            number = parse_duration(value)
        else:
            try:
                number = int(float(str(value)))
            except ValueError:
                number = None
        if number is not None:
            found.setdefault(kind, {})[what] = number
    return {k: v for k, v in found.items() if "remaining" in v}


def tokens(n) -> str:
    return f"{int(n):,}"


def low_note(limits) -> str:
    """'only 800 of 6,000 tokens left' for the tightest limit that is nearly used up, else ''."""
    worst = None
    for kind, v in (limits or {}).items():
        if v.get("limit") and v["remaining"] / v["limit"] < LOW_SHARE:
            ratio = v["remaining"] / v["limit"]
            if worst is None or ratio < worst[0]:
                worst = (ratio, kind, v)
    if worst is None:
        return ""
    _, kind, v = worst
    return f"only {tokens(v['remaining'])} of {tokens(v['limit'])} {kind.replace('-', ' per ')} left"


def reply_suffix(reply) -> str:
    """For the line printed after each reply: ', 5,200 in / 310 out tokens' (plus a low-limit warning)."""
    usage = getattr(reply, "usage", None)
    out = f", {tokens(usage[0])} in / {tokens(usage[1])} out tokens" if usage else ""
    note = low_note(getattr(reply, "limits", None))
    return out + (f", {note}" if note else "")


def _ago(seconds: float) -> str:
    return f"{seconds:.0f}s" if seconds < 90 else f"{seconds / 60:.0f} min"


class Ledger:
    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self.rows: dict[str, dict] = {}
        self.fixed_chars = 0          # system prompt + tool list, as last sent

    def record(self, name, reply, fixed_chars=0) -> None:
        row = self.rows.setdefault(name, {"calls": 0, "counted": 0, "in": 0, "out": 0, "limits": None, "min_in": None})
        row["calls"] += 1
        usage = getattr(reply, "usage", None)
        if usage:
            row["counted"] += 1
            row["in"] += int(usage[0])
            row["out"] += int(usage[1])
            row["min_in"] = int(usage[0]) if row["min_in"] is None else min(row["min_in"], int(usage[0]))
        limits = getattr(reply, "limits", None)
        if limits:
            row["limits"] = (self._clock(), limits)
        self.fixed_chars = fixed_chars or self.fixed_chars

    def report(self, extra=None) -> str:
        """`extra` maps a provider name to extra lines (e.g. OpenRouter's key status)."""
        if not self.rows:
            return "No requests yet this session."
        lines = ["Tokens used this session, as the providers report them:"]
        total_in = total_out = counted = 0
        for name, r in self.rows.items():
            if r["counted"]:
                lines.append(f"  {name:<11} {r['calls']:>3} requests   {tokens(r['in']):>10} in   {tokens(r['out']):>9} out")
            else:
                lines.append(f"  {name:<11} {r['calls']:>3} requests   (this provider gives no token counts)")
            total_in += r["in"]
            total_out += r["out"]
            counted += r["counted"]
        if len(self.rows) > 1 and counted:
            lines.append(f"  {'all':<11} {sum(r['calls'] for r in self.rows.values()):>3} requests   "
                         f"{tokens(total_in):>10} in   {tokens(total_out):>9} out")
        many = {n: r for n, r in self.rows.items() if r["counted"] >= 2}
        seen_in = sum(r["in"] for r in many.values())
        if many and seen_in:
            # The smallest request a provider saw is almost only the fixed part (system prompt + tool list),
            # counted in that provider's own tokens. A provider with one request has no "smallest", so it is left out.
            fixed = {n: r["min_in"] for n, r in many.items()}
            spent = sum(r["counted"] * r["min_in"] for r in many.values())
            share = min(100, int(100 * spent / seen_in))
            each = ", ".join(f"{n} {tokens(v)}" for n, v in fixed.items())
            lines.append(f"The system prompt and tool list go out with every request (at least: {each} tokens), "
                         f"roughly {share}% of the input above.")
        lines.append("What is left at the provider:")
        now = self._clock()
        for name, r in self.rows.items():
            if r["limits"]:
                when, limits = r["limits"]
                age = now - when
                parts = []
                for kind, v in limits.items():
                    part = f"{kind.replace('-', ' per ')}: {tokens(v['remaining'])}"
                    if v.get("limit"):
                        part += f" of {tokens(v['limit'])}"
                    part += " left"
                    if "reset" in v:
                        left = v["reset"] - age
                        part += f" (back to full in {_ago(left)})" if left > 0 else " (should have reset by now)"
                    parts.append(part)
                lines.append(f"  {name:<11} " + "; ".join(parts) + f"   [as of {_ago(age)} ago]")
            elif extra and extra.get(name):
                lines += [f"  {name:<11} {x}" for x in extra[name]]
            elif name in ("gemini", "ollama", "mock"):
                why = {"gemini": "the Gemini API does not say how much quota is left; /providers why gemini shows the last quota error",
                       "ollama": "local: no quota",
                       "mock": "offline test provider"}[name]
                lines.append(f"  {name:<11} {why}")
            else:
                lines.append(f"  {name:<11} not reported by this provider")
        return "\n".join(lines)


def openrouter_status(api_key, base_url="https://openrouter.ai/api/v1", timeout=4.0, opener=urllib.request.urlopen):
    """Lines about the key's free-model requests and spending, from GET /key. Best effort."""
    if not api_key:
        return []
    try:
        req = urllib.request.Request(base_url.rstrip("/") + "/key", headers={"Authorization": f"Bearer {api_key}"})
        with opener(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode()).get("data") or {}
    except Exception:
        return ["could not ask OpenRouter for the key's status right now"]
    lines = []
    free = data.get("free_model_daily_requests")
    if isinstance(free, dict) and "remaining" in free:
        lines.append(f"free-model requests today (UTC): {tokens(free['remaining'])} of {tokens(free.get('limit', 0))} left")
    if data.get("limit_remaining") is not None:
        lines.append(f"this key's spending cap left (set in the OpenRouter console): ${float(data['limit_remaining']):.2f}")
    if data.get("usage_daily") is not None:
        lines.append(f"spent today: ${float(data['usage_daily']):.4f}")
    return lines or ["OpenRouter gave no quota details for this key"]
