"""Try providers in order; retry transient errors, then fail over to the next.

Error handling per provider:
  - timeout:                       local Ollama: not retried (a repeat only starts the slow request over);
                                   an online provider that is the last one left: retried once (overload often
                                   clears at once); with another provider left: fail over
  - transient (503, ...), or a tool call the server could not read ("tool call validation failed"):
                                   fail over at once if another provider is left;
                                   the last provider is retried with backoff
                                   (a failed provider is skipped for 60s, doubling
                                   on repeat failures, up to 10 min)
  - rate limited (429):            fail over immediately; skipped for as long as the server asks
                                   ("try again in 7s", retryDelay), else for the cooldown above
  - daily quota used up (429 that says "per day"): skipped for an hour (SLOP_QUOTA_COOLDOWN), then
                                   tried again by itself; /providers retry <name> tries it sooner
  - misconfigured (401/403/404):   disabled for the rest of the session, fail over
  - 413 (request too large):       its request limit is lowered for the session and the same provider is asked
                                   again at once (up to 3 times); waiting could never help
  - 402 (needs credits):           skipped for the rest of the session
  - history it cannot continue:    Gemini rejecting another provider's tool calls (400
                                   "thought_signature"): skipped for the rest of the session
  - anything else (e.g. 400):      no retry, fail over (another model may cope)
If every provider fails but one will be free again within WAIT_MAX seconds (a per-minute rate
limit, say), SLOP waits for it and tries once more. Otherwise the last error is raised.
"""
import json
import math
import time

from . import context, models
from .waiting import notice
from .usage import Ledger
from .base import (
    Reply, _status, is_history_rejected, is_no_tool_support, is_payment_required, is_provider_fatal,
    is_malformed_call, is_quota_exhausted, is_rate_limited, is_timeout, is_transient, request_too_large, retry_after,
)

WAIT_MAX = 60.0      # (a per-minute limit is back within a minute) wait this long at most for a rate-limited provider instead of giving up
ERROR_CHARS = 2000   # how much of an error /providers why keeps


class AllFailed(RuntimeError):
    """Every provider failed (or is being skipped)."""


def _clean(text: str, limit: int = ERROR_CHARS) -> str:
    """Error text safe to print: no terminal codes, line breaks and tabs kept."""
    text = "".join(c if c.isprintable() or c in "\n\t" else "?" for c in text)
    return text if len(text) <= limit else text[:limit] + f" ... ({len(text) - limit} more characters)"


def _short(exc: Exception, limit: int = 160) -> str:
    """One-line description: type, status code if any, and the start of the message.
    With a large limit, the whole message (line breaks included)."""
    text = str(exc)
    lines = text.splitlines() or [""]
    code = _status(exc)
    head = f"{type(exc).__name__}" + (f" {code}" if code else "")
    body = text if limit > 1000 else lines[0][:limit]
    first = "".join(c if c.isprintable() or (limit > 1000 and c in "\n\t") else "?" for c in body)  # no terminal codes
    return f"{head}: {first}"


class FallbackProvider:
    name = "fallback"

    def __init__(
        self,
        providers,
        retries: int = 2,        # extra attempts per provider on transient errors
        base_delay: float = 1.0,  # backoff: 1s, 2s, 4s, ...
        cooldown: float = 60.0,   # skip a provider that just failed for this long...
        max_cooldown: float = 600.0,  # ...doubling on each repeat failure, up to this
        quota_cooldown: float = 3600.0,  # skip a provider whose DAILY quota is used up for this long
        notify=notice,
        sleep=time.sleep,
        clock=time.monotonic,
    ):
        if not providers:
            raise ValueError("FallbackProvider needs at least one provider")
        self.providers = list(providers)
        self.retries = retries
        self.base_delay = base_delay
        self.cooldown = cooldown
        self.max_cooldown = max_cooldown
        self.quota_cooldown = quota_cooldown
        self._quota: set[str] = set()   # providers currently skipped because their daily quota is gone
        self._fails: dict[str, int] = {}  # consecutive failures per provider
        self._notify = notify
        self._sleep = sleep
        self._clock = clock
        self._down_until: dict[str, float] = {}
        self._told: set[str] = set()       # cooling down because the server said when to come back
        self._disabled: dict[str, str] = {}  # name -> reason (bad key/model)
        self._last_used: str | None = None
        self._switch_told: str | None = None      # who "[switched to ...]" was already said for
        self.current: str | None = None      # who is being asked right now (for the wait line)
        self._trim_announced: dict[str, bool] = {}   # per provider: already told the user
        self._warned_small: set[str] = set()
        self._seen_len: dict[str, int] = {}
        self._errors: dict[str, tuple[float, str]] = {}   # last error per provider: (when, text)
        self._window_checked: set[str] = set()
        self.ledger = Ledger(clock)

    def _check_window(self, provider) -> None:
        """Once per session, after a local model has answered (so it is loaded): say if its context
        window is too small for what SLOP sends. Never lets a failed check break a reply."""
        local = getattr(provider, "local", None)
        if local is None or provider.name in self._window_checked:
            return
        try:
            if local.window() is None:
                return
            self._window_checked.add(provider.name)
            warning = local.window_warning(getattr(provider, "context_chars", None),
                                           getattr(provider, "max_tokens", None))
        except Exception:
            return
        if warning:
            self._notify(f"  [{provider.name}: {warning}]")

    def waiting_label(self):
        """Who is being waited for, for the waiting line (with a note while a local model loads)."""
        name = self.current
        provider = next((p for p in self.providers if p.name == name), None)
        note = getattr(getattr(provider, "local", None), "waiting_note", None)
        return f"{name}{note()}" if name and note else name

    def context_limit(self):
        """Request size limit of the provider that answered last (None: no limit or unknown)."""
        provider = next((p for p in self.providers if p.name == (self._last_used or self.current)), None)
        return getattr(provider, "context_chars", None)

    def last_error(self, name: str):
        """(seconds ago, full sanitized error text) for a provider's latest failure, or None."""
        if name not in self._errors:
            return None
        when, text = self._errors[name]
        return max(0.0, self._clock() - when), text

    def status(self) -> list[dict]:
        """One entry per provider, for /providers."""
        now = self._clock()
        return [{
            "name": p.name,
            "model": getattr(p, "model", None),
            "disabled": self._disabled.get(p.name),
            "cooldown": max(0.0, self._down_until.get(p.name, 0) - now),
            "quota": p.name in self._quota and self._down_until.get(p.name, 0) > now,
        } for p in self.providers]

    def reset(self, name: str | None = None) -> list[str]:
        """Forget every skip and cooldown (for one provider, or all). Returns the names that were
        being held back. A changed .env still needs a restart: providers keep the key they started with."""
        held = []
        for p in self.providers:
            if name not in (None, p.name):
                continue
            if p.name in self._disabled or self._down_until.get(p.name, 0) > self._clock():
                held.append(p.name)
            self._disabled.pop(p.name, None)
            self._down_until.pop(p.name, None)
            self._told.discard(p.name)
            self._fails.pop(p.name, None)
            self._quota.discard(p.name)
        return held

    def skip(self, name: str, reason: str) -> bool:
        """Leave a provider out for the rest of the session. False if there is no such provider."""
        if not any(p.name == name for p in self.providers):
            return False
        self._disabled[name] = reason
        return True

    def _lower_limit(self, provider, system, view, tools, factor):
        """The server said the request is too big (HTTP 413): lower this provider's request limit for the
        rest of the session, so it fits, and say so. Returns the new limit, or None if it cannot go lower."""
        size = len(system) + len(json.dumps(tools, default=str)) + context.total(view)
        current = getattr(provider, "context_chars", None) or size
        new = max(context.MIN_BUDGET, int(min(current, size) * factor))
        if new >= current and getattr(provider, "context_chars", None):
            return None
        provider.context_chars = new
        self._notify(f"  [{provider.name}: that request was too large for it; lowering its limit to "
                     f"{new:,} characters for this session ({provider.name.upper()}_CONTEXT_CHARS makes it permanent)]")
        return new

    def _announce_switch(self, provider) -> None:
        """Say "[switched to X]" once, when X is first heard from (for a streamed reply, that is before
        its text, so the note does not end up glued to the end of the answer)."""
        if self._last_used is not None and self._last_used != provider.name \
                and self._switch_told != provider.name:
            self._switch_told = provider.name
            weak = models.weak_note(provider)
            self._notify(f"  [switched to {provider.name}]" +
                         (f"  ! {provider.model} is a very small model: do not trust its answer" if weak else ""))

    def _order(self) -> list:
        """Healthy providers first (in configured order), cooling-down ones last.
        Providers disabled for a bad key/model are left out entirely."""
        now = self._clock()
        alive = [p for p in self.providers if p.name not in self._disabled]
        ready = [p for p in alive if self._down_until.get(p.name, 0) <= now]
        cooling = [p for p in alive if p not in ready]
        return ready + cooling

    def _fit(self, provider, system: str, history: list[dict], tools: list[dict]) -> list[dict]:
        """The history as this provider should see it: old long tool results stubbed (when keep_results
        is set for it), then shortened if it has a size limit."""
        history = context.age(history, getattr(provider, "keep_results", None))
        limit = getattr(provider, "context_chars", None)
        if not limit:
            return history
        overhead = len(system) + len(json.dumps(tools, default=str))
        room = limit - overhead
        if room < context.MIN_BUDGET and provider.name not in self._warned_small:
            self._warned_small.add(provider.name)
            self._notify(
                f"  [{provider.name}: its {limit:,}-character context limit is too small: the system "
                f"prompt and tool descriptions alone take about {overhead:,}. Using {context.MIN_BUDGET:,} "
                f"for the conversation anyway; set {provider.name.upper()}_CONTEXT_CHARS to "
                f"{overhead + 8000:,} or more]"
            )
        view, stats = context.fit(history, max(room, context.MIN_BUDGET))
        if len(history) < self._seen_len.get(provider.name, 0):
            self._trim_announced[provider.name] = False        # the conversation shrank (/clear)
        self._seen_len[provider.name] = len(history)
        if stats["dropped"] and not self._trim_announced.get(provider.name):
            self._trim_announced[provider.name] = True
            self._notify(
                f"  [context trimmed for {provider.name}: older messages are left out "
                f"to fit its {limit // 1000}k-character limit (see /context)]"
            )
        return view

    def _soonest(self):
        """(seconds, provider name) for the rate-limited provider that frees up first, or None. Only a
        cooldown the server asked for is worth waiting out; our own 60 s after an outage is not."""
        now = self._clock()
        waits = [(self._down_until[p.name] - now, p.name) for p in self.providers
                 if p.name not in self._disabled and p.name in self._down_until and p.name in self._told]
        return min(waits) if waits else None

    def _pause(self, seconds: float, name: str, why: str):
        seconds = max(0.0, seconds)
        self._notify(f"  [{why}; waiting {math.ceil(seconds)}s for {name}, then trying again]")
        self._sleep(seconds)

    @property
    def streams(self) -> bool:
        """True when at least one provider can hand over reply text as it arrives."""
        return any(getattr(p, "streams", False) for p in self.providers)

    def generate(self, system: str, history: list[dict], tools: list[dict], on_text=None) -> Reply:
        """`on_text(piece)` is called with the reply text as it arrives, by providers that stream. If a
        provider fails after some text was shown, on_text.discard() (when it has one) is called, and the
        next provider writes the reply again from the start."""
        if not self._order():
            reasons = "; ".join(f"{n}: {r}" for n, r in self._disabled.items())
            raise RuntimeError(
                f"No usable providers left ({reasons}). Check your .env, or restart SLOP to try again.")
        now = self._clock()
        if all(self._down_until.get(p.name, 0) > now for p in self.providers if p.name not in self._disabled):
            soon = self._soonest()
            if soon and soon[0] <= WAIT_MAX:
                self._pause(soon[0] + 0.5, soon[1], "every provider is cooling down")
        try:
            return self._once(system, history, tools, on_text)
        except AllFailed:
            soon = self._soonest()
            if soon is None or soon[0] > WAIT_MAX:
                raise
            self._pause(soon[0] + 0.5, soon[1], "every provider is rate limited")
            return self._once(system, history, tools, on_text)

    def _once(self, system: str, history: list[dict], tools: list[dict], on_text=None) -> Reply:
        order = self._order()
        last_exc: Exception | None = None
        for i, provider in enumerate(order):
            # Only retry (with backoff) when nothing else is left to try. With another
            # provider available, switching is faster than waiting on a struggling one.
            max_attempts = self.retries + 1 if i + 1 == len(order) else 1
            self.current = provider.name
            quota_hit = False
            view = self._fit(provider, system, history, tools)
            attempt, resized, timed_out, bad_call = -1, 0, False, False
            while attempt + 1 < max_attempts:
                attempt += 1
                shown = []
                try:
                    if on_text is not None and getattr(provider, "streams", False):
                        def emit(piece, provider=provider, shown=shown):
                            if not shown:
                                self._announce_switch(provider)    # before the text, not after it
                            shown.append(1)
                            on_text(piece)
                        reply = provider.generate(system, view, tools, on_text=emit)
                    else:
                        reply = provider.generate(system, view, tools)
                except Exception as exc:
                    if shown and getattr(on_text, "discard", None):
                        on_text.discard()
                    last_exc = exc
                    factor = request_too_large(exc)
                    if factor is not None and resized < 3:
                        new_limit = self._lower_limit(provider, system, view, tools, factor)
                        if new_limit:
                            resized += 1
                            attempt -= 1                      # asking again with a smaller request is not a retry
                            view = self._fit(provider, system, history, tools)
                            continue
                    self._errors[provider.name] = (self._clock(), _clean(f"{_short(exc, 10**6)}"))
                    if is_payment_required(exc):
                        self._disabled[provider.name] = "needs credits or a subscription"
                        self._notify(
                            f"  [{provider.name}] needs credits or a subscription ({_short(exc)}), "
                            "skipping it for this session")
                        break
                    if is_provider_fatal(exc):
                        self._disabled[provider.name] = _short(exc)
                        self._notify(
                            f"  [{provider.name}] disabled for this session "
                            f"({_short(exc)}) - check its key/model in .env"
                        )
                        break
                    if is_no_tool_support(exc):
                        model = getattr(provider, "model", None) or "this model"
                        self._disabled[provider.name] = f"{model} does not support tool calling"
                        self._notify(
                            f"  [{provider.name}] {model} does not support tool calling, and SLOP cannot work "
                            "without it: skipping it for this session. Pick another model (see MODELS.md)")
                        break
                    if is_history_rejected(exc):
                        self._disabled[provider.name] = (
                            "cannot continue a conversation that holds another provider's tool calls")
                        self._notify(
                            f"  [{provider.name}] can't continue this conversation after another "
                            "provider's tool calls, skipping it for this session")
                        break
                    if is_quota_exhausted(exc):
                        quota_hit = True
                        self._quota.add(provider.name)
                        hint = retry_after(exc)
                        pause = max(self.quota_cooldown, hint or 0)   # a longer hint wins; a short one may be per-minute
                        self._down_until[provider.name] = self._clock() + pause
                        self._told.discard(provider.name)
                        self._notify(
                            f"  [{provider.name}] daily quota used up ({_short(exc)}); skipping it for "
                            f"about {max(1, round(pause / 60))} minutes "
                            f"(/providers retry {provider.name} tries it sooner)")
                        break
                    if not is_transient(exc):
                        break  # e.g. 400: retrying is pointless, another provider may cope
                    if is_malformed_call(exc) and not bad_call:
                        # The model wrote a broken tool call. The same request usually works the next time,
                        # and the next provider may be a much weaker one: ask once more here first.
                        bad_call = True
                        max_attempts = max(max_attempts, attempt + 2)
                    # A rate limit will not clear in a few seconds: switch right away.
                    if is_rate_limited(exc) or attempt == max_attempts - 1:
                        break
                    if is_timeout(exc):
                        # Local model: a repeat only starts the slow request over. Online: once is worth it.
                        if getattr(provider, "local", None) is not None or timed_out:
                            break
                        timed_out = True
                    delay = self.base_delay * 2**attempt
                    self._notify(f"  [{provider.name}] {_short(exc)} - retrying in {delay:g}s")
                    self._sleep(delay)
                    continue
                self._announce_switch(provider)
                self._switch_told = None
                self._last_used = provider.name
                self._down_until.pop(provider.name, None)
                self._told.discard(provider.name)
                self._fails.pop(provider.name, None)
                self._quota.discard(provider.name)
                self._errors.pop(provider.name, None)
                self._check_window(provider)
                self.ledger.record(provider.name, reply, len(system) + len(json.dumps(tools)))
                return reply
            if quota_hit:
                if i + 1 < len(order):
                    self._notify(f"  trying {order[i + 1].name}")
            elif provider.name not in self._disabled:
                n = self._fails.get(provider.name, 0) + 1
                self._fails[provider.name] = n
                wait = min(self.cooldown * 2 ** (n - 1), self.max_cooldown)
                hint = retry_after(last_exc) if is_rate_limited(last_exc) else None
                self._told.discard(provider.name)
                if hint is not None:
                    wait = min(hint + 1.0, self.max_cooldown)   # the server said when to come back
                    self._told.add(provider.name)
                self._down_until[provider.name] = self._clock() + wait
                if i + 1 < len(order):
                    self._notify(
                        f"  [{provider.name}] unavailable ({_short(last_exc)}), "
                        f"trying {order[i + 1].name}"
                    )
            elif i + 1 < len(order):
                self._notify(f"  trying {order[i + 1].name}")
        hint = ""
        if last_exc is not None and "Connection" in type(last_exc).__name__ and any(
                getattr(p, "local", None) is not None for p in order):
            hint = (" Ollama did not answer: is it running (systemctl status ollama)? It may have been stopped "
                    "for lack of memory; once it is back, send your message again.")
        raise AllFailed(f"All providers failed. Last error: {_short(last_exc)}{hint}") from last_exc
