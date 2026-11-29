"""Try providers in order; retry transient errors, then fail over to the next.

Error handling per provider:
  - transient (503, timeout, ...): fail over at once if another provider is left;
                                   the last provider is retried with backoff
                                   (a failed provider is skipped for 60s, doubling
                                   on repeat failures, up to 10 min)
  - rate limited (429):            fail over immediately
  - daily quota used up (429 that says "per day"): skipped for an hour (SLOP_QUOTA_COOLDOWN), then
                                   tried again by itself; /providers retry <name> tries it sooner
  - misconfigured (401/403/404):   disabled for the rest of the session, fail over
  - 402 (needs credits):           skipped for the rest of the session
  - history it cannot continue:    Gemini rejecting another provider's tool calls (400
                                   "thought_signature"): skipped for the rest of the session
  - anything else (e.g. 400):      no retry, fail over (another model may cope)
If every provider fails, the last error is raised.
"""
import json
import time

from . import context
from .waiting import notice
from .base import (
    Reply, _status, is_history_rejected, is_payment_required, is_provider_fatal, is_quota_exhausted,
    is_rate_limited, is_transient,
)


def _short(exc: Exception) -> str:
    """One-line description: type, status code if any, and the start of the message."""
    lines = str(exc).splitlines() or [""]
    code = _status(exc)
    head = f"{type(exc).__name__}" + (f" {code}" if code else "")
    first = "".join(c if c.isprintable() else "?" for c in lines[0][:160])  # no terminal codes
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
        self._disabled: dict[str, str] = {}  # name -> reason (bad key/model)
        self._last_used: str | None = None
        self.current: str | None = None      # who is being asked right now (for the wait line)
        self._trim_announced: dict[str, bool] = {}   # per provider: already told the user
        self._warned_small: set[str] = set()
        self._seen_len: dict[str, int] = {}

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
            self._fails.pop(p.name, None)
            self._quota.discard(p.name)
        return held

    def skip(self, name: str, reason: str) -> bool:
        """Leave a provider out for the rest of the session. False if there is no such provider."""
        if not any(p.name == name for p in self.providers):
            return False
        self._disabled[name] = reason
        return True

    def _order(self) -> list:
        """Healthy providers first (in configured order), cooling-down ones last.
        Providers disabled for a bad key/model are left out entirely."""
        now = self._clock()
        alive = [p for p in self.providers if p.name not in self._disabled]
        ready = [p for p in alive if self._down_until.get(p.name, 0) <= now]
        cooling = [p for p in alive if p not in ready]
        return ready + cooling

    def _fit(self, provider, system: str, history: list[dict], tools: list[dict]) -> list[dict]:
        """The history as this provider should see it (shortened if it has a size limit)."""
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

    def generate(self, system: str, history: list[dict], tools: list[dict]) -> Reply:
        order = self._order()
        if not order:
            reasons = "; ".join(f"{n}: {r}" for n, r in self._disabled.items())
            raise RuntimeError(
                f"No usable providers left ({reasons}). Check your .env, or restart SLOP to try again.")
        last_exc: Exception | None = None
        for i, provider in enumerate(order):
            # Only retry (with backoff) when nothing else is left to try. With another
            # provider available, switching is faster than waiting on a struggling one.
            max_attempts = self.retries + 1 if i + 1 == len(order) else 1
            self.current = provider.name
            quota_hit = False
            view = self._fit(provider, system, history, tools)
            for attempt in range(max_attempts):
                try:
                    reply = provider.generate(system, view, tools)
                except Exception as exc:
                    last_exc = exc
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
                        self._down_until[provider.name] = self._clock() + self.quota_cooldown
                        self._notify(
                            f"  [{provider.name}] daily quota used up ({_short(exc)}); skipping it for "
                            f"about {max(1, round(self.quota_cooldown / 60))} minutes "
                            f"(/providers retry {provider.name} tries it sooner)")
                        break
                    if not is_transient(exc):
                        break  # e.g. 400: retrying is pointless, another provider may cope
                    # A rate limit will not clear in a few seconds: switch right away.
                    if is_rate_limited(exc) or attempt == max_attempts - 1:
                        break
                    delay = self.base_delay * 2**attempt
                    self._notify(f"  [{provider.name}] {_short(exc)} - retrying in {delay:g}s")
                    self._sleep(delay)
                    continue
                if self._last_used is not None and self._last_used != provider.name:
                    self._notify(f"  [switched to {provider.name}]")
                self._last_used = provider.name
                self._down_until.pop(provider.name, None)
                self._fails.pop(provider.name, None)
                self._quota.discard(provider.name)
                return reply
            if quota_hit:
                if i + 1 < len(order):
                    self._notify(f"  trying {order[i + 1].name}")
            elif provider.name not in self._disabled:
                n = self._fails.get(provider.name, 0) + 1
                self._fails[provider.name] = n
                wait = min(self.cooldown * 2 ** (n - 1), self.max_cooldown)
                self._down_until[provider.name] = self._clock() + wait
                if i + 1 < len(order):
                    self._notify(
                        f"  [{provider.name}] unavailable ({_short(last_exc)}), "
                        f"trying {order[i + 1].name}"
                    )
            elif i + 1 < len(order):
                self._notify(f"  trying {order[i + 1].name}")
        raise RuntimeError(f"All providers failed. Last error: {_short(last_exc)}") from last_exc
