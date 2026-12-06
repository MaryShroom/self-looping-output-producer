"""Keep the conversation small enough for a provider's context window.

`fit(history, budget)` returns a copy of the history that is at most `budget` characters
(a rough stand-in for tokens: about 4 characters per token), plus a stats dict. The stored
history is never changed, so a provider with a bigger window still gets the full conversation
after a failover.

What gets cut, in this order, stopping as soon as it fits:
  1. tool output of OLDER turns is shortened (the model has already acted on it)
  2. the oldest turns are dropped, whole (a turn = one user message and everything the model
     did in answer to it), so a tool result never loses its tool call
  3. tool output of the CURRENT turn is shortened, oldest first; the newest result keeps all
     the room that is left, because it is what the model is about to read
The user's current message is never shortened (when older turns are dropped, a one-line note
is put in front of the first message that remains).
"""
import json

AGE_MIN = 4000          # a tool result shorter than this is never replaced by a stub (re-reading costs a step)
STUB_START = "[Earlier output of "
KEEP_OLD = 400          # characters of an old tool result that are kept
KEEP_MIN = 200          # last resort, for the current turn
DROP_NOTE = "[Earlier messages were dropped to fit the context window.]\n"
MIN_BUDGET = 4000       # the conversation always gets at least this much room, whatever the arithmetic says


READ_MIN = 2000         # smallest chunk of a file one read returns
READ_SHARE = 0.8        # a file read may fill this much of the room the conversation has left
JOIN_MAX = 40_000       # but never joins more than this, however large the window


def read_cap(context_chars, maximum: int, used: int = 0) -> int:
    """Most characters of one file that should reach a provider with this request limit
    (None = no limit), given how much of the conversation is already stored (`used`).
    The agent reads the file in pieces of at most `maximum` and joins them up to this total, so a
    model is shown as much of the file as fits, not half of it with a "more follows" note."""
    if not context_chars:
        return maximum
    room = max(context_chars - 6000 - used, 0)          # ~6k goes to the system prompt and tool list
    return max(READ_MIN, min(JOIN_MAX, int(room * READ_SHARE)))


def _stub(msg: dict, call, n: int) -> str:
    args = ""
    if call:
        args = ", ".join(f"{k}={v!r}" for k, v in (call.get("args") or {}).items())
        args = args if len(args) <= 100 else args[:97] + "..."
    return (f"{STUB_START}{msg.get('name', 'a tool')}({args}) left out to save tokens: {n:,} characters. "
            "Call the tool again if you need it.]")


def age(history: list[dict], keep) -> list[dict]:
    """The history with all but the newest `keep` tool results replaced by a one-line stub, when the
    result is long (AGE_MIN). Meant for the copy that is sent: the stored history is never changed.
    keep = None or 0 turns it off. Short results (errors, edit confirmations) stay as they are."""
    if not keep:
        return history
    tools = [i for i, m in enumerate(history) if m.get("role") == "tool"]
    old = tools[:-keep] if len(tools) > keep else []
    if not old:
        return history
    calls = {c["id"]: c for m in history for c in (m.get("tool_calls") or []) if c.get("id")}
    out = list(history)
    for i in old:
        msg = history[i]
        result = msg.get("result") or ""
        if len(result) >= AGE_MIN and not result.startswith(STUB_START):
            out[i] = {**msg, "result": _stub(msg, calls.get(msg.get("id")), len(result))}
    return out


def size(msg: dict) -> int:
    n = 40 + len(msg.get("text") or "") + len(msg.get("result") or "")
    for call in msg.get("tool_calls") or []:
        n += 20 + len(call.get("name", "")) + len(json.dumps(call.get("args", {}), default=str))
    return n


def total(history: list[dict]) -> int:
    return sum(size(m) for m in history)


def _turns(msgs: list[dict]) -> list[tuple[int, int]]:
    """(start, end) index pairs; every turn starts at a user message."""
    starts = [i for i, m in enumerate(msgs) if m.get("role") == "user"]
    if not starts:
        return [(0, len(msgs))] if msgs else []
    starts[0] = 0                         # anything before the first user message joins turn 1
    return [(s, starts[k + 1] if k + 1 < len(starts) else len(msgs)) for k, s in enumerate(starts)]


def _note(cut: int) -> str:
    return (f"\n[output trimmed to fit the context window: {cut} more characters. "
            "Ask for a smaller piece (read_file offset/limit, or grep) if you need the rest.]")


def _clip(msg: dict, keep: int) -> dict:
    """A copy of a tool message with its result shortened (or the same object if it is short)."""
    result = msg.get("result") or ""
    if len(result) <= keep + len(_note(len(result))):
        return msg
    return {**msg, "result": result[:keep] + _note(len(result) - keep)}


def fit(history: list[dict], budget) -> tuple[list[dict], dict]:
    stats = {"shrunk": 0, "dropped": 0}
    if not budget or total(history) <= budget:
        return history, stats
    budget = max(int(budget), MIN_BUDGET)
    msgs = list(history)                  # replace items below; never modify the originals
    cur = total(msgs)
    turns = _turns(msgs)

    def shrink(indices, keep):
        nonlocal cur
        for i in indices:
            if cur <= budget:
                return
            if msgs[i].get("role") != "tool":
                continue
            clipped = _clip(msgs[i], keep)
            if clipped is not msgs[i]:
                cur -= size(msgs[i]) - size(clipped)
                msgs[i] = clipped
                stats["shrunk"] += 1

    older, last = turns[:-1], turns[-1]
    # 1. shorten tool output in older turns, oldest first
    shrink([i for s, e in older for i in range(s, e)], KEEP_OLD)

    # 2. drop the oldest turns, whole
    drop_to = 0                           # index of the first message that is kept
    for s, e in older:
        if cur <= budget:
            break
        if drop_to == 0:
            cur += len(DROP_NOTE)
        cur -= sum(size(m) for m in msgs[s:e])
        drop_to = e
    if drop_to:
        stats["dropped"] = drop_to
        msgs = msgs[drop_to:]
        first = msgs[0]
        msgs[0] = {**first, "text": DROP_NOTE + (first.get("text") or "")}
        last = (last[0] - drop_to, last[1] - drop_to)
    cur = total(msgs)

    # 3. still too big: the current turn's own tool output, oldest first, newest last
    mine = [i for i in range(*last) if msgs[i].get("role") == "tool"]
    shrink(mine[:-1], KEEP_OLD)
    if cur > budget and mine:
        newest = mine[-1]
        room = budget - (cur - size(msgs[newest]))               # what is left for it
        keep = max(KEEP_MIN, room - 40 - len(_note(10 ** 6)))     # 40 = per-message overhead in size()
        clipped = _clip(msgs[newest], keep)
        if clipped is not msgs[newest]:
            msgs[newest] = clipped
            stats["shrunk"] += 1
    return msgs, stats
