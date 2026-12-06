"""A visible "still waiting" line while a provider is slow, so a slow reply and a hang do not
look the same. Nothing is shown for the first few seconds, so fast replies look as before.

On a terminal one line is updated in place:   waiting for gemini ... 23s  (Ctrl+C cancels)
When output is piped or logged, a plain line is printed every 15 seconds instead.
Messages from other code (failover notices) go through `notice()`, which clears the line first.
"""
import sys
import threading
import time

FIRST_AFTER = 4.0       # seconds of silence before anything is shown
TTY_EVERY = 1.0         # redraw period on a terminal
PLAIN_EVERY = 15.0      # line period when not a terminal
CLEAR = "\r\033[K"

_lock = threading.Lock()
_drawn = False          # a status line is currently on screen (terminal only)


def notice(text: str) -> None:
    """print(), but safe while a status line is showing."""
    global _drawn
    with _lock:
        if _drawn:
            sys.stdout.write(CLEAR)
            _drawn = False
        print(text)


class Waiter:
    """Context manager: shows the status line while the block runs. `label()` names who we wait for."""

    def __init__(self, label=lambda: None, first=FIRST_AFTER, tty_every=TTY_EVERY,
                 plain_every=PLAIN_EVERY, tty=None, out=None, clock=time.monotonic):
        self.label = label
        self.first = first
        self.tty_every = tty_every
        self.plain_every = plain_every
        self.tty = sys.stdout.isatty() if tty is None else tty
        self.out = out or sys.stdout
        self.clock = clock
        self._stop = threading.Event()
        self._thread = None
        self._start = 0.0

    def _text(self, lead: str) -> str:
        who = self.label()
        secs = int(self.clock() - self._start)
        return f"  {lead} {who or 'the model'} ... {secs}s" + ("  (Ctrl+C cancels)" if self.tty else "")

    def _draw(self, text: str) -> None:
        global _drawn
        with _lock:
            if self._stop.is_set():
                return
            if self.tty:
                self.out.write(CLEAR + text)
                _drawn = True
            else:
                self.out.write(text + "\n")
            self.out.flush()

    def _run(self) -> None:
        if self._stop.wait(self.first):
            return
        every = self.tty_every if self.tty else self.plain_every
        lead = "waiting for"
        while True:
            self._draw(self._text(lead))
            lead = "waiting for" if self.tty else "still waiting for"
            if self._stop.wait(every):
                return

    def __enter__(self):
        self._start = self.clock()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def quiet(self) -> None:
        """Stop showing the status line (the reply has started to arrive) and clear it."""
        global _drawn
        with _lock:
            self._stop.set()
            if self.tty and _drawn:
                self.out.write(CLEAR)
                self.out.flush()
            _drawn = False

    def __exit__(self, *exc):
        global _drawn
        self._stop.set()
        self._thread.join(timeout=2)
        with _lock:
            if self.tty and _drawn:
                self.out.write(CLEAR)
                self.out.flush()
            _drawn = False
        return False
