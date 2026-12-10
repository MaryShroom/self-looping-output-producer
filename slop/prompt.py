"""The system prompt: fixed instructions plus a short "environment" block.

Models do not know today's date or where they are running, and guess when asked ("tomorrow is
Friday"). The block gives them the date (with weekday and timezone offset), the NAME of the project
folder, and the operating system. It is rebuilt for every request, so a session left open past
midnight stays right. Deliberately left out: the clock time (it would change every request), the full
path (it contains your user name, and the prompt goes to the provider), and anything from .env.
"""
import datetime
import platform
from pathlib import Path

BASE = (
    "You are a coding assistant running in the user's terminal. "
    "Use the available tools only when the request needs information from the user's project; "
    "answer greetings and general questions directly. File paths are relative to the project folder. "
    "Be concise and accurate. When a test fails, look for the cause in the code first; change a test only "
    "if the test itself is wrong, and say so. Report only changes you actually made."
)

WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September",
          "October", "November", "December")
OS_NAMES = {"Linux": "Linux", "Darwin": "macOS", "Windows": "Windows"}


def _offset(now: datetime.datetime) -> str:
    delta = now.utcoffset() or datetime.timedelta(0)
    minutes = int(delta.total_seconds() // 60)
    sign = "+" if minutes >= 0 else "-"
    hours, mins = divmod(abs(minutes), 60)
    return f"UTC{sign}{hours:02d}:{mins:02d}"


def environment(now=None, root=None) -> str:
    now = now or datetime.datetime.now().astimezone()
    folder = Path(root or Path.cwd()).resolve().name or "/"
    system = platform.system()
    return (
        "Environment:\n"
        f"- Today is {WEEKDAYS[now.weekday()]}, {now.day} {MONTHS[now.month - 1]} {now.year} "
        f"(the user's local date, {_offset(now)}).\n"
        f"- Project folder: {folder} (where SLOP was started; the tools only reach files inside it).\n"
        f"- Operating system: {OS_NAMES.get(system, system or 'unknown')}."
    )


def build(now=None, root=None) -> str:
    return f"{BASE}\n\n{environment(now, root)}"
