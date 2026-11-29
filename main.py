"""Minimal coding assistant: terminal chat + tool loop, with provider failover."""
import os
import re
import time
import sys
import commands
import config
import sessions
import shell
from pathlib import Path

from providers import build_provider
from agent import run_turn

SYSTEM = (
    "You are a coding assistant running in the user's terminal. "
    "Use the available tools only when the request needs information from the user's project; "
    "answer greetings and general questions directly. Be concise and accurate."
)


def env_value(raw: str) -> str:
    """'abc  # note' -> 'abc'; quoted values keep any '#' inside the quotes."""
    raw = raw.strip()
    if raw[:1] in ("'", '"'):
        end = raw.find(raw[0], 1)
        return raw[1:end] if end != -1 else raw[1:]
    return re.split(r"\s+#", raw, maxsplit=1)[0].strip()


def load_env(path: Path) -> None:
    """Tiny .env loader (KEY=value lines). Real environment variables win over the file."""
    if not path.is_file():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip().removeprefix("export ").strip()
        os.environ.setdefault(key, env_value(value))


def main() -> None:
    # Look for .env next to this script first, then in the folder you launched from.
    load_env(Path(__file__).resolve().parent / ".env")
    load_env(Path.cwd() / ".env")

    settings = config.load(Path.cwd())
    for note in settings.notes:
        print(f"warning: {note}", file=sys.stderr)
    config.apply(settings, shell)
    names = None if os.environ.get("PROVIDERS") else (settings.providers or None)
    provider = build_provider(names)
    history: list[dict] = []
    session = sessions.Session(Path.cwd())
    if "--resume" in sys.argv[1:]:
        print(commands.resume([], history, provider, session))
    names = " -> ".join(p.name for p in provider.providers)
    print(f"Coding assistant ready (providers: {names}). Type a request, or 'exit' to quit.")
    while True:
        try:
            user = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if user in ("exit", "quit"):
            break
        if not user:
            continue
        if user.startswith("/"):
            print(commands.handle_slash(user, history, provider, session, settings) or "unknown command. Try /help")
            continue
        history.append({"role": "user", "text": user})
        try:
            run_turn(provider, history, SYSTEM)
        except KeyboardInterrupt:
            print("\n(interrupted)")
        except Exception as e:
            print(f"error: {e}")
        if not session.save(history) and not session.warned:
            session.warned = True
            print(f"warning: could not save the session to {session.dir}")


if __name__ == "__main__":
    main()
