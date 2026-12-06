"""Slash commands the USER types (/sandbox, /auto, /help). The model can never run these:
only text typed at the prompt reaches this module.

Auto-approve is deliberately only a runtime switch. It is not read from .env, because SLOP loads
.env from the project folder, and a project you just cloned must not be able to turn off your
approval prompts.
"""
from slop import config
from slop import sessions
from slop import shell
from slop import tools
from slop.providers import context, models, ollama
from slop.providers import usage as usage_mod
from slop.providers.base import retry_after
from slop.providers.check import probe

ask = input  # replaceable in tests

HELP = (
    "commands:\n"
    "  /auto               show auto-approve settings\n"
    "  /auto files on|off  apply write_file/edit_file changes without asking (diffs still shown)\n"
    "  /auto shell on|off  run sandboxed, safe-looking commands without asking\n"
    "  /auto off           turn both off\n"
    "  /sandbox ...        shell sandbox settings (try /sandbox)\n"
    "  /providers          the provider chain: model, state, tool-calling warnings\n"
    "  /providers why [name]    the full last error of each provider (per-minute or per-day limit?)\n"
    "  /providers retry [name]  stop skipping providers (cooldown, daily quota, needs credits) now\n"
    "  /providers test     one tiny live request per provider: can SLOP connect, and does the\n"
    "                      model make a tool call? (costs a few tokens each)\n"
    "  /fits <file>        does this file fit each provider's limit (and Ollama's real window)?\n"
    "  /usage              tokens used this session, and what is left at each provider (where it says)\n"
    "  /context            how big the conversation is, and each provider's limit\n"
    "  /clear              forget the conversation so far and start fresh (a saved copy stays)\n"
    "  /sessions           saved conversations for this project (/sessions delete <n> removes one)\n"
    "  /resume [n]         continue a saved conversation (default: the newest)\n"
    "  /continue           tell the model to carry on where it stopped (after \"too many tool steps\")\n"
    "  /config             the project's .slop.toml settings in effect\n"
    "  /help               this text\n"
    "  exit                quit"
)

AUTO_USAGE = (
    "usage:\n"
    "  /auto               show the settings\n"
    "  /auto files on|off\n"
    "  /auto shell on|off\n"
    "  /auto off           turn both off"
)


def auto_status() -> str:
    _, label, error = shell._plan()
    files = "ON  - file changes are applied without asking (the diff is still printed)" \
        if tools.auto_approve else "off - you approve each file change"
    if not shell.auto_approve:
        sh = "off - you approve each command"
    elif error or label.startswith("UNSANDBOXED"):
        sh = "ON  - but the sandbox is not in use right now, so every command still asks"
    else:
        sh = ("ON  - sandboxed commands run without asking; risky-looking or unsandboxed "
              "ones still ask")
    return f"auto-approve files: {files}\nauto-approve shell: {sh}"


def _enable_shell() -> str:
    _, label, error = shell._plan()
    print("Auto-approving shell commands means the model's commands run without your review.")
    if error or label.startswith("UNSANDBOXED"):
        print("The sandbox is not in use right now, so nothing would be auto-approved yet.")
    else:
        print("They run inside the sandbox; commands that look risky still ask. A sandbox is "
              "a strong barrier, not a perfect one.")
    try:
        answer = ask("Type 'yes' to turn it on: ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        print()
        answer = ""
    if answer != "yes":
        return "not enabled.\n" + auto_status()
    shell.auto_approve = True
    return auto_status()


def _auto(args: list[str]) -> str:
    if not args:
        return auto_status()
    if args == ["off"]:
        tools.auto_approve = False
        shell.auto_approve = False
        return auto_status()
    if len(args) == 2 and args[0] in ("files", "file", "shell") and args[1] in ("on", "off"):
        on = args[1] == "on"
        if args[0] == "shell":
            if on:
                return _enable_shell()
            shell.auto_approve = False
        else:
            tools.auto_approve = on
        return auto_status()
    return AUTO_USAGE


def context_status(history, provider) -> str:
    used = context.total(history)
    lines = [f"conversation: {len(history)} messages, about {used:,} characters "
             f"(~{used // 4:,} tokens)"]
    for p in getattr(provider, "providers", []):
        limit = getattr(p, "context_chars", None)
        if not limit:
            lines.append(f"  {p.name}: no limit set")
            continue
        _, stats = context.fit(history, max(limit - 6000, context.MIN_BUDGET))   # ~6k for prompt+tools
        cut = (f"; older messages are being trimmed ({stats['dropped']} left out)"
               if stats["dropped"] else "; old tool output shortened" if stats["shrunk"] else "")
        lines.append(f"  {p.name}: limit {limit:,} characters; the stored conversation is "
                     f"{used * 100 // limit}% of that{cut}")
    lines.append("(set <PROVIDER>_CONTEXT_CHARS or SLOP_CONTEXT_CHARS in .env to change a limit; "
                 "/clear starts over)")
    return "\n".join(lines)


def fits(args, history, chain) -> str:
    """How much of a file each provider can be given, with the current conversation taken into account."""
    if len(args) != 1:
        return "usage: /fits <file>"
    try:
        target = tools._safe(args[0])
        if not target.is_file():
            return f"{args[0]}: not a file"
        if tools._is_secret(target):
            return f"{args[0]}: SLOP does not read secrets files"
        if target.stat().st_size > 20_000_000:
            return f"{args[0]}: too large to estimate"
        chars = len(target.read_text(encoding="utf-8", errors="replace"))
    except (ValueError, OSError) as exc:
        return f"error: {exc}"
    used = context.total(history or [])
    lines = [f"{args[0]}: {chars:,} characters, about {int(chars / 3):,} tokens "
             f"(the conversation so far: {used:,} characters)"]
    for p in getattr(chain, "providers", []):
        limit = getattr(p, "context_chars", None)
        cap = context.read_cap(limit, tools.MAX_CHARS, used)
        if not limit:
            lines.append(f"  {p.name:<11} no request limit; read in pieces of up to {tools.MAX_CHARS:,} characters")
        elif chars <= cap:
            lines.append(f"  {p.name:<11} limit {limit:,}: fits, the model gets all of it")
        else:
            lines.append(f"  {p.name:<11} limit {limit:,}: at most {cap:,} characters ({cap * 100 // chars}%) "
                         "reach the model; it has to read the rest in a second step")
        local = getattr(p, "local", None)
        window = local.window() if local is not None else None
        if window:
            need = ollama.needed_window(min(chars, cap) + 6000 + used, getattr(p, "max_tokens", None))
            verdict = "enough" if need <= window else f"TOO SMALL: it would need about {ollama.suggest_window(need):,}"
            lines.append(f"              Ollama window {window:,} tokens, this request needs about {need:,}: {verdict}")
    return "\n".join(lines)


def providers_status(chain) -> str:
    lines = []
    for entry, p in zip(chain.status(), chain.providers):
        if entry["disabled"]:
            state = f"skipped this session ({entry['disabled']})"
        elif entry["quota"]:
            state = (f"daily quota used up; tried again in about {max(1, round(entry['cooldown'] / 60))} min "
                     f"(/providers retry {entry['name']})")
        elif entry["cooldown"] > 0:
            state = f"cooling down for {entry['cooldown']:.0f}s after errors"
        else:
            state = "ready"
        lines.append(f"  {entry['name']:<11} {str(entry['model'] or '-'):<34} {state}")
        local = getattr(p, "local", None)
        if local is not None and not entry["disabled"]:
            lines.append(f"              {local.describe()}")
        if models.weak_note(p):
            lines.append("              ! very small model: tool calls are unreliable (see MODELS.md)")
    lines.append("(/providers test checks the connection and tool calling with one tiny request each)")
    return "\n".join(lines)


def providers_retry(chain, only=None) -> str:
    names = [p.name for p in chain.providers]
    if only is not None and only not in names:
        return f"no provider named {only!r} in the chain (it has: {', '.join(names)})"
    held = chain.reset(only)
    if not held:
        return "nothing was being skipped" + (f" for {only}" if only else "") + "."
    return (f"will try again on the next request: {', '.join(held)}. (A provider with a bad key or model "
            "will fail again; after changing .env, restart SLOP.)")


def _ago(seconds: float) -> str:
    return f"{seconds:.0f}s ago" if seconds < 90 else f"{seconds / 60:.0f} min ago"


def providers_why(chain, only=None) -> str:
    names = [p.name for p in chain.providers]
    if only is not None and only not in names:
        return f"no provider named {only!r} in the chain (it has: {', '.join(names)})"
    lines = []
    for p in chain.providers:
        if only not in (None, p.name):
            continue
        found = chain.last_error(p.name)
        if not found:
            lines.append(f"{p.name}: no error recorded since it last worked")
            continue
        ago, text = found
        hint = retry_after_text(text)
        lines.append(f"{p.name}: last error {_ago(ago)}" + (f" (server asks for {hint})" if hint else "") + ":")
        lines += [f"  {line}" for line in text.splitlines() or [""]]
    return "\n".join(lines)


def retry_after_text(text: str):
    seconds = retry_after(Exception(text))
    if seconds is None:
        return None
    return f"{seconds:.0f}s" if seconds < 90 else f"{seconds / 60:.0f} min"


def providers_test(chain, only=None) -> str:
    targets = [p for p in chain.providers if only is None or p.name == only]
    if not targets:
        known = ", ".join(p.name for p in chain.providers)
        return f"no provider named {only!r} in the chain (it has: {known})"
    print(f"testing {len(targets)} provider(s) with one tiny request each ...")
    reached = tool_ok = 0
    try:
        for p in targets:
            r = probe(p)
            reached += r["reached"]
            tool_ok += r["tool_call"]
            if r["ok"]:
                verdict = "tool call: yes" if r["tool_call"] else "tool call: NO - " + r["detail"]
                print(f"  {r['name']:<11} ok      {r['seconds']:>5.1f}s  {verdict}")
            else:
                note = ""
                if r.get("payment") and hasattr(chain, "skip") and chain.skip(r["name"], "needs credits or a subscription"):
                    note = "\n              (left out for the rest of this session; add credits and restart to use it)"
                print(f"  {r['name']:<11} FAILED  {r['seconds']:>5.1f}s  {r['detail']}{note}")
    except KeyboardInterrupt:
        print("  (interrupted)")
    return f"done: {reached} of {len(targets)} reached, {tool_ok} made the tool call."


def sessions_list(session) -> str:
    items = session.entries()
    if not items:
        return "no saved sessions for this project yet (conversations are saved after each turn)"
    lines = [f"{n}. {i['saved']}  {i['messages']:>3} messages  {i['title'] or '(no title)'}"
             + ("   <- current" if i["id"] == session.id else "")
             for n, i in enumerate(items[:20], 1)]
    return "\n".join(lines) + f"\n(/resume <number> to continue one; files are in {session.dir})"


def sessions_delete(args, session) -> str:
    if len(args) != 1 or not args[0].isdigit():
        return "usage: /sessions delete <number> (numbers are from /sessions)"
    items = session.entries()
    n = int(args[0])
    if 1 <= n <= len(items) and items[n - 1]["id"] != session.id:
        try:
            answer = ask(f"Delete '{items[n - 1]['title'] or items[n - 1]['id']}' "
                         f"({items[n - 1]['messages']} messages)? Type 'yes': ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print()
            answer = ""
        if answer != "yes":
            return "not deleted."
    return session.delete(args[0])


def resume(args, history, provider, session) -> str:
    if len(args) > 1:
        return "usage: /resume [number]"
    loaded, ident = session.load(args[0] if args else None)
    if loaded is None:
        return ident
    if history:
        try:
            answer = ask(f"Replace the current conversation ({len(history)} messages) with the saved "
                         "one? Type 'yes': ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print()
            answer = ""
        if answer != "yes":
            return "not resumed."
    history[:] = loaded
    session.id = ident
    return f"resumed {ident}: {len(history)} messages."


CONTINUE_TEXT = ("Please carry on from where you stopped. Do not start over and do not repeat steps "
                 "that are already done.")


def continue_text(history) -> str | None:
    """The message /continue sends, or None when there is nothing to continue yet."""
    return CONTINUE_TEXT if history else None


def handle_slash(line: str, history=None, provider=None, session=None, settings=None):
    """Returns the text to print, or None when the line is not a command we know."""
    parts = line.strip().split()
    if not parts or not parts[0].startswith("/"):
        return None
    name, args = parts[0].lower(), [p.lower() for p in parts[1:]]
    if name == "/sandbox":
        return shell.handle_slash(line)
    if name == "/auto":
        return _auto(args)
    if name == "/providers" and provider is not None:
        if not args:
            return providers_status(provider)
        if args[0] == "test" and len(args) <= 2:
            return providers_test(provider, args[1] if len(args) == 2 else None)
        if args[0] == "retry" and len(args) <= 2:
            return providers_retry(provider, args[1] if len(args) == 2 else None)
        if args[0] == "why" and len(args) <= 2:
            return providers_why(provider, args[1] if len(args) == 2 else None)
        return ("usage: /providers   or   /providers test [name]   or   /providers retry [name]"
                "   or   /providers why [name]")
    if name == "/usage":
        ledger = getattr(provider, "ledger", None)
        if ledger is None:
            return "no usage figures for this provider"
        extra = {p.name: usage_mod.openrouter_status(getattr(p, "api_key", None), p.base_url)
                 for p in getattr(provider, "providers", [])
                 if p.name == "openrouter" and p.name in ledger.rows and "openrouter.ai" in str(getattr(p, "base_url", ""))}
        return ledger.report(extra)
    if name == "/fits":
        return fits(parts[1:], history, provider)     # not lowercased: file names matter
    if name == "/context" and history is not None:
        return context_status(history, provider)
    if name == "/clear" and history is not None:
        count = len(history)
        history.clear()
        if session is not None:
            session.start_new()
        return f"cleared {count} messages. Starting fresh."
    if name == "/sessions" and session is not None:
        if args[:1] == ["delete"]:
            return sessions_delete(args[1:], session)
        return sessions_list(session)
    if name == "/resume" and history is not None and session is not None:
        return resume(args, history, provider, session)
    if name == "/config" and settings is not None:
        return config.describe(settings)
    if name in ("/help", "/?"):
        return HELP
    return None
