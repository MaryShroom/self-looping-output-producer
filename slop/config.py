"""Per-project settings from `.slop.toml` in the folder you launch SLOP from.

    # .slop.toml
    sandbox = "on"                       # off | auto | on   (the shell sandbox mode)
    allowed_commands = ["pytest", "git status"]   # run without asking (sandbox only; see below)
    deny = ["secrets/", "*.pem", "super_secret.txt"]   # files the model may never see (deny.py)
    read_only_paths = ["~/docs/api"]     # extra folders the sandbox may READ (never write)
    providers = ["groq", "ollama"]       # try these first, in this order

Safety rule: a project file can only make SLOP safer without asking. A repository you just
cloned must not be able to switch the sandbox off or open your files to it, just as it cannot
turn on auto-approve (that is not a project setting at all and is ignored if present).

  - `providers`, `deny`, and `sandbox = "auto"` or "on": applied silently (they only restrict).
  - `sandbox = "off"`, `read_only_paths` and `allowed_commands`: SLOP shows them and asks once. If you type
    "yes", the answer is remembered for exactly that file content (a sha256 hash in
    ~/.config/slop/trusted.json); editing the file asks again. Without a "yes" they are ignored.

Environment variables you set yourself (SLOP_SANDBOX, PROVIDERS) win over the project file.
Needs Python 3.11+ (tomllib).
"""
import hashlib
import json
import os
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from slop import deny as deny_module

FILENAME = ".slop.toml"
MAX_BYTES = 64_000
KNOWN = {"sandbox", "read_only_paths", "providers", "allowed_commands", "deny"}
SAFE_ENTRY = re.compile(r"[A-Za-z0-9_./:=@%+,\- ]+")
# Programs that run other programs or shells: allowing them would allow anything.
WRAPPERS = {"sh", "bash", "zsh", "dash", "ksh", "fish", "csh", "tcsh", "env", "sudo", "doas", "su",
            "xargs", "nohup", "nice", "time", "timeout", "watch", "eval", "exec", "command",
            "busybox", "setsid", "script"}
MAX_ALLOWED = 50
SANDBOX_ALIASES = {"true": "on", "false": "off"}


@dataclass
class Settings:
    path: Path | None = None
    sandbox: str | None = None
    read_only_paths: list[str] = field(default_factory=list)
    providers: list[str] = field(default_factory=list)
    allowed_commands: list[str] = field(default_factory=list)
    deny: list[str] = field(default_factory=list)          # patterns the model may never see
    needs_trust: list[str] = field(default_factory=list)   # human-readable weakening items
    notes: list[str] = field(default_factory=list)         # warnings about the file itself
    digest: str = ""


def _config_dir() -> Path:
    return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "slop"


def _trust_file() -> Path:
    return _config_dir() / "trusted.json"


def _read_trust() -> dict:
    try:
        data = json.loads(_trust_file().read_text())
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def is_trusted(path: Path, digest: str) -> bool:
    return _read_trust().get(str(path)) == digest


def remember_trust(path: Path, digest: str) -> bool:
    data = _read_trust()
    data[str(path)] = digest
    try:
        d = _trust_file().parent
        d.mkdir(parents=True, exist_ok=True, mode=0o700)
        fd, tmp = tempfile.mkstemp(dir=d, prefix=".trusted-")
        with os.fdopen(fd, "w") as f:
            json.dump(data, f, indent=2)
        os.chmod(tmp, 0o600)
        os.replace(tmp, _trust_file())
        return True
    except OSError:
        return False


def parse(text: str) -> Settings:
    """Validate the file's text. Never raises: problems become `notes`."""
    import tomllib
    s = Settings()
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        s.notes.append(f"{FILENAME} is not valid TOML ({e}); ignoring it")
        return s
    for key in data:
        if key not in KNOWN:
            extra = " (auto-approve is never a project setting)" if "auto" in key.lower() else ""
            s.notes.append(f"{FILENAME}: unknown setting '{key}' ignored{extra}")
    mode = data.get("sandbox")
    if mode is not None:
        value = str(mode).strip().lower() if isinstance(mode, (str, bool)) else ""
        value = SANDBOX_ALIASES.get(value, value)
        if value not in ("off", "auto", "on"):
            s.notes.append(f"{FILENAME}: sandbox must be \"off\", \"auto\" or \"on\"; ignored")
        else:
            s.sandbox = value
            if value == "off":
                s.needs_trust.append("sandbox = \"off\" (commands would run without the sandbox)")
    paths = data.get("read_only_paths")
    if paths is not None:
        if not isinstance(paths, list) or not all(isinstance(p, str) for p in paths):
            s.notes.append(f"{FILENAME}: read_only_paths must be a list of strings; ignored")
        else:
            for p in paths:
                full = os.path.expanduser(p.strip())
                if not os.path.isabs(full):
                    s.notes.append(f"{FILENAME}: read_only_paths entry '{p}' must be absolute or "
                                   "start with ~; ignored")
                elif os.path.realpath(full) == "/":
                    s.notes.append(f"{FILENAME}: read_only_paths entry '/' is not allowed; ignored")
                else:
                    s.read_only_paths.append(os.path.realpath(full))
                    s.needs_trust.append(f"the sandbox may read {full}")
    cmds = data.get("allowed_commands")
    if cmds is not None:
        if not isinstance(cmds, list) or not all(isinstance(c, str) for c in cmds):
            s.notes.append(f"{FILENAME}: allowed_commands must be a list of strings; ignored")
        else:
            for raw in cmds[:MAX_ALLOWED]:
                entry = " ".join(raw.split())
                first = entry.split(" ")[0] if entry else ""
                shown = raw.strip()[:40]
                if not entry or len(entry) > 100 or not SAFE_ENTRY.fullmatch(entry):
                    s.notes.append(f"{FILENAME}: allowed command '{shown}' must be plain words "
                                   "(letters, digits and . / _ - : = @ % + ,); ignored")
                elif first.startswith("-") or "=" in first:
                    s.notes.append(f"{FILENAME}: allowed command '{shown}' must start with a "
                                   "program name; ignored")
                elif os.path.basename(first) in WRAPPERS:
                    s.notes.append(f"{FILENAME}: allowed command '{shown}' runs other programs "
                                   "(a shell or wrapper); ignored")
                elif entry not in s.allowed_commands:
                    s.allowed_commands.append(entry)
                    s.needs_trust.append(f"'{entry}' (and the same command with more arguments) "
                                         "would run without asking")
            if len(cmds) > MAX_ALLOWED:
                s.notes.append(f"{FILENAME}: only the first {MAX_ALLOWED} allowed commands are used")
    deny = data.get("deny")
    if deny is not None:
        if not isinstance(deny, list) or not all(isinstance(d, str) for d in deny):
            s.notes.append(f"{FILENAME}: deny must be a list of strings; ignored")
        else:
            for raw in deny[:deny_module.MAX_PATTERNS]:
                entry = raw.strip()
                problem = deny_module.check_pattern(entry)
                if problem:
                    s.notes.append(f"{FILENAME}: deny entry '{raw.strip()[:40]}' {problem}; ignored")
                elif entry not in s.deny:
                    s.deny.append(entry)
            if len(deny) > deny_module.MAX_PATTERNS:
                s.notes.append(f"{FILENAME}: only the first {deny_module.MAX_PATTERNS} deny entries are used")
    names = data.get("providers")
    if names is not None:
        if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
            s.notes.append(f"{FILENAME}: providers must be a list of names; ignored")
        else:
            s.providers = [n.strip().lower() for n in names if n.strip()]
    return s


def load(root, ask=input, say=print) -> Settings:
    """Read root/.slop.toml. Settings that weaken the sandbox are dropped unless trusted."""
    path = Path(root) / FILENAME
    if not path.is_file():
        return Settings()
    try:
        raw = path.read_bytes()
    except OSError as e:
        return Settings(notes=[f"could not read {FILENAME}: {e}"])
    if len(raw) > MAX_BYTES:
        return Settings(notes=[f"{FILENAME} is too large; ignoring it"])
    s = parse(raw.decode("utf-8", "replace"))
    s.path = path.resolve()
    s.digest = hashlib.sha256(raw).hexdigest()
    if s.needs_trust and not is_trusted(s.path, s.digest):
        say(f"This project's {FILENAME} asks to loosen the safety settings:")
        for item in s.needs_trust:
            say(f"  - {item}")
        try:
            ok = ask("Type 'yes' to allow this (remembered until the file changes): ").strip().lower() == "yes"
        except (EOFError, KeyboardInterrupt):
            say("")
            ok = False
        if ok:
            if not remember_trust(s.path, s.digest):
                s.notes.append("could not save your answer; you will be asked again next time")
        else:
            s.notes.append("those sandbox settings were NOT applied")
            s.needs_trust = []
            s.read_only_paths = []
            s.allowed_commands = []
            if s.sandbox == "off":
                s.sandbox = None
    return s


def apply(s: Settings, shell_module) -> None:
    """Hand the accepted settings to the shell module (environment variables still win there)."""
    shell_module.project_mode = s.sandbox
    shell_module.project_ro = list(s.read_only_paths)
    shell_module.project_allowed = list(s.allowed_commands)
    deny_module.set_patterns(s.deny)


def describe(s: Settings) -> str:
    if s.path is None:
        return f"no {FILENAME} in this folder"
    lines = [f"project config: {s.path}"]
    lines.append(f"  sandbox: {s.sandbox or '(not set)'}")
    lines.append(f"  read-only paths: {', '.join(s.read_only_paths) or '(none)'}")
    lines.append(f"  allowed commands: {', '.join(s.allowed_commands) or '(none)'}")
    lines.append(f"  deny (hidden from the model): {', '.join(s.deny) or '(none)'}")
    lines.append(f"  providers: {', '.join(s.providers) or '(not set)'}")
    lines += [f"  note: {n}" for n in s.notes]
    return "\n".join(lines)
