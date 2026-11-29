"""Save the conversation after every turn, so a restart does not lose it.

Files live in  ~/.local/state/slop/sessions/<project>/<id>.json  (XDG_STATE_HOME), one folder
per project (the folder you launch from), readable only by you. They hold the conversation as
plain text: what you typed, the model's replies and the tool output it saw. Delete a file to
forget that session.

Not saved: provider-private data (`raw`), which is not plain text. The one visible effect:
Gemini cannot continue a resumed conversation that already contains tool calls (it needs
signatures it no longer has), so SLOP skips Gemini for that session and says so.
"""
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path

VERSION = 1
MAX_BYTES = 20_000_000
ROLES = ("user", "assistant", "tool")


def state_dir() -> Path:
    return Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state") / "slop" / "sessions"


def project_dir(root) -> Path:
    root = str(Path(root).resolve())
    tag = "".join(c if c.isalnum() else "-" for c in Path(root).name)[:30] or "root"
    return state_dir() / f"{tag}-{hashlib.sha256(root.encode()).hexdigest()[:10]}"


def new_id() -> str:
    return time.strftime("%Y%m%d-%H%M%S")


def _valid_text(v) -> bool:
    return isinstance(v, str)


def validate(history) -> str | None:
    """None when the history is well-formed, else what is wrong. Loaded files are not trusted."""
    if not isinstance(history, list):
        return "history is not a list"
    for i, m in enumerate(history):
        if not isinstance(m, dict) or m.get("role") not in ROLES:
            return f"message {i + 1}: bad role"
        if m["role"] == "tool":
            if not all(_valid_text(m.get(k)) for k in ("id", "name", "result")):
                return f"message {i + 1}: bad tool result"
            continue
        if not _valid_text(m.get("text")):
            return f"message {i + 1}: bad text"
        if m["role"] == "assistant":
            for c in m.get("tool_calls") or []:
                if not (isinstance(c, dict) and _valid_text(c.get("id")) and _valid_text(c.get("name"))
                        and isinstance(c.get("args"), dict)):
                    return f"message {i + 1}: bad tool call"
    return None


def _clean(history) -> list[dict]:
    out = []
    for m in history:
        m = {k: v for k, v in m.items() if k != "raw"}
        if m["role"] == "assistant":
            m["raw"] = {}
        out.append(m)
    return out


def _title(history) -> str:
    for m in history:
        if m["role"] == "user":
            return " ".join(m["text"].split())[:60]
    return ""


class Session:
    def __init__(self, root=None, directory: Path | None = None):
        self.dir = Path(directory) if directory else project_dir(root or Path.cwd())
        self.id = new_id()
        self.warned = False

    def start_new(self) -> None:
        """Later saves go to a new file; the old one stays as it was."""
        self.id = new_id()
        while (self.dir / f"{self.id}.json").exists():
            self.id += "x"

    def save(self, history) -> bool:
        if not history:
            return True
        try:
            self.dir.mkdir(parents=True, exist_ok=True, mode=0o700)
            data = {"version": VERSION, "saved": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "title": _title(history), "history": _clean(history)}
            fd, tmp = tempfile.mkstemp(dir=self.dir, prefix=".tmp-")
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False)
            os.chmod(tmp, 0o600)
            os.replace(tmp, self.dir / f"{self.id}.json")
            return True
        except (OSError, TypeError, ValueError):
            return False

    def _files(self) -> list[Path]:
        if not self.dir.is_dir():
            return []
        keyed = []
        for p in self.dir.glob("*.json"):
            try:
                keyed.append((p.stat().st_mtime, p.stem, p))
            except OSError:
                continue
        return [p for _, _, p in sorted(keyed, reverse=True)]

    def entries(self) -> list[dict]:
        """Most recently saved first: [{id, saved, title, messages}]. Unreadable files are skipped."""
        found = []
        for p in self._files():
            try:
                if p.stat().st_size > MAX_BYTES:
                    continue
                data = json.loads(p.read_text(encoding="utf-8"))
                if data.get("version") != VERSION or validate(data["history"]):
                    continue
                found.append({"id": p.stem, "saved": str(data.get("saved", "")),
                              "title": " ".join(str(data.get("title", "")).split())[:60],
                              "messages": len(data["history"])})
            except (OSError, ValueError, KeyError, AttributeError):
                continue
        return found

    def delete(self, ref: str) -> str:
        """Delete one saved session by its number in entries(). Never the one in use."""
        items = self.entries()
        if not ref.isdigit() or not 1 <= int(ref) <= len(items):
            return "usage: /sessions delete <number> (numbers are from /sessions)"
        item = items[int(ref) - 1]
        if item["id"] == self.id:
            return "that is the conversation you are in; /clear first, then delete it"
        try:
            (self.dir / f"{item['id']}.json").unlink()
        except OSError as e:
            return f"could not delete it: {e}"
        return f"deleted: {item['title'] or item['id']}"

    def load(self, ref: str | None = None) -> tuple[list[dict] | None, str]:
        """ref: None = newest, a number from list(), or an id. Returns (history, id-or-error)."""
        items = self.entries()
        if not items:
            return None, "no saved sessions for this project"
        if ref is None:
            pick = items[0]
        elif ref.isdigit():
            n = int(ref)
            if not 1 <= n <= len(items):
                return None, f"no session number {n} (see /sessions)"
            pick = items[n - 1]
        else:
            pick = next((i for i in items if i["id"] == ref), None)
            if not pick:
                return None, f"no session '{ref[:40]}' (see /sessions)"
        data = json.loads((self.dir / f"{pick['id']}.json").read_text(encoding="utf-8"))
        return data["history"], pick["id"]


def uses_tools(history) -> bool:
    return any(m.get("tool_calls") for m in history if m.get("role") == "assistant")
