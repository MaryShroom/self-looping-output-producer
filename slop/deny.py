"""The project's deny list: files and folders SLOP must never show the model.

Set with `deny = [...]` in .slop.toml (see config.py). Entries use .gitignore pattern syntax, relative
to the project folder: a plain name matches at any depth, `/name` only at the top, a trailing `/` means
folders, `*`, `?`, `[a-z]` and `**` work as in .gitignore. (`!` and `#` lines are not allowed.)

Enforced here:
  - read_file, write_file, edit_file, list_files, grep, glob: a denied path is refused, and denied
    entries are left out of listings and search results (include_ignored does not override this)
  - bash inside the sandbox: a denied file or folder cannot be opened ("Permission denied", the same
    as .env files). Their names can still show up in `ls`. (Folders need bubblewrap 0.5 or newer.)
Not enforced: a bash command that runs WITHOUT the sandbox (SLOP says so when it asks), and the
creation of a NEW file whose name matches (the sandbox cannot forbid a name that does not exist yet).
Matching is case-sensitive, like git on Linux.
"""
import os
import time
from pathlib import Path

from slop import gitignore

MAX_PATTERNS = 100
MAX_PATTERN_CHARS = 200
SCAN_FILE_LIMIT = 200_000
SCAN_SECONDS = 5.0

_rules: list = []
_patterns: list = []


def check_pattern(pattern: str) -> str | None:
    """Why this entry cannot be used, or None if it can."""
    if not pattern.strip():
        return "is empty"
    if len(pattern) > MAX_PATTERN_CHARS:
        return "is too long"
    if pattern.startswith(("!", "#")):
        return "may not start with ! or #"
    if any(ord(c) < 32 for c in pattern):
        return "contains control characters"
    if gitignore.parse_line(pattern) is None:
        return "is not a usable pattern"
    return None


def set_patterns(patterns) -> None:
    global _rules, _patterns
    _patterns = [p for p in patterns if check_pattern(p) is None]
    _rules = [gitignore.parse_line(p) for p in _patterns]


def patterns() -> list[str]:
    return list(_patterns)


def active() -> bool:
    return bool(_rules)


def entry_denied(rel: str, is_dir: bool) -> bool:
    """Does this one path (relative to the project, '/' separated) match a pattern?"""
    for rule in _rules:
        if (is_dir or not rule.dir_only) and rule.rx.match(rel):
            return True
    return False


def is_denied(rel: str, is_dir: bool = False) -> bool:
    """Is this path, or any folder above it, denied?"""
    if not _rules or rel in ("", "."):
        return False
    parts = rel.split("/")
    for i in range(1, len(parts)):
        if entry_denied("/".join(parts[:i]), True):
            return True
    return entry_denied(rel, is_dir)


def masks(root) -> tuple[list[str], list[str]]:
    """(files, folders) under root that the sandbox must hide. Raises ValueError if the project is
    too big to scan completely, so the caller can refuse to run rather than run half-protected."""
    if not _rules:
        return [], []
    root = os.fspath(root)
    files, folders = [], []
    deadline = time.monotonic() + SCAN_SECONDS
    seen = 0
    for dirpath, dirnames, filenames in os.walk(root):
        keep = []
        for d in sorted(dirnames):
            full = os.path.join(dirpath, d)
            if entry_denied(full[len(root) + 1:].replace(os.sep, "/"), True):
                if not os.path.islink(full):
                    folders.append(full)
                continue
            if d != ".git":
                keep.append(d)
        dirnames[:] = keep
        for name in filenames:
            seen += 1
            full = os.path.join(dirpath, name)
            if entry_denied(full[len(root) + 1:].replace(os.sep, "/"), False):
                files.append(full)
        if seen > SCAN_FILE_LIMIT or time.monotonic() > deadline:
            raise ValueError("the project is too large to apply the deny list to a shell command; "
                             "narrow the deny list or run without a deny list")
    return files, folders
