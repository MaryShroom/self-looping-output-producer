"""Read-only search tools: grep (search file contents) and glob (find files by name).

Plain Python, nothing to install. Guard rails:
  - never searches inside .env files (except .env.example)
  - skips .git, virtual environments, node_modules and caches, and whatever .gitignore files
    exclude (gitignore.py); include_ignored=true searches those too
  - skips binary files and files over 1 MB (and says how many it skipped)
  - never shows anything on the project's deny list (deny.py), whatever include_ignored says
  - skips symlinks that point outside the project
  - caps the number of results and the length of each line shown
  - gives up after a time budget and says the results may be incomplete

Limit: the regular expression runs inside SLOP, so a pathological pattern (for example
nested quantifiers like "(a+)+$") can be slow on long lines. Lines are cut to 2000
characters before matching, which keeps this in check.
"""
import os
import re
import time
from pathlib import Path

from slop import deny
from slop import gitignore

SKIP_DIRS = {
    ".git", ".venv", "venv", "node_modules", "__pycache__",
    ".mypy_cache", ".pytest_cache", ".ruff_cache", ".tox",
}
MAX_FILE_BYTES = 1_000_000
MAX_LINE_SCAN = 2000        # characters of a line that are searched
MAX_LINE_SHOWN = 200        # characters of a matching line that are shown
DEFAULT_GREP_RESULTS, MAX_GREP_RESULTS = 100, 500
DEFAULT_GLOB_RESULTS, MAX_GLOB_RESULTS = 200, 1000
TIME_BUDGET = 10.0          # seconds
MAX_FILES_VISITED = 200_000
MAX_BRACE_EXPANSIONS = 50


def _is_secret_name(name: str) -> bool:
    return name.startswith(".env") and name != ".env.example"


def _clamp(value, low: int, high: int, default: int) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return default
    return max(low, min(number, high))


def _as_bool(value) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1", "yes", "y", "on")
    return bool(value)


# --- glob patterns --------------------------------------------------------------------------------

_BRACES = re.compile(r"\{([^{}]*)\}")


def expand_braces(pattern: str) -> list[str]:
    """'*.{py,js}' -> ['*.py', '*.js'] (nesting works too)."""
    m = _BRACES.search(pattern)
    if not m:
        return [pattern]
    out = []
    for alt in m.group(1).split(","):
        out += expand_braces(pattern[: m.start()] + alt + pattern[m.end():])
        if len(out) > MAX_BRACE_EXPANSIONS:
            raise ValueError("too many {a,b} alternatives in the pattern")
    return list(dict.fromkeys(out))        # nested braces can produce repeats


def _translate(glob: str) -> str:
    """One glob (no braces) -> regular expression source."""
    i, n, out = 0, len(glob), []
    while i < n:
        c = glob[i]
        if c == "*":
            if glob[i:i + 2] == "**":
                j = i + 2
                if glob[j:j + 1] == "/":
                    out.append("(?:.*/)?")     # '**/' = zero or more folders
                    i = j + 1
                else:
                    out.append(".*")
                    i = j
            else:
                out.append("[^/]*")
                i += 1
        elif c == "?":
            out.append("[^/]")
            i += 1
        elif c == "[":
            j = i + 1
            if j < n and glob[j] in "!^":
                j += 1
            if j < n and glob[j] == "]":
                j += 1
            while j < n and glob[j] != "]":
                j += 1
            if j >= n:                         # no closing bracket: a literal '['
                out.append(re.escape(c))
                i += 1
            else:
                body = glob[i + 1:j].replace("\\", "\\\\")
                if body and body[0] in "!^":
                    body = "^" + body[1:]
                out.append(f"[{body}]")
                i = j + 1
        else:
            out.append(re.escape(c))
            i += 1
    return "".join(out)


def compile_glob(pattern: str):
    """Returns match(relative_posix_path) -> bool.

    A pattern without '/' (like '*.py') matches file names at any depth; a pattern with
    '/' (like 'tests/test_*.py' or '**/*.py') matches the path from the search folder.
    """
    pattern = (pattern or "").strip()
    if not pattern:
        raise ValueError("pattern must not be empty")
    if pattern.startswith(("/", "~")):
        raise ValueError("pattern must be relative to the project folder")
    if ".." in pattern.replace("\\", "/").split("/"):
        raise ValueError("pattern must not contain '..'")
    while pattern.startswith("./"):
        pattern = pattern[2:]
    compiled = []
    for alt in expand_braces(pattern):
        compiled.append(("/" not in alt, re.compile(_translate(alt))))

    def match(rel: str) -> bool:
        name = rel.rsplit("/", 1)[-1]
        return any(rx.fullmatch(name if anywhere else rel) for anywhere, rx in compiled)

    return match


# --- walking ------------------------------------------------------------------------------------------

def iter_files(base: Path, root: Path | None = None, include_ignored: bool = False, stats=None):
    """Files under base in a stable order. Skips SKIP_DIRS and, when `root` (the project folder)
    is given, whatever the .gitignore files from root down exclude. With include_ignored only .git
    is skipped. Never follows folder symlinks. `stats["gitignore"]` is set if any rule applied."""
    skip = {".git"} if include_ignored else SKIP_DIRS
    matcher = gitignore.Matcher(root, base) if root is not None and not include_ignored else None
    chains = {os.fspath(base): matcher.start()} if matcher else {}
    hide = root is not None and deny.active()
    cut = len(os.fspath(root)) + 1 if hide else 0
    for dirpath, dirnames, filenames in os.walk(base):
        chain = chains.pop(dirpath, [])
        kept = []
        for d in sorted(dirnames):
            full = os.path.join(dirpath, d)
            if d in skip or (matcher and matcher.ignored(chain, full, True)):
                continue
            if hide and deny.entry_denied(full[cut:].replace(os.sep, "/"), True):
                continue
            if matcher:
                chains[full] = matcher.descend(chain, full)
            kept.append(d)
        dirnames[:] = kept
        for name in sorted(filenames):
            full = os.path.join(dirpath, name)
            if matcher and matcher.ignored(chain, full, False):
                continue
            if hide and deny.entry_denied(full[cut:].replace(os.sep, "/"), False):
                continue
            yield Path(full)
    if stats is not None and matcher:
        stats["gitignore"] = matcher.found_rules


def _inside(path: Path, root: Path) -> bool:
    try:
        resolved = path.resolve()
    except (OSError, RuntimeError):
        return False
    return resolved == root or root in resolved.parents


def _count(n: int, word: str) -> str:
    if n == 1:
        return f"{n} {word}"
    return f"{n} {word}" + ("es" if word.endswith(("ch", "s", "x")) else "s")


def _notes(*notes) -> str:
    notes = [n for n in notes if n]
    return "(" + "; ".join(notes) + ")" if notes else ""


# --- glob ------------------------------------------------------------------------------------------------

IGNORE_HINT = ("(.gitignore rules were applied; pass include_ignored=true to search ignored files "
               "too)")
HINT_SECONDS = 3.0          # extra time allowed to look for matches among ignored files
HINT_NAMES = 5
HINT_RESULTS = 50


def _ignored_note(names: list[str], found: str, timed_out: bool) -> str:
    """What to tell the model when nothing matched but .gitignore rules hid some files.
    `found` says what was found among them, e.g. '2 ignored files match'."""
    if names:
        return (f"but {found}: {', '.join(names)}. Pass include_ignored=true to include them.")
    if timed_out:
        return IGNORE_HINT
    return "(.gitignore rules were applied; no ignored file matches either)"


def find_files(root: Path, base: Path, pattern: str, max_results=DEFAULT_GLOB_RESULTS,
               include_ignored=False) -> str:
    match = compile_glob(pattern)
    limit = _clamp(max_results, 1, MAX_GLOB_RESULTS, DEFAULT_GLOB_RESULTS)
    if not base.is_dir():
        raise ValueError("path is not a folder")
    deadline = time.monotonic() + TIME_BUDGET
    found, visited, timed_out = [], 0, False
    stats = {}
    for p in iter_files(base, root, _as_bool(include_ignored), stats):
        visited += 1
        if visited > MAX_FILES_VISITED or time.monotonic() > deadline:
            timed_out = True
            break
        if match(p.relative_to(base).as_posix()):
            found.append(p.relative_to(root).as_posix())
    shown = found[:limit]
    more = f"{len(found) - limit} more not shown, narrow the pattern or path" if len(found) > limit else ""
    stopped = f"search stopped after {TIME_BUDGET:g}s, results may be incomplete" if timed_out else ""
    if not shown:
        hint = ""
        if "/" in pattern:
            hint = ("Patterns with '/' match the path from the search folder; a pattern without '/' "
                    "(like '*.py') matches file names at any depth.")
        ignore = ""
        if stats.get("gitignore") and not _as_bool(include_ignored):
            names, total, late = [], 0, False
            stop = time.monotonic() + HINT_SECONDS
            for q in iter_files(base, root, True):
                if time.monotonic() > stop:
                    late = True
                    break
                if match(q.relative_to(base).as_posix()):
                    total += 1
                    if len(names) < HINT_NAMES:
                        names.append(q.relative_to(root).as_posix())
            more = f" (showing {len(names)})" if total > len(names) else ""
            ignore = _ignored_note(
                names, (f"1 ignored file matches" if total == 1 else f"{total} ignored files match") + more, late)
        return "\n".join(
            [f"no files match (checked {_count(visited, 'file')})", _notes(stopped), hint, ignore]).strip()
    return "\n".join(shown + [n for n in (_notes(more, stopped),) if n])


SIMILAR_SECONDS = 2.0
SIMILAR_MAX = 3


def similar_files(root: Path, wanted: str) -> list[str]:
    """Project files with the same name as `wanted` (a path the model guessed), case ignored, so a
    "file not found" can say where the file really is. Obeys .gitignore and the deny list; never
    suggests a secrets file."""
    name = os.path.basename(wanted.replace("\\", "/").rstrip("/")).lower()
    if not name or _is_secret_name(name):
        return []
    found, stop = [], time.monotonic() + SIMILAR_SECONDS
    for p in iter_files(root, root):
        if time.monotonic() > stop:
            break
        if p.name.lower() == name and not _is_secret_name(p.name):
            found.append(p.relative_to(root).as_posix())
            if len(found) == SIMILAR_MAX:
                break
    return found


# --- grep --------------------------------------------------------------------------------------------------

def _scan(root, base, rx, include_match, limit, include_ignored, single, deadline, stats=None) -> dict:
    """Search files for rx. Returns the matching lines and what was skipped."""
    files = [base] if single else iter_files(base, root, include_ignored, stats)
    out = {"results": [], "matched": set(), "too_big": 0, "timed_out": False, "truncated": False,
           "searched": 0}                        # searched: files whose text was actually looked at
    visited = 0
    for p in files:
        visited += 1
        if visited > MAX_FILES_VISITED or time.monotonic() > deadline:
            out["timed_out"] = True
            break
        if _is_secret_name(p.name):
            continue
        rel_base = p.name if single else p.relative_to(base).as_posix()
        if include_match and not include_match(rel_base):
            continue
        if not _inside(p, root):                 # a symlink pointing out of the project
            continue
        try:
            if p.stat().st_size > MAX_FILE_BYTES:
                out["too_big"] += 1
                continue
            data = p.read_bytes()
        except OSError:
            continue
        if b"\0" in data[:8192]:                 # binary file
            continue
        out["searched"] += 1
        rel = p.relative_to(root).as_posix()
        for number, line in enumerate(data.decode("utf-8", errors="replace").splitlines(), 1):
            if rx.search(line[:MAX_LINE_SCAN]):
                text = line.strip()
                if len(text) > MAX_LINE_SHOWN:
                    text = text[:MAX_LINE_SHOWN] + "…"
                out["results"].append(f"{rel}:{number}: {text}")
                out["matched"].add(rel)
                if len(out["results"]) >= limit:
                    out["truncated"] = True
                    break
        if out["truncated"]:
            break
    return out


def grep_files(root: Path, base: Path, pattern: str, include=None, ignore_case=False,
               literal=False, max_results=DEFAULT_GREP_RESULTS, include_ignored=False) -> str:
    if not isinstance(pattern, str) or pattern == "":
        raise ValueError("pattern must not be empty")
    flags = re.IGNORECASE if _as_bool(ignore_case) else 0
    try:
        rx = re.compile(re.escape(pattern) if _as_bool(literal) else pattern, flags)
    except re.error as e:
        raise ValueError(f"invalid regular expression: {e}. Use literal=true to search for plain text.")
    include_match = compile_glob(include) if include else None
    limit = _clamp(max_results, 1, MAX_GREP_RESULTS, DEFAULT_GREP_RESULTS)
    single = base.is_file()
    ignored = _as_bool(include_ignored)
    stats = {}
    r = _scan(root, base, rx, include_match, limit, ignored, single,
              time.monotonic() + TIME_BUDGET, stats)
    results, matched_files = r["results"], r["matched"]

    big = (f"skipped {_count(r['too_big'], 'file')} larger than {MAX_FILE_BYTES // 1_000_000} MB"
           if r["too_big"] else "")
    stopped = f"search stopped after {TIME_BUDGET:g}s, results may be incomplete" if r["timed_out"] else ""
    if r["truncated"]:
        summary = _notes(
            f"stopped after {limit} matches; narrow it with `include` or a more specific path",
            big, stopped)
    elif results:
        summary = _notes(
            f"{_count(len(results), 'match')} in {_count(len(matched_files), 'file')}", big, stopped)
    else:
        hint = ""
        if r["searched"] == 0 and include:
            hint = (f"no file matched include='{include}'. Patterns without '/' match file names at any "
                    "depth, patterns with '/' match the path from the search folder. "
                    "Try again without `include`.")
        ignore = ""
        if stats.get("gitignore") and not ignored and not single:
            more = _scan(root, base, rx, include_match, HINT_RESULTS, True, False,
                         time.monotonic() + HINT_SECONDS)
            names = sorted(more["matched"])[:HINT_NAMES]
            n = len(more["results"])
            found = (f"{_count(n, 'match')} in {_count(len(more['matched']), 'ignored file')}"
                     + (" or more" if more["truncated"] else ""))
            ignore = _ignored_note(names, found, more["timed_out"])
        return "\n".join(
            [f"no matches (searched {_count(r['searched'], 'file')})", _notes(big, stopped), hint,
             ignore]).strip()
    return "\n".join(results + [summary])
