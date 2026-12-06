"""A small, dependency-free reader for .gitignore files, used by grep and glob.

Follows the rules in `man gitignore`: patterns in a .gitignore apply below that file's folder; the
last matching pattern wins, and a deeper file beats a shallower one; `!` re-includes; a trailing `/`
means folders only; a `/` at the start or in the middle anchors the pattern to the file's folder;
`*`, `?` and `[...]` never match `/`; `**` crosses folders; `\\` escapes. Also read:
`.git/info/exclude` (below every .gitignore in precedence).

Not read: your global ignore file (core.excludesFile) and anything git itself would only learn from
its config. Files git tracks despite a matching pattern are still treated as ignored here, since
that needs the index; searching them takes include_ignored=true. Nothing here runs git.
"""
import os
import re
from pathlib import Path

MAX_BYTES = 1_000_000
MAX_RULES = 5000


class Rule:
    __slots__ = ("negated", "dir_only", "rx")

    def __init__(self, negated: bool, dir_only: bool, rx):
        self.negated, self.dir_only, self.rx = negated, dir_only, rx


def _class(pattern: str, i: int):
    """A [...] group starting at pattern[i]: (regex, next index), or None if it is not closed."""
    j = i + 1
    if j < len(pattern) and pattern[j] in "!^":
        j += 1
    if j < len(pattern) and pattern[j] == "]":
        j += 1
    while j < len(pattern) and pattern[j] != "]":
        j += 1
    if j >= len(pattern):
        return None
    body = pattern[i + 1:j]
    negate = body[:1] in ("!", "^")
    if negate:
        body = body[1:]
    inner = "".join("-" if ch == "-" else re.escape(ch) for ch in body)
    return "(?!/)[" + ("^" if negate else "") + inner + "]", j + 1


def _translate(p: str) -> str:
    out, i, n = [], 0, len(p)
    while i < n:
        c = p[i]
        if c == "\\" and i + 1 < n:
            out.append(re.escape(p[i + 1]))
            i += 2
        elif c == "*":
            j = i
            while j < n and p[j] == "*":
                j += 1
            boundary = (i == 0 or p[i - 1] == "/") and (j == n or p[j] == "/")
            if j - i >= 2 and boundary:
                if j == n:
                    out.append(".*")                  # trailing "/**": everything inside
                else:
                    out.append("(?:.*/)?")            # "**/" or "/**/": any number of folders
                    j += 1
            else:
                out.append("[^/]*")
            i = j
        elif c == "?":
            out.append("[^/]")
            i += 1
        elif c == "[":
            group = _class(p, i)
            if group is None:
                out.append(re.escape(c))
                i += 1
            else:
                out.append(group[0])
                i = group[1]
        else:
            out.append(re.escape(c))
            i += 1
    return "".join(out)


def parse_line(line: str):
    line = line.rstrip("\r\n")
    while line.endswith(" ") and not line.endswith("\\ "):
        line = line[:-1]
    if not line or line.startswith("#") or line.endswith("\\") and not line.endswith("\\\\"):
        return None
    negated = line.startswith("!")
    if negated:
        line = line[1:]
    dir_only = line.endswith("/")
    line = line.rstrip("/")
    if not line:
        return None
    anchored = "/" in line
    if line.startswith("/"):
        line = line[1:]
    try:
        rx = re.compile(("^" if anchored else "^(?:.*/)?") + _translate(line) + "$")
    except re.error:
        return None
    return Rule(negated, dir_only, rx)


def parse(text: str) -> list[Rule]:
    rules = []
    for line in text.splitlines():
        rule = parse_line(line)
        if rule:
            rules.append(rule)
            if len(rules) >= MAX_RULES:
                break
    return rules


def load(path) -> list[Rule]:
    p = Path(path)
    try:
        if p.is_symlink() or not p.is_file() or p.stat().st_size > MAX_BYTES:
            return []
        return parse(p.read_text(encoding="utf-8", errors="replace"))
    except OSError:
        return []


class Matcher:
    """Ignore rules for a walk that starts at `base` inside the project `root`.

    A "chain" is the list of (folder, rules) in force at some folder, shallowest first."""

    def __init__(self, root, base):
        self.root, self.base = str(root), str(base)
        self.found_rules = False

    def _add(self, chain, folder: str, rules):
        if rules:
            self.found_rules = True
            chain = chain + [(folder, rules)]
        return chain

    def start(self) -> list:
        chain = self._add([], self.root, load(os.path.join(self.root, ".git", "info", "exclude")))
        folder = self.root
        chain = self._add(chain, folder, load(os.path.join(folder, ".gitignore")))
        try:
            parts = Path(self.base).relative_to(self.root).parts
        except ValueError:
            return chain
        for part in parts:
            folder = os.path.join(folder, part)
            chain = self._add(chain, folder, load(os.path.join(folder, ".gitignore")))
        return chain

    def descend(self, chain, folder: str) -> list:
        return self._add(chain, folder, load(os.path.join(folder, ".gitignore")))

    @staticmethod
    def ignored(chain, path: str, is_dir: bool) -> bool:
        decision = False
        for folder, rules in chain:
            rel = path[len(folder) + 1:].replace(os.sep, "/")
            for rule in rules:
                if (is_dir or not rule.dir_only) and rule.rx.match(rel):
                    decision = not rule.negated
        return decision
