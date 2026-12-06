"""Tests for .gitignore handling in grep/glob. Where git is installed, the same tree is also given
to real `git` and the two answers must agree.

Run:  python tests/test_gitignore.py     (or: pytest)
"""
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from slop import gitignore  # noqa: E402
from slop import search  # noqa: E402

HAVE_GIT = shutil.which("git") is not None


def build(files: dict, ignores: dict) -> Path:
    """files: {path: text}; ignores: {folder: .gitignore text} ('' = the project root)."""
    root = Path(tempfile.mkdtemp()).resolve()
    for rel, text in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    for folder, text in ignores.items():
        d = root / folder
        d.mkdir(parents=True, exist_ok=True)
        (d / ".gitignore").write_text(text)
    return root


def mine(root: Path, base=None) -> set:
    found = {p.relative_to(root).as_posix() for p in search.iter_files(base or root, root)}
    return {f for f in found if not f.endswith(".gitignore")}


def git_says(root: Path) -> set:
    env = dict(os.environ, GIT_CONFIG_GLOBAL="/dev/null", GIT_CONFIG_SYSTEM="/dev/null")
    subprocess.run(["git", "init", "-q"], cwd=root, check=True, env=env)
    out = subprocess.run(["git", "ls-files", "-o", "--exclude-standard", "-z"], cwd=root, check=True,
                         capture_output=True, text=True, env=env).stdout
    return {f for f in out.split("\0") if f and not f.endswith(".gitignore")}


FILES = {
    "a.py": "x", "b.pyc": "x", "README.md": "x", "notes.txt": "x", "Makefile": "x",
    "src/main.py": "x", "src/util.pyc": "x", "src/deep/mod.py": "x", "src/deep/mod.log": "x",
    "build/out.o": "x", "build/sub/gen.py": "x", "dist/pkg.whl": "x",
    "docs/guide.md": "x", "docs/api/ref.md": "x", "docs/build/x.html": "x",
    "logs/app.log": "x", "logs/keep.log": "x", "tmp/a/b/c.txt": "x", "tmp/readme": "x",
    "foo.txt": "x", "sub/foo.txt": "x", "sub/bar.txt": "x", "sub/sub2/foo.txt": "x",
    "[x].txt": "x", "a b.txt": "x", "!bang.txt": "x", "#hash.txt": "x", "trail ": "x",
    "node/x.js": "x", "test_a.py": "x", "tests/test_b.py": "x", "tests/data/big.bin": "x",
}

CASES = {
    "extension": "*.pyc\n*.log\n",
    "dir only": "build/\ndist/\n",
    "anchored": "/build\n/foo.txt\n",
    "anchored middle": "docs/build\nsrc/deep/*.log\n",
    "unanchored name": "foo.txt\nbuild\n",
    "negation": "*.log\n!keep.log\n",
    "negation dir order": "logs/\n!logs/keep.log\n",
    "negation below ignored dir": "logs\n!logs/keep.log\n",
    "double star lead": "**/foo.txt\n**/build\n",
    "double star trail": "tmp/**\n",
    "double star middle": "docs/**/ref.md\nsrc/**/mod.py\n",
    "question and class": "?.py\n[ab].pyc\nfoo.[a-z]xt\n",
    "negated class": "[!a]*.pyc\n",
    "comments and blanks": "# comment\n\n*.pyc\n   \n",
    "escaped specials": "\\#hash.txt\n\\!bang.txt\n\\[x\\].txt\n",
    "trailing space": "a\\ b.txt\ntrail\\ \n",
    "star only in name": "*.txt\n!notes.txt\n",
    "dir slash not file": "node/\ntest_a.py/\n",
    "nested wildcard dirs": "*/build/\n",
    "star does not cross slash": "docs/*.md\nsrc/*.py\n",
    "crlf": "*.pyc\r\nbuild/\r\n",
    "everything but": "*\n!*/\n!*.md\n",
}


def test_patterns_agree_with_real_git():
    if not HAVE_GIT:
        return
    bad = []
    for name, text in CASES.items():
        root = build(FILES, {"": text})
        try:
            a, b = mine(root), git_says(root)
            if a != b:
                bad.append(f"{name}: only mine {sorted(a - b)}, only git {sorted(b - a)}")
        finally:
            shutil.rmtree(root, ignore_errors=True)
    assert not bad, "\n".join(bad)


def test_nested_gitignore_files_agree_with_real_git():
    if not HAVE_GIT:
        return
    scenarios = [
        {"": "*.log\n", "logs": "!keep.log\n"},                    # deeper file re-includes
        {"": "build/\n", "src": "*.py\n", "src/deep": "!mod.py\n"},
        {"sub": "foo.txt\n/bar.txt\n"},                            # anchored to its own folder
        {"docs": "*.md\n!guide.md\n", "docs/api": "ref.md\n"},
        {"": "foo.txt\n", "sub": "!foo.txt\n"},
    ]
    bad = []
    for ignores in scenarios:
        root = build(FILES, ignores)
        try:
            a, b = mine(root), git_says(root)
            if a != b:
                bad.append(f"{ignores}: only mine {sorted(a - b)}, only git {sorted(b - a)}")
        finally:
            shutil.rmtree(root, ignore_errors=True)
    assert not bad, "\n".join(bad)


def test_info_exclude_is_read_below_gitignore():
    root = build(FILES, {"": "!*.log\n"})
    try:
        (root / ".git" / "info").mkdir(parents=True)
        (root / ".git" / "info" / "exclude").write_text("*.log\n*.pyc\n")
        got = mine(root)
        assert "logs/app.log" in got and "b.pyc" not in got       # .gitignore beats the exclude file
        if HAVE_GIT:
            assert got == git_says(root)
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_searching_inside_a_subfolder_still_honours_parent_rules():
    root = build(FILES, {"": "*.log\n", "docs": "api/\n"})
    try:
        got = mine(root, root / "docs")
        assert "docs/guide.md" in got and "docs/api/ref.md" not in got
        got = mine(root, root / "logs")
        assert got == set()                                        # *.log covers everything there
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_pointing_at_an_ignored_folder_searches_it():
    root = build(FILES, {"": "build/\n"})
    try:
        assert "build/out.o" in mine(root, root / "build")
        assert not any(f.startswith("build/") for f in mine(root))
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_include_ignored_turns_it_off_but_still_skips_dot_git():
    root = build(FILES, {"": "build/\n*.log\n"})
    try:
        (root / ".git").mkdir()
        (root / ".git" / "config").write_text("x")
        got = {p.relative_to(root).as_posix() for p in search.iter_files(root, root, include_ignored=True)}
        assert "build/out.o" in got and "logs/app.log" in got and ".git/config" not in got
        node = root / "node_modules"
        node.mkdir()
        (node / "x.js").write_text("x")
        again = {p.relative_to(root).as_posix() for p in search.iter_files(root, root, include_ignored=True)}
        assert "node_modules/x.js" in again                          # noise folders are searched too
        default = {p.relative_to(root).as_posix() for p in search.iter_files(root, root)}
        assert "node_modules/x.js" not in default
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_grep_and_glob_apply_gitignore_and_say_so_when_nothing_is_found():
    root = build({"src/a.py": "needle", "build/gen.py": "needle", "x.log": "needle"},
                 {"": "build/\n*.log\n"})
    try:
        out = search.grep_files(root, root, "needle", literal=True)
        assert "src/a.py:1" in out and "build/" not in out and "x.log" not in out
        assert "1 match in 1 file" in out
        both = search.grep_files(root, root, "needle", literal=True, include_ignored=True)
        assert "build/gen.py" in both and "x.log" in both
        assert "build/gen.py" not in search.find_files(root, root, "*.py")
        assert "build/gen.py" in search.find_files(root, root, "*.py", include_ignored=True)
        none = search.find_files(root, root, "*.log")
        assert none.startswith("no files match") and "1 ignored file matches: x.log" in none
        assert "include_ignored=true" in none
        nothing = search.find_files(root, root, "*.zzz")
        assert "no ignored file matches either" in nothing
        nothing = search.grep_files(root, root, "zzz", literal=True)
        assert nothing.startswith("no matches") and "no ignored file matches either" in nothing
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_empty_results_name_the_ignored_files_that_do_match():
    root = build({"src/a.py": "x", "build/gen.py": "needle here", "build/more.py": "needle too",
                  "x.log": "needle"}, {"": "build/\n*.log\n"})
    try:
        out = search.grep_files(root, root, "needle", literal=True)
        assert out.startswith("no matches") and "3 matches in 3 ignored files" in out
        assert "build/gen.py" in out and "include_ignored=true" in out
        out = search.grep_files(root, root, "nope", literal=True)
        assert "no ignored file matches either" in out
        out = search.find_files(root, root, "gen.*")
        assert "1 ignored file matches: build/gen.py" in out
        out = search.find_files(root, root, "*.py", include_ignored=True)
        assert "build/gen.py" in out and "ignored" not in out
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_one_ignored_file_is_described_in_the_singular():
    root = build({"build/a.txt": "needle", "b.txt": "x"}, {"": "build/\n"})
    try:
        out = search.grep_files(root, root, "needle", literal=True)
        assert "1 match in 1 ignored file: build/a.txt" in out
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_no_hint_when_there_is_no_gitignore():
    root = build({"a.py": "x"}, {})
    try:
        assert "include_ignored" not in search.find_files(root, root, "*.zzz")
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_a_single_file_is_searched_even_if_ignored():
    root = build({"x.log": "needle"}, {"": "*.log\n"})
    try:
        assert "x.log:1" in search.grep_files(root, root / "x.log", "needle", literal=True)
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_hostile_or_broken_gitignore_files_are_harmless():
    root = build({"a.py": "x"}, {"": "\x00\xff[\n(((\n*\\\n[z-a]\n" + "x\n" * 10000})
    try:
        assert "a.py" in mine(root)
        (root / ".gitignore").write_bytes(b"\xff\xfe*.py\n")           # not UTF-8
        mine(root)
        (root / ".gitignore").unlink()
        (root / ".gitignore").symlink_to("/etc/passwd")                # a link is not followed
        assert "a.py" in mine(root)
        (root / ".gitignore").unlink()
        (root / ".gitignore").write_text("*" * 2_000_000)              # too big: ignored
        assert "a.py" in mine(root)
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_rule_limit_and_parse_edge_cases():
    assert len(gitignore.parse("a\n" * (gitignore.MAX_RULES + 10))) == gitignore.MAX_RULES
    assert gitignore.parse_line("") is None and gitignore.parse_line("#x") is None
    assert gitignore.parse_line("/") is None and gitignore.parse_line("!") is None
    assert gitignore.parse_line("foo\\") is None                       # dangling backslash


def test_the_tools_accept_include_ignored():
    from slop import tools
    names = {s["name"]: s for s in tools.TOOL_SPECS}
    for tool in ("grep", "glob"):
        assert names[tool]["parameters"]["properties"]["include_ignored"]["type"] == "boolean"
    old = tools.ROOT
    root = build({"b/x.py": "needle", "a.py": "needle"}, {"": "b/\n"})
    try:
        tools.ROOT = root
        assert "b/x.py" not in tools.run_tool("grep", {"pattern": "needle"})
        assert "b/x.py" in tools.run_tool("grep", {"pattern": "needle", "include_ignored": True})
        assert "b/x.py" in tools.run_tool("glob", {"pattern": "*.py", "include_ignored": True})
        assert "b/x.py" not in tools.run_tool("glob", {"pattern": "*.py"})
    finally:
        tools.ROOT = old
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    print(f"{len(tests)} passed")
