"""Tests for the project deny list (`deny = [...]` in .slop.toml). No network.

Run:  python tests/test_deny.py     (or: pytest)
"""
import contextlib
import io
import os
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from slop import config  # noqa: E402
from slop import deny  # noqa: E402
from slop import search  # noqa: E402
from slop import shell  # noqa: E402
from slop import tools  # noqa: E402

FILES = {
    "README.md": "readme needle", "super_secret.txt": "do not open needle", "app/main.py": "needle",
    "app/super_secret.txt": "nested needle", "secrets/key.txt": "needle", "secrets/sub/more.txt": "needle",
    "certs/a.pem": "needle", "certs/b.crt": "needle", "docs/guide.md": "needle",
}


@contextlib.contextmanager
def project(*patterns, files=None):
    root = Path(tempfile.mkdtemp()).resolve()
    for rel, text in (files or FILES).items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    old = tools.ROOT
    tools.ROOT = root
    deny.set_patterns(patterns)
    try:
        yield root
    finally:
        tools.ROOT = old
        deny.set_patterns([])
        shutil.rmtree(root, ignore_errors=True)


def refused(fn, *a, **kw) -> str:
    try:
        fn(*a, **kw)
    except ValueError as e:
        return str(e)
    raise AssertionError("expected the call to be refused")


# --- pattern rules ---------------------------------------------------------------------------

def test_a_not_found_hint_never_names_a_denied_file():
    files = {"secrets/target.py": "x", "public/target.py": "y", "secrets/only_here.py": "z"}
    with project("secrets/", files=files) as root:
        assert search.similar_files(root, "target.py") == ["public/target.py"]
        assert search.similar_files(root, "only_here.py") == []
        out = tools.run_tool("read_file", {"path": "only_here.py"})
        assert "file not found" in out and "secrets" not in out
    with project(files=files) as root:                                  # with no deny list it is found
        assert search.similar_files(root, "only_here.py") == ["secrets/only_here.py"]


def test_a_plain_name_matches_at_any_depth_but_not_look_alikes():
    deny.set_patterns(["super_secret.txt"])
    try:
        assert deny.is_denied("super_secret.txt") and deny.is_denied("app/super_secret.txt")
        assert not deny.is_denied("super_secret.txt.bak") and not deny.is_denied("my_super_secret.txt")
    finally:
        deny.set_patterns([])


def test_anchored_folder_wildcard_and_double_star_patterns():
    deny.set_patterns(["/top.txt", "secrets/", "*.pem", "docs/**/private.md"])
    try:
        assert deny.is_denied("top.txt") and not deny.is_denied("a/top.txt")
        assert deny.is_denied("secrets/key.txt") and deny.is_denied("x/secrets/sub/k.txt")
        assert deny.is_denied("secrets", True) and not deny.is_denied("secrets", False)  # folders only
        assert deny.is_denied("certs/a.pem") and not deny.is_denied("certs/a.crt")
        assert deny.is_denied("docs/a/b/private.md") and not deny.is_denied("other/private.md")
    finally:
        deny.set_patterns([])


def test_nothing_is_denied_with_an_empty_list():
    deny.set_patterns([])
    assert not deny.active() and not deny.is_denied("anything/at/all")


def test_bad_entries_are_explained_and_never_applied():
    for bad in ("", "   ", "!keep", "#comment", "x" * 300, "a\x00b", "/"):
        assert deny.check_pattern(bad), repr(bad)
    deny.set_patterns(["ok.txt", "!no", ""])
    try:
        assert deny.patterns() == ["ok.txt"]
    finally:
        deny.set_patterns([])


# --- the file tools ----------------------------------------------------------------------------

def test_reading_writing_and_editing_a_denied_file_is_refused():
    with project("super_secret.txt", "secrets/") as root:
        for path in ("super_secret.txt", "app/super_secret.txt", "secrets/key.txt", "secrets/sub/more.txt"):
            assert "deny list" in refused(tools.read_file, path), path
            assert "deny list" in refused(tools.write_file, path, "x"), path
            assert "deny list" in refused(tools.edit_file, path, "needle", "y"), path
        assert (root / "super_secret.txt").read_text() == "do not open needle"
        assert "readme needle" in tools.read_file("README.md")          # others still work
        assert "deny list" in refused(tools.list_files, "secrets")
        assert "deny list" in refused(tools.write_file, "secrets/new.txt", "x")


def test_listings_leave_denied_entries_out():
    with project("super_secret.txt", "secrets/", "*.pem") as root:
        top = tools.list_files(".").splitlines()
        assert "README.md" in top and "super_secret.txt" not in top and "secrets/" not in top
        assert tools.list_files("certs").splitlines() == ["b.crt"]
        assert "super_secret.txt" not in tools.list_files("app")


def test_grep_and_glob_never_show_denied_files_even_with_include_ignored():
    with project("super_secret.txt", "secrets/", "*.pem") as root:
        for flag in (False, True):
            out = tools.run_tool("grep", {"pattern": "needle", "include_ignored": flag})
            assert "README.md" in out and "app/main.py" in out
            assert "super_secret" not in out and "secrets/" not in out and ".pem" not in out
            files = tools.run_tool("glob", {"pattern": "**/*", "include_ignored": flag})
            assert "super_secret" not in files and "secrets/" not in files and "a.pem" not in files
            assert "b.crt" in files
        assert "deny list" in refused(tools.grep_tool, "needle", "secrets")
        assert "deny list" in refused(tools.grep_tool, "needle", "super_secret.txt")


def test_denied_files_are_not_hinted_at_as_ignored_matches():
    with project("super_secret.txt", files={"super_secret.txt": "needle", "a.txt": "x",
                                           ".gitignore": "super_secret.txt\n"}) as root:
        out = search.grep_files(root, root, "needle", literal=True)
        assert "super_secret" not in out and "no ignored file matches either" in out
        out = search.find_files(root, root, "super_secret.*")
        assert "super_secret" not in out.replace("super_secret.*", "")


def test_paths_cannot_get_round_the_list():
    with project("super_secret.txt", "secrets/") as root:
        (root / "link.txt").symlink_to(root / "super_secret.txt")            # a link to a denied file
        (root / "alias").symlink_to(root / "secrets")                         # a link to a denied folder
        (root / "innocent.txt").write_text("harmless")
        (root / "secrets" / "pointer").symlink_to(root / "innocent.txt")      # inside a denied folder
        assert "deny list" in refused(tools.read_file, "link.txt")
        assert "deny list" in refused(tools.read_file, "alias/key.txt")
        assert "deny list" in refused(tools.read_file, "secrets/pointer")
        assert "deny list" in refused(tools.read_file, "app/../super_secret.txt")
        assert "deny list" in refused(tools.read_file, "./secrets/../secrets/key.txt")
        assert "outside" in refused(tools.read_file, "../x")
        assert "harmless" in tools.read_file("innocent.txt")


def test_a_denied_name_that_is_a_link_to_a_harmless_file_is_still_refused():
    with project("super_secret.txt", files={"real.txt": "harmless"}) as root:
        (root / "super_secret.txt").symlink_to(root / "real.txt")
        assert "deny list" in refused(tools.read_file, "super_secret.txt")


# --- the config file -----------------------------------------------------------------------------

def test_config_accepts_deny_entries_without_asking_and_applies_them():
    r = config.parse('deny = ["secrets/", "*.pem", "super_secret.txt", "secrets/"]\n')
    assert r.deny == ["secrets/", "*.pem", "super_secret.txt"] and not r.needs_trust and not r.notes
    try:
        config.apply(r, shell)
        assert deny.active() and deny.is_denied("x/a.pem")
        r.path = Path("/x/.slop.toml")
        assert "deny (hidden from the model): secrets/, *.pem, super_secret.txt" in config.describe(r)
    finally:
        deny.set_patterns([])


def test_config_reports_bad_deny_entries():
    r = config.parse('deny = ["ok", "!x", "#y", "", 5]\n')
    assert r.deny == [] and any("must be a list of strings" in n for n in r.notes)
    r = config.parse('deny = ["ok", "!x", "#y", ""]\n')
    assert r.deny == ["ok"] and len(r.notes) == 3
    many = ", ".join(f'"f{i}"' for i in range(deny.MAX_PATTERNS + 3))
    r = config.parse(f"deny = [{many}]\n")
    assert len(r.deny) == deny.MAX_PATTERNS and any("only the first" in n for n in r.notes)


def test_applying_a_config_without_deny_clears_an_earlier_list():
    deny.set_patterns(["x"])
    config.apply(config.parse(""), shell)
    assert not deny.active()


# --- the sandbox ---------------------------------------------------------------------------------

def test_masks_list_denied_files_and_folders_and_skip_dot_git():
    with project("super_secret.txt", "secrets/", "*.pem") as root:
        (root / ".git").mkdir()
        (root / ".git" / "super_secret.txt").write_text("x")
        files, folders = deny.masks(root)
        rel = lambda ps: sorted(Path(p).relative_to(root).as_posix() for p in ps)  # noqa: E731
        assert rel(files) == ["app/super_secret.txt", "certs/a.pem", "super_secret.txt"]
        assert rel(folders) == ["secrets"]


def test_bwrap_hides_denied_paths():
    with project("super_secret.txt", "secrets/") as root:
        argv = shell.bwrap_argv("true", root, network=False)
        for f in ("super_secret.txt", "app/super_secret.txt"):
            i = argv.index(str(root / f))
            assert argv[i - 2:i] == ["--ro-bind", "/dev/null"]
        i = argv.index(str(root / "secrets"))
        assert argv[i - 3:i] == ["--perms", "000", "--tmpfs"]              # nobody may open it
        assert argv.index(str(root / "secrets")) > argv.index("--bind")   # applied over the project mount


def test_bwrap_adds_nothing_when_there_is_no_deny_list():
    with project() as root:
        argv = shell.bwrap_argv("true", root, network=False)
        assert str(root / "super_secret.txt") not in argv and "--tmpfs" in argv    # only /tmp


def test_a_project_too_large_to_scan_blocks_the_command_instead_of_half_protecting_it():
    old = (deny.SCAN_FILE_LIMIT, shell._plan, shell.confirm_fn)
    asked = []
    with project("super_secret.txt") as root:
        deny.SCAN_FILE_LIMIT = 2
        shell._plan = lambda: (True, "sandbox: bwrap, network off", None)
        shell.confirm_fn = lambda *a, **k: asked.append(a) or True
        try:
            out = shell.run_command("echo hi", 5, cwd=str(root))
        finally:
            deny.SCAN_FILE_LIMIT, shell._plan, shell.confirm_fn = old
    assert out.startswith("error:") and "too large" in out and asked == []


def test_without_the_sandbox_the_prompt_says_the_deny_list_is_not_enforced():
    old = (shell._plan, shell.confirm_fn, shell.project_allowed)
    seen = []
    with project("super_secret.txt") as root:
        shell._plan = lambda: (False, "UNSANDBOXED (sandbox off)", None)
        shell.confirm_fn = lambda c, t, cwd, w, label="": seen.append(list(w)) or False
        shell.project_allowed = ["echo"]                       # even an allowed command must ask
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                shell.run_command("echo hi", 5, cwd=str(root))
        finally:
            shell._plan, shell.confirm_fn, shell.project_allowed = old
    assert len(seen) == 1 and any("deny list" in w and "NOT enforced" in w for w in seen[0])


def test_no_extra_warning_without_a_deny_list():
    old = (shell._plan, shell.confirm_fn)
    seen = []
    with project() as root:
        shell._plan = lambda: (False, "UNSANDBOXED (sandbox off)", None)
        shell.confirm_fn = lambda c, t, cwd, w, label="": seen.append(list(w)) or False
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                shell.run_command("echo hi", 5, cwd=str(root))
        finally:
            shell._plan, shell.confirm_fn = old
    assert seen == [[]]


def test_permission_denied_output_gets_the_deny_note_only_when_something_is_hidden():
    old = (shell._plan, shell.confirm_fn)
    shell._plan = lambda: (False, "UNSANDBOXED (sandbox off)", None)
    shell.confirm_fn = lambda *a, **k: True
    try:
        with project("super_secret.txt") as root:
            plain = shell.run_command("echo 'cat: x: Permission denied'", 5, cwd=str(root))
        assert "deny list" not in plain                     # not sandboxed: nothing was hidden
    finally:
        shell._plan, shell.confirm_fn = old
    fake = shell.subprocess.Popen
    old = (shell._plan, shell.confirm_fn)

    class Proc:
        returncode = 1

        def communicate(self, timeout=None):
            return b"cat: super_secret.txt: Permission denied\n", b""

    shell._plan = lambda: (True, "sandbox: bwrap, network off", None)
    shell.confirm_fn = lambda *a, **k: True
    shell.subprocess.Popen = lambda *a, **k: Proc()
    try:
        with project("super_secret.txt") as root:
            out = shell.run_command("cat super_secret.txt", 5, cwd=str(root))
            assert "Permission denied" in out and "deny list" in out and "do not try to get around" in out
        with project("nothing-matches.xyz") as root:
            out = shell.run_command("cat super_secret.txt", 5, cwd=str(root))
            assert "deny list" not in out                   # an ordinary permission error stays ordinary
        with project() as root:
            out = shell.run_command("cat super_secret.txt", 5, cwd=str(root))
            assert "deny list" not in out
    finally:
        shell.subprocess.Popen = fake
        shell._plan, shell.confirm_fn = old


def test_an_old_bubblewrap_gets_a_clear_note_when_folders_are_denied():
    old = (shell._plan, shell.confirm_fn)
    fake = shell.subprocess.Popen

    class Proc:
        returncode = 1

        def communicate(self, timeout=None):
            return b"bwrap: Unknown option --perms\n", b""

    shell._plan = lambda: (True, "sandbox: bwrap, network off", None)
    shell.confirm_fn = lambda *a, **k: True
    shell.subprocess.Popen = lambda *a, **k: Proc()
    try:
        with project("secrets/") as root:
            assert "too old" in shell.run_command("ls", 5, cwd=str(root))
        with project("super_secret.txt") as root:             # only files denied: no note
            assert "too old" not in shell.run_command("ls", 5, cwd=str(root))
    finally:
        shell.subprocess.Popen = fake
        shell._plan, shell.confirm_fn = old


def test_a_real_sandbox_shows_the_model_nothing_if_bwrap_works_here():
    ok, _ = shell._probe()
    if not ok:
        return
    old = shell.confirm_fn
    with project("super_secret.txt", "secrets/") as root:
        shell.confirm_fn = lambda *a, **k: True
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                out = shell.run_command("cat super_secret.txt app/super_secret.txt; ls secrets; cat README.md",
                                        10, cwd=str(root))
                assert "Permission denied" in out and "deny list" in out
        finally:
            shell.confirm_fn = old
        assert "do not open" not in out and "nested needle" not in out and "key.txt" not in out
        assert "readme needle" in out


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    print(f"{len(tests)} passed")
