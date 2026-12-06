"""Tests for allowed_commands from .slop.toml: matching rules, safety limits, approval behaviour.

Run:  python tests/test_allowlist.py     (or: pytest)
"""
import contextlib
import io
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from slop import config  # noqa: E402
from slop import shell  # noqa: E402

SANDBOXED = "sandbox: bwrap, network off"


@contextlib.contextmanager
def allowed(*entries, label=SANDBOXED, answer=False):
    """Run the shell module with these allowed commands; records every question it asks."""
    old = (shell.project_allowed, shell.confirm_fn, shell._plan, shell.auto_approve)
    asked = []
    shell.project_allowed = list(entries)
    shell.confirm_fn = lambda c, t, cwd, w, label="": asked.append(c) or answer
    shell._plan = lambda: (False, label, None)       # plan only; commands run plainly
    shell.auto_approve = False
    try:
        yield asked
    finally:
        shell.project_allowed, shell.confirm_fn, shell._plan, shell.auto_approve = old


def quiet(fn, *a, **kw):
    with contextlib.redirect_stdout(io.StringIO()) as out:
        result = fn(*a, **kw)
    return result, out.getvalue()


# --- matching -------------------------------------------------------------------

def test_entry_matches_that_command_and_longer_ones_by_whole_words():
    with allowed("git status", "pytest"):
        assert shell.allowed_by_project("git status") == "git status"
        assert shell.allowed_by_project("git status -s") == "git status"
        assert shell.allowed_by_project("pytest -x tests/test_a.py") == "pytest"
        assert shell.allowed_by_project("git statusx") is None
        assert shell.allowed_by_project("git") is None
        assert shell.allowed_by_project("git push") is None
        assert shell.allowed_by_project("pytestx") is None
        assert shell.allowed_by_project("xpytest") is None


def test_extra_spaces_do_not_matter_but_the_words_do():
    with allowed("git  diff"):
        assert shell.allowed_by_project("git   diff   --stat")


def test_nothing_matches_when_the_list_is_empty():
    with allowed():
        assert shell.allowed_by_project("pytest") is None


def test_anything_that_is_not_plain_words_never_matches():
    bad = [
        "pytest; rm -rf ~", "pytest && ls", "pytest || ls", "pytest | cat", "pytest > out.txt",
        "pytest < in", "pytest $(id)", "pytest `id`", "pytest $HOME", "pytest\nrm -rf .",
        "pytest 'a b'", 'pytest "a"', "pytest *", "pytest ?", "pytest [a]", "pytest {a,b}",
        "pytest ~", "pytest #x", "pytest !!", "pytest a\\b", "pytest &", "pytest (x)",
        "pytest \tx", "pytest é",
    ]
    with allowed("pytest"):
        for command in bad:
            assert shell.allowed_by_project(command) is None, repr(command)


def test_an_environment_assignment_cannot_hide_in_front():
    with allowed("pytest"):
        assert shell.allowed_by_project("LD_PRELOAD=/x pytest") is None
        assert shell.allowed_by_project("FOO=1 pytest") is None


# --- approval behaviour ------------------------------------------------------------

def test_an_allowed_command_runs_without_a_question_and_says_why():
    with allowed("echo") as asked:
        result, out = quiet(shell.run_command, "echo hello")
    assert asked == [] and "exit code: 0" in result and "hello" in result
    assert "allowed without asking" in out and "'echo'" in out


def test_other_commands_still_ask_and_a_no_is_respected():
    with allowed("echo") as asked:
        result, _ = quiet(shell.run_command, "echo hi; echo there")
    assert asked == ["echo hi; echo there"] and result == shell.DECLINED


def test_a_risky_looking_command_asks_even_if_allowed():
    with allowed("rm -rf build") as asked:
        result, _ = quiet(shell.run_command, "rm -rf build")
    assert asked == ["rm -rf build"] and result == shell.DECLINED


def test_touching_a_secrets_file_asks_even_if_allowed():
    with allowed("cat") as asked:
        quiet(shell.run_command, "cat .env")
    assert asked == ["cat .env"]


def test_without_the_sandbox_everything_asks():
    with allowed("echo", label="UNSANDBOXED (sandbox off)") as asked:
        result, _ = quiet(shell.run_command, "echo hi")
    assert asked == ["echo hi"] and result == shell.DECLINED


def test_auto_approve_off_does_not_disable_the_allowlist():
    with allowed("echo") as asked:
        shell.auto_approve = False
        result, _ = quiet(shell.run_command, "echo hi")
    assert asked == [] and "exit code: 0" in result


# --- the config file -----------------------------------------------------------------

def test_config_parses_and_normalises_entries():
    r = config.parse('allowed_commands = ["pytest", "git   status", "pytest", "python -m pytest -q"]\n')
    assert r.allowed_commands == ["pytest", "git status", "python -m pytest -q"]
    assert len(r.needs_trust) == 3 and not r.notes


def test_config_refuses_unsafe_entries_with_a_note_each():
    toml = ('allowed_commands = ["pytest; ls", "bash", "/bin/sh", "env", "sudo ls", "xargs rm", '
            '"FOO=1 pytest", "-x", "", "a | b", "echo $HOME", "git commit -m \\"x\\""]\n')
    r = config.parse(toml)
    assert r.allowed_commands == [] and not r.needs_trust
    assert len(r.notes) == 12, r.notes


def test_config_rejects_non_lists_and_caps_the_count():
    assert config.parse('allowed_commands = "pytest"\n').allowed_commands == []
    many = ", ".join(f'"tool{i}"' for i in range(config.MAX_ALLOWED + 5))
    r = config.parse(f"allowed_commands = [{many}]\n")
    assert len(r.allowed_commands) == config.MAX_ALLOWED and any("only the first" in n for n in r.notes)


def test_the_list_needs_a_typed_yes_and_is_dropped_otherwise():
    tmp = tempfile.TemporaryDirectory()
    os.environ["XDG_CONFIG_HOME"] = str(Path(tmp.name) / "cfg")
    project = Path(tmp.name) / "p"
    project.mkdir()
    (project / ".slop.toml").write_text('allowed_commands = ["pytest"]\n')
    said = []
    r = config.load(project, ask=lambda q="": "no", say=said.append)
    assert r.allowed_commands == [] and any("would run without asking" in s for s in said)
    r = config.load(project, ask=lambda q="": "yes", say=said.append)
    assert r.allowed_commands == ["pytest"]
    r = config.load(project, ask=lambda q="": 1 / 0, say=said.append)    # remembered: no question
    assert r.allowed_commands == ["pytest"]


def test_apply_and_describe_show_the_list():
    r = config.parse('allowed_commands = ["pytest"]\n')
    r.path = Path("/x/.slop.toml")
    old = shell.project_allowed
    try:
        config.apply(r, shell)
        assert shell.project_allowed == ["pytest"]
        assert "allowed commands: pytest" in config.describe(r)
    finally:
        shell.project_allowed = old


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    print(f"{len(tests)} passed")
