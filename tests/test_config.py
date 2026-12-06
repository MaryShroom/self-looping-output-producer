"""Tests for the per-project .slop.toml (no network).

Run:  python tests/test_config.py     (or: pytest)
"""
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from slop import config  # noqa: E402
from slop import shell  # noqa: E402


class Sandbox:
    """A project folder plus a private config dir, so the real ~/.config is never touched."""

    def __init__(self, toml: str | None):
        self.tmp = tempfile.TemporaryDirectory()
        self.project = Path(self.tmp.name) / "proj"
        self.project.mkdir()
        if toml is not None:
            (self.project / ".slop.toml").write_text(toml)
        os.environ["XDG_CONFIG_HOME"] = str(Path(self.tmp.name) / "cfg")
        self.said, self.asked = [], []
        shell.project_mode, shell.project_ro, shell.project_allowed = None, [], []

    def load(self, *answers):
        queue = list(answers)

        def ask(prompt=""):
            self.asked.append(prompt)
            return queue.pop(0) if queue else ""

        return config.load(self.project, ask=ask, say=self.said.append)


def test_no_file_means_no_settings_and_no_questions():
    s = Sandbox(None)
    r = s.load()
    assert r.path is None and not s.asked and "no .slop.toml" in config.describe(r)


def test_providers_and_stricter_sandbox_apply_without_asking():
    s = Sandbox('sandbox = "on"\nproviders = ["Groq", "ollama"]\n')
    r = s.load()
    assert not s.asked and r.sandbox == "on" and r.providers == ["groq", "ollama"]


def test_sandbox_off_is_dropped_unless_the_user_types_yes():
    s = Sandbox('sandbox = "off"\n')
    r = s.load("no")
    assert len(s.asked) == 1 and r.sandbox is None
    assert any("NOT applied" in n for n in r.notes)
    assert any("without the sandbox" in line for line in s.said)


def test_read_only_paths_need_trust_and_are_then_remembered_for_that_exact_file():
    toml = 'read_only_paths = ["~/docs", "/opt/shared"]\n'
    s = Sandbox(toml)
    assert s.load("").read_only_paths == []                 # empty answer: not applied
    r = s.load("yes")
    assert len(r.read_only_paths) == 2 and len(s.asked) == 2
    again = s.load()                                         # same file: no question
    assert len(s.asked) == 2 and len(again.read_only_paths) == 2
    (s.project / ".slop.toml").write_text(toml + "# edited\n")
    assert s.load("no").read_only_paths == [] and len(s.asked) == 3   # changed file: asked again


def test_trust_file_is_private():
    s = Sandbox('sandbox = "off"\n')
    s.load("yes")
    f = Path(os.environ["XDG_CONFIG_HOME"]) / "slop" / "trusted.json"
    assert f.is_file() and (f.stat().st_mode & 0o777) == 0o600


def test_eof_at_the_question_counts_as_no():
    s = Sandbox('sandbox = "off"\n')

    def ask(prompt=""):
        raise EOFError

    r = config.load(s.project, ask=ask, say=lambda *_: None)
    assert r.sandbox is None


def test_bad_values_are_ignored_with_a_note():
    r = config.parse('sandbox = "maybe"\nread_only_paths = "x"\nproviders = [1]\nread_only_paths_x = 1\n')
    assert r.sandbox is None and not r.read_only_paths and not r.providers
    assert len(r.notes) == 4


def test_unsafe_or_relative_paths_are_refused():
    r = config.parse('read_only_paths = ["/", "relative/dir", "../x"]\n')
    assert r.read_only_paths == [] and not r.needs_trust and len(r.notes) == 3


def test_auto_approve_is_never_a_project_setting():
    r = config.parse('auto_approve_shell = true\n')
    assert any("never a project setting" in n for n in r.notes)
    from slop import tools
    assert tools.auto_approve is False and shell.auto_approve is False


def test_invalid_toml_and_huge_files_are_ignored():
    r = config.parse("this is = = bad")
    assert "not valid TOML" in r.notes[0]
    s = Sandbox("#" * (config.MAX_BYTES + 1))
    assert "too large" in s.load().notes[0]


def test_environment_variable_beats_the_project_file():
    shell.project_mode = "off"
    old = os.environ.get("SLOP_SANDBOX")
    try:
        os.environ["SLOP_SANDBOX"] = "on"
        assert shell.current_mode() == "on"
        del os.environ["SLOP_SANDBOX"]
        assert shell.current_mode() == "off"
        shell.project_mode = None
        assert shell.current_mode() == "auto"
    finally:
        shell.project_mode = None
        if old is not None:
            os.environ["SLOP_SANDBOX"] = old


def test_project_read_only_paths_reach_the_bwrap_command():
    shell.project_ro = ["/opt/shared"]
    try:
        argv = shell.bwrap_argv("true", tempfile.gettempdir(), network=False)
    finally:
        shell.project_ro = []
    i = argv.index("/opt/shared")
    assert argv[i - 1] == "--ro-bind-try" and argv[i + 1] == "/opt/shared"


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    print(f"{len(tests)} passed")
