"""Tests for saving and resuming conversations (no network).

Run:  python tests/test_sessions.py     (or: pytest)
"""
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import commands  # noqa: E402
import sessions  # noqa: E402

HIST = [
    {"role": "user", "text": "read main.py please"},
    {"role": "assistant", "text": "", "tool_calls": [{"id": "a1", "name": "read_file", "args": {"path": "main.py"}}],
     "raw": {"gemini": object()}},                       # not JSON-serializable on purpose
    {"role": "tool", "id": "a1", "name": "read_file", "result": "print('hi')"},
    {"role": "assistant", "text": "It prints hi.", "tool_calls": [], "raw": {}},
]


def make():
    tmp = tempfile.TemporaryDirectory()
    s = sessions.Session(directory=Path(tmp.name) / "s")
    s._tmp = tmp
    return s


def test_save_then_load_roundtrip_without_raw():
    s = make()
    assert s.save(HIST)
    loaded, ident = s.load()
    assert ident == s.id and len(loaded) == 4
    assert loaded[1]["tool_calls"][0]["args"] == {"path": "main.py"} and loaded[1]["raw"] == {}
    assert "raw" not in loaded[0] and HIST[1]["raw"]["gemini"] is not None   # original untouched


def test_file_and_folder_are_private():
    s = make()
    s.save(HIST)
    f = s.dir / f"{s.id}.json"
    assert (f.stat().st_mode & 0o777) == 0o600 and (s.dir.stat().st_mode & 0o777) == 0o700
    assert not list(s.dir.glob(".tmp-*"))


def test_empty_history_is_not_saved():
    s = make()
    assert s.save([]) and s.entries() == []


def _age(s, ident, seconds_ago):
    f = s.dir / f"{ident}.json"
    t = f.stat().st_mtime - seconds_ago
    os.utime(f, (t, t))


def test_list_is_newest_first_with_titles_and_skips_damaged_files():
    s = make()
    s.save(HIST)
    _age(s, s.id, 100)
    s.id = "20990101-000000"
    s.save([{"role": "user", "text": "  newer   one "}])
    (s.dir / "broken.json").write_text("{not json")
    (s.dir / "bad.json").write_text(json.dumps({"version": 1, "history": [{"role": "root", "text": "x"}]}))
    (s.dir / "old.json").write_text(json.dumps({"version": 0, "history": []}))
    items = s.entries()
    assert [i["title"] for i in items] == ["newer one", "read main.py please"]
    assert items[1]["messages"] == 4


def test_a_continued_old_session_moves_to_the_top():
    s = make()
    s.id = "20260101-000000"
    s.save(HIST)
    _age(s, s.id, 500)
    s.id = "20260102-000000"
    s.save([{"role": "user", "text": "newer start"}])
    _age(s, s.id, 100)
    assert s.entries()[0]["id"] == "20260102-000000"
    s.id = "20260101-000000"            # resume the older one and keep working
    s.save(HIST + [{"role": "user", "text": "more"}])
    assert s.entries()[0]["id"] == "20260101-000000"
    assert s.load()[1] == "20260101-000000"             # --resume now picks it


def test_load_by_number_by_id_and_bad_references():
    s = make()
    s.save(HIST)
    first = s.id
    s.id = "20990101-000000"
    s.save([{"role": "user", "text": "two"}])
    assert len(s.load("2")[0]) == 4 and s.load(first)[1] == first
    assert s.load("9")[0] is None and s.load("../../etc/passwd")[0] is None
    assert s.load("0")[0] is None


def test_validation_rejects_malformed_history():
    assert sessions.validate(HIST) is None
    for bad in ("x", [1], [{"role": "user"}], [{"role": "tool", "id": "a"}],
                [{"role": "assistant", "text": "", "tool_calls": [{"id": "1", "name": "x", "args": "no"}]}]):
        assert sessions.validate(bad)


def test_new_session_after_clear_keeps_the_old_file():
    s = make()
    s.save(HIST)
    old = s.id
    history = list(HIST)
    commands.handle_slash("/clear", history, None, s)
    assert history == [] and s.id != old and (s.dir / f"{old}.json").exists()


def test_delete_removes_one_but_never_the_current_session():
    s = make()
    s.save(HIST)
    keep = s.id
    _age(s, keep, 100)
    s.id = "20990101-000000"
    s.save([{"role": "user", "text": "current"}])
    assert "conversation you are in" in s.delete("1")
    assert s.delete("x").startswith("usage") and s.delete("9").startswith("usage")
    assert s.delete("2").startswith("deleted") and not (s.dir / f"{keep}.json").exists()
    assert (s.dir / f"{s.id}.json").exists()


def test_delete_command_asks_first():
    s = make()
    s.save(HIST)
    _age(s, s.id, 100)
    s.id = "20990101-000000"
    s.save([{"role": "user", "text": "current"}])
    old, asked = commands.ask, []
    try:
        commands.ask = lambda q="": asked.append(q) or "no"
        assert commands.handle_slash("/sessions delete 2", [], None, s) == "not deleted."
        assert len(s.entries()) == 2 and len(asked) == 1
        commands.ask = lambda q="": "yes"
        assert commands.handle_slash("/sessions delete 2", [], None, s).startswith("deleted")
        assert len(s.entries()) == 1
        assert commands.handle_slash("/sessions delete", [], None, s).startswith("usage")
    finally:
        commands.ask = old


class FakeFallback:
    def __init__(self):
        self.skipped = []

    def skip(self, name, reason):
        self.skipped.append(name)
        return True


def test_resume_command_replaces_history_and_skips_gemini_when_tools_were_used():
    s = make()
    s.save(HIST)
    s.id = "other"
    history, p = [], FakeFallback()
    out = commands.handle_slash("/resume", history, p, s)
    assert "resumed" in out and len(history) == 4 and p.skipped == ["gemini"] and "gemini is skipped" in out
    assert s.id != "other"                                   # now saving into the resumed file


def test_resume_without_tool_calls_does_not_skip_gemini():
    s = make()
    s.save([{"role": "user", "text": "hi"}, {"role": "assistant", "text": "hello", "tool_calls": [], "raw": {}}])
    p = FakeFallback()
    commands.handle_slash("/resume", [], p, s)
    assert p.skipped == []


def test_resume_asks_before_replacing_a_running_conversation():
    s = make()
    s.save(HIST)
    asked = []
    old = commands.ask
    try:
        commands.ask = lambda q="": asked.append(q) or "no"
        history = [{"role": "user", "text": "current"}]
        assert commands.handle_slash("/resume", history, None, s) == "not resumed."
        assert history[0]["text"] == "current" and len(asked) == 1
        commands.ask = lambda q="": "yes"
        commands.handle_slash("/resume 1", history, None, s)
        assert len(history) == 4
    finally:
        commands.ask = old


def test_sessions_command_lists_and_marks_current():
    s = make()
    assert "no saved sessions" in commands.handle_slash("/sessions", [], None, s)
    s.save(HIST)
    out = commands.handle_slash("/sessions", [], None, s)
    assert "read main.py please" in out and "<- current" in out and "/resume" in out


def test_resume_errors_are_plain_messages():
    s = make()
    assert "no saved sessions" in commands.handle_slash("/resume", [], None, s)
    s.save(HIST)
    assert "no session number 5" in commands.handle_slash("/resume 5", [], None, s)
    assert commands.handle_slash("/resume 1 2", [], None, s).startswith("usage")


def test_project_folders_are_separate_and_follow_xdg_state_home():
    tmp = tempfile.mkdtemp()
    os.environ["XDG_STATE_HOME"] = tmp
    a, b = sessions.project_dir("/tmp/aaa"), sessions.project_dir("/tmp/bbb")
    assert a != b and str(a).startswith(tmp) and sessions.project_dir("/tmp/aaa") == a


def test_unwritable_location_reports_failure_instead_of_crashing():
    tmp = tempfile.mkdtemp()
    blocker = Path(tmp) / "file"
    blocker.write_text("x")
    s = sessions.Session(directory=blocker / "sub")
    assert s.save(HIST) is False


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    print(f"{len(tests)} passed")
