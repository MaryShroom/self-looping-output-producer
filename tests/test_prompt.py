"""Tests for the system prompt's environment block. No network.

Run:  python tests/test_prompt.py     (or: pytest)
"""
import builtins
import datetime as dt
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from slop import prompt  # noqa: E402


def at(y, m, d, hh=12, mm=0, offset=8.0):
    return dt.datetime(y, m, d, hh, mm, tzinfo=dt.timezone(dt.timedelta(hours=offset)))


def test_date_has_the_right_weekday_month_and_offset():
    text = prompt.environment(at(2026, 11, 29), "/tmp/x")
    assert "Today is Sunday, 29 November 2026 (the user's local date, UTC+08:00)." in text
    assert "Monday, 1 January 2029" in prompt.environment(at(2029, 1, 1), "/tmp/x")
    assert "UTC-05:30" in prompt.environment(at(2026, 3, 3, offset=-5.5), "/tmp/x")
    assert "UTC+00:00" in prompt.environment(at(2026, 3, 3, offset=0), "/tmp/x")


def test_every_weekday_and_month_name_is_right():
    day = at(2026, 11, 23)                                     # a Monday
    for n, name in enumerate(prompt.WEEKDAYS):
        assert name in prompt.environment(day + dt.timedelta(days=n), "/tmp/x").splitlines()[1]
    for m, name in enumerate(prompt.MONTHS, 1):
        assert f"{name} 2026" in prompt.environment(at(2026, m, 1), "/tmp/x")


def test_only_the_folder_name_is_included_never_the_full_path():
    root = Path(tempfile.mkdtemp()) / "my-project"
    root.mkdir()
    text = prompt.environment(at(2026, 11, 29), root)
    assert "Project folder: my-project " in text
    assert str(root.parent) not in text and str(Path.home()) not in text


def test_the_block_is_the_same_all_day_and_changes_at_midnight():
    a = prompt.build(at(2026, 11, 29, 0, 1), "/tmp/x")
    b = prompt.build(at(2026, 11, 29, 23, 59), "/tmp/x")
    c = prompt.build(at(2026, 11, 30, 0, 1), "/tmp/x")
    assert a == b and a != c and "30 November" in c            # no clock time: nothing changes per request
    assert "13:45" not in prompt.environment(at(2026, 11, 29, 13, 45), "/tmp/x")


def test_the_instructions_come_first_and_the_os_is_named():
    text = prompt.build(at(2026, 11, 29), "/tmp/x")
    assert text.startswith(prompt.BASE) and "Operating system: " in text
    old = prompt.platform.system
    try:
        for raw, shown in (("Darwin", "macOS"), ("Linux", "Linux"), ("Windows", "Windows"),
                           ("FreeBSD", "FreeBSD"), ("", "unknown")):
            prompt.platform.system = lambda raw=raw: raw
            assert f"Operating system: {shown}." in prompt.environment(at(2026, 11, 29), "/tmp/x")
    finally:
        prompt.platform.system = old


def test_defaults_use_today_and_the_current_folder():
    text = prompt.environment()
    today = dt.datetime.now().astimezone()
    assert f"{today.day} {prompt.MONTHS[today.month - 1]} {today.year}" in text
    assert f"Project folder: {Path.cwd().resolve().name}" in text


def test_main_sends_the_block_with_every_request_and_rebuilds_it():
    import main
    sent, lines = [], iter(["hello", "again", "exit"])
    old = (main.run_turn, main.build_provider, builtins.input, os.environ.get("PROVIDERS"), sys.argv, os.getcwd())
    tmp = tempfile.mkdtemp()
    os.chdir(tmp)
    os.environ["PROVIDERS"] = "mock"
    os.environ["XDG_STATE_HOME"] = tmp
    os.environ["XDG_CONFIG_HOME"] = tmp
    stamps = iter([at(2026, 11, 29), at(2026, 11, 30)])
    old_build = prompt.build
    try:
        main.run_turn = lambda provider, history, system, **kw: sent.append(system)
        builtins.input = lambda prompt_text="": next(lines)
        prompt.build = lambda now=None, root=None: old_build(next(stamps), root)
        sys.argv = ["main.py"]
        main.main()
    finally:
        prompt.build = old_build
        main.run_turn, main.build_provider, builtins.input = old[:3]
        sys.argv = old[4]
        os.chdir(old[5])
        if old[3] is None:
            os.environ.pop("PROVIDERS", None)
        else:
            os.environ["PROVIDERS"] = old[3]
    assert len(sent) == 2 and "29 November" in sent[0] and "30 November" in sent[1]
    assert all(s.startswith(prompt.BASE) and "Environment:" in s for s in sent)


def test_the_prompt_tells_the_model_to_fix_code_before_tests_and_report_honestly():
    assert "change a test only if the test itself is wrong" in prompt.BASE
    assert "Report only changes you actually made" in prompt.BASE


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    print(f"{len(tests)} passed")
