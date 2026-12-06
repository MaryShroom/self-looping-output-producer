"""Tests for the .env loader in main.py (no network, no API keys).

Run:  python tests/test_env.py     (or: pytest)
"""
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import main  # noqa: E402


def test_env_value_strips_inline_comments_and_quotes():
    f = main.env_value
    assert f("16000") == "16000"
    assert f("16000     # per-provider limits win over SLOP_CONTEXT_CHARS") == "16000"
    assert f("  abc  \t# note") == "abc"
    assert f('"quoted # not a comment"') == "quoted # not a comment"
    assert f("'single'  # trailing") == "single"
    assert f("") == "" and f("''") == ""
    assert f("https://host/path#anchor") == "https://host/path#anchor"      # no space before '#'
    assert f('"unterminated') == "unterminated"


def test_load_env_reads_values_and_never_overrides_real_variables():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / ".env"
        path.write_text(
            "# comment\n"
            "TEST_SLOP_A=1   # inline\n"
            "export TEST_SLOP_B = two\n"
            "TEST_SLOP_C=\"x # y\"\n"
            "TEST_SLOP_D=kept\n"
            "no equals sign\n"
        )
        os.environ["TEST_SLOP_D"] = "from the real environment"
        try:
            main.load_env(path)
            assert os.environ["TEST_SLOP_A"] == "1"
            assert os.environ["TEST_SLOP_B"] == "two"
            assert os.environ["TEST_SLOP_C"] == "x # y"
            assert os.environ["TEST_SLOP_D"] == "from the real environment"
        finally:
            for k in ("TEST_SLOP_A", "TEST_SLOP_B", "TEST_SLOP_C", "TEST_SLOP_D"):
                os.environ.pop(k, None)


def test_the_commented_example_from_env_example_now_loads():
    """The exact line that broke a real run: a value followed by an inline comment."""
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / ".env"
        path.write_text("OLLAMA_CONTEXT_CHARS=6000     # per-provider limits win over slop_context_chars\n")
        os.environ.pop("OLLAMA_CONTEXT_CHARS", None)
        try:
            main.load_env(path)
            from slop import providers
            assert providers._context_chars("ollama") == 6000
        finally:
            os.environ.pop("OLLAMA_CONTEXT_CHARS", None)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    print(f"{len(tests)} passed")
