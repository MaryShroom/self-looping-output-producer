"""Tests for base provider functionality.

Run:  python tests/test_base.py     (or: pytest)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import providers.base as base


def test_tool_call():
    """Test ToolCall dataclass creation and properties."""
    call = base.ToolCall(name="read_file", args={"path": "main.py"})
    assert call.name == "read_file"
    assert call.args == {"path": "main.py"}
    assert len(call.id) == 9  # Should be 9 alphanumeric characters
    assert call.id.isalnum()


def test_reply():
    """Test Reply dataclass and to_message method."""
    tool_call = base.ToolCall(name="read_file", args={"path": "main.py"})
    reply = base.Reply(
        text="This is the answer",
        tool_calls=[tool_call],
        provider="openai"
    )
    
    message = reply.to_message()
    assert message["role"] == "assistant"
    assert message["text"] == "This is the answer"
    assert len(message["tool_calls"]) == 1
    assert message["tool_calls"][0]["name"] == "read_file"
    assert message["raw"] == {}


def test_reply_with_raw():
    """Test Reply with non-None raw value."""
    tool_call = base.ToolCall(name="read_file", args={"path": "main.py"})
    reply = base.Reply(
        text="This is the answer",
        tool_calls=[tool_call],
        provider="openai",
        raw={"some_key": "some_value"}
    )
    
    message = reply.to_message()
    assert message["role"] == "assistant"
    assert message["text"] == "This is the answer"
    assert len(message["tool_calls"]) == 1
    assert message["tool_calls"][0]["name"] == "read_file"
    assert message["raw"] == {"openai": {"some_key": "some_value"}}


def test_error_classification():
    """Test error classification functions."""
    
    # Test that we can create exceptions for testing
    class MockException(Exception):
        def __init__(self, code=None):
            self.code = code
    
    # Test rate limiting detection
    rate_limited = MockException(code=429)
    assert base.is_rate_limited(rate_limited) is True
    
    not_rate_limited = MockException(code=404)
    assert base.is_rate_limited(not_rate_limited) is False
    
    # Test provider fatal error detection
    fatal_error = MockException(code=401)
    assert base.is_provider_fatal(fatal_error) is True
    
    not_fatal_error = MockException(code=429)
    assert base.is_provider_fatal(not_fatal_error) is False
    
    # Test payment required detection
    payment_error = MockException(code=402)
    assert base.is_payment_required(payment_error) is True
    
    # Test that we can create a basic provider with a name
    assert hasattr(base, 'TRANSIENT_CODES')
    assert 429 in base.TRANSIENT_CODES
    assert 503 in base.TRANSIENT_CODES


def test_new_call_id():
    """Test the new_call_id function generates proper IDs."""
    ids = [base.new_call_id() for _ in range(10)]
    # All should be 9 characters long
    assert all(len(id) == 9 for id in ids)
    # All should be alphanumeric
    assert all(id.isalnum() for id in ids)
    # Should be different (very high probability)
    assert len(set(ids)) == len(ids)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    print(f"{len(tests)} passed")