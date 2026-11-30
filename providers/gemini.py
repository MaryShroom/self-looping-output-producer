"""Gemini adapter (google-genai SDK).

Thought signatures: Gemini 3+ wants every tool call in the current turn to carry a signature it
issued. Calls written by another provider (after a failover) or loaded from a saved session have
none. Google's documented workaround is a placeholder value, which skips the check; Google calls
it a last resort, so it is used only for calls Gemini did not write itself. Gemini's own messages
are still sent back unchanged. The SDK's encoding of the placeholder is not documented, so two
encodings are tried in turn and the one that works is remembered. If Gemini still refuses, the
400 reaches FallbackProvider, which skips Gemini for the session as before.
"""
import base64
import os

from google import genai
from google.genai import types

from .base import Reply, ToolCall, is_history_rejected

PLACEHOLDER = "skip_thought_signature_validator"   # from Google's thought-signature docs


def placeholder_variants() -> list[bytes]:
    """bytes to give the SDK. It base64-encodes them, so the second one puts the documented
    string itself on the wire (URL-safe base64), the first its base64."""
    return [PLACEHOLDER.encode("ascii"), base64.urlsafe_b64decode(PLACEHOLDER)]


class GeminiProvider:
    name = "gemini"

    def __init__(self, model: str | None = None, api_key: str | None = None, timeout: float = 30):
        self.model = model or os.environ.get("GEMINI_MODEL", "models/gemini-3.8-flash")
        # Fail after `timeout` seconds instead of hanging while Google is overloaded.
        opts = types.HttpOptions(timeout=int(timeout * 1000))  # SDK takes milliseconds
        self.client = genai.Client(api_key=api_key, http_options=opts)  # None -> env var
        self._variants = placeholder_variants()
        self._variant = 0   # index of the encoding that last worked

    def _foreign_calls(self, history: list[dict]) -> bool:
        """True when some tool call in the history was not written by Gemini itself."""
        return any(
            m.get("role") == "assistant" and m.get("tool_calls")
            and (m.get("raw") or {}).get(self.name) is None
            for m in history
        )

    def _to_contents(self, history: list[dict], placeholder: bytes | None = None) -> list:
        """Convert neutral history into Gemini messages. With `placeholder`, the first tool call
        of every message rebuilt here carries it as its signature (later parallel calls do not:
        Google attaches a signature only to the first)."""
        contents = []
        pending = []  # consecutive tool results are sent as one message

        def flush():
            nonlocal pending
            if pending:
                contents.append(types.Content(role="user", parts=pending))
                pending = []

        for m in history:
            if m["role"] == "tool":
                pending.append(
                    types.Part.from_function_response(
                        name=m["name"], response={"result": m["result"]}
                    )
                )
                continue
            flush()
            if m["role"] == "user":
                contents.append(
                    types.Content(role="user", parts=[types.Part.from_text(text=m["text"])])
                )
                continue
            # assistant: reuse Gemini's own message if it wrote this turn,
            # otherwise rebuild it from the neutral fields.
            raw = (m.get("raw") or {}).get(self.name)
            if raw is not None:
                contents.append(raw)
                continue
            parts = []
            if m.get("text"):
                parts.append(types.Part.from_text(text=m["text"]))
            for n, c in enumerate(m.get("tool_calls") or []):
                part = types.Part.from_function_call(name=c["name"], args=c["args"])
                if placeholder is not None and n == 0:
                    part.thought_signature = placeholder
                parts.append(part)
            if parts:
                contents.append(types.Content(role="model", parts=parts))
        flush()
        return contents

    def _call(self, history: list[dict], config):
        if not self._foreign_calls(history):
            return self.client.models.generate_content(
                model=self.model, contents=self._to_contents(history), config=config)
        last = len(self._variants) - 1
        for i in range(self._variant, len(self._variants)):
            try:
                resp = self.client.models.generate_content(
                    model=self.model,
                    contents=self._to_contents(history, self._variants[i]),
                    config=config)
            except Exception as exc:
                if is_history_rejected(exc) and i < last:
                    continue          # try the other encoding of the placeholder
                raise
            self._variant = i
            return resp

    def generate(self, system: str, history: list[dict], tools: list[dict]) -> Reply:
        config = types.GenerateContentConfig(
            system_instruction=system,
            tools=[
                types.Tool(
                    function_declarations=[types.FunctionDeclaration(**t) for t in tools]
                )
            ],
            # We run the tool loop ourselves instead of letting the SDK do it.
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )
        # API errors propagate; FallbackProvider classifies them by status code.
        resp = self._call(history, config)
        if not resp.candidates:
            raise RuntimeError("The model returned no candidates (possibly blocked).")
        content = resp.candidates[0].content
        parts = content.parts or []
        text = "".join(p.text for p in parts if p.text and not p.thought)
        calls = [ToolCall(fc.name, dict(fc.args or {})) for fc in (resp.function_calls or [])]
        meta = getattr(resp, "usage_metadata", None)
        counts = None
        if meta is not None and isinstance(getattr(meta, "prompt_token_count", None), int):
            # thinking tokens are billed as output
            out = (getattr(meta, "candidates_token_count", 0) or 0) + (getattr(meta, "thoughts_token_count", 0) or 0)
            counts = (meta.prompt_token_count, int(out))
        return Reply(text=text, tool_calls=calls, provider=self.name, raw=content, usage=counts)
