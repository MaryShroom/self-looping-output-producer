"""Adapter for any OpenAI-compatible chat API (Groq, Cerebras, OpenRouter, Ollama, ...)."""
import json

from .base import Reply, ToolCall
from .usage import parse_limits


class OpenAICompatProvider:
    def __init__(self, name, base_url, api_key, model, timeout=30, client=None, max_tokens=None,
                 headers=None):
        self.name = name
        self.model = model
        self.base_url = base_url
        self.api_key = api_key
        self.max_tokens = max_tokens  # cap on one reply's length (stops runaway loops)
        if client is None:
            from openai import OpenAI  # imported here so the module loads without the SDK

            # max_retries=0: FallbackProvider owns the retry/backoff policy.
            client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=0,
                            default_headers=headers or None)
        self.client = client

    def _to_messages(self, system: str, history: list[dict]) -> list[dict]:
        msgs = [{"role": "system", "content": system}]
        for m in history:
            role = m["role"]
            if role == "user":
                msgs.append({"role": "user", "content": m["text"]})
            elif role == "tool":
                msgs.append({"role": "tool", "tool_call_id": m["id"], "content": m["result"]})
            else:  # assistant
                calls = m.get("tool_calls") or []
                text = m.get("text") or None
                if not calls and text is None:
                    continue
                msg = {"role": "assistant", "content": text}
                if calls:
                    msg["tool_calls"] = [
                        {
                            "id": c["id"],
                            "type": "function",
                            "function": {"name": c["name"], "arguments": json.dumps(c["args"])},
                        }
                        for c in calls
                    ]
                msgs.append(msg)
        return msgs

    def generate(self, system: str, history: list[dict], tools: list[dict]) -> Reply:
        extra = {"max_tokens": self.max_tokens} if self.max_tokens else {}
        completions = self.client.chat.completions
        raw_api = getattr(completions, "with_raw_response", None)    # gives the headers (rate limits) too
        send = raw_api.create if raw_api is not None else completions.create
        resp = send(
            model=self.model,
            messages=self._to_messages(system, history),
            tools=[{"type": "function", "function": t} for t in tools],
            **extra,
        )
        limits = None
        if raw_api is not None:
            limits = parse_limits(getattr(resp, "headers", None)) or None
            resp = resp.parse()
        if not resp.choices:
            raise RuntimeError("The model returned no choices.")
        choice = resp.choices[0]
        msg = choice.message
        calls = []
        for tc in msg.tool_calls or []:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            calls.append(ToolCall(name=tc.function.name, args=args, id=tc.id))
        text = msg.content or ""
        if getattr(choice, "finish_reason", None) == "length":
            text += "\n[reply was cut off at the max_tokens limit]"
        usage = getattr(resp, "usage", None)
        counts = None
        if usage is not None and isinstance(getattr(usage, "prompt_tokens", None), int):
            counts = (usage.prompt_tokens, int(getattr(usage, "completion_tokens", 0) or 0))
        return Reply(text=text, tool_calls=calls, provider=self.name, usage=counts, limits=limits)
