"""Ollama's own API (next to its OpenAI-compatible one): is the model loaded, and load it ahead of time.

A local model has to be read from disk into memory before its first reply, which can take a minute or
more on a CPU, and Ollama unloads an idle model after a few minutes (the Ollama server's
OLLAMA_KEEP_ALIVE setting changes that). Everything here is best effort: any failure means "unknown"
and SLOP carries on as before.
"""
import json
import threading
import time
import urllib.request

CHECK_SECONDS = 1.5       # how long one status check may take
RECHECK_EVERY = 5.0       # the waiting line asks at most this often
WARMUP_SECONDS = 600.0    # a cold CPU load can be slow


def native_base(base_url: str) -> str:
    """http://localhost:11434/v1 -> http://localhost:11434"""
    url = base_url.rstrip("/")
    return url[:-3] if url.endswith("/v1") else url


def _tag(model: str) -> str:
    return model if ":" in model else model + ":latest"


CHARS_PER_TOKEN = 3.0     # code; prose is nearer 4
WINDOWS = (4096, 8192, 16384, 24576, 32768, 49152, 65536, 98304, 131072)


def needed_window(chars: int, max_tokens) -> int:
    """Tokens a request of `chars` characters plus the longest reply (max_tokens) takes."""
    return int(chars / CHARS_PER_TOKEN) + int(max_tokens or 4096)


def suggest_window(tokens: int) -> int:
    return next((w for w in WINDOWS if w >= tokens), WINDOWS[-1])


def safe_chars(window: int, max_tokens) -> int:
    """The most characters SLOP may send for Ollama's window to hold them and the reply."""
    return max(0, int((window - int(max_tokens or 4096)) * CHARS_PER_TOKEN))


def is_cloud(model: str) -> bool:
    """Ollama's hosted models (qwen3-coder:480b-cloud, glm-x:cloud): nothing to load locally."""
    tag = model.rsplit(":", 1)[-1].lower()
    return tag == "cloud" or tag.endswith("-cloud")


class OllamaState:
    def __init__(self, base_url, model, api_key=None, opener=urllib.request.urlopen, clock=time.monotonic):
        self.base = native_base(base_url)
        self.model = model
        self.api_key = api_key
        self._open = opener
        self._clock = clock
        self.warming = False
        self._cache: tuple[float, bool | None] = (-1e9, None)

    def _request(self, path, body=None, timeout=CHECK_SECONDS):
        headers = {"Content-Type": "application/json"}
        if self.api_key and self.api_key != "ollama":
            headers["Authorization"] = f"Bearer {self.api_key}"
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.base + path, data=data, headers=headers)
        with self._open(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode() or "{}")

    def loaded(self):
        """True if the model is in memory right now, False if not, None if Ollama cannot say."""
        try:
            running = self._request("/api/ps").get("models") or []
        except Exception:
            return None
        names = {_tag(str(m.get("model") or m.get("name") or "")) for m in running}
        return _tag(self.model) in names

    def tools_supported(self):
        """True/False if Ollama says whether the model can call tools (its 'capabilities' list), None if
        it does not say (an older Ollama, or the model is not installed)."""
        try:
            info = self._request("/api/show", {"model": self.model})
        except Exception:
            return None
        caps = info.get("capabilities")
        return ("tools" in caps) if isinstance(caps, list) else None

    def window(self):
        """The context window (tokens) Ollama gave the loaded model, or None (not loaded, or an Ollama
        too old to say)."""
        try:
            running = self._request("/api/ps").get("models") or []
        except Exception:
            return None
        for m in running:
            if _tag(str(m.get("model") or m.get("name") or "")) == _tag(self.model):
                value = m.get("context_length")
                return value if isinstance(value, int) and value > 0 else None
        return None

    def window_warning(self, chars, max_tokens) -> str:
        """Why a request of up to `chars` characters will not fit Ollama's window (and what to do), or ""."""
        window = self.window()
        if not window or not chars or needed_window(chars, max_tokens) <= window:
            return ""
        want = suggest_window(needed_window(chars, max_tokens))
        fit = safe_chars(window, max_tokens)
        return (f"Ollama gave {self.model} a window of only {window:,} tokens, but SLOP may send "
                f"{chars:,} characters (about {int(chars / CHARS_PER_TOKEN):,} tokens) plus a reply of up to "
                f"{int(max_tokens or 4096):,}. Ollama then silently cuts the start of the request, and the model "
                f"answers without your question or the file. Set OLLAMA_CONTEXT_LENGTH={want} on the Ollama server "
                f"(and restart it)" + (f", or lower OLLAMA_CONTEXT_CHARS to about {fit:,}." if fit >= 4000 else "."))

    def waiting_note(self) -> str:
        """For the waiting line: say so while the model is still being loaded."""
        now = self._clock()
        if now - self._cache[0] >= RECHECK_EVERY:
            self._cache = (now, self.loaded())
        return " (loading the model into memory, the first reply is slow)" if self._cache[1] is False else ""

    def warm_up(self) -> bool:
        """Ask Ollama to load the model without generating anything. True if it worked."""
        self.warming = True
        try:
            self._request("/api/generate", {"model": self.model}, timeout=WARMUP_SECONDS)
            return True
        except Exception:
            return False
        finally:
            self.warming = False

    def start_warm_up(self) -> threading.Thread | None:
        """Load the model in the background. Skipped when it is loaded already, hosted, or unreachable."""
        if is_cloud(self.model) or self.loaded() is not False or self.tools_supported() is False:
            return None
        thread = threading.Thread(target=self.warm_up, daemon=True)
        thread.start()
        return thread

    def describe(self) -> str:
        if is_cloud(self.model):
            return "hosted model"
        if self.warming:
            return "loading the model into memory"
        if self.tools_supported() is False:
            return "this model does not support tool calling, so SLOP cannot use it: pick another (see MODELS.md)"
        state = self.loaded()
        if state:
            window = self.window()
            if window:
                return f"model loaded, window {window:,} tokens"
        return {True: "model loaded", False: "model not loaded yet (the first reply will be slow)",
                None: "Ollama did not answer"}[state]
