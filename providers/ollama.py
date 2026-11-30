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
        if is_cloud(self.model) or self.loaded() is not False:
            return None
        thread = threading.Thread(target=self.warm_up, daemon=True)
        thread.start()
        return thread

    def describe(self) -> str:
        if is_cloud(self.model):
            return "hosted model"
        if self.warming:
            return "loading the model into memory"
        state = self.loaded()
        return {True: "model loaded", False: "model not loaded yet (the first reply will be slow)",
                None: "Ollama did not answer"}[state]
