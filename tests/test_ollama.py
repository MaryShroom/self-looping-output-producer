"""Tests for the Ollama load-state helpers, against a tiny local fake server.

Run:  python tests/test_ollama.py     (or: pytest)
"""
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import commands  # noqa: E402
import providers as P  # noqa: E402
from providers import ollama  # noqa: E402
from providers.fallback import FallbackProvider  # noqa: E402
from providers.ollama import OllamaState  # noqa: E402


class Server:
    """Pretends to be Ollama: /api/ps lists `loaded`; /api/generate loads whatever it is asked for."""

    def __init__(self, loaded=()):
        self.loaded = list(loaded)
        self.posts = []
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, obj):
                body = json.dumps(obj).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path == "/api/ps":
                    self._send({"models": [{"name": n, "model": n} for n in outer.loaded]})
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.posts.append((self.path, body))
                outer.loaded.append(body["model"])
                self._send({"done": True})

        self.httpd = HTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


def test_addresses_and_model_names():
    assert ollama.native_base("http://localhost:11434/v1") == "http://localhost:11434"
    assert ollama.native_base("http://localhost:11434/v1/") == "http://localhost:11434"
    assert ollama.native_base("http://h:1") == "http://h:1"
    assert ollama.is_cloud("glm-5.3-flash:cloud") and ollama.is_cloud("qwen3-coder:480b-cloud")
    assert not ollama.is_cloud("qwen3:8b") and not ollama.is_cloud("qwen3")


def test_loaded_is_true_false_or_unknown():
    srv = Server(["qwen3:8b"])
    try:
        assert OllamaState(srv.url, "qwen3:8b").loaded() is True
        assert OllamaState(srv.url, "qwen3:14b").loaded() is False
        srv.loaded[:] = ["llama3:latest"]
        assert OllamaState(srv.url, "llama3").loaded() is True       # ":latest" is implied
    finally:
        srv.close()
    assert OllamaState("http://127.0.0.1:1/v1", "x").loaded() is None  # nothing listening


def test_the_waiting_note_appears_only_while_the_model_is_not_loaded():
    srv = Server([])
    now = [0.0]
    try:
        st = OllamaState(srv.url, "m:1", clock=lambda: now[0])
        assert "loading the model" in st.waiting_note()
        srv.loaded.append("m:1")
        assert "loading" in st.waiting_note()          # answer is cached for a few seconds
        now[0] = 6.0
        assert st.waiting_note() == ""
    finally:
        srv.close()
    assert OllamaState("http://127.0.0.1:1/v1", "m:1").waiting_note() == ""   # unknown: say nothing


def test_warm_up_asks_ollama_to_load_the_model_without_a_prompt():
    srv = Server([])
    try:
        st = OllamaState(srv.url, "m:1")
        thread = st.start_warm_up()
        thread.join(5)
        assert srv.posts == [("/api/generate", {"model": "m:1"})]
        assert st.loaded() is True and st.warming is False
        assert st.start_warm_up() is None and len(srv.posts) == 1     # already loaded: nothing to do
    finally:
        srv.close()


def test_warm_up_skips_hosted_models_and_a_server_that_does_not_answer():
    srv = Server([])
    try:
        assert OllamaState(srv.url, "glm:cloud").start_warm_up() is None
        assert srv.posts == []
    finally:
        srv.close()
    assert OllamaState("http://127.0.0.1:1/v1", "m:1").start_warm_up() is None


def test_describe_says_what_is_going_on():
    srv = Server(["a:1"])
    try:
        assert OllamaState(srv.url, "a:1").describe() == "model loaded"
        assert "not loaded yet" in OllamaState(srv.url, "b:1").describe()
        st = OllamaState(srv.url, "b:1")
        st.warming = True
        assert st.describe() == "loading the model into memory"
    finally:
        srv.close()
    assert OllamaState("http://127.0.0.1:1/v1", "b:1").describe() == "Ollama did not answer"
    assert OllamaState("http://x/v1", "m:cloud").describe() == "hosted model"


class Fake:
    def __init__(self, name, local=None):
        self.name, self.model = name, "m"
        if local is not None:
            self.local = local

    def generate(self, *a):
        raise AssertionError("not used")


class Local:
    def __init__(self):
        self.started = 0

    def start_warm_up(self):
        self.started += 1

    def waiting_note(self):
        return " (loading)"

    def describe(self):
        return "model loaded"


def test_the_waiting_line_names_the_provider_and_the_loading_note():
    chain = FallbackProvider([Fake("groq"), Fake("ollama", Local())])
    chain.current = "groq"
    assert chain.waiting_label() == "groq"
    chain.current = "ollama"
    assert chain.waiting_label() == "ollama (loading)"
    chain.current = None
    assert chain.waiting_label() is None


def test_only_a_first_ollama_provider_is_warmed_up_and_it_can_be_switched_off():
    loc = Local()
    chain = FallbackProvider([Fake("ollama", loc), Fake("groq")])
    chain.warm_up_first = True
    P.warm_up(chain)
    assert loc.started == 1
    chain.warm_up_first = False
    P.warm_up(chain)
    assert loc.started == 1
    late = Local()
    chain2 = FallbackProvider([Fake("groq"), Fake("ollama", late)])
    chain2.warm_up_first = True
    P.warm_up(chain2)
    assert late.started == 0                                  # not first: may never be needed
    old = os.environ.get("OLLAMA_WARMUP")
    try:
        os.environ["OLLAMA_WARMUP"] = "off"
        os.environ["PROVIDERS"] = "mock"
        assert P.build_provider(["mock"]).warm_up_first is False
        os.environ["OLLAMA_WARMUP"] = ""
        assert P.build_provider(["mock"]).warm_up_first is True
    finally:
        os.environ.pop("PROVIDERS", None)
        if old is None:
            os.environ.pop("OLLAMA_WARMUP", None)
        else:
            os.environ["OLLAMA_WARMUP"] = old


def test_providers_command_shows_the_load_state():
    chain = FallbackProvider([Fake("ollama", Local()), Fake("groq")])
    out = commands.handle_slash("/providers", provider=chain)
    lines = out.splitlines()
    assert lines[0].lstrip().startswith("ollama") and lines[1].strip() == "model loaded"
    assert lines[2].lstrip().startswith("groq")


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    print(f"{len(tests)} passed")
