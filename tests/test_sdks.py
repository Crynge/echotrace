"""Checks capture and replay through the real OpenAI and Anthropic SDKs (skipped if not installed)."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

import echotrace

openai = pytest.importorskip("openai")
anthropic = pytest.importorskip("anthropic")


class _Handler(BaseHTTPRequestHandler):
    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        if self.path.endswith("/messages"):
            out = {"id": "m", "type": "message", "role": "assistant", "model": body["model"],
                   "content": [{"type": "text", "text": "hi from claude"}], "stop_reason": "end_turn",
                   "usage": {"input_tokens": 5, "output_tokens": 3}}
        else:
            out = {"id": "c", "object": "chat.completion", "created": 0, "model": body["model"],
                   "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi from gpt"}, "finish_reason": "stop"}],
                   "usage": {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6}}
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


def _call(base: str) -> list[str]:
    a = openai.OpenAI(api_key="sk-test-" + "x" * 30, base_url=base + "/v1", max_retries=0).chat.completions.create(
        model="gpt-4.1-mini", messages=[{"role": "user", "content": "hi"}]).choices[0].message.content
    b = anthropic.Anthropic(api_key="sk-ant-" + "y" * 30, base_url=base, max_retries=0).messages.create(
        model="claude-sonnet-4-5", max_tokens=10, messages=[{"role": "user", "content": "hi"}]).content[0].text
    return [a, b]


def test_official_sdks_record_and_replay(tmp_path, monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_port}"
    try:
        with echotrace.record("sdk", dir=tmp_path) as run:
            run.output = _call(base)
    finally:
        srv.shutdown()
        srv.server_close()
    assert run.output == ["hi from gpt", "hi from claude"]
    assert [s.attributes["model"] for s in run.trace.llm_calls] == ["gpt-4.1-mini", "claude-sonnet-4-5"]
    text = open(run.trace.metadata["path"]).read()
    assert "sk-test-" not in text and "sk-ant-" not in text

    with echotrace.replay(run.trace, save=False) as rerun:   # the server is gone: this must be offline
        rerun.output = _call(base)
    assert rerun.output == run.output
