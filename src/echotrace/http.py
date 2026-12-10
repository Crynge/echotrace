"""HTTP capture and replay for LLM SDKs built on httpx or httpx2 (OpenAI, Anthropic, Mistral, Groq...).

`instrument()` patches the default transports of httpx and, when installed, httpx2 (which recent OpenAI
and Anthropic SDKs use), so any client works with no code changes while a run is active. For clients
with a custom transport, wrap it: `httpx.Client(transport=echotrace.transport(inner))`.
"""

from __future__ import annotations

import base64
import contextvars
import hashlib
import importlib
import json
import sys
import time
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx

from . import providers
from .model import Span
from .recorder import Recorder, ReplayMiss, canonical, current
from .redact import redact, redact_text, safe_headers

VOLATILE_KEYS = {"user", "metadata", "stream_options", "service_tier", "store"}
_DROP_HEADERS = {"content-encoding", "content-length", "transfer-encoding"}
_busy: contextvars.ContextVar[bool] = contextvars.ContextVar("echotrace_http_busy", default=False)


def _body_json(raw: bytes) -> Any:
    if not raw:
        return None
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None


def request_key(method: str, url: str, body: Any) -> str:
    """A stable key for matching a request to its recording, ignoring volatile fields."""
    if isinstance(body, dict):
        body = {k: v for k, v in body.items() if k not in VOLATILE_KEYS}
    base = _strip_query(url)
    digest = hashlib.sha256(canonical(redact(body)).encode()).hexdigest()[:20]
    return f"{method} {base} {digest}"


def _strip_query(url: str) -> str:
    parts = urlsplit(url)
    return urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))


def _encode(content: bytes) -> tuple[str, str]:
    try:
        return content.decode("utf-8"), "text"
    except UnicodeDecodeError:
        return base64.b64encode(content).decode(), "base64"


def _decode(text: str, encoding: str) -> bytes:
    return base64.b64decode(text) if encoding == "base64" else text.encode("utf-8")


def _record(rec: Recorder, request: httpx.Request, response: httpx.Response, content: bytes, started: float) -> None:
    raw = request.content
    body = _body_json(raw)
    url = str(request.url)
    flavour = providers.detect(url, body)
    if flavour is None and rec.http != "all":
        return
    text, enc = _encode(content)
    http = {
        "key": request_key(request.method, url, body),
        "method": request.method,
        "url": redact_text(_strip_query(url)),
        "request_headers": safe_headers(request.headers),
        "request_body": redact(body) if body is not None else redact_text(raw.decode("utf-8", "replace")) if raw else None,
        "status": response.status_code,
        "response_headers": safe_headers(response.headers),
        "response_body": redact_text(text) if enc == "text" else text,
        "response_encoding": enc,
    }
    if flavour:
        parsed = providers.parse(flavour, url, body, text if enc == "text" else "")
        name = parsed.get("model") or flavour
        out = parsed.get("output_text") or None
        if parsed.get("tool_calls_requested"):
            out = {"text": out, "tool_calls": parsed["tool_calls_requested"]} if out else {"tool_calls": parsed["tool_calls_requested"]}
        span = Span(kind="llm", name=name, input=_llm_input(body), output=redact(out),
                    attributes={**{k: v for k, v in parsed.items() if k not in ("output_text", "tool_calls_requested")}, "http": http})
    else:
        span = Span(kind="http", name=f"{request.method} {request.url.host}{request.url.path}", input=http["request_body"],
                    attributes={"http": http})
    if response.status_code >= 400:
        span.error = f"HTTP {response.status_code}"
    span.start = started
    span.end = time.time()
    rec.add(span)


def _llm_input(body: Any) -> Any:
    if not isinstance(body, dict):
        return body
    keep = ("messages", "input", "system", "contents", "instructions", "prompt", "tools", "tool_choice", "temperature", "max_tokens")
    return redact({k: body[k] for k in keep if k in body})


def _replay(rec: Recorder, request: httpx.Request) -> httpx.Response | None:
    body = _body_json(request.content)
    url = str(request.url)
    key = request_key(request.method, url, body)
    hit = rec.next_http(key, request.method, redact_text(_strip_query(url)))
    if hit is None:
        if rec.strict:
            raise ReplayMiss(f"{request.method} {request.url} was not in the recording")
        return None
    span, how = hit
    h = span.attributes["http"]
    copy = Span(kind=span.kind, name=span.name, input=span.input, output=span.output, error=span.error,
                attributes={**span.attributes, "replayed": True, "replay_match": how})
    copy.end = copy.start
    rec.add(copy)
    headers = {**h.get("response_headers", {})}
    hx = sys.modules.get(type(request).__module__.split(".")[0], httpx)
    return hx.Response(h["status"], headers=headers, content=_decode(h["response_body"], h.get("response_encoding", "text")),
                       request=request)


def _rebuild(response: httpx.Response, content: bytes, request: httpx.Request) -> httpx.Response:
    headers = [(k, v) for k, v in response.headers.multi_items() if k.lower() not in _DROP_HEADERS]
    return type(response)(response.status_code, headers=headers, content=content, request=request,
                          extensions={k: v for k, v in response.extensions.items() if k != "network_stream"})


class RecordingTransport(httpx.BaseTransport):
    """Wraps any httpx transport. Records in a recorded run, answers from the trace in a replayed one."""

    def __init__(self, inner: httpx.BaseTransport | None = None):
        self.inner = inner or httpx.HTTPTransport()

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        return _handle_sync(self.inner.handle_request, request)

    def close(self) -> None:
        self.inner.close()


class AsyncRecordingTransport(httpx.AsyncBaseTransport):
    def __init__(self, inner: httpx.AsyncBaseTransport | None = None):
        self.inner = inner or httpx.AsyncHTTPTransport()

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        return await _handle_async(self.inner.handle_async_request, request)

    async def aclose(self) -> None:
        await self.inner.aclose()


def _handle_sync(send: Any, request: httpx.Request) -> httpx.Response:
    rec = current()
    if rec is None or _busy.get():
        return send(request)
    request.read()
    if rec.mode == "replay":
        resp = _replay(rec, request)
        if resp is not None:
            return resp
    started = time.time()
    token = _busy.set(True)
    try:
        response = send(request)
        content = response.read()
        response.close()
    finally:
        _busy.reset(token)
    _record(rec, request, response, content, started)
    return _rebuild(response, content, request)


async def _handle_async(send: Any, request: httpx.Request) -> httpx.Response:
    rec = current()
    if rec is None or _busy.get():
        return await send(request)
    await request.aread()
    if rec.mode == "replay":
        resp = _replay(rec, request)
        if resp is not None:
            return resp
    started = time.time()
    token = _busy.set(True)
    try:
        response = await send(request)
        content = await response.aread()
        await response.aclose()
    finally:
        _busy.reset(token)
    _record(rec, request, response, content, started)
    return _rebuild(response, content, request)


def transport(inner: httpx.BaseTransport | None = None) -> RecordingTransport:
    return RecordingTransport(inner)


def async_transport(inner: httpx.AsyncBaseTransport | None = None) -> AsyncRecordingTransport:
    return AsyncRecordingTransport(inner)


_originals: dict[str, tuple[Any, Any]] = {}
_installed = False
PATCHED_MODULES = ("httpx", "httpx2")


def _patch_module(name: str) -> None:
    try:
        mod = importlib.import_module(name)
    except ImportError:
        return
    sync_cls, async_cls = getattr(mod, "HTTPTransport", None), getattr(mod, "AsyncHTTPTransport", None)
    if sync_cls is None or async_cls is None or name in _originals:
        return
    orig_sync, orig_async = sync_cls.handle_request, async_cls.handle_async_request
    _originals[name] = (orig_sync, orig_async)

    def patched_sync(self: Any, request: Any) -> Any:
        return _handle_sync(lambda r: orig_sync(self, r), request)

    async def patched_async(self: Any, request: Any) -> Any:
        return await _handle_async(lambda r: orig_async(self, r), request)

    sync_cls.handle_request = patched_sync
    async_cls.handle_async_request = patched_async


def instrument() -> None:
    """Patch the default transports of httpx (and httpx2 when installed).

    Safe to call more than once; does nothing outside an active run.
    """
    global _installed
    if _installed:
        return
    for name in PATCHED_MODULES:
        _patch_module(name)
    _installed = True


def uninstrument() -> None:
    global _installed
    for name, (orig_sync, orig_async) in _originals.items():
        mod = importlib.import_module(name)
        mod.HTTPTransport.handle_request = orig_sync
        mod.AsyncHTTPTransport.handle_async_request = orig_async
    _originals.clear()
    _installed = False
