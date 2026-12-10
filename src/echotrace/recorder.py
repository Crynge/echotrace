"""Recording and replay of agent runs.

    with echotrace.record("support-agent", input=question) as run:
        run.output = agent(question)

    with echotrace.replay(".echotrace/support-agent-1a2b.json") as run:
        run.output = agent(question)   # same LLM answers and tool results, no network, no cost
"""

from __future__ import annotations

import contextvars
import functools
import inspect
import json
import time
from collections import defaultdict, deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal, TypeVar, overload

from .model import Span, SpanKind, Trace
from .redact import redact

F = TypeVar("F", bound=Callable[..., Any])
Mode = Literal["record", "replay"]

_current: contextvars.ContextVar[Recorder | None] = contextvars.ContextVar("echotrace_recorder", default=None)
_parent: contextvars.ContextVar[str | None] = contextvars.ContextVar("echotrace_parent", default=None)
_global_stack: list[Recorder] = []


class ReplayMiss(LookupError):
    """Raised in strict replay when the code makes a call that the recording doesn't contain."""


class ReplayedToolError(RuntimeError):
    """Re-raised in replay when the recorded tool call had failed."""


def current() -> Recorder | None:
    """The active recorder, also visible from worker threads started inside the run."""
    return _current.get() or (_global_stack[-1] if _global_stack else None)


def _jsonable(value: Any, limit: int = 20_000) -> Any:
    try:
        text = json.dumps(value, default=str)
    except (TypeError, ValueError):
        text = json.dumps(repr(value))
    if len(text) > limit:
        return {"_truncated": True, "preview": text[:limit]}
    return json.loads(text)


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, default=str, separators=(",", ":"))


class Recorder:
    def __init__(
        self,
        name: str,
        *,
        mode: Mode = "record",
        source: Trace | None = None,
        strict: bool = True,
        replay_tools: bool = True,
        http: Literal["llm", "all", "off"] = "llm",
        metadata: dict[str, Any] | None = None,
    ):
        self.mode = mode
        self.source = source
        self.strict = strict
        self.replay_tools = replay_tools
        self.http = http
        self.trace = Trace(name=name, metadata=dict(metadata or {}))
        if mode == "replay" and source is not None:
            self.trace.metadata["replay_of"] = source.id
        self._tool_queue: dict[str, deque[Span]] = defaultdict(deque)
        self._http_used: set[str] = set()
        if source is not None:
            for s in sorted(source.tool_calls, key=lambda s: s.start):
                self._tool_queue[s.name].append(s)
        self.root: Span | None = None

    # ---- spans ---------------------------------------------------------------------------------
    def add(self, span: Span) -> Span:
        if span.parent_id is None and span.kind != "run":
            span.parent_id = _parent.get() or (self.root.id if self.root else None)
        self.trace.spans.append(span)
        return span

    @contextmanager
    def span(self, name: str, kind: SpanKind = "step", input: Any = None, **attributes: Any) -> Iterator[Span]:
        s = self.add(Span(kind=kind, name=name, input=_jsonable(redact(input)), attributes=attributes))
        token = _parent.set(s.id)
        try:
            yield s
        except BaseException as e:
            s.error = f"{type(e).__name__}: {e}"
            raise
        finally:
            _parent.reset(token)
            s.end = time.time()
            s.output = _jsonable(redact(s.output))

    @property
    def output(self) -> Any:
        return self.root.output if self.root else None

    @output.setter
    def output(self, value: Any) -> None:
        if self.root:
            self.root.output = _jsonable(redact(value))

    def log_llm(self, *, model: str, input: Any = None, output: Any = None, input_tokens: int | None = None,
                output_tokens: int | None = None, provider: str | None = None, **attributes: Any) -> Span:
        """Record an LLM call made by an SDK that doesn't go through httpx."""
        from .pricing import estimate_cost

        attrs = {"model": model, "provider": provider, "input_tokens": input_tokens, "output_tokens": output_tokens,
                 "cost_usd": estimate_cost(model, input_tokens, output_tokens), **attributes}
        s = Span(kind="llm", name=model, input=_jsonable(redact(input)), output=_jsonable(redact(output)),
                 attributes={k: v for k, v in attrs.items() if v is not None})
        s.end = s.start
        return self.add(s)

    # ---- replay lookups ------------------------------------------------------------------------
    def next_tool(self, name: str, args: Any) -> Span | None:
        q = self._tool_queue.get(name)
        if not q:
            return None
        want = canonical(_jsonable(redact(args)))
        for i, s in enumerate(q):
            if canonical(s.input) == want:
                del q[i]
                return s
        return q.popleft()

    def next_http(self, key: str, method: str, url: str) -> tuple[Span, str] | None:
        if self.source is None:
            return None
        exchanges = [s for s in sorted(self.source.spans, key=lambda s: s.start) if "http" in s.attributes]
        for s in exchanges:
            if s.id not in self._http_used and s.attributes["http"].get("key") == key:
                self._http_used.add(s.id)
                return s, "exact"
        for s in exchanges:
            h = s.attributes["http"]
            if s.id not in self._http_used and h.get("method") == method and h.get("url") == url:
                self._http_used.add(s.id)
                return s, "sequence"
        return None


@contextmanager
def _activate(rec: Recorder, input: Any, save_to: str | Path | None, dir: str | Path, save: bool = True) -> Iterator[Recorder]:
    from .http import instrument

    if rec.http != "off":
        instrument()
    rec.root = rec.add(Span(kind="run", name=rec.trace.name, input=_jsonable(redact(input))))
    token = _current.set(rec)
    ptoken = _parent.set(rec.root.id)
    _global_stack.append(rec)
    try:
        yield rec
    except BaseException as e:
        rec.root.error = f"{type(e).__name__}: {e}"
        raise
    finally:
        _global_stack.remove(rec)
        _parent.reset(ptoken)
        _current.reset(token)
        rec.root.end = time.time()
        if save:
            path = Path(save_to) if save_to else Path(dir) / f"{rec.trace.name}-{rec.trace.id}.json"
            rec.trace.metadata["path"] = str(path)
            rec.trace.save(path)


def record(name: str, *, input: Any = None, path: str | Path | None = None, dir: str | Path = ".echotrace",
           http: Literal["llm", "all", "off"] = "llm", metadata: dict[str, Any] | None = None):
    """Record a run. The trace is written to `path`, or to `dir/<name>-<id>.json`."""
    return _activate(Recorder(name, http=http, metadata=metadata), input, path, dir)


def replay(source: str | Path | Trace, *, input: Any = None, path: str | Path | None = None,
           dir: str | Path = ".echotrace/replays", strict: bool = True, replay_tools: bool = True,
           save: bool = True):
    """Re-run code against a recording: LLM responses and tool results come from the trace.

    strict=True raises ReplayMiss when the code makes a call that wasn't recorded.
    replay_tools=False runs your real tools but still replays the LLM.
    """
    src = source if isinstance(source, Trace) else Trace.load(source)
    rec = Recorder(src.name, mode="replay", source=src, strict=strict, replay_tools=replay_tools, http="all")
    run_input = input if input is not None else (src.root.input if src.root else None)
    return _activate(rec, run_input, path, dir, save=save)


@contextmanager
def span(name: str, kind: SpanKind = "step", input: Any = None, **attributes: Any) -> Iterator[Span | None]:
    """A span inside the active run. Does nothing when no run is active."""
    rec = current()
    if rec is None:
        yield None
        return
    with rec.span(name, kind=kind, input=input, **attributes) as s:
        yield s


def _bind_args(fn: Callable[..., Any], args: tuple, kwargs: dict) -> dict[str, Any]:
    try:
        bound = inspect.signature(fn).bind_partial(*args, **kwargs)
        return {k: v for k, v in bound.arguments.items() if k not in ("self", "cls")}
    except (TypeError, ValueError):
        return {"args": list(args), "kwargs": kwargs}


def _wrap(fn: F, kind: SpanKind, name: str | None) -> F:
    span_name = name or fn.__name__

    def replayed(rec: Recorder, call_args: dict[str, Any]) -> tuple[bool, Any]:
        if rec.mode != "replay" or kind != "tool" or not rec.replay_tools:
            return False, None
        hit = rec.next_tool(span_name, call_args)
        if hit is None:
            if rec.strict:
                raise ReplayMiss(f"tool {span_name!r} was called with {call_args!r} but the recording has no such call")
            return False, None
        s = rec.add(Span(kind="tool", name=span_name, input=_jsonable(redact(call_args)), output=hit.output,
                         error=hit.error, attributes={"replayed": True}))
        s.end = s.start
        if hit.error:
            raise ReplayedToolError(hit.error)
        return True, hit.output

    if inspect.iscoroutinefunction(fn):
        @functools.wraps(fn)
        async def awrapper(*args: Any, **kwargs: Any) -> Any:
            rec = current()
            if rec is None:
                return await fn(*args, **kwargs)
            call_args = _bind_args(fn, args, kwargs)
            done, value = replayed(rec, call_args)
            if done:
                return value
            with rec.span(span_name, kind=kind, input=call_args) as s:
                result = await fn(*args, **kwargs)
                s.output = result
            return result
        return awrapper  # type: ignore[return-value]

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        rec = current()
        if rec is None:
            return fn(*args, **kwargs)
        call_args = _bind_args(fn, args, kwargs)
        done, value = replayed(rec, call_args)
        if done:
            return value
        with rec.span(span_name, kind=kind, input=call_args) as s:
            result = fn(*args, **kwargs)
            s.output = result
        return result
    return wrapper  # type: ignore[return-value]


@overload
def tool(fn: F) -> F: ...
@overload
def tool(*, name: str | None = None) -> Callable[[F], F]: ...
def tool(fn: Any = None, *, name: str | None = None) -> Any:
    """Mark a function as an agent tool: recorded in traces, and served from the recording in replay."""
    if fn is None:
        return lambda f: _wrap(f, "tool", name)
    return _wrap(fn, "tool", name)


@overload
def step(fn: F) -> F: ...
@overload
def step(*, name: str | None = None) -> Callable[[F], F]: ...
def step(fn: Any = None, *, name: str | None = None) -> Any:
    """Mark a function as a step of the agent (planning, routing, a sub-agent). Always runs for real."""
    if fn is None:
        return lambda f: _wrap(f, "step", name)
    return _wrap(fn, "step", name)
