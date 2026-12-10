"""Fluent assertions over a trace, for pytest or plain scripts.

    expect(trace).called("search_docs").before("send_reply")
    expect(trace).not_called("delete_*").max_llm_calls(6).output_contains("refund")
"""

from __future__ import annotations

import fnmatch
import json
import re
from typing import Any

from .model import Span, Trace


class TraceAssertionError(AssertionError):
    pass


def _text(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, default=str)


class TraceExpect:
    def __init__(self, trace: Trace):
        self.trace = trace
        self._last: str | None = None

    def _tools(self, pattern: str) -> list[Span]:
        return [s for s in sorted(self.trace.tool_calls, key=lambda s: s.start) if fnmatch.fnmatchcase(s.name, pattern)]

    def _fail(self, msg: str) -> None:
        names = [s.name for s in sorted(self.trace.tool_calls, key=lambda s: s.start)]
        raise TraceAssertionError(f"{msg}\n  tool calls in trace {self.trace.name!r}: {names}")

    def called(self, tool: str, *, times: int | None = None, with_args: dict[str, Any] | None = None) -> TraceExpect:
        hits = self._tools(tool)
        if with_args:
            hits = [s for s in hits if isinstance(s.input, dict) and all(s.input.get(k) == v for k, v in with_args.items())]
        if not hits:
            self._fail(f"expected a call to {tool!r}{f' with {with_args}' if with_args else ''}")
        if times is not None and len(hits) != times:
            self._fail(f"expected {tool!r} to be called {times} time(s), got {len(hits)}")
        self._last = tool
        return self

    def not_called(self, tool: str) -> TraceExpect:
        hits = self._tools(tool)
        if hits:
            self._fail(f"expected no call to {tool!r}, got {len(hits)}")
        return self

    def before(self, tool: str) -> TraceExpect:
        if self._last is None:
            raise TraceAssertionError("before() needs a preceding called()")
        first = self._tools(self._last)
        later = self._tools(tool)
        if not later:
            self._fail(f"expected a call to {tool!r}")
        if first[0].start > later[0].start:
            self._fail(f"expected {self._last!r} to be called before {tool!r}")
        self._last = tool
        return self

    def tool_sequence(self, *tools: str) -> TraceExpect:
        """The given tools appear in this order (other calls may sit between them)."""
        names = [s.name for s in sorted(self.trace.tool_calls, key=lambda s: s.start)]
        i = 0
        for n in names:
            if i < len(tools) and fnmatch.fnmatchcase(n, tools[i]):
                i += 1
        if i < len(tools):
            self._fail(f"expected tool sequence {list(tools)}")
        return self

    def output_contains(self, text: str, *, case: bool = False) -> TraceExpect:
        out = _text(self.trace.output or "")
        if (text not in out) if case else (text.lower() not in out.lower()):
            raise TraceAssertionError(f"expected output to contain {text!r}, got {out[:300]!r}")
        return self

    def output_matches(self, pattern: str) -> TraceExpect:
        out = _text(self.trace.output or "")
        if not re.search(pattern, out):
            raise TraceAssertionError(f"expected output to match /{pattern}/, got {out[:300]!r}")
        return self

    def output_not_contains(self, text: str) -> TraceExpect:
        out = _text(self.trace.output or "")
        if text.lower() in out.lower():
            raise TraceAssertionError(f"expected output not to contain {text!r}")
        return self

    def max_llm_calls(self, n: int) -> TraceExpect:
        got = len(self.trace.llm_calls)
        if got > n:
            raise TraceAssertionError(f"expected at most {n} LLM calls, got {got}")
        return self

    def max_tool_calls(self, n: int) -> TraceExpect:
        got = len(self.trace.tool_calls)
        if got > n:
            self._fail(f"expected at most {n} tool calls, got {got}")
        return self

    def max_tokens(self, n: int) -> TraceExpect:
        t = self.trace.totals()
        got = t["input_tokens"] + t["output_tokens"]
        if got > n:
            raise TraceAssertionError(f"expected at most {n} tokens, got {got}")
        return self

    def max_cost(self, usd: float) -> TraceExpect:
        cost = self.trace.totals()["cost_usd"]
        if cost is None:
            raise TraceAssertionError("no cost data in trace; register prices with echotrace.set_prices()")
        if cost > usd:
            raise TraceAssertionError(f"expected cost at most ${usd}, got ${cost}")
        return self

    def max_duration_ms(self, ms: float) -> TraceExpect:
        got = self.trace.totals()["duration_ms"]
        if got > ms:
            raise TraceAssertionError(f"expected run under {ms}ms, took {got}ms")
        return self

    def no_errors(self) -> TraceExpect:
        errs = [f"{s.kind}:{s.name}: {s.error}" for s in self.trace.spans if s.error]
        if errs:
            raise TraceAssertionError("expected no errors, got:\n  " + "\n  ".join(errs))
        return self

    def used_model(self, pattern: str) -> TraceExpect:
        models = self.trace.totals()["models"]
        if not any(fnmatch.fnmatchcase(m, pattern) for m in models):
            raise TraceAssertionError(f"expected a model matching {pattern!r}, got {models}")
        return self


def expect(trace: Trace) -> TraceExpect:
    return TraceExpect(trace)
