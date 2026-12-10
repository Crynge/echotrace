"""Run behaviour checks from an `echotrace.toml` over recorded traces. Built for CI.

    [[check]]
    name = "looks up the order before replying"
    trace = "support-agent*"
    sequence = ["get_order", "send_reply"]
    not_called = ["issue_refund"]
    max_llm_calls = 6
"""

from __future__ import annotations

import fnmatch
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .assertions import TraceAssertionError, expect
from .model import Trace

KNOWN = {"name", "trace", "called", "not_called", "sequence", "output_contains", "output_not_contains", "output_matches",
         "max_llm_calls", "max_tool_calls", "max_tokens", "max_cost", "max_duration_ms", "no_errors", "used_model"}


@dataclass
class CheckResult:
    check: str
    trace: str
    passed: bool
    message: str = ""


def load_checks(path: str | Path) -> list[dict[str, Any]]:
    data = tomllib.loads(Path(path).read_text())
    checks = data.get("check", [])
    for i, c in enumerate(checks):
        unknown = set(c) - KNOWN
        if unknown:
            raise ValueError(f"check {i + 1} ({c.get('name', 'unnamed')}): unknown keys {sorted(unknown)}")
    return checks


def _as_list(v: Any) -> list[Any]:
    return v if isinstance(v, list) else [v]


def apply(check: dict[str, Any], trace: Trace) -> None:
    e = expect(trace)
    for t in _as_list(check.get("called", [])):
        e.called(t)
    for t in _as_list(check.get("not_called", [])):
        e.not_called(t)
    if check.get("sequence"):
        e.tool_sequence(*check["sequence"])
    for t in _as_list(check.get("output_contains", [])):
        e.output_contains(t)
    for t in _as_list(check.get("output_not_contains", [])):
        e.output_not_contains(t)
    if "output_matches" in check:
        e.output_matches(check["output_matches"])
    for key, fn in (("max_llm_calls", e.max_llm_calls), ("max_tool_calls", e.max_tool_calls), ("max_tokens", e.max_tokens),
                    ("max_cost", e.max_cost), ("max_duration_ms", e.max_duration_ms), ("used_model", e.used_model)):
        if key in check:
            fn(check[key])
    if check.get("no_errors"):
        e.no_errors()


def load_traces(directory: str | Path) -> list[Trace]:
    paths = sorted(Path(directory).rglob("*.json"))
    traces = []
    for p in paths:
        try:
            traces.append(Trace.load(p))
        except (ValueError, KeyError, TypeError):
            continue
    return traces


def run_checks(checks: list[dict[str, Any]], traces: list[Trace]) -> list[CheckResult]:
    results: list[CheckResult] = []
    for c in checks:
        name = c.get("name", "unnamed check")
        matching = [t for t in traces if fnmatch.fnmatchcase(t.name, c.get("trace", "*"))]
        if not matching:
            results.append(CheckResult(name, "-", False, f"no traces match {c.get('trace', '*')!r}"))
            continue
        for t in matching:
            try:
                apply(c, t)
                results.append(CheckResult(name, f"{t.name}/{t.id}", True))
            except TraceAssertionError as err:
                results.append(CheckResult(name, f"{t.name}/{t.id}", False, str(err)))
    return results
