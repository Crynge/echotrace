"""Compare two runs of an agent: what it did differently, and how much more it cost."""

from __future__ import annotations

import difflib
import json
from dataclasses import dataclass, field
from typing import Any

from .model import Trace


@dataclass
class TraceDiff:
    a: Trace
    b: Trace
    tool_changes: list[str] = field(default_factory=list)
    arg_changes: list[str] = field(default_factory=list)
    output_changed: bool = False
    output_similarity: float = 1.0
    metrics: dict[str, tuple[Any, Any]] = field(default_factory=dict)
    new_errors: list[str] = field(default_factory=list)
    models: tuple[list[str], list[str]] = ([], [])

    @property
    def behaviour_changed(self) -> bool:
        return bool(self.tool_changes or self.output_changed or self.new_errors)

    def metric_drift(self, key: str) -> float | None:
        a, b = self.metrics.get(key, (None, None))
        if not a or b is None:
            return None
        return (b - a) / a

    def to_dict(self) -> dict[str, Any]:
        return {
            "a": self.a.id, "b": self.b.id,
            "behaviour_changed": self.behaviour_changed,
            "tool_changes": self.tool_changes, "arg_changes": self.arg_changes,
            "output_changed": self.output_changed, "output_similarity": round(self.output_similarity, 3),
            "metrics": {k: {"a": a, "b": b} for k, (a, b) in self.metrics.items()},
            "new_errors": self.new_errors,
            "models": {"a": self.models[0], "b": self.models[1]},
        }

    def to_text(self) -> str:
        lines = [f"Comparing {self.a.name} {self.a.id} → {self.b.id}"]
        lines.append("Behaviour: " + ("CHANGED" if self.behaviour_changed else "same"))
        if self.tool_changes:
            lines.append("Tool calls:")
            lines += [f"  {c}" for c in self.tool_changes]
        if self.arg_changes:
            lines.append("Arguments:")
            lines += [f"  {c}" for c in self.arg_changes]
        if self.output_changed:
            lines.append(f"Output: changed (similarity {self.output_similarity:.0%})")
        if self.new_errors:
            lines.append("New errors:")
            lines += [f"  {e}" for e in self.new_errors]
        if self.models[0] != self.models[1]:
            lines.append(f"Models: {self.models[0]} → {self.models[1]}")
        lines.append("Metrics:")
        for k, (a, b) in self.metrics.items():
            drift = self.metric_drift(k)
            pct = f" ({drift:+.0%})" if drift is not None and drift != 0 else ""
            lines.append(f"  {k:<14} {a!s:>10} → {b!s:<10}{pct}")
        return "\n".join(lines)


def _text(v: Any) -> str:
    return v if isinstance(v, str) else json.dumps(v, sort_keys=True, default=str)


def diff(a: Trace, b: Trace) -> TraceDiff:
    d = TraceDiff(a, b)
    ta = sorted(a.tool_calls, key=lambda s: s.start)
    tb = sorted(b.tool_calls, key=lambda s: s.start)
    na, nb = [s.name for s in ta], [s.name for s in tb]
    sm = difflib.SequenceMatcher(a=na, b=nb, autojunk=False)
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            for x, y in zip(ta[i1:i2], tb[j1:j2], strict=True):
                if _text(x.input) != _text(y.input):
                    d.arg_changes.append(f"{x.name}: {_text(x.input)[:120]} → {_text(y.input)[:120]}")
        elif op == "delete":
            d.tool_changes += [f"- {n}" for n in na[i1:i2]]
        elif op == "insert":
            d.tool_changes += [f"+ {n}" for n in nb[j1:j2]]
        else:
            d.tool_changes += [f"- {n}" for n in na[i1:i2]] + [f"+ {n}" for n in nb[j1:j2]]

    oa, ob = _text(a.output or ""), _text(b.output or "")
    d.output_similarity = difflib.SequenceMatcher(a=oa, b=ob).ratio() if (oa or ob) else 1.0
    d.output_changed = oa != ob

    errs_a = {f"{s.kind}:{s.name}: {s.error}" for s in a.spans if s.error}
    d.new_errors = sorted(f"{s.kind}:{s.name}: {s.error}" for s in b.spans if s.error and f"{s.kind}:{s.name}: {s.error}" not in errs_a)

    xa, xb = a.totals(), b.totals()
    for k in ("llm_calls", "tool_calls", "input_tokens", "output_tokens", "cost_usd", "duration_ms"):
        d.metrics[k] = (xa.get(k), xb.get(k))
    d.models = (xa["models"], xb["models"])
    return d
