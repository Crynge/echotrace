"""Trace data model: a run is a tree of spans (steps, LLM calls, tool calls, HTTP exchanges)."""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

SpanKind = Literal["run", "step", "llm", "tool", "retrieval", "http"]
SCHEMA_VERSION = 1


def new_id() -> str:
    return uuid.uuid4().hex[:16]


@dataclass
class Span:
    kind: SpanKind
    name: str
    id: str = field(default_factory=new_id)
    parent_id: str | None = None
    start: float = field(default_factory=time.time)
    end: float | None = None
    input: Any = None
    output: Any = None
    error: str | None = None
    attributes: dict[str, Any] = field(default_factory=dict)

    @property
    def duration_ms(self) -> float:
        return round(((self.end or self.start) - self.start) * 1000, 2)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["duration_ms"] = self.duration_ms
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Span:
        d = {k: v for k, v in d.items() if k != "duration_ms"}
        return cls(**d)


@dataclass
class Trace:
    name: str
    id: str = field(default_factory=new_id)
    created: float = field(default_factory=time.time)
    metadata: dict[str, Any] = field(default_factory=dict)
    spans: list[Span] = field(default_factory=list)

    # ---- queries -------------------------------------------------------------------------------
    def by_kind(self, *kinds: str) -> list[Span]:
        return [s for s in self.spans if s.kind in kinds]

    @property
    def root(self) -> Span | None:
        return next((s for s in self.spans if s.kind == "run"), None)

    @property
    def llm_calls(self) -> list[Span]:
        return self.by_kind("llm")

    @property
    def tool_calls(self) -> list[Span]:
        return self.by_kind("tool")

    def children(self, span_id: str | None) -> list[Span]:
        return sorted((s for s in self.spans if s.parent_id == span_id), key=lambda s: s.start)

    @property
    def output(self) -> Any:
        return self.root.output if self.root else None

    @property
    def error(self) -> str | None:
        return self.root.error if self.root else None

    def totals(self) -> dict[str, Any]:
        llm = self.llm_calls
        cost = [s.attributes.get("cost_usd") for s in llm]
        return {
            "llm_calls": len(llm),
            "tool_calls": len(self.tool_calls),
            "input_tokens": sum(s.attributes.get("input_tokens") or 0 for s in llm),
            "output_tokens": sum(s.attributes.get("output_tokens") or 0 for s in llm),
            "cost_usd": round(sum(c for c in cost if c), 6) if any(c is not None for c in cost) else None,
            "duration_ms": self.root.duration_ms if self.root else 0,
            "errors": sum(1 for s in self.spans if s.error),
            "models": sorted({s.attributes["model"] for s in llm if s.attributes.get("model")}),
        }

    # ---- serialisation -------------------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA_VERSION,
            "id": self.id,
            "name": self.name,
            "created": self.created,
            "metadata": self.metadata,
            "totals": self.totals(),
            "spans": [s.to_dict() for s in self.spans],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Trace:
        return cls(
            name=d["name"],
            id=d["id"],
            created=d.get("created", 0.0),
            metadata=d.get("metadata", {}),
            spans=[Span.from_dict(s) for s in d.get("spans", [])],
        )

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, default=str))
        return p

    @classmethod
    def load(cls, path: str | Path) -> Trace:
        return cls.from_dict(json.loads(Path(path).read_text()))
