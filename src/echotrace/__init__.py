"""Echotrace: record, replay and regression-test AI agents."""

from .assertions import TraceAssertionError, expect
from .diff import TraceDiff, diff
from .http import async_transport, instrument, transport, uninstrument
from .model import Span, Trace
from .pricing import clear_prices, set_prices
from .recorder import ReplayedToolError, ReplayMiss, current, record, replay, span, step, tool

__version__ = "0.1.0"

__all__ = [
    "Span", "Trace", "TraceAssertionError", "TraceDiff", "ReplayMiss", "ReplayedToolError",
    "async_transport", "clear_prices", "current", "diff", "expect", "instrument", "record", "replay",
    "set_prices", "span", "step", "tool", "transport", "uninstrument", "__version__",
]


def log_llm(**kwargs):  # noqa: ANN001, ANN201 - thin convenience wrapper
    """Record an LLM call made outside httpx (e.g. a gRPC SDK). No-op outside a run."""
    rec = current()
    return rec.log_llm(**kwargs) if rec else None
