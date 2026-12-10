"""Optional cost estimates. Echotrace ships no prices, because they change: you register your own.

    import echotrace
    echotrace.set_prices({"gpt-4.1-mini": (0.40, 1.60), "claude-sonnet-4-5": (3.00, 15.00)})

Values are USD per million input and output tokens. Keys match exactly or as a prefix of the model id.
You can also put them in a TOML file and point ECHOTRACE_PRICES at it:

    [prices]
    "gpt-4.1-mini" = [0.40, 1.60]
"""

from __future__ import annotations

import os
import tomllib
from pathlib import Path

_PRICES: dict[str, tuple[float, float]] = {}
_loaded_env = False


def set_prices(prices: dict[str, tuple[float, float] | list[float]]) -> None:
    for model, (inp, outp) in prices.items():
        _PRICES[model] = (float(inp), float(outp))


def clear_prices() -> None:
    _PRICES.clear()


def _load_env() -> None:
    global _loaded_env
    if _loaded_env:
        return
    _loaded_env = True
    path = os.environ.get("ECHOTRACE_PRICES")
    if path and Path(path).exists():
        set_prices(tomllib.loads(Path(path).read_text()).get("prices", {}))


def price_for(model: str | None) -> tuple[float, float] | None:
    _load_env()
    if not model:
        return None
    if model in _PRICES:
        return _PRICES[model]
    best = max((k for k in _PRICES if model.startswith(k)), key=len, default=None)
    return _PRICES[best] if best else None


def estimate_cost(model: str | None, input_tokens: int | None, output_tokens: int | None) -> float | None:
    p = price_for(model)
    if p is None or input_tokens is None:
        return None
    return round((input_tokens * p[0] + (output_tokens or 0) * p[1]) / 1_000_000, 6)
