"""pytest integration: record once, replay forever.

    def test_refund_flow(echotrace_run):
        with echotrace_run("refund", input=QUESTION) as run:
            run.output = agent(QUESTION)
        echotrace.expect(run.trace).called("get_order").before("search_docs")

The first run (or any run with --echotrace-record) calls the real model and saves a cassette under
tests/traces/<test name>/<name>.json. Later runs replay it: no network, no cost, same answers.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from .recorder import Recorder, record, replay


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("echotrace")
    group.addoption("--echotrace-record", action="store_true", help="re-record agent cassettes instead of replaying them")
    group.addoption("--echotrace-dir", default="tests/traces", help="where cassettes live (default: tests/traces)")


@pytest.fixture
def echotrace_run(request: pytest.FixtureRequest) -> Callable[..., Any]:
    force = request.config.getoption("--echotrace-record")
    base = Path(request.config.rootpath) / request.config.getoption("--echotrace-dir")
    test_dir = base / re.sub(r"[^\w.-]+", "_", request.node.name)

    @contextmanager
    def run(name: str, *, input: Any = None, strict: bool = True, replay_tools: bool = True) -> Iterator[Recorder]:
        cassette = test_dir / f"{name}.json"
        if cassette.exists() and not force:
            with replay(cassette, input=input, save=False, strict=strict, replay_tools=replay_tools) as rec:
                rec.trace.metadata["cassette"] = str(cassette)
                yield rec
        else:
            with record(name, input=input, path=cassette) as rec:
                yield rec

    return run
