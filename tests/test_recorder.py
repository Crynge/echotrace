import json

import httpx
import pytest

import echotrace
from echotrace import ReplayedToolError, ReplayMiss, Trace, expect, record, replay, step, tool
from echotrace.demo import fake_llm, run_agent

Q = "Hi, I'd like a refund for order A1001, is that possible?"


def offline_client():
    def fail(_req):
        raise AssertionError("network used during replay")
    return httpx.Client(transport=echotrace.transport(httpx.MockTransport(fail)))


def test_records_llm_and_tool_calls(tmp_path):
    with record("agent", input=Q, dir=tmp_path) as run:
        with httpx.Client(transport=echotrace.transport(fake_llm())) as c:
            run.output = run_agent(Q, c)
    t = Trace.load(run.trace.metadata["path"])
    assert [s.name for s in t.tool_calls] == ["get_order", "search_docs"]
    assert len(t.llm_calls) == 3
    llm = t.llm_calls[0]
    assert llm.attributes["model"] == "demo-mini"
    assert llm.attributes["input_tokens"] > 0
    assert llm.output["tool_calls"][0]["name"] == "get_order"
    assert t.output.startswith("Your desk lamp")
    x = t.totals()
    assert x["llm_calls"] == 3 and x["tool_calls"] == 2 and x["models"] == ["demo-mini"]
    # tool spans hang under the run
    assert all(s.parent_id == t.root.id for s in t.tool_calls)


def test_replay_is_offline_and_identical(tmp_path):
    with record("agent", input=Q, dir=tmp_path) as run:
        with httpx.Client(transport=echotrace.transport(fake_llm())) as c:
            run.output = run_agent(Q, c)
    with replay(run.trace.metadata["path"], dir=tmp_path / "r") as rerun, offline_client() as c:
        rerun.output = run_agent(Q, c)
    assert rerun.output == run.output
    assert rerun.trace.metadata["replay_of"] == run.trace.id
    assert all(s.attributes.get("replayed") for s in rerun.trace.llm_calls + rerun.trace.tool_calls)
    assert not echotrace.diff(run.trace, rerun.trace).behaviour_changed


def test_replay_does_not_run_tools(tmp_path):
    calls = []

    @tool
    def send_email(to: str) -> str:
        calls.append(to)
        return "sent"

    with record("mailer", dir=tmp_path) as run:
        run.output = send_email("a@example.com")
    with replay(run.trace.metadata["path"], save=False) as rerun:
        rerun.output = send_email("a@example.com")
    assert calls == ["a@example.com"]
    assert rerun.output == "sent"


def test_strict_replay_raises_on_unrecorded_calls(tmp_path):
    @tool
    def lookup(key: str) -> str:
        return key.upper()

    with record("lk", dir=tmp_path) as run:
        lookup("a")
    with pytest.raises(ReplayMiss):
        with replay(run.trace.metadata["path"], save=False):
            lookup("a")
            lookup("b")
    with replay(run.trace.metadata["path"], save=False, strict=False) as rerun:
        assert lookup("a") == "A"
        assert lookup("b") == "B"
    assert [s.attributes.get("replayed", False) for s in rerun.trace.tool_calls] == [True, False]


def test_strict_replay_raises_on_unrecorded_http(tmp_path):
    with record("agent", input=Q, dir=tmp_path) as run:
        with httpx.Client(transport=echotrace.transport(fake_llm())) as c:
            run.output = run_agent(Q, c)
    with pytest.raises(ReplayMiss):
        with replay(run.trace.metadata["path"], save=False), offline_client() as c:
            c.post("https://other.example/v1/chat/completions", json={"model": "x", "messages": []})


def test_tool_errors_are_recorded_and_replayed(tmp_path):
    @tool
    def flaky(n: int) -> int:
        raise ValueError("boom")

    with pytest.raises(ValueError):
        with record("err", dir=tmp_path) as run:
            flaky(1)
    t = run.trace
    assert t.tool_calls[0].error == "ValueError: boom"
    assert t.error == "ValueError: boom"
    with pytest.raises(ReplayedToolError, match="boom"):
        with replay(t, save=False):
            flaky(1)


def test_steps_nest_spans(tmp_path):
    @tool
    def leaf(x: int) -> int:
        return x * 2

    @step
    def plan(x: int) -> int:
        return leaf(x) + 1

    with record("nest", dir=tmp_path) as run:
        run.output = plan(2)
        with echotrace.span("retrieve", kind="retrieval", input="q") as s:
            s.output = ["doc"]
    t = run.trace
    plan_span = next(s for s in t.spans if s.name == "plan")
    assert next(s for s in t.spans if s.name == "leaf").parent_id == plan_span.id
    assert t.output == 5
    assert next(s for s in t.spans if s.kind == "retrieval").output == ["doc"]


async def test_async_tools_and_transport(tmp_path):
    @tool
    async def fetch(q: str) -> str:
        return f"result for {q}"

    async def handler(request):
        return httpx.Response(200, json={"id": "x", "model": "m", "choices": [{"message": {"role": "assistant", "content": "hi"}}],
                                         "usage": {"prompt_tokens": 3, "completion_tokens": 1}})

    with record("async", dir=tmp_path) as run:
        async with httpx.AsyncClient(transport=echotrace.async_transport(httpx.MockTransport(handler))) as c:
            r = await c.post("https://api.openai.com/v1/chat/completions", json={"model": "m", "messages": []})
            run.output = r.json()["choices"][0]["message"]["content"] + " " + await fetch("x")
    assert run.output == "hi result for x"
    assert run.trace.llm_calls[0].attributes["provider"] == "openai"

    async def fail(_r):
        raise AssertionError("network")

    with replay(run.trace, save=False):
        async with httpx.AsyncClient(transport=echotrace.async_transport(httpx.MockTransport(fail))) as c:
            r = await c.post("https://api.openai.com/v1/chat/completions", json={"model": "m", "messages": []})
            assert r.json()["choices"][0]["message"]["content"] == "hi"
            assert await fetch("x") == "result for x"


def test_secrets_never_reach_the_trace(tmp_path):
    key = "sk-proj-" + "Z" * 40

    def handler(request):
        assert request.headers["authorization"] == f"Bearer {key}"
        return httpx.Response(200, json={"choices": [{"message": {"content": f"your key is {key}"}}], "usage": {}})

    with record("secret", dir=tmp_path):
        with httpx.Client(transport=echotrace.transport(httpx.MockTransport(handler)), headers={"Authorization": f"Bearer {key}"}) as c:
            c.post("https://api.openai.com/v1/chat/completions?key=abc123", json={"model": "m", "messages": [{"role": "user", "content": key}]})
    text = (tmp_path).joinpath(next(p.name for p in tmp_path.iterdir())).read_text()
    assert key not in text
    assert "abc123" not in text
    assert "authorization" not in text.lower()


def test_costs_use_registered_prices(tmp_path):
    echotrace.set_prices({"demo-mini": (1.0, 2.0)})
    with record("agent", input=Q, dir=tmp_path) as run:
        with httpx.Client(transport=echotrace.transport(fake_llm())) as c:
            run.output = run_agent(Q, c)
    cost = run.trace.totals()["cost_usd"]
    assert cost and cost > 0
    expect(run.trace).max_cost(1.0)


def test_log_llm_outside_httpx(tmp_path):
    with record("manual", dir=tmp_path) as run:
        echotrace.log_llm(model="gemini-2.5-flash", input="hi", output="hello", input_tokens=5, output_tokens=2)
    assert run.trace.llm_calls[0].attributes["output_tokens"] == 2
    assert echotrace.log_llm(model="x") is None


def test_patched_default_transport(tmp_path, monkeypatch):
    """httpx clients without a custom transport are captured via instrument()."""
    def fake_send(self, request):
        return httpx.Response(200, json={"choices": [{"message": {"content": "patched"}}], "usage": {"prompt_tokens": 1, "completion_tokens": 1}})

    echotrace.uninstrument()
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", fake_send)
    try:
        with record("patched", dir=tmp_path) as run:
            with httpx.Client() as c:
                c.post("https://api.openai.com/v1/chat/completions", json={"model": "gpt-x", "messages": []})
        assert run.trace.llm_calls[0].output == "patched"
        with replay(run.trace, save=False), httpx.Client() as c:
            r = c.post("https://api.openai.com/v1/chat/completions", json={"model": "gpt-x", "messages": []})
            assert r.json()["choices"][0]["message"]["content"] == "patched"
    finally:
        echotrace.uninstrument()


def test_trace_roundtrip(tmp_path):
    with record("rt", input={"a": 1}, dir=tmp_path) as run:
        run.output = {"ok": True}
    data = json.loads(open(run.trace.metadata["path"]).read())
    assert data["schema"] == 1 and data["totals"]["llm_calls"] == 0
    assert Trace.from_dict(data).output == {"ok": True}
