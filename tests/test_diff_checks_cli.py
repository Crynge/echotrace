import httpx
import pytest

import echotrace
from echotrace import TraceAssertionError, expect, record
from echotrace.checks import load_checks, load_traces, run_checks
from echotrace.cli import main
from echotrace.demo import fake_llm, run_agent
from echotrace.viewer import render_html

Q = "Hi, I'd like a refund for order A1001, is that possible?"


def _run(tmp_path, version="v1"):
    with record("support-agent", input=Q, dir=tmp_path) as run:
        with httpx.Client(transport=echotrace.transport(fake_llm(version))) as c:
            run.output = run_agent(Q, c)
    return run.trace


def test_assertions(tmp_path):
    t = _run(tmp_path)
    expect(t).called("get_order", times=1, with_args={"order_id": "A1001"}).before("search_docs")
    expect(t).not_called("issue_refund").tool_sequence("get_order", "search_docs").max_llm_calls(3).max_tool_calls(2)
    expect(t).output_contains("30-day").output_matches(r"\d+ business days").output_not_contains("sorry").no_errors()
    expect(t).used_model("demo-*").max_tokens(10_000).max_duration_ms(60_000)
    with pytest.raises(TraceAssertionError, match="tool calls in trace"):
        expect(t).called("issue_refund")
    with pytest.raises(TraceAssertionError):
        expect(t).called("search_docs").before("get_order")
    with pytest.raises(TraceAssertionError):
        expect(t).max_llm_calls(1)
    with pytest.raises(TraceAssertionError, match="no cost data"):
        expect(t).max_cost(1)


def test_diff_detects_behaviour_change(tmp_path):
    a, b = _run(tmp_path), _run(tmp_path, "v2")
    d = echotrace.diff(a, b)
    assert d.behaviour_changed and d.tool_changes == ["- search_docs"] and d.output_changed
    assert d.metrics["llm_calls"] == (3, 2)
    assert "CHANGED" in d.to_text() and d.to_dict()["behaviour_changed"] is True
    same = echotrace.diff(a, _run(tmp_path))
    assert not same.behaviour_changed and same.output_similarity == 1.0


def test_checks_from_toml(tmp_path):
    _run(tmp_path / "traces")
    cfg = tmp_path / "echotrace.toml"
    cfg.write_text('''
[[check]]
name = "looks up the order then the policy"
trace = "support-*"
sequence = ["get_order", "search_docs"]
not_called = ["issue_refund"]
output_contains = ["refund"]
max_llm_calls = 4
no_errors = true

[[check]]
name = "too strict"
trace = "support-*"
max_llm_calls = 1

[[check]]
name = "nothing matches"
trace = "billing-*"
''')
    results = run_checks(load_checks(cfg), load_traces(tmp_path / "traces"))
    assert [r.passed for r in results] == [True, False, False]
    bad = tmp_path / "bad.toml"
    bad.write_text('[[check]]\nname="x"\nmax_llms=1\n')
    with pytest.raises(ValueError, match="unknown keys"):
        load_checks(bad)


def test_viewer_escapes_script_breakouts(tmp_path):
    with record("x</script><b>", dir=tmp_path) as run:
        run.output = "</script><script>alert(1)</script>"
    page = render_html(run.trace)
    assert "</script><script>alert" not in page
    assert "x&lt;/script&gt;" in page


def test_cli_end_to_end(tmp_path, capsys):
    d = str(tmp_path / "t")
    assert main(["demo", "--dir", d]) == 0
    assert "same answer = True" in capsys.readouterr().out
    assert main(["ls", "--dir", d]) == 0
    traces = sorted(load_traces(d), key=lambda t: t.created)
    first, changed = traces[0], traces[-1]
    assert main(["show", first.id, "--dir", d, "-v"]) == 0
    assert "get_order" in capsys.readouterr().out
    out_html = tmp_path / "v.html"
    assert main(["view", first.id, "--dir", d, "-o", str(out_html)]) == 0 and out_html.exists()
    assert main(["diff", first.id, changed.id, "--dir", d]) == 0
    assert main(["diff", first.id, changed.id, "--dir", d, "--fail-on", "behaviour"]) == 1
    assert main(["diff", first.id, changed.id, "--dir", d, "--json"]) == 0
    cfg = tmp_path / "echotrace.toml"
    cfg.write_text('[[check]]\nname = "no refunds issued"\ntrace = "support-*"\nnot_called = ["issue_refund"]\n')
    assert main(["check", "--config", str(cfg), "--dir", d]) == 0
    with pytest.raises(SystemExit):
        main(["show", "does-not-exist", "--dir", d])
