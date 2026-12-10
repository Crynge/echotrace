pytest_plugins = ["pytester"]


def test_cassettes_record_then_replay(pytester):
    pytester.makeini("[pytest]\nasyncio_default_fixture_loop_scope = function\n")
    pytester.makepyfile(test_agent='''
import httpx
import echotrace
from echotrace.demo import fake_llm, run_agent

CALLS = {"n": 0}

def counting_llm():
    inner = fake_llm()
    def handler(req):
        CALLS["n"] += 1
        return inner.handle_request(req)
    return httpx.MockTransport(handler)

def test_refund(echotrace_run):
    q = "refund for order A1001?"
    with echotrace_run("refund", input=q) as run:
        with httpx.Client(transport=echotrace.transport(counting_llm())) as c:
            run.output = run_agent(q, c)
    echotrace.expect(run.trace).called("get_order").before("search_docs")
    print("LLM_CALLS", CALLS["n"])
''')
    first = pytester.runpytest("-s")
    first.assert_outcomes(passed=1)
    assert "LLM_CALLS 3" in first.stdout.str()
    assert (pytester.path / "tests" / "traces" / "test_refund" / "refund.json").exists()

    second = pytester.runpytest("-s")
    second.assert_outcomes(passed=1)
    assert "LLM_CALLS 0" in second.stdout.str()

    third = pytester.runpytest("-s", "--echotrace-record")
    third.assert_outcomes(passed=1)
    assert "LLM_CALLS 3" in third.stdout.str()
