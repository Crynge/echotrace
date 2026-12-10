"""pytest with cassettes. First run records (needs the model), later runs replay for free.

    pytest examples/test_support_agent.py                     # replay if a cassette exists
    pytest examples/test_support_agent.py --echotrace-record  # refresh the cassettes
"""

import httpx

import echotrace
from echotrace.demo import fake_llm, run_agent


def test_refund_request_checks_order_then_policy(echotrace_run):
    q = "Can I get a refund for order A1001?"
    with echotrace_run("refund", input=q) as run:
        with httpx.Client(transport=echotrace.transport(fake_llm())) as client:  # swap in your real client
            run.output = run_agent(q, client)

    (echotrace.expect(run.trace)
        .called("get_order", with_args={"order_id": "A1001"})
        .before("search_docs")
        .not_called("issue_refund")
        .max_llm_calls(4)
        .output_contains("30-day"))
