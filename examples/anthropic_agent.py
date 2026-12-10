"""Record an Anthropic Messages call and assert on what the agent did.

    pip install echotrace anthropic
    export ANTHROPIC_API_KEY=...
    python examples/anthropic_agent.py
"""

import anthropic

import echotrace

echotrace.set_prices({"claude-sonnet-4-5": (3.0, 15.0)})  # your own prices, USD per million tokens


@echotrace.step
def summarise(text: str) -> str:
    client = anthropic.Anthropic()
    msg = client.messages.create(model="claude-sonnet-4-5", max_tokens=300,
                                 messages=[{"role": "user", "content": f"Summarise in one sentence:\n\n{text}"}])
    return msg.content[0].text


if __name__ == "__main__":
    doc = "Echotrace records every LLM and tool call an agent makes, so runs can be replayed and compared."
    with echotrace.record("summariser", input=doc) as run:
        run.output = summarise(doc)
    echotrace.expect(run.trace).max_llm_calls(1).max_cost(0.01).no_errors()
    print(run.output, run.trace.totals())
