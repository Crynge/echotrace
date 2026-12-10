"""Record a real OpenAI tool-calling agent, then replay it offline.

    pip install echotrace openai
    export OPENAI_API_KEY=...
    python examples/openai_agent.py            # records .echotrace/weather-agent-<id>.json
    python examples/openai_agent.py --replay   # replays the newest recording: no network, no cost
"""

import json
import sys
from pathlib import Path

from openai import OpenAI

import echotrace


@echotrace.tool
def get_weather(city: str) -> dict:
    # A real implementation would call a weather API; in replay this never runs.
    return {"city": city, "temp_c": 21, "sky": "clear"}


TOOLS = [{"type": "function", "function": {"name": "get_weather", "parameters": {
    "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]


def agent(question: str) -> str:
    client = OpenAI()  # the official SDK uses httpx, so Echotrace captures it automatically
    messages = [{"role": "user", "content": question}]
    for _ in range(4):
        msg = client.chat.completions.create(model="gpt-4.1-mini", messages=messages, tools=TOOLS).choices[0].message
        messages.append(msg.model_dump(exclude_none=True))
        if not msg.tool_calls:
            return msg.content
        for call in msg.tool_calls:
            result = get_weather(**json.loads(call.function.arguments))
            messages.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(result)})
    return "gave up"


if __name__ == "__main__":
    q = "Should I bring an umbrella in Lisbon today?"
    if "--replay" in sys.argv:
        newest = max(Path(".echotrace").glob("weather-agent-*.json"), key=lambda p: p.stat().st_mtime)
        with echotrace.replay(newest) as run:
            run.output = agent(q)
        print("Replayed:", run.output)
    else:
        with echotrace.record("weather-agent", input=q) as run:
            run.output = agent(q)
        print(run.output, "\nSaved", run.trace.metadata["path"])
