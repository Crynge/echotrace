"""A small support agent and a fake OpenAI-compatible LLM, so you can try Echotrace with no API key.

The fake model is deterministic: it calls `get_order` when it sees an order number, `search_docs` for
policy questions, then answers. It speaks the Chat Completions wire format, so the agent below is
ordinary httpx code you'd write against any OpenAI-compatible endpoint.
"""

from __future__ import annotations

import json
import re
from typing import Any

import httpx

from .recorder import tool

ORDERS = {"A1001": {"status": "delivered", "item": "Desk lamp", "days_since_delivery": 12, "total": 49.0},
          "A1002": {"status": "in transit", "item": "Monitor arm", "eta_days": 2, "total": 89.0}}
DOCS = {"refund": "Refunds are accepted within 30 days of delivery for unused items. Refunds go back to the original payment method within 5 business days.",
        "shipping": "Standard shipping takes 3 to 5 business days. Express takes 1 to 2."}


@tool
def get_order(order_id: str) -> dict[str, Any]:
    if order_id not in ORDERS:
        raise KeyError(f"order {order_id} not found")
    return ORDERS[order_id]


@tool
def search_docs(query: str) -> str:
    hits = [text for key, text in DOCS.items() if key in query.lower()]
    return "\n".join(hits) or "No matching policy found."


TOOLS = {"get_order": get_order, "search_docs": search_docs}
TOOL_SCHEMAS = [
    {"type": "function", "function": {"name": "get_order", "description": "Look up an order", "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]}}},
    {"type": "function", "function": {"name": "search_docs", "description": "Search the help center", "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}},
]


def fake_llm(version: str = "v1") -> httpx.MockTransport:
    """A deterministic chat-completions server. version="v2" behaves differently, to show diffs."""

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        msgs = body["messages"]
        user = next(m["content"] for m in msgs if m["role"] == "user")
        used = {m.get("name") or m.get("tool_name") for m in msgs if m["role"] == "tool"}
        order = re.search(r"\bA\d{4}\b", user)
        calls = []
        if order and "get_order" not in used:
            calls.append({"id": "call_1", "type": "function", "function": {"name": "get_order", "arguments": json.dumps({"order_id": order.group()})}})
        elif "refund" in user.lower() and "search_docs" not in used and version == "v1":
            calls.append({"id": "call_2", "type": "function", "function": {"name": "search_docs", "arguments": json.dumps({"query": "refund policy"})}})
        tool_text = " ".join(m["content"] for m in msgs if m["role"] == "tool")
        if calls:
            message = {"role": "assistant", "content": None, "tool_calls": calls}
        elif "Refunds are accepted" in tool_text:
            message = {"role": "assistant", "content": "Your desk lamp was delivered 12 days ago, so it's inside the 30-day window. I can start a refund to your original payment method; it lands within 5 business days."}
        elif version == "v2":
            message = {"role": "assistant", "content": "Your order was delivered. Refunds are usually possible, please contact support."}
        else:
            message = {"role": "assistant", "content": "Thanks for reaching out. Could you share your order number?"}
        prompt = sum(len(str(m.get("content") or "")) for m in msgs) // 4 + 60
        completion = len(json.dumps(message)) // 4
        return httpx.Response(200, json={
            "id": "chatcmpl-demo", "object": "chat.completion", "model": body["model"],
            "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls" if calls else "stop"}],
            "usage": {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion},
        })

    return httpx.MockTransport(handler)


def run_agent(question: str, client: httpx.Client, model: str = "demo-mini", max_turns: int = 5) -> str:
    """A plain tool-calling loop over the Chat Completions API."""
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "You are a helpful support agent for an online store."},
        {"role": "user", "content": question},
    ]
    for _ in range(max_turns):
        r = client.post("https://llm.example/v1/chat/completions", json={"model": model, "messages": messages, "tools": TOOL_SCHEMAS})
        r.raise_for_status()
        msg = r.json()["choices"][0]["message"]
        messages.append(msg)
        if not msg.get("tool_calls"):
            return msg["content"]
        for call in msg["tool_calls"]:
            fn = call["function"]
            try:
                result = TOOLS[fn["name"]](**json.loads(fn["arguments"]))
            except Exception as e:  # noqa: BLE001 - surface tool errors to the model
                result = {"error": str(e)}
            messages.append({"role": "tool", "tool_call_id": call["id"], "name": fn["name"], "content": json.dumps(result)})
    return "I couldn't finish that request."
