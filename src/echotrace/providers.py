"""Turns raw HTTP exchanges with LLM APIs into readable `llm` span attributes.

Supports OpenAI (Chat Completions and Responses), Anthropic Messages, Gemini generateContent and any
OpenAI-compatible server (Ollama, vLLM, LM Studio, OpenRouter, Groq, Together...).
"""

from __future__ import annotations

import json
from typing import Any
from urllib.parse import urlparse

from .pricing import estimate_cost


def detect(url: str, body: Any) -> str | None:
    """Return the API flavour for an HTTP request, or None if it isn't an LLM call."""
    path = urlparse(url).path
    host = urlparse(url).hostname or ""
    if path.endswith("/chat/completions"):
        return "openai_chat"
    if path.endswith("/responses") and isinstance(body, dict) and ("input" in body or "model" in body):
        return "openai_responses"
    if path.endswith("/messages") and ("anthropic" in host or (isinstance(body, dict) and "max_tokens" in body and "messages" in body)):
        return "anthropic"
    if ":generateContent" in path or ":streamGenerateContent" in path:
        return "gemini"
    if path.endswith("/api/chat") or path.endswith("/api/generate"):
        return "ollama"
    return None


def _provider_name(flavour: str, url: str) -> str:
    host = urlparse(url).hostname or ""
    for name in ("openai", "anthropic", "googleapis", "openrouter", "groq", "together", "mistral", "deepseek"):
        if name in host:
            return "google" if name == "googleapis" else name
    if host in ("localhost", "127.0.0.1"):
        return "local"
    return {"openai_chat": "openai-compatible", "openai_responses": "openai", "anthropic": "anthropic", "gemini": "google", "ollama": "ollama"}[flavour]


def _sse_json(text: str) -> list[dict[str, Any]]:
    events = []
    for line in text.splitlines():
        if line.startswith("data:"):
            data = line[5:].strip()
            if data and data != "[DONE]":
                try:
                    events.append(json.loads(data))
                except json.JSONDecodeError:
                    pass
    return events


def parse(flavour: str, url: str, req: Any, resp_text: str) -> dict[str, Any]:
    """Extract model, token usage, tool calls requested and output text from an exchange."""
    req = req if isinstance(req, dict) else {}
    try:
        resp = json.loads(resp_text)
        events: list[dict[str, Any]] = []
    except (json.JSONDecodeError, TypeError):
        resp = {}
        events = _sse_json(resp_text or "")

    out: dict[str, Any] = {"provider": _provider_name(flavour, url), "api": flavour, "model": req.get("model")}
    text_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    usage: dict[str, Any] = {}

    if flavour in ("openai_chat",):
        if events:
            for ev in events:
                for ch in ev.get("choices", []):
                    delta = ch.get("delta", {})
                    if delta.get("content"):
                        text_parts.append(delta["content"])
                    for tc in delta.get("tool_calls") or []:
                        fn = tc.get("function", {})
                        if fn.get("name"):
                            tool_calls.append({"name": fn["name"], "arguments": fn.get("arguments", "")})
                        elif tool_calls and fn.get("arguments"):
                            tool_calls[-1]["arguments"] += fn["arguments"]
                usage = ev.get("usage") or usage
                out["model"] = ev.get("model") or out["model"]
        else:
            msg = (resp.get("choices") or [{}])[0].get("message", {})
            if msg.get("content"):
                text_parts.append(msg["content"])
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function", {})
                tool_calls.append({"name": fn.get("name"), "arguments": fn.get("arguments")})
            usage = resp.get("usage") or {}
            out["model"] = resp.get("model") or out["model"]
        out["input_tokens"] = usage.get("prompt_tokens")
        out["output_tokens"] = usage.get("completion_tokens")
        out["finish_reason"] = ((resp.get("choices") or [{}])[0]).get("finish_reason") if resp else None

    elif flavour == "openai_responses":
        src = resp
        if events:
            done = next((e.get("response") for e in events if e.get("type") == "response.completed"), None)
            src = done or {}
        for item in src.get("output", []):
            if item.get("type") == "message":
                for c in item.get("content", []):
                    if c.get("type") == "output_text":
                        text_parts.append(c.get("text", ""))
            elif item.get("type") == "function_call":
                tool_calls.append({"name": item.get("name"), "arguments": item.get("arguments")})
        usage = src.get("usage") or {}
        out["model"] = src.get("model") or out["model"]
        out["input_tokens"] = usage.get("input_tokens")
        out["output_tokens"] = usage.get("output_tokens")

    elif flavour == "anthropic":
        if events:
            for ev in events:
                t = ev.get("type")
                if t == "message_start":
                    usage = dict(ev.get("message", {}).get("usage", {}))
                    out["model"] = ev.get("message", {}).get("model") or out["model"]
                elif t == "content_block_start" and ev.get("content_block", {}).get("type") == "tool_use":
                    tool_calls.append({"name": ev["content_block"].get("name"), "arguments": ""})
                elif t == "content_block_delta":
                    d = ev.get("delta", {})
                    if d.get("type") == "text_delta":
                        text_parts.append(d.get("text", ""))
                    elif d.get("type") == "input_json_delta" and tool_calls:
                        tool_calls[-1]["arguments"] += d.get("partial_json", "")
                elif t == "message_delta":
                    usage["output_tokens"] = ev.get("usage", {}).get("output_tokens", usage.get("output_tokens"))
                    out["finish_reason"] = ev.get("delta", {}).get("stop_reason")
        else:
            for block in resp.get("content", []):
                if block.get("type") == "text":
                    text_parts.append(block.get("text", ""))
                elif block.get("type") == "tool_use":
                    tool_calls.append({"name": block.get("name"), "arguments": block.get("input")})
            usage = resp.get("usage") or {}
            out["model"] = resp.get("model") or out["model"]
            out["finish_reason"] = resp.get("stop_reason")
        out["input_tokens"] = usage.get("input_tokens")
        out["output_tokens"] = usage.get("output_tokens")

    elif flavour == "gemini":
        chunks = events or [resp]
        for ch in chunks:
            for cand in ch.get("candidates", [])[:1]:
                for part in cand.get("content", {}).get("parts", []):
                    if "text" in part:
                        text_parts.append(part["text"])
                    if "functionCall" in part:
                        tool_calls.append({"name": part["functionCall"].get("name"), "arguments": part["functionCall"].get("args")})
            usage = ch.get("usageMetadata") or usage
        path = urlparse(url).path
        out["model"] = out["model"] or path.split("/models/")[-1].split(":")[0] if "/models/" in path else out["model"]
        out["input_tokens"] = usage.get("promptTokenCount")
        out["output_tokens"] = usage.get("candidatesTokenCount")

    elif flavour == "ollama":
        lines = [json.loads(line) for line in (resp_text or "").splitlines() if line.strip().startswith("{")] if not resp else [resp]
        for ch in lines:
            msg = ch.get("message") or {}
            text_parts.append(msg.get("content") or ch.get("response") or "")
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function", {})
                tool_calls.append({"name": fn.get("name"), "arguments": fn.get("arguments")})
            if ch.get("done"):
                out["input_tokens"] = ch.get("prompt_eval_count")
                out["output_tokens"] = ch.get("eval_count")
            out["model"] = ch.get("model") or out["model"]

    out["output_text"] = "".join(text_parts)
    out["tool_calls_requested"] = tool_calls
    out["cost_usd"] = estimate_cost(out.get("model"), out.get("input_tokens"), out.get("output_tokens"))
    return {k: v for k, v in out.items() if v is not None}
