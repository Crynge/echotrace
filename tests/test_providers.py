import json

from echotrace.providers import detect, parse


def test_detects_flavours():
    assert detect("https://api.openai.com/v1/chat/completions", {}) == "openai_chat"
    assert detect("https://api.openai.com/v1/responses", {"model": "x", "input": "hi"}) == "openai_responses"
    assert detect("https://api.anthropic.com/v1/messages", {}) == "anthropic"
    assert detect("https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent", {}) == "gemini"
    assert detect("http://localhost:11434/api/chat", {}) == "ollama"
    assert detect("https://example.com/search", {}) is None


def test_openai_chat_with_tools():
    resp = {"model": "gpt-4.1-mini", "choices": [{"message": {"content": None, "tool_calls": [
        {"function": {"name": "search", "arguments": "{\"q\":\"x\"}"}}]}, "finish_reason": "tool_calls"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5}}
    p = parse("openai_chat", "https://api.openai.com/v1/chat/completions", {"model": "gpt-4.1-mini"}, json.dumps(resp))
    assert p["provider"] == "openai" and p["input_tokens"] == 10 and p["output_tokens"] == 5
    assert p["tool_calls_requested"] == [{"name": "search", "arguments": "{\"q\":\"x\"}"}]


def test_openai_chat_streaming():
    events = [
        {"model": "gpt-x", "choices": [{"delta": {"content": "Hel"}}]},
        {"choices": [{"delta": {"content": "lo"}}]},
        {"choices": [], "usage": {"prompt_tokens": 4, "completion_tokens": 2}},
    ]
    sse = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"
    p = parse("openai_chat", "https://api.openai.com/v1/chat/completions", {"model": "gpt-x"}, sse)
    assert p["output_text"] == "Hello" and p["output_tokens"] == 2


def test_openai_responses():
    resp = {"model": "gpt-5", "output": [{"type": "function_call", "name": "lookup", "arguments": "{}"},
                                          {"type": "message", "content": [{"type": "output_text", "text": "done"}]}],
            "usage": {"input_tokens": 20, "output_tokens": 3}}
    p = parse("openai_responses", "https://api.openai.com/v1/responses", {}, json.dumps(resp))
    assert p["output_text"] == "done" and p["tool_calls_requested"][0]["name"] == "lookup" and p["input_tokens"] == 20


def test_anthropic_plain_and_streaming():
    resp = {"model": "claude-x", "content": [{"type": "text", "text": "hi"}, {"type": "tool_use", "name": "get", "input": {"a": 1}}],
            "usage": {"input_tokens": 7, "output_tokens": 9}, "stop_reason": "tool_use"}
    p = parse("anthropic", "https://api.anthropic.com/v1/messages", {}, json.dumps(resp))
    assert p["output_text"] == "hi" and p["tool_calls_requested"] == [{"name": "get", "arguments": {"a": 1}}]
    assert p["finish_reason"] == "tool_use"
    events = [
        {"type": "message_start", "message": {"model": "claude-x", "usage": {"input_tokens": 11, "output_tokens": 1}}},
        {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Hey"}},
        {"type": "content_block_start", "content_block": {"type": "tool_use", "name": "f"}},
        {"type": "content_block_delta", "delta": {"type": "input_json_delta", "partial_json": "{\"x\":"}},
        {"type": "content_block_delta", "delta": {"type": "input_json_delta", "partial_json": "1}"}},
        {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 15}},
    ]
    sse = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)
    p = parse("anthropic", "https://api.anthropic.com/v1/messages", {}, sse)
    assert p["output_text"] == "Hey" and p["input_tokens"] == 11 and p["output_tokens"] == 15
    assert p["tool_calls_requested"] == [{"name": "f", "arguments": "{\"x\":1}"}]


def test_gemini_and_ollama():
    resp = {"candidates": [{"content": {"parts": [{"text": "a"}, {"functionCall": {"name": "g", "args": {"k": 1}}}]}}],
            "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 6}}
    p = parse("gemini", "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent", {}, json.dumps(resp))
    assert p["model"] == "gemini-2.5-flash" and p["output_tokens"] == 6 and p["tool_calls_requested"][0]["name"] == "g"
    stream = "\n".join(json.dumps(x) for x in [{"model": "llama3.1", "message": {"content": "he"}, "done": False},
                                               {"model": "llama3.1", "message": {"content": "y"}, "done": True, "prompt_eval_count": 3, "eval_count": 2}])
    p = parse("ollama", "http://localhost:11434/api/chat", {"model": "llama3.1"}, stream)
    assert p["output_text"] == "hey" and p["provider"] == "local" and p["input_tokens"] == 3
