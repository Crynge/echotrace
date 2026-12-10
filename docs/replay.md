# How record and replay work

## What gets recorded

| Span kind | Created by | Contains |
| --- | --- | --- |
| `run` | `echotrace.record()` / `replay()` | The run's input, output and error. |
| `llm` | HTTP capture of an LLM API, or `echotrace.log_llm()` | Model, provider, token counts, cost (if you set prices), tool calls the model asked for, the text it returned, and the full HTTP exchange used for replay. |
| `tool` | `@echotrace.tool` | Arguments, return value or error. |
| `step` | `@echotrace.step` | A unit of agent logic. Child spans nest under it. |
| `retrieval` / custom | `with echotrace.span(...)` | Anything you want on the timeline. |
| `http` | HTTP capture with `http="all"` | Non-LLM HTTP calls. |

HTTP capture recognises OpenAI Chat Completions and Responses, Anthropic Messages, Gemini `generateContent`, Ollama, and any OpenAI-compatible server (vLLM, LM Studio, OpenRouter, Groq, Together...). Streaming responses (SSE and NDJSON) are recorded whole and replayed byte for byte.

## How capture hooks in

`record()` and `replay()` call `echotrace.instrument()`, which patches the default `HTTPTransport` and `AsyncHTTPTransport` of httpx and, when installed, httpx2. The official OpenAI and Anthropic Python SDKs use one of those, so there's nothing to change in your code. Outside an active run the patch passes straight through.

If your client uses a custom transport, wrap it: `httpx.Client(transport=echotrace.transport(inner))`, or `echotrace.async_transport(inner)` for async.

## How replay matches calls

Each recorded exchange stores a key: method, URL without query string, and a hash of the canonical JSON body with volatile fields (`user`, `metadata`, `stream_options`, `service_tier`, `store`) removed.

On replay, a request is answered by:

1. the next unused recording with the **same key** (`replay_match: exact`), or
2. the next unused recording to the **same method and URL** (`replay_match: sequence`), which covers prompts that contain timestamps or ids.

If neither exists, strict mode raises `ReplayMiss`. With `strict=False` the call goes to the network and is recorded.

Tools decorated with `@echotrace.tool` are served from the recording in order, preferring a call with identical arguments. The real function doesn't run, so replay never sends an email or charges a card twice. Use `replay_tools=False` to run your real tools while still replaying the model.

## Secrets

Trace files are meant to be committed, so Echotrace never writes request headers other than a short allow-list (`content-type`, `accept`, API version headers, `user-agent`). Bodies, URLs and outputs are scanned and API keys, tokens, JWTs and private keys are replaced with `[REDACTED]`. Query parameters named `key`, `api_key`, `token`, `access_token` or `sig` are redacted too.

## Costs

Echotrace ships no price table, because prices change. Register yours once:

```python
echotrace.set_prices({"gpt-4.1-mini": (0.40, 1.60), "claude-sonnet-4-5": (3.00, 15.00)})
```

or point `ECHOTRACE_PRICES` at a TOML file with a `[prices]` table. Keys match a model id exactly or as its prefix.
