# Architecture

```mermaid
flowchart LR
  subgraph Your agent
    A[agent code] --> T["@echotrace.tool"]
    A --> S["@echotrace.step"]
    A --> H[httpx / OpenAI / Anthropic SDK]
  end
  H --> P{patched transport}
  P -- record --> N[(LLM API)]
  P -- replay --> R[(trace.json)]
  T -- replay --> R
  P --> REC[Recorder]
  T --> REC
  S --> REC
  REC --> F[(trace.json)]
  F --> CLI[echotrace ls · show · view · diff · check]
  F --> PY[pytest cassettes + expect]
```

| Module | Role |
| --- | --- |
| `model.py` | `Trace` and `Span` dataclasses, totals, JSON round trip. |
| `recorder.py` | `record()`, `replay()`, `span()`, `@tool`, `@step`; context variables so spans nest correctly across sync and async code. |
| `http.py` | Transport wrappers and httpx patching; request keys; record and replay of exchanges. |
| `providers.py` | Parses OpenAI, Anthropic, Gemini and Ollama exchanges (plain and streaming) into model, tokens, text and requested tool calls. |
| `redact.py` | Header allow-list and secret patterns. |
| `assertions.py` | `expect(trace)` fluent checks. |
| `diff.py` | Behaviour and metric comparison of two traces. |
| `checks.py` | `echotrace.toml` rules for CI. |
| `viewer.py` | Single-file HTML timeline. |
| `pytest_plugin.py` | `echotrace_run` fixture and `--echotrace-record`. |
