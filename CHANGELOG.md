# Changelog

## 0.1.0 (2026-12-10)

First release.

- `record()` and `replay()` for agent runs, with `@tool`, `@step` and `span()`.
- Automatic capture of OpenAI, Anthropic, Gemini, Ollama and OpenAI-compatible calls through httpx, sync and async, plain and streaming.
- Offline replay of LLM responses and tool results, with strict misses and argument-aware tool matching.
- Secret redaction for everything written to disk.
- `expect(trace)` assertions, `echotrace diff`, `echotrace check` with TOML rules.
- pytest plugin with cassettes and `--echotrace-record`.
- Single-file HTML timeline viewer.
