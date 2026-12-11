<div align="center">

<img src="docs/assets/logo.svg" width="96" alt="Echotrace logo" />

# Echotrace

### Record, replay and regression-test AI agents.

Capture every LLM call and tool call your agent makes. **Replay runs offline** for free and deterministically, **assert on behaviour** in pytest, and **diff** two runs to see exactly what a prompt change or model upgrade broke.

[![CI](https://github.com/Crynge/echotrace/actions/workflows/ci.yml/badge.svg)](https://github.com/Crynge/echotrace/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![pytest plugin](https://img.shields.io/badge/pytest-plugin-0A9EDC?logo=pytest&logoColor=white)](docs/ci.md)
[![Providers](https://img.shields.io/badge/OpenAI%20·%20Anthropic%20·%20Gemini%20·%20Ollama-supported-7c5cff)](docs/replay.md)
[![License: MIT](https://img.shields.io/badge/license-MIT-22c55e)](LICENSE)
[![PRs welcome](https://img.shields.io/badge/PRs-welcome-22d3ee)](CONTRIBUTING.md)

[Quick start](#-quick-start) · [pytest](#-agent-tests-with-cassettes) · [Diff](#-diff-two-runs) · [How replay works](docs/replay.md) · [CI guide](docs/ci.md)

<img src="docs/assets/hero.svg" alt="Echotrace timeline of an agent run and a diff showing a behaviour change" width="100%" />

</div>

---

## Why

Agents are hard to test. Every run costs money, answers change between runs, and a "small" prompt tweak or model upgrade can quietly stop the agent from calling the tool it needs. Most teams find out in production.

Echotrace treats an agent run like a recording:

- **Record** the run once against the real model.
- **Replay** it as often as you like: same model answers, same tool results, no network, no API key, no cost.
- **Test behaviour** (which tools, in what order, what never ran, how many calls and tokens) instead of brittle exact strings.
- **Diff** a new run against the old one when you change a prompt or a model.

It works with plain code. No framework, no hosted service, traces are JSON files you can commit.

### Who it's for

- Developers who want AI agent tests in pytest that run offline, deterministically, and without API keys in CI.
- Teams upgrading a model or changing a prompt who need a run diff, not a vibe check.
- Anyone debugging an agent run after the fact and wishing they could replay exactly what the model saw.

## ✨ Features

| | |
| --- | --- |
| 🎙️ **Zero-config capture** | Patches httpx and httpx2, so the official OpenAI and Anthropic SDKs (and anything else built on them) are recorded with no code changes. Sync, async and streaming. |
| ⏪ **Deterministic replay** | LLM responses and `@tool` results come from the recording. Side effects never run twice. Unrecorded calls raise `ReplayMiss`. |
| 🧪 **pytest cassettes** | `echotrace_run` fixture records on first run, replays after. `--echotrace-record` refreshes. |
| ✅ **Behaviour assertions** | `expect(trace).called("get_order").before("issue_refund").not_called("delete_*").max_llm_calls(5)` |
| 🔀 **Run diffs** | Tool sequence changes, argument changes, output similarity, token, cost and latency drift. `--fail-on behaviour` for CI. |
| 📋 **Rules in TOML** | `echotrace check` applies rules to any folder of traces: staging runs, production samples, nightly evals. |
| 🔍 **Timeline viewer** | `echotrace view` writes one self-contained HTML file with a waterfall of every span. |
| 🔒 **Safe to commit** | Auth headers are never stored; keys, tokens, JWTs and private keys are redacted everywhere. |
| 💸 **Cost tracking** | Token counts for every provider, costs from prices you register (no stale price table baked in). |

## 🚀 Quick start

```bash
pip install "echotrace @ git+https://github.com/Crynge/echotrace"
echotrace demo            # records, replays and diffs a demo agent; no API key needed
```

Record your own agent:

```python
import echotrace
from openai import OpenAI

@echotrace.tool
def get_weather(city: str) -> dict:
    return weather_api.lookup(city)        # skipped during replay

with echotrace.record("weather-agent", input=question) as run:
    run.output = agent(question)          # OpenAI() calls are captured automatically
# → .echotrace/weather-agent-<id>.json
```

Replay it, offline:

```python
with echotrace.replay(".echotrace/weather-agent-1a2b3c.json") as run:
    run.output = agent(question)          # same answers, zero network, zero cost
```

Look at it:

```bash
echotrace ls
echotrace show weather-agent -v
echotrace view weather-agent --open
```

```text
weather-agent · 1a2b3c4d · 1840 ms · 2 LLM calls · 1 tool calls · 913 tokens · cost $0.0007
▶ weather-agent (1840 ms)
  ✦ gpt-4.1-mini (912 ms)  [212→31 tok]
  ⚙ get_weather (88 ms)
  ✦ gpt-4.1-mini (790 ms)  [286→44 tok]
```

## 🧪 Agent tests with cassettes

```python
def test_refund_checks_the_order_first(echotrace_run):
    with echotrace_run("refund", input=Q) as run:
        run.output = support_agent(Q)

    (echotrace.expect(run.trace)
        .called("get_order", with_args={"order_id": "A1001"})
        .before("issue_refund")
        .not_called("delete_*")
        .max_llm_calls(5)
        .output_contains("refund"))
```

```bash
pytest --echotrace-record   # first time, or after a prompt/model change: talks to the real model
pytest                      # every other time: replays tests/traces/, no keys, no cost
```

All assertions: `called`, `not_called`, `before`, `tool_sequence`, `output_contains`, `output_not_contains`, `output_matches`, `max_llm_calls`, `max_tool_calls`, `max_tokens`, `max_cost`, `max_duration_ms`, `no_errors`, `used_model`.

## 🔀 Diff two runs

```text
$ echotrace diff before.json after.json --fail-on behaviour
Comparing support-agent 04425cfe → 3a9e0094
Behaviour: CHANGED
Tool calls:
  - search_docs
Output: changed (similarity 30%)
Metrics:
  llm_calls               3 → 2          (-33%)
  input_tokens          338 → 195        (-42%)
```

The model stopped checking the refund policy. That's the kind of regression Echotrace is built to catch before your users do.

## 📋 Rules for CI

```toml
# echotrace.toml
[[check]]
name = "support agent looks up the order before answering"
trace = "support-agent*"
sequence = ["get_order", "search_docs"]
not_called = ["issue_refund", "delete_*"]
max_llm_calls = 6
no_errors = true
```

```bash
echotrace check --config echotrace.toml --dir tests/traces
```

A ready-made workflow is in [examples/agent-regression.yml](examples/agent-regression.yml).

## Supported providers

| Provider | Plain | Streaming | Tokens | Tool calls |
| --- | :-: | :-: | :-: | :-: |
| OpenAI Chat Completions | ✅ | ✅ | ✅ | ✅ |
| OpenAI Responses | ✅ | ✅ | ✅ | ✅ |
| Anthropic Messages | ✅ | ✅ | ✅ | ✅ |
| Google Gemini | ✅ | ✅ | ✅ | ✅ |
| Ollama | ✅ | ✅ | ✅ | ✅ |
| OpenAI-compatible (vLLM, LM Studio, OpenRouter, Groq, Together…) | ✅ | ✅ | ✅ | ✅ |
| Anything else | `echotrace.log_llm(...)` or `http="all"` | | | |

## How it compares

| | Echotrace | Hosted tracing platforms | HTTP cassette libraries | Eval frameworks |
| --- | :-: | :-: | :-: | :-: |
| Offline, deterministic replay of agent runs | ✅ | ❌ | ✅ | ❌ |
| Understands LLM calls, tokens and tool calls | ✅ | ✅ | ❌ | ✅ |
| Replays tool results without side effects | ✅ | ❌ | ❌ | ❌ |
| Behaviour assertions and run diffs | ✅ | some | ❌ | some |
| Local files you can commit, no account | ✅ | ❌ | ✅ | some |
| Works with plain code, no framework | ✅ | ✅ | ✅ | some |

## ❓ FAQ

### How do I test an AI agent without calling the model every time?

Record once against the real model with `echotrace.record(...)` or the `echotrace_run` pytest fixture, commit the JSON trace, and replay it after that. Replay uses the recorded LLM responses and `@tool` results: no network, no API key, no cost, and side effects never run twice.

### Is this just VCR cassettes for HTTP?

No. HTTP cassette libraries replay bytes. Echotrace understands LLM calls, tokens and tool calls, replays tool results safely, and gives you behaviour assertions (`called`, `before`, `not_called`, `max_llm_calls`) plus run diffs.

### How do I catch agent regressions after a prompt or model change?

Re-record, then `echotrace diff before.json after.json --fail-on behaviour`. The diff shows tool sequence and argument changes, output similarity, and token, cost and latency drift, and can fail CI.

### Which providers are supported?

OpenAI (Chat Completions and Responses), Anthropic, Google Gemini, Ollama and OpenAI-compatible endpoints, including streaming — see the table above. Anything else can be captured with `echotrace.log_llm(...)`.

### Are traces safe to commit?

Auth headers are never stored, and keys, tokens, JWTs and private keys are redacted. Still, read a trace before committing it if your agent handles customer data.

## 🧑‍💻 Development

```bash
git clone https://github.com/Crynge/echotrace && cd echotrace
pip install -e ".[dev]"
pytest          # 26 tests, including the real OpenAI and Anthropic SDKs and a pytester run of the plugin
ruff check .
```

## Roadmap

- OpenTelemetry (OTLP) export and import
- LangGraph, LlamaIndex and CrewAI helpers
- Semantic output comparison with an embedding or judge model
- `echotrace serve`: a local UI to browse and compare runs
- TypeScript SDK

## License

[MIT](LICENSE)

## Related projects

- [toolgate](https://github.com/Crynge/toolgate) — a security gateway for MCP and AI agent tool calls, for the calls your agent makes in production.
- [testsieve](https://github.com/Crynge/testsieve) — run only the pytest tests a change can affect, and find the flaky ones.

If Echotrace catches a regression before your users do, a star or fork helps other agent builders find it.
