# Agent regression tests in CI

The pattern is the same one VCR made popular for HTTP tests:

1. **Record once** against the real model: `pytest --echotrace-record`. Cassettes land in `tests/traces/<test>/<name>.json`. Commit them.
2. **Replay in CI.** Plain `pytest` replays every cassette: no API keys, no cost, and the same answers every time, so the test checks *your code*, not the model's mood.
3. **Assert on behaviour**, not exact strings: which tools ran, in what order, what never ran, how many model calls, how many tokens.
4. **Re-record on purpose** when you change a prompt or upgrade a model, then review the diff:

```bash
cp -r tests/traces /tmp/before
pytest --echotrace-record
echotrace diff /tmp/before/test_refund/refund.json tests/traces/test_refund/refund.json
```

`echotrace diff --fail-on behaviour` exits 1 when the tool sequence, output or errors changed, and `--max-token-increase 20` fails when prompts grow by more than 20%.

## Rules without writing tests

`echotrace check` applies rules from `echotrace.toml` to every matching trace in a directory. Useful for traces recorded in staging or from production samples:

```toml
[[check]]
name = "never issues a refund without looking up the order"
trace = "support-agent*"
sequence = ["get_order", "issue_refund"]

[[check]]
name = "stays inside budget"
trace = "*"
max_llm_calls = 8
max_cost = 0.05
```

See [examples/agent-regression.yml](../examples/agent-regression.yml) for a full GitHub Actions workflow.
