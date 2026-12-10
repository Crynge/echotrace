"""Command line: list, show, view, diff and check recorded agent runs."""

from __future__ import annotations

import argparse
import json
import sys
import time
import webbrowser
from pathlib import Path

from . import __version__
from .checks import load_checks, load_traces, run_checks
from .diff import diff
from .model import Trace
from .viewer import write_html

KIND_ICON = {"run": "▶", "step": "◆", "llm": "✦", "tool": "⚙", "retrieval": "⌕", "http": "↔"}


def _resolve(ref: str, directory: str) -> Path:
    p = Path(ref)
    if p.exists():
        return p
    hits = sorted(Path(directory).rglob(f"*{ref}*.json"), key=lambda x: x.stat().st_mtime)
    if not hits:
        raise SystemExit(f"no trace matches {ref!r} in {directory}")
    return hits[-1]


def _fmt_cost(c: float | None) -> str:
    return "-" if c is None else f"${c:.4f}"


def cmd_ls(a: argparse.Namespace) -> int:
    traces = sorted(load_traces(a.dir), key=lambda t: t.created, reverse=True)
    if not traces:
        print(f"No traces in {a.dir}. Record one with `with echotrace.record(...)` or run `echotrace demo`.")
        return 0
    print(f"{'WHEN':<17} {'NAME':<24} {'ID':<17} {'LLM':>4} {'TOOLS':>5} {'TOKENS':>8} {'COST':>9} {'MS':>8}  STATUS")
    for t in traces[: a.limit]:
        x = t.totals()
        status = "error" if t.error else ("replay" if t.metadata.get("replay_of") else "ok")
        print(f"{time.strftime('%Y-%m-%d %H:%M', time.localtime(t.created)):<17} {t.name[:24]:<24} {t.id:<17} "
              f"{x['llm_calls']:>4} {x['tool_calls']:>5} {x['input_tokens'] + x['output_tokens']:>8} {_fmt_cost(x['cost_usd']):>9} "
              f"{x['duration_ms']:>8.0f}  {status}")
    return 0


def _short(v: object, n: int = 90) -> str:
    s = v if isinstance(v, str) else json.dumps(v, default=str)
    s = s.replace("\n", " ")
    return s if len(s) <= n else s[: n - 1] + "…"


def cmd_show(a: argparse.Namespace) -> int:
    t = Trace.load(_resolve(a.trace, a.dir))
    x = t.totals()
    print(f"{t.name} · {t.id} · {x['duration_ms']:.0f} ms · {x['llm_calls']} LLM calls · {x['tool_calls']} tool calls · "
          f"{x['input_tokens'] + x['output_tokens']} tokens · cost {_fmt_cost(x['cost_usd'])}")

    def walk(pid: str | None, depth: int) -> None:
        for s in t.children(pid):
            extra = ""
            if s.kind == "llm":
                extra = f"  [{s.attributes.get('input_tokens', '?')}→{s.attributes.get('output_tokens', '?')} tok]"
            mark = " ✗ " + s.error if s.error else ""
            replay = " ↺" if s.attributes.get("replayed") else ""
            print(f"{'  ' * depth}{KIND_ICON.get(s.kind, '·')} {s.name} ({s.duration_ms:.0f} ms){extra}{replay}{mark}")
            if a.verbose and s.input is not None:
                print(f"{'  ' * depth}    in:  {_short(s.input)}")
            if a.verbose and s.output is not None:
                print(f"{'  ' * depth}    out: {_short(s.output)}")
            walk(s.id, depth + 1)

    walk(None, 0)
    if t.output is not None:
        print(f"\nOutput: {_short(t.output, 400)}")
    return 1 if t.error else 0


def cmd_view(a: argparse.Namespace) -> int:
    t = Trace.load(_resolve(a.trace, a.dir))
    out = Path(a.output or f"{t.name}-{t.id}.html")
    write_html(t, out)
    print(f"Wrote {out}")
    if a.open:
        webbrowser.open(out.resolve().as_uri())
    return 0


def cmd_diff(a: argparse.Namespace) -> int:
    d = diff(Trace.load(_resolve(a.a, a.dir)), Trace.load(_resolve(a.b, a.dir)))
    print(json.dumps(d.to_dict(), indent=2, default=str) if a.json else d.to_text())
    failed = d.behaviour_changed if a.fail_on in ("behaviour", "any") else False
    if a.max_token_increase is not None:
        drift = d.metric_drift("input_tokens")
        if drift is not None and drift * 100 > a.max_token_increase:
            print(f"Input tokens grew {drift:.0%}, more than the allowed {a.max_token_increase}%")
            failed = True
    return 1 if failed else 0


def cmd_check(a: argparse.Namespace) -> int:
    checks = load_checks(a.config)
    results = run_checks(checks, load_traces(a.dir))
    failed = [r for r in results if not r.passed]
    for r in results:
        print(f"{'✓' if r.passed else '✗'} {r.check}  [{r.trace}]")
        if r.message:
            print("    " + r.message.replace("\n", "\n    "))
    print(f"\n{len(results) - len(failed)} passed, {len(failed)} failed")
    return 1 if failed else 0


def cmd_demo(a: argparse.Namespace) -> int:
    import httpx

    from . import record, replay, transport
    from .demo import fake_llm, run_agent

    q = "Hi, I'd like a refund for order A1001, is that possible?"
    out_dir = Path(a.dir)
    with record("support-agent", input=q, dir=out_dir) as run:
        with httpx.Client(transport=transport(fake_llm("v1"))) as client:
            run.output = run_agent(q, client)
    first = run.trace
    print(f"1. Recorded a run: {first.metadata['path']}")

    def offline(_req: httpx.Request) -> httpx.Response:
        raise RuntimeError("network used during replay")

    with replay(first.metadata["path"], dir=out_dir / "replays") as rerun:
        with httpx.Client(transport=transport(httpx.MockTransport(offline))) as client:
            rerun.output = run_agent(q, client)
    print(f"2. Replayed it offline: same answer = {rerun.output == first.output}")

    with record("support-agent", input=q, dir=out_dir) as changed:
        with httpx.Client(transport=transport(fake_llm("v2"))) as client:
            changed.output = run_agent(q, client)
    print("3. Recorded again after a 'model update':\n")
    print(diff(first, changed.trace).to_text())
    html = write_html(first, out_dir / "support-agent.html")
    print(f"\nTimeline: {html}\nTry: echotrace ls --dir {out_dir}  ·  echotrace show {first.id} --dir {out_dir} -v")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="echotrace", description="Record, replay and regression-test AI agents.")
    p.add_argument("--version", action="version", version=f"echotrace {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name: str, help: str):  # noqa: A002
        sp = sub.add_parser(name, help=help)
        sp.add_argument("--dir", default=".echotrace", help="trace directory (default: .echotrace)")
        return sp

    s = add("ls", "list recorded runs")
    s.add_argument("--limit", type=int, default=30)
    s.set_defaults(fn=cmd_ls)
    s = add("show", "print a run as a tree")
    s.add_argument("trace", help="path, id or name of a trace")
    s.add_argument("-v", "--verbose", action="store_true", help="show inputs and outputs")
    s.set_defaults(fn=cmd_show)
    s = add("view", "write an HTML timeline of a run")
    s.add_argument("trace")
    s.add_argument("-o", "--output")
    s.add_argument("--open", action="store_true")
    s.set_defaults(fn=cmd_view)
    s = add("diff", "compare two runs")
    s.add_argument("a")
    s.add_argument("b")
    s.add_argument("--json", action="store_true")
    s.add_argument("--fail-on", choices=["behaviour", "any", "never"], default="never")
    s.add_argument("--max-token-increase", type=float, help="fail if input tokens grow more than this percent")
    s.set_defaults(fn=cmd_diff)
    s = add("check", "run behaviour checks from echotrace.toml over recorded runs")
    s.add_argument("--config", default="echotrace.toml")
    s.set_defaults(fn=cmd_check)
    s = add("demo", "record, replay and diff a demo agent (no API key needed)")
    s.set_defaults(fn=cmd_demo)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.fn(args)
    except (FileNotFoundError, ValueError) as e:
        print(f"echotrace: {e}", file=sys.stderr)
        return 2
