"""`careloop` command line: serve | worker | chat | evaluate | mcp | migrate | seed."""
from __future__ import annotations

import argparse
import asyncio
import importlib
import signal
import sys

from careloop.config import get_settings
from careloop.observability import setup_logging


def _serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run("careloop.api:app_factory", factory=True, host=args.host, port=args.port, reload=args.reload,
                log_config=None, proxy_headers=True)
    return 0


async def _worker_main(once: bool) -> int:
    from careloop.interfaces import call_tool
    from careloop.runtime import build_runtime

    settings = get_settings()
    rt = await build_runtime(settings)
    patients: list[str] = []
    if rt.tools is not None:
        patients = [p["patient_id"] if "patient_id" in p else p.get("id") for p in await call_tool(rt.tools.list_patients)]
        patients = [p for p in patients if p]
    report = rt.scheduler.sync(patients)
    print(f"careloop worker: {len(report.added)} job(s) added, {len(report.unchanged)} unchanged, "
          f"{len(report.removed)} removed; timezone {settings.timezone}", flush=True)
    if once:
        for job in rt.scheduler.jobs():
            print(f"  {job['id']:<60} next={job['next_run_time']}")
        await rt.aclose()
        return 0

    async def resync() -> None:  # pick up adoptions made through the API
        rt.scheduler.sync(patients)

    rt.scheduler.scheduler.add_job(resync, "interval", minutes=5, id="scheduler:resync", replace_existing=True)
    rt.scheduler.start()
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop.set)
        except NotImplementedError:  # pragma: no cover - Windows
            pass
    await stop.wait()
    await rt.aclose()
    return 0


async def _chat_main(patient_id: str, role: str) -> int:
    from careloop.approvals import Decision
    from careloop.runtime import build_runtime

    rt = await build_runtime(get_settings())
    print(f"CareLoop chat ({role}) for patient {patient_id}. Commands: /pending  /approve <id>  /edit <id> <text>  "
          "/reject <id>  /quit\nDecision support only; not a medical device.\n")
    try:
        while True:
            try:
                line = await asyncio.to_thread(input, "> ")
            except EOFError:
                break
            line = line.strip()
            if not line:
                continue
            if line in {"/quit", "/exit"}:
                break
            if line == "/pending":
                for a in rt.approvals.pending(patient_id):
                    print(f"  {a.id}  [{a.kind}] by {a.agent}\n    {a.draft[:300]}")
                continue
            if line.startswith(("/approve ", "/reject ", "/edit ")):
                cmd, _, rest = line.partition(" ")
                approval_id, _, text = rest.partition(" ")
                action = {"/approve": "approve", "/reject": "reject", "/edit": "edit"}[cmd]
                outcome = await rt.approvals.decide(approval_id, Decision(action=action, text=text or None), actor="clinician:cli")
                print(f"  {outcome.approval.status}. " + ((outcome.result or {}).get("response") or ""))
                continue
            async for ev in rt.supervisor.stream(patient_id, line, role=role, channel="cli"):
                kind, data = ev["event"], ev["data"]
                if kind == "token":
                    print(data["text"], end="", flush=True)
                elif kind == "escalation":
                    print(f"\n!! ESCALATION ({data['level']}, {data['category']})")
                elif kind == "approval":
                    print(f"\n[awaiting clinician approval {data['approval_id']}]")
                elif kind == "finding":
                    f = data["finding"]
                    print(f"\n  [{f['severity']}] {f['title']}")
                elif kind == "done":
                    print(f"\n  ({data['status']}, {data['total_ms']:.0f} ms, agents: {', '.join(data['agents']) or '-'})\n")
    finally:
        await rt.aclose()
    return 0


def _evaluate(args: argparse.Namespace) -> int:
    try:
        module = importlib.import_module("careloop.evaluate")
    except ModuleNotFoundError:
        print("careloop.evaluate is not available yet (eval suites land in phase 2).", file=sys.stderr)
        return 2
    return int(module.main(args.rest) or 0)


def _mcp(args: argparse.Namespace) -> int:
    try:
        module = importlib.import_module("careloop.mcp_server")
    except ModuleNotFoundError:
        print("careloop.mcp_server is not installed.", file=sys.stderr)
        return 2
    module.main(args.rest)
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="careloop", description="Persistent, clinician-in-the-loop healthcare agents.")
    sub = ap.add_subparsers(dest="command", required=True)
    s = sub.add_parser("serve", help="run the FastAPI server")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--reload", action="store_true")
    w = sub.add_parser("worker", help="run heartbeats, nightly consolidation and adopted playbooks")
    w.add_argument("--once", action="store_true", help="sync schedules, print them and exit")
    c = sub.add_parser("chat", help="interactive chat against the local runtime")
    c.add_argument("--patient", required=True)
    c.add_argument("--role", choices=["patient", "clinician"], default="patient")
    e = sub.add_parser("evaluate", help="run evaluation suites")
    e.add_argument("rest", nargs=argparse.REMAINDER)
    m = sub.add_parser("mcp", help="run the clinical MCP server (passthrough to careloop.mcp_server)")
    m.add_argument("rest", nargs=argparse.REMAINDER)
    from careloop.cli_ops import add_parsers

    add_parsers(sub)  # migrate | seed
    return ap


def parse_cli(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse arguments; `mcp` and `evaluate` pass unknown options through to the wrapped command."""
    parser = build_parser()
    args, extra = parser.parse_known_args(argv)
    if args.command in {"mcp", "evaluate"}:
        args.rest = [*extra, *args.rest]
    elif extra:
        parser.error(f"unrecognized arguments: {' '.join(extra)}")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_cli(argv)
    settings = get_settings()
    if args.command != "mcp":  # the stdio MCP server owns stdout/stderr conventions
        setup_logging(settings.log_level)
    if args.command == "serve":
        return _serve(args)
    if args.command == "worker":
        return asyncio.run(_worker_main(args.once))
    if args.command == "chat":
        return asyncio.run(_chat_main(args.patient, args.role))
    if args.command == "evaluate":
        return _evaluate(args)
    if args.command in {"migrate", "seed"}:
        from careloop.cli_ops import run

        return run(args)
    return _mcp(args)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
