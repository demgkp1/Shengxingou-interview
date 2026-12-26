"""Interactive async CLI entrypoint for mini-agent."""

from __future__ import annotations

import argparse
import asyncio
import sys
from typing import Any

from src import __version__
from src.agent import MiniAgent, build_agent
from src.config import load_config

_HELP = "\nCommands: /session <id> | /sessions | /todos | /trace [on|off] | /reset | /help | /quit | /exit"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="mini-agent", description="Minimal AI Agent interactive CLI.")
    p.add_argument("--session", default="default", help="Initial session ID (default: default).")
    p.add_argument("--mock", action="store_true", help="Run offline mock mode without LLM_API_KEY.")
    p.add_argument("--trace", action="store_true", help="Enable verbose execution trace output.")
    p.add_argument("--data-dir", default=None, help="Override directory for sessions and traces.")
    return p


def _info(session: Any) -> str:
    turns = sum(1 for m in session.messages if isinstance(m, dict) and m.get("role") == "user")
    return f"(turns: {turns}, todos: {len(session.todos)})"


def _handle_command(raw: str, agent: MiniAgent, sid: str, verbose: bool) -> tuple[str, bool, bool]:
    parts = raw.strip().split(maxsplit=1)
    cmd, arg = parts[0].lower(), (parts[1].strip() if len(parts) > 1 else "")
    if cmd in ("/quit", "/exit"):
        return sid, verbose, True
    if cmd == "/help":
        print(_HELP)
    elif cmd == "/trace":
        verbose = {"on": True, "true": True, "1": True, "verbose": True, "off": False, "false": False, "0": False, "summary": False}.get(arg.lower(), not verbose)
        print(f"Verbose trace: {'ON' if verbose else 'OFF'}.")
    elif cmd == "/session":
        sid = arg or sid
        s = agent.session_store.load(sid)
        print(f"{'Switched to' if arg else 'Current'} session '{sid}' {_info(s)}.")
    elif cmd == "/sessions":
        sessions = agent.session_store.list_sessions()
        lines = [f"  {'*' if s == sid else ' '} {s}{' (active)' if s == sid else ''}" for s in sessions]
        if sid not in sessions:
            lines.append(f"  * {sid} (active, unsaved)")
        print(f"Sessions ({len(sessions)} saved):\n" + "\n".join(lines))
    elif cmd == "/todos":
        todos = agent.session_store.load(sid).todos
        print(f"Todos in '{sid}' ({len(todos)}):" if todos else f"No todos in '{sid}'.")
        for i, t in enumerate(todos, 1):
            print(f"  [{'x' if t.get('done') else ' '}] {t.get('id', i)}. {t.get('item', t)}" if isinstance(t, dict) else f"  [ ] {i}. {t}")
    elif cmd == "/reset":
        agent.session_store.reset(sid)
        print(f"Session '{sid}' reset.")
    else:
        print(f"Unknown command: {cmd}. Type /help for commands.")
    return sid, verbose, False


async def _run_turn(agent: MiniAgent, sid: str, text: str, verbose: bool) -> None:
    chunks: list[str] = []
    def on_chunk(chunk: str) -> None:
        if chunk:
            print(("Assistant > " if not chunks else "") + chunk, end="", flush=True)
            chunks.append(chunk)
    resp = await agent.run_turn(sid, text, on_chunk=on_chunk)
    streamed, reply = "".join(chunks), (resp.reply or "").strip()
    if chunks and not streamed.endswith("\n"):
        print(flush=True)
    if not chunks or (reply and (resp.reached_max_rounds or reply not in streamed)):
        print(f"Assistant > {resp.reply}", flush=True)
    if summary := resp.trace.format_summary(verbose=verbose):
        print(summary, flush=True)


async def run_repl(args: argparse.Namespace) -> int:
    try:
        cfg = load_config(dotenv_path=".env", require_api_key=not args.mock, data_dir=args.data_dir)
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1
    agent = build_agent(cfg, use_mock=args.mock)
    sid, verbose = (args.session or "default").strip() or "default", bool(args.trace)
    try:
        s = agent.session_store.load(sid)
        mode = "mock" if args.mock else f"live ({cfg.llm_model})"
        print(f"mini-agent v{__version__} | mode={mode} | data_dir={cfg.data_dir}\nActive session: '{sid}' {_info(s)} | trace={'verbose' if verbose else 'summary'} | /help for commands")
        while True:
            try:
                raw = await asyncio.to_thread(input, f"\n[{sid}] You > ")
            except (EOFError, KeyboardInterrupt):
                print("\nBye!")
                break
            if not (text := raw.strip()):
                continue
            if text.startswith("/"):
                sid, verbose, stop = _handle_command(text, agent, sid, verbose)
                if stop:
                    print("Bye!")
                    break
            else:
                try:
                    await _run_turn(agent, sid, text, verbose)
                except KeyboardInterrupt:
                    print("\n[Interrupted]")
    finally:
        await agent.aclose()
    return 0


def main(argv: list[str] | None = None) -> int:
    try:
        return asyncio.run(run_repl(build_parser().parse_args(argv)))
    except KeyboardInterrupt:
        print("\nBye!")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
