"""Interactive async CLI entrypoint for mini-agent."""

from __future__ import annotations

import argparse
import asyncio
import sys
from typing import Any, Sequence

from src import __version__
from src.agent import MiniAgent, build_agent
from src.config import AgentConfig, load_config


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line argument parser."""
    parser = argparse.ArgumentParser(
        prog="mini-agent",
        description="Minimal production-minded AI Agent interactive CLI.",
    )
    parser.add_argument(
        "--session",
        default="default",
        help="Initial session ID to load or create (default: default).",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run in offline mock mode without requiring LLM_API_KEY.",
    )
    parser.add_argument(
        "--trace",
        action="store_true",
        help="Enable verbose execution trace output by default.",
    )
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Override directory used for sessions, memory, and traces.",
    )
    return parser


def _count_turns(session: Any) -> int:
    messages = getattr(session, "messages", None) or []
    return sum(
        1
        for msg in messages
        if isinstance(msg, dict) and msg.get("role") == "user"
    )


def _get_todos(session: Any) -> list[Any]:
    todos = getattr(session, "todos", None)
    return list(todos) if todos else []


def _format_todo_item(index: int, entry: Any) -> str:
    if isinstance(entry, str):
        return f"  [ ] {index}. {entry}"

    if isinstance(entry, dict):
        todo_id = entry.get("id", index)
        item_text = (
            entry.get("item")
            or entry.get("title")
            or entry.get("text")
            or entry.get("task")
            or entry.get("content")
            or str(entry)
        )
        done = entry.get("done")
        if done is None:
            done = entry.get("completed")
        if done is None:
            status = str(entry.get("status", "")).lower()
            done = status in ("done", "completed", "closed")
    else:
        todo_id = getattr(entry, "id", index)
        item_text = (
            getattr(entry, "item", None)
            or getattr(entry, "title", None)
            or getattr(entry, "text", None)
            or getattr(entry, "task", None)
            or getattr(entry, "content", None)
            or str(entry)
        )
        done = getattr(entry, "done", None)
        if done is None:
            done = getattr(entry, "completed", None)
        if done is None:
            status = str(getattr(entry, "status", "")).lower()
            done = status in ("done", "completed", "closed")

    mark = "x" if bool(done) else " "
    return f"  [{mark}] {todo_id}. {item_text}"


def _print_help() -> None:
    print(
        "\nAvailable commands:\n"
        "  /session <id>   Switch active session (creates or loads persisted history)\n"
        "  /sessions       List all persisted session IDs\n"
        "  /todos          Show current session's isolated todo list\n"
        "  /memory [text]  Save a cross-session memory, or list memories if no text given\n"
        "  /trace          Toggle verbose trace output on/off\n"
        "  /reset          Reset current session history and todos\n"
        "  /help           Show this help message\n"
        "  /quit | /exit   Exit the CLI cleanly"
    )


def _print_banner(
    config: AgentConfig,
    session_id: str,
    *,
    turns: int,
    todo_count: int,
    use_mock: bool,
    verbose_trace: bool,
) -> None:
    mode = "mock (offline demo)" if use_mock else f"live ({config.llm_model})"
    trace_mode = "verbose" if verbose_trace else "summary"
    print(f"mini-agent v{__version__} | mode={mode} | data_dir={config.data_dir}")
    print(
        f"Active session: '{session_id}' (turns: {turns}, todos: {todo_count}) | "
        f"trace={trace_mode}"
    )
    print("Type your message, or /help for slash commands. Press Ctrl+D or /quit to exit.")


def _print_todos(agent: MiniAgent, session_id: str) -> None:
    session = agent.session_store.load(session_id)
    todos = _get_todos(session)
    if not todos:
        print(f"No todos in session '{session_id}'.")
        return
    print(f"Todos in session '{session_id}' ({len(todos)}):")
    for idx, item in enumerate(todos, start=1):
        print(_format_todo_item(idx, item))


def _print_memories(agent: MiniAgent) -> None:
    if agent.memory_store is None:
        print("Memory store is disabled.")
        return
    entries = agent.memory_store.list_memories(user_id=agent.config.user_id)
    if not entries:
        print("No cross-session memories stored yet. Use /memory <text> to save one.")
        return
    print(f"Stored memories for user '{agent.config.user_id}' ({len(entries)}):")
    for idx, entry in enumerate(entries, start=1):
        if isinstance(entry, dict):
            content = entry.get("content", str(entry))
        else:
            content = getattr(entry, "content", str(entry))
        print(f"  {idx}. {content}")


def _handle_slash_command(
    raw_input: str,
    agent: MiniAgent,
    session_id: str,
    verbose_trace: bool,
) -> tuple[str, bool, bool]:
    """Execute a REPL slash command.

    Returns (updated_session_id, updated_verbose_trace, should_exit).
    """
    parts = raw_input.strip().split(maxsplit=1)
    cmd = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""

    if cmd in ("/quit", "/exit"):
        return session_id, verbose_trace, True

    if cmd == "/help":
        _print_help()
        return session_id, verbose_trace, False

    if cmd == "/trace":
        if arg.lower() in ("on", "true", "1", "verbose"):
            verbose_trace = True
        elif arg.lower() in ("off", "false", "0", "summary"):
            verbose_trace = False
        else:
            verbose_trace = not verbose_trace
        state = "ON (verbose)" if verbose_trace else "OFF (concise summary)"
        print(f"Verbose trace is now {state}.")
        return session_id, verbose_trace, False

    if cmd == "/session":
        if not arg:
            current = agent.session_store.load(session_id)
            print(
                f"Current session: '{session_id}' "
                f"(turns: {_count_turns(current)}, todos: {len(_get_todos(current))}). "
                "Usage: /session <id>"
            )
            return session_id, verbose_trace, False
        try:
            loaded = agent.session_store.load(arg)
        except ValueError as exc:
            print(f"Invalid session ID '{arg}': {exc}")
            return session_id, verbose_trace, False
        session_id = arg
        print(
            f"Switched to session '{session_id}' "
            f"(turns: {_count_turns(loaded)}, todos: {len(_get_todos(loaded))})."
        )
        return session_id, verbose_trace, False

    if cmd == "/sessions":
        sessions = agent.session_store.list_sessions()
        if not sessions:
            print(f"No persisted sessions yet. Active session: '{session_id}'.")
            return session_id, verbose_trace, False
        print(f"Persisted sessions ({len(sessions)}):")
        for sid in sessions:
            marker = "*" if sid == session_id else " "
            suffix = " (active)" if sid == session_id else ""
            print(f"  {marker} {sid}{suffix}")
        if session_id not in sessions:
            print(f"  * {session_id} (active, not yet persisted)")
        return session_id, verbose_trace, False

    if cmd == "/todos":
        _print_todos(agent, session_id)
        return session_id, verbose_trace, False

    if cmd == "/memory":
        if not arg:
            _print_memories(agent)
            return session_id, verbose_trace, False
        if agent.memory_store is None:
            print("Memory store is disabled.")
            return session_id, verbose_trace, False
        agent.memory_store.remember(arg, user_id=agent.config.user_id)
        print(f"Saved memory for user '{agent.config.user_id}': {arg}")
        return session_id, verbose_trace, False

    if cmd == "/reset":
        agent.session_store.reset(session_id)
        print(f"Session '{session_id}' has been reset.")
        return session_id, verbose_trace, False

    print(f"Unknown command: {cmd}. Type /help for available commands.")
    return session_id, verbose_trace, False


async def _run_turn_with_streaming(
    agent: MiniAgent,
    session_id: str,
    user_message: str,
    *,
    verbose_trace: bool,
) -> None:
    streamed_chunks: list[str] = []
    printed_prefix = False

    def on_chunk(chunk: str) -> None:
        nonlocal printed_prefix
        if not chunk:
            return
        if not printed_prefix:
            print("Assistant > ", end="", flush=True)
            printed_prefix = True
        streamed_chunks.append(chunk)
        print(chunk, end="", flush=True)

    response = await agent.run_turn(session_id, user_message, on_chunk=on_chunk)

    streamed_text = "".join(streamed_chunks)
    reply_text = (response.reply or "").strip()

    if not printed_prefix:
        print(f"Assistant > {response.reply}", flush=True)
    else:
        if not streamed_text.endswith("\n"):
            print(flush=True)
        already_streamed = (
            not response.reached_max_rounds
            and bool(reply_text)
            and (
                streamed_text.rstrip().endswith(reply_text)
                or reply_text in streamed_text
            )
        )
        if not already_streamed and reply_text:
            print(f"Assistant > {response.reply}", flush=True)

    trace_summary = response.trace.format_summary(verbose=verbose_trace)
    if trace_summary:
        print(trace_summary, flush=True)


async def run_repl(args: argparse.Namespace) -> int:
    """Initialize agent components and run the interactive REPL."""
    try:
        config = load_config(
            dotenv_path=".env",
            require_api_key=not args.mock,
            data_dir=args.data_dir,
        )
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1

    agent = build_agent(config, use_mock=args.mock)
    session_id = (args.session or "default").strip() or "default"
    verbose_trace = bool(args.trace)

    try:
        try:
            initial_session = agent.session_store.load(session_id)
        except ValueError as exc:
            print(f"Invalid session ID '{session_id}': {exc}", file=sys.stderr)
            return 1

        _print_banner(
            config,
            session_id,
            turns=_count_turns(initial_session),
            todo_count=len(_get_todos(initial_session)),
            use_mock=args.mock,
            verbose_trace=verbose_trace,
        )

        while True:
            try:
                raw_input = await asyncio.to_thread(
                    input, f"\n[{session_id}] You > "
                )
            except (EOFError, KeyboardInterrupt):
                print("\nBye!")
                break

            user_text = raw_input.strip()
            if not user_text:
                continue

            if user_text.startswith("/"):
                session_id, verbose_trace, should_exit = _handle_slash_command(
                    user_text, agent, session_id, verbose_trace
                )
                if should_exit:
                    print("Bye!")
                    break
                continue

            try:
                await _run_turn_with_streaming(
                    agent,
                    session_id,
                    user_text,
                    verbose_trace=verbose_trace,
                )
            except KeyboardInterrupt:
                print("\n[Interrupted]")
                continue
    finally:
        await agent.aclose()

    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return asyncio.run(run_repl(args))
    except KeyboardInterrupt:
        print("\nBye!")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
