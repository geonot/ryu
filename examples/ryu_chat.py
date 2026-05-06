#!/usr/bin/env python3
"""ryu_chat.py — CLI chat tool powered by RyuClient.

Usage examples:

    # Single prompt, use config file defaults
    python examples/ryu_chat.py "What is the capital of France?"

    # Pipe from stdin
    echo "Summarise this: $(cat README.md)" | python examples/ryu_chat.py

    # Choose backend + model inline (no config file needed)
    python examples/ryu_chat.py --backend openrouter --model haiku \
        --api-key sk-or-... "Explain async/await in Python"

    # Stream output token-by-token
    python examples/ryu_chat.py --stream "Write a haiku about recursion"

    # Override system prompt
    python examples/ryu_chat.py --system "You are a terse Rust expert." \
        "How do I implement Display?"

    # Raise token budget
    python examples/ryu_chat.py --max-tokens 4096 "Write me a sorting algorithm"

    # Show cost + token usage after each reply
    python examples/ryu_chat.py --show-cost "How does RLHF work?"

    # Interactive multi-turn REPL (no prompt arg → enters REPL mode)
    python examples/ryu_chat.py --stream --show-cost --interactive
"""

from __future__ import annotations

import argparse
import os
import sys

# ── Allow running directly from the repo root without installing ──────────────
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ryu_ai.client import RyuClient, Settings


# ─────────────────────────────────────────────────────────────────────────────
# Argument parser
# ─────────────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="ryu_chat",
        description="CLI chat interface for ryu-ai backends.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # ── Input ─────────────────────────────────────────────────────────────────
    p.add_argument(
        "prompt",
        nargs="?",
        default=None,
        help="Prompt text.  Omit to read from stdin, or use --interactive.",
    )
    p.add_argument(
        "-i", "--interactive",
        action="store_true",
        help="Enter multi-turn REPL mode (ignores positional prompt).",
    )

    # ── Backend / model ───────────────────────────────────────────────────────
    p.add_argument(
        "--backend",
        default=None,
        metavar="NAME",
        help="Backend to use: bedrock | openrouter | google  (default: from config).",
    )
    p.add_argument(
        "--model",
        default=None,
        metavar="ALIAS",
        help="Model alias or full name (e.g. sonnet, haiku, gpt4o).",
    )
    p.add_argument(
        "--api-key",
        default=None,
        metavar="KEY",
        help="API key for the chosen backend (overrides config / env vars).",
    )
    p.add_argument(
        "--aws-region",
        default=None,
        metavar="REGION",
        help="AWS region for Bedrock (e.g. us-east-1).",
    )

    # ── Generation params ─────────────────────────────────────────────────────
    p.add_argument(
        "--system",
        default=None,
        metavar="TEXT",
        help="System prompt to inject (overrides config default).",
    )
    p.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        metavar="N",
        help="Maximum output tokens (default: from config / Settings default).",
    )

    # ── Output control ────────────────────────────────────────────────────────
    p.add_argument(
        "--stream",
        action="store_true",
        help="Stream output token-by-token instead of printing after completion.",
    )
    p.add_argument(
        "--show-cost",
        action="store_true",
        help="Print token counts and estimated USD cost after each response.",
    )
    p.add_argument(
        "--no-color",
        action="store_true",
        help="Disable ANSI color codes (useful when piping output).",
    )

    return p


# ─────────────────────────────────────────────────────────────────────────────
# ANSI helpers
# ─────────────────────────────────────────────────────────────────────────────

class _Fmt:
    """Minimal ANSI formatter.  All codes become empty strings when disabled."""

    def __init__(self, enabled: bool = True) -> None:
        self._on = enabled and sys.stdout.isatty()

    def _c(self, code: str, text: str) -> str:
        return f"\033[{code}m{text}\033[0m" if self._on else text

    def bold(self, t: str) -> str:       return self._c("1", t)
    def dim(self, t: str) -> str:        return self._c("2", t)
    def green(self, t: str) -> str:      return self._c("32", t)
    def cyan(self, t: str) -> str:       return self._c("36", t)
    def yellow(self, t: str) -> str:     return self._c("33", t)
    def magenta(self, t: str) -> str:    return self._c("35", t)
    def red(self, t: str) -> str:        return self._c("31", t)


# ─────────────────────────────────────────────────────────────────────────────
# Core logic
# ─────────────────────────────────────────────────────────────────────────────

def build_settings(args: argparse.Namespace) -> Settings:
    """Load base settings from config, then apply CLI overrides."""
    try:
        settings = Settings.from_config()
    except FileNotFoundError:
        # No config file — start from pure defaults; user must supply credentials.
        settings = Settings()

    overrides: dict = {}
    if args.backend:
        overrides["backend"] = args.backend
    if args.model:
        overrides["model"] = args.model
    if args.api_key:
        overrides["api_key"] = args.api_key
        # Also route into the right backend-specific key
        backend = overrides.get("backend") or settings.backend
        if backend in ("openrouter", "or"):
            overrides["openrouter_api_key"] = args.api_key
        elif backend in ("google", "gemini"):
            overrides["google_api_key"] = args.api_key
    if args.aws_region:
        overrides["aws_region"] = args.aws_region
    if args.max_tokens:
        overrides["max_tokens"] = args.max_tokens

    return settings.merge(overrides) if overrides else settings


def print_cost_line(fmt: _Fmt, input_tokens: int, output_tokens: int, cost: float) -> None:
    total = input_tokens + output_tokens
    parts = [
        fmt.dim(f"↑{input_tokens} tok"),
        fmt.dim(f"↓{output_tokens} tok"),
        fmt.dim(f"Σ{total}"),
    ]
    if cost > 0:
        parts.append(fmt.dim(f"${cost:.5f}"))
    print("  " + "  ".join(parts), file=sys.stderr)


def run_single(
    client: RyuClient,
    prompt: str,
    system: str | None,
    stream: bool,
    show_cost: bool,
    fmt: _Fmt,
) -> None:
    """Execute one prompt and print the response."""
    if stream:
        input_tokens = output_tokens = 0
        cost = 0.0
        first_chunk = True
        for chunk in client.stream(prompt, system=system):
            if first_chunk:
                first_chunk = False
            print(chunk, end="", flush=True)
        print()  # final newline

        # Cost info is only available via chat() on non-native-streaming backends.
        # For a stream call we report what we can from the last raw message in history.
        if show_cost and client._messages:
            last = client._messages[-1]
            content = last.get("content", [])
            # Token counts aren't embedded in history — show a placeholder.
            print(fmt.dim("  (cost unavailable for streamed responses — use --no-stream for cost tracking)"), file=sys.stderr)
    else:
        resp = client.chat(prompt, system=system)
        print(resp.text)
        if show_cost:
            print_cost_line(fmt, resp.input_tokens, resp.output_tokens, resp.cost)


def run_repl(
    client: RyuClient,
    system: str | None,
    stream: bool,
    show_cost: bool,
    fmt: _Fmt,
) -> None:
    """Interactive multi-turn REPL loop."""
    backend = client._settings.backend
    model = client._settings.model
    print(fmt.bold(f"ryu_chat REPL  [{backend}/{model}]"))
    print(fmt.dim("Commands:  /reset  /cost  /quit  (Ctrl-C or Ctrl-D to exit)"))
    print()

    session_input_tokens = 0
    session_output_tokens = 0
    session_cost = 0.0

    while True:
        try:
            user_input = input(fmt.green("you> ")).strip()
        except (EOFError, KeyboardInterrupt):
            print(fmt.dim("\nBye."))
            break

        if not user_input:
            continue

        # ── Built-in REPL commands ────────────────────────────────────────────
        if user_input == "/quit":
            print(fmt.dim("Bye."))
            break
        if user_input == "/reset":
            client.reset()
            session_input_tokens = session_output_tokens = 0
            session_cost = 0.0
            print(fmt.yellow("  conversation reset."))
            continue
        if user_input == "/cost":
            print(
                fmt.yellow(
                    f"  session totals — "
                    f"↑{session_input_tokens} ↓{session_output_tokens} "
                    f"Σ{session_input_tokens + session_output_tokens} "
                    + (f"${session_cost:.5f}" if session_cost > 0 else "(cost N/A)")
                )
            )
            continue

        # ── Send to model ─────────────────────────────────────────────────────
        print(fmt.cyan("ryu> "), end="", flush=True)
        try:
            if stream:
                for chunk in client.stream(user_input, system=system):
                    print(chunk, end="", flush=True)
                print()
            else:
                resp = client.chat(user_input, system=system)
                print(resp.text)
                session_input_tokens += resp.input_tokens
                session_output_tokens += resp.output_tokens
                session_cost += resp.cost
                if show_cost:
                    print_cost_line(fmt, resp.input_tokens, resp.output_tokens, resp.cost)
        except KeyboardInterrupt:
            print(fmt.red("\n  interrupted."))
        except Exception as exc:
            print(fmt.red(f"\n  error: {exc}"))


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    fmt = _Fmt(enabled=not args.no_color)

    # ── Build settings + client ───────────────────────────────────────────────
    try:
        settings = build_settings(args)
        client = RyuClient(settings)
    except Exception as exc:
        print(fmt.red(f"error: {exc}"), file=sys.stderr)
        sys.exit(1)

    system_override: str | None = args.system  # None → use settings default

    # ── Decide mode ───────────────────────────────────────────────────────────
    if args.interactive:
        run_repl(client, system_override, args.stream, args.show_cost, fmt)
        return

    # Resolve prompt: positional arg → stdin pipe → interactive fallback
    prompt = args.prompt
    if prompt is None:
        if not sys.stdin.isatty():
            prompt = sys.stdin.read().strip()
        else:
            # No prompt and not interactive — drop into single-turn with input()
            try:
                prompt = input(fmt.green("you> ")).strip()
            except (EOFError, KeyboardInterrupt):
                sys.exit(0)

    if not prompt:
        print(fmt.red("error: no prompt provided."), file=sys.stderr)
        parser.print_help(sys.stderr)
        sys.exit(1)

    try:
        run_single(client, prompt, system_override, args.stream, args.show_cost, fmt)
    except KeyboardInterrupt:
        print(fmt.red("\ninterrupted."), file=sys.stderr)
        sys.exit(130)
    except Exception as exc:
        print(fmt.red(f"error: {exc}"), file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
