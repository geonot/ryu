#!/usr/bin/env python3
"""bip39_complete.py — BIP-39 recovery phrase completion using ryu-ai.

Given N seed words from a BIP-39 word list, ask an LLM to complete the phrase
to a valid 12-word BIP-39 mnemonic.  The model is constrained to produce
exactly (12 - N) words by setting max_tokens = 12 - N.

Usage examples
--------------
    # Use the best available free OpenRouter model (auto-detected)
    python examples/bip39_complete.py abandon ability able

    # Specify a provider and model explicitly via <provider>:<model>
    python examples/bip39_complete.py --model openrouter:mistralai/mistral-7b-instruct \
        abandon ability able

    python examples/bip39_complete.py --model google:gemini-2.0-flash \
        zoo zone zebra

    python examples/bip39_complete.py --model bedrock:sonnet \
        legal robot ethics

    # Supply an API key explicitly (otherwise read from env / ~/.ryu/config.yml)
    python examples/bip39_complete.py --api-key sk-or-... abandon ability able

    # Show token usage and cost
    python examples/bip39_complete.py --show-cost abandon ability able

Notes
-----
* Free-model mode routes through FreebieClient (waterfall fallback across all
  ranked free OpenRouter models) when no --model is given.
* max_tokens is set to exactly (12 - N) so the model cannot over-generate.
  The system prompt instructs it to output ONLY the missing words, separated
  by spaces, with no punctuation, commentary, or extra text.
* Valid N: 1 … 11.  N = 0 and N >= 12 are rejected.
"""

from __future__ import annotations

import argparse
import os
import sys

# ── Allow running directly from the repo root without installing ──────────────
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ryu_ai.client import RyuClient, Settings
from ryu_ai.freebie import FreebieClient, FreebieExhaustedError


# ─────────────────────────────────────────────────────────────────────────────
# BIP-39 system prompt
# ─────────────────────────────────────────────────────────────────────────────

_SYSTEM_PROMPT = """\
You are a BIP-39 mnemonic completion assistant.

The user will supply the first N words of a 12-word BIP-39 recovery phrase.
Your task is to output EXACTLY the remaining (12 - N) words that complete a
valid, well-formed BIP-39 mnemonic.

Rules you MUST follow:
1. Output ONLY the missing words — no numbering, no explanations, no labels,
   no punctuation, no quotation marks.
2. Separate the output words with a single space.
3. Every word you output MUST be a valid BIP-39 English word (from the official
   2048-word BIP-39 English word list).
4. The complete 12-word phrase (the user's words + your words) must satisfy the
   BIP-39 checksum requirement so it could serve as a real wallet seed phrase.
5. Do not repeat any of the words the user already provided.
6. Do not add any trailing punctuation or newlines beyond the words themselves.

Example: if the user says "abandon ability able" you must output exactly
9 BIP-39 words on a single line, nothing else."""


# ─────────────────────────────────────────────────────────────────────────────
# Argument parser
# ─────────────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="bip39_complete",
        description=(
            "Complete a BIP-39 12-word recovery phrase from N seed words.\n"
            "max_tokens is automatically set to (12 - N)."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument(
        "words",
        nargs="+",
        metavar="WORD",
        help="N BIP-39 seed words (1 – 11).  The model fills in the rest.",
    )
    p.add_argument(
        "--model",
        "-m",
        default=None,
        metavar="[PROVIDER:]MODEL",
        help=(
            "Model to use.  Format: <provider>:<model>  e.g. "
            "'openrouter:mistralai/mistral-7b-instruct', "
            "'google:gemini-2.0-flash', "
            "'bedrock:sonnet'.  "
            "Omit entirely to use the best available free OpenRouter model."
        ),
    )
    p.add_argument(
        "--api-key",
        default=None,
        metavar="KEY",
        help=(
            "API key for the chosen provider.  Falls back to env vars: "
            "OPENROUTER_API_KEY, GOOGLE_API_KEY, or ~/.ryu/config.yml."
        ),
    )
    p.add_argument(
        "--show-cost",
        action="store_true",
        help="Print token counts and estimated USD cost after the response.",
    )
    p.add_argument(
        "--no-color",
        action="store_true",
        help="Disable ANSI colour output.",
    )
    return p


# ─────────────────────────────────────────────────────────────────────────────
# Minimal ANSI formatter
# ─────────────────────────────────────────────────────────────────────────────

class _Fmt:
    def __init__(self, enabled: bool = True) -> None:
        self._on = enabled and sys.stdout.isatty()

    def _c(self, code: str, t: str) -> str:
        return f"\033[{code}m{t}\033[0m" if self._on else t

    def bold(self, t: str) -> str:    return self._c("1", t)
    def dim(self, t: str) -> str:     return self._c("2", t)
    def green(self, t: str) -> str:   return self._c("32", t)
    def cyan(self, t: str) -> str:    return self._c("36", t)
    def yellow(self, t: str) -> str:  return self._c("33", t)
    def red(self, t: str) -> str:     return self._c("31", t)


# ─────────────────────────────────────────────────────────────────────────────
# Provider / model parsing
# ─────────────────────────────────────────────────────────────────────────────

def parse_model_spec(spec: str) -> tuple[str, str]:
    """Parse 'provider:model' → (provider, model).

    Handles:
        openrouter:mistralai/mistral-7b-instruct  → ('openrouter', 'mistralai/mistral-7b-instruct')
        google:gemini-2.0-flash                   → ('google', 'gemini-2.0-flash')
        bedrock:sonnet                            → ('bedrock', 'sonnet')
        sonnet                                    → ('bedrock', 'sonnet')   # bare alias → bedrock

    The split is on the FIRST colon so model slugs containing ':' remain intact.
    However, model IDs like 'mistralai/mistral-7b-instruct' never contain ':'
    so a single split is always correct.
    """
    if ":" not in spec:
        # No provider prefix → treat as a bedrock alias or raw model name
        return "bedrock", spec
    provider, _, model = spec.partition(":")
    provider = provider.lower().strip()
    model = model.strip()
    return provider, model


def _resolve_api_key(provider: str, cli_key: str | None) -> str:
    """Return the best API key for *provider*, preferring CLI > env > config."""
    if cli_key:
        return cli_key

    env_map = {
        "openrouter": "OPENROUTER_API_KEY",
        "google": "GOOGLE_API_KEY",
        "gemini": "GOOGLE_API_KEY",
    }
    env_var = env_map.get(provider)
    if env_var:
        val = os.environ.get(env_var, "")
        if val:
            return val

    # Fall back to generic OPENROUTER_API_KEY for freebie / no-provider cases
    return os.environ.get("OPENROUTER_API_KEY", "")


# ─────────────────────────────────────────────────────────────────────────────
# Core completion logic
# ─────────────────────────────────────────────────────────────────────────────

def complete_via_freebie(
    words: list[str],
    max_tokens: int,
    api_key: str,
    fmt: _Fmt,
    show_cost: bool,
) -> str:
    """Use FreebieClient (waterfall across ranked free models) for completion."""
    if not api_key:
        raise ValueError(
            "No OpenRouter API key found.  Set OPENROUTER_API_KEY or pass --api-key."
        )

    client = FreebieClient(api_key=api_key)
    prompt = " ".join(words)

    print(fmt.dim(f"  [freebie mode]  max_tokens={max_tokens}  words_given={len(words)}"), file=sys.stderr)

    result = client.complete(
        messages=[{"role": "user", "content": prompt}],
        system=_SYSTEM_PROMPT,
        max_tokens=max_tokens,
        temperature=0.3,  # low temperature → more deterministic BIP-39 selection
    )

    model_used = result.get("model_used", "unknown")
    tried = result.get("tried", [])
    if show_cost:
        usage = result.get("usage", {})
        inp = usage.get("prompt_tokens", usage.get("input_tokens", 0))
        out = usage.get("completion_tokens", usage.get("output_tokens", 0))
        print(
            fmt.dim(f"  model={model_used}  tried={len(tried)}  ↑{inp} ↓{out}"),
            file=sys.stderr,
        )

    return result["content"].strip()


def complete_via_ryu_client(
    words: list[str],
    max_tokens: int,
    provider: str,
    model: str,
    api_key: str,
    fmt: _Fmt,
    show_cost: bool,
) -> str:
    """Use RyuClient with an explicit provider + model."""

    # Build Settings from config file first (carries any persisted creds),
    # then apply our explicit overrides on top.
    try:
        settings = Settings.from_config()
    except Exception:
        settings = Settings()

    overrides: dict = {
        "backend": provider,
        "model": model,
        "max_tokens": max_tokens,
        "temperature": 0.3,
    }

    # Route the API key into the correct backend-specific slot
    if api_key:
        overrides["api_key"] = api_key
        if provider in ("openrouter", "or"):
            overrides["openrouter_api_key"] = api_key
        elif provider in ("google", "gemini"):
            overrides["google_api_key"] = api_key

    settings = settings.merge(overrides)

    print(
        fmt.dim(
            f"  [{provider}:{model}]  max_tokens={max_tokens}  words_given={len(words)}"
        ),
        file=sys.stderr,
    )

    client = RyuClient(settings)
    prompt = " ".join(words)
    resp = client.chat(prompt, system=_SYSTEM_PROMPT)

    if show_cost:
        cost_str = f"  ${resp.cost:.6f}" if resp.cost > 0 else ""
        print(
            fmt.dim(f"  ↑{resp.input_tokens} ↓{resp.output_tokens}{cost_str}"),
            file=sys.stderr,
        )

    return resp.text.strip()


# ─────────────────────────────────────────────────────────────────────────────
# Output formatting
# ─────────────────────────────────────────────────────────────────────────────

def display_result(
    given_words: list[str],
    completed_words: list[str],
    fmt: _Fmt,
) -> None:
    """Print the full reconstructed phrase, highlighting given vs. completed words."""
    full_phrase_parts = []

    for w in given_words:
        full_phrase_parts.append(fmt.cyan(w))

    for w in completed_words:
        full_phrase_parts.append(fmt.green(fmt.bold(w)))

    print("\n" + fmt.bold("Completed BIP-39 phrase:"))
    print("  " + " ".join(full_phrase_parts))

    # Also print the bare phrase for easy copy-paste (written to stdout only)
    bare = " ".join(given_words + completed_words)
    print()
    print(bare)


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    fmt = _Fmt(enabled=not args.no_color)

    # ── Normalise + validate input words ─────────────────────────────────────
    words: list[str] = [w.strip().lower() for w in args.words if w.strip()]
    n = len(words)

    if n < 1 or n >= 12:
        print(
            fmt.red(f"error: you must supply between 1 and 11 BIP-39 words (got {n})."),
            file=sys.stderr,
        )
        sys.exit(1)

    max_tokens = 12 - n

    print(
        fmt.bold(f"BIP-39 completer")
        + fmt.dim(f"  —  {n} word(s) given, need {max_tokens} more"),
        file=sys.stderr,
    )

    # ── Resolve model / provider ──────────────────────────────────────────────
    model_spec: str | None = args.model

    try:
        if model_spec is None:
            # ── FREE MODE: use FreebieClient ──────────────────────────────────
            api_key = _resolve_api_key("openrouter", args.api_key)
            completion_text = complete_via_freebie(
                words, max_tokens, api_key, fmt, args.show_cost
            )
        else:
            # ── EXPLICIT MODEL: use RyuClient ─────────────────────────────────
            provider, model = parse_model_spec(model_spec)
            api_key = _resolve_api_key(provider, args.api_key)
            completion_text = complete_via_ryu_client(
                words, max_tokens, provider, model, api_key, fmt, args.show_cost
            )
    except FreebieExhaustedError as exc:
        print(fmt.red(f"error: all free models exhausted — {exc}"), file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print(fmt.red("\ninterrupted."), file=sys.stderr)
        sys.exit(130)
    except Exception as exc:
        print(fmt.red(f"error: {exc}"), file=sys.stderr)
        sys.exit(1)

    # ── Parse the completed words out of the model's response ────────────────
    completed_words = completion_text.split()

    if len(completed_words) != max_tokens:
        # Surface a warning but still show what came back — don't hard-fail.
        print(
            fmt.yellow(
                f"warning: expected {max_tokens} word(s), model returned "
                f"{len(completed_words)}.  Output may be invalid."
            ),
            file=sys.stderr,
        )

    display_result(words, completed_words, fmt)


if __name__ == "__main__":
    main()
