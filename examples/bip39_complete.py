#!/usr/bin/env python3
"""bip39_complete.py — BIP-39 recovery phrase completion using ryu-ai.

Given N seed words from a BIP-39 word list, ask an LLM to complete the phrase
to a valid 12-word BIP-39 mnemonic.

Usage examples
--------------
    # Supply 3 explicit seed words
    python examples/bip39_complete.py abandon ability able

    # Pick 3 words at random from the BIP-39 list and use them as seeds
    python examples/bip39_complete.py --words 3

    # Run 5 independent generations (each gets a fresh random seed if --words used)
    python examples/bip39_complete.py --words 3 --rounds 5

    # Write all validated phrases to a file (one per line)
    python examples/bip39_complete.py --words 3 --rounds 10 --output phrases.txt

    # Explicit model
    python examples/bip39_complete.py --model google:gemini-2.0-flash --words 3

    # Show token usage and cost
    python examples/bip39_complete.py --show-cost --words 3

Notes
-----
* When --words N is given, N words are sampled uniformly at random from
  examples/words.txt (BIP-39 English wordlist, 1 word per line, 2048 words).
* Validation pipeline per attempt:
    1. Every output token must appear in the BIP-39 word list.
    2. Total words (seed + generated) must equal exactly 12.
    3. If either check fails the attempt is retried up to 6 times.
* Only the final validated 12-word phrase is printed to stdout.
* --output FILE writes every validated phrase to FILE (one per line, appended).
* --rounds controls how many independent phrases to generate.
* If the model returns too many valid BIP-39 words the surplus is silently
  truncated so the phrase still passes validation without a retry.
"""

from __future__ import annotations

import argparse
import os
import random
import sys
from pathlib import Path

# ── Allow running directly from the repo root without installing ──────────────
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ryu_ai.client import RyuClient, Settings
from ryu_ai.freebie import FreebieClient, FreebieExhaustedError


# ─────────────────────────────────────────────────────────────────────────────
# BIP-39 word list
# ─────────────────────────────────────────────────────────────────────────────

_WORDS_FILE = Path(__file__).parent / "words.txt"
_MAX_RETRIES = 6


def load_bip39_wordlist(path: Path = _WORDS_FILE) -> frozenset[str]:
    """Load the BIP-39 English word list from *path* (1 word per line)."""
    if not path.exists():
        raise FileNotFoundError(
            f"BIP-39 word list not found: {path}\n"
            "Place the official 2048-word list at examples/words.txt"
        )
    words = {w.strip().lower() for w in path.read_text().splitlines() if w.strip()}
    if len(words) < 2048:
        raise ValueError(
            f"Word list looks truncated: only {len(words)} entries (expected 2048)."
        )
    return frozenset(words)


def sample_seed_words(n: int, wordlist: frozenset[str]) -> list[str]:
    """Return *n* unique words sampled uniformly at random from *wordlist*."""
    if n < 1 or n > 11:
        raise ValueError(f"--words must be between 1 and 11 (got {n}).")
    return random.sample(sorted(wordlist), n)   # sorted first → deterministic RNG


# ─────────────────────────────────────────────────────────────────────────────
# BIP-39 system prompt
# ─────────────────────────────────────────────────────────────────────────────

def _build_system_prompt(n_seed: int, n_needed: int) -> str:
    return f"""\
You are a BIP-39 mnemonic completion engine.

The user will provide exactly {n_seed} seed word{"s" if n_seed != 1 else ""} \
from the BIP-39 English word list.
Your sole task: output the {n_needed} words that complete a 12-word BIP-39 mnemonic.

═══ HARD CONSTRAINTS ═══
1. Output EXACTLY {n_needed} word{"s" if n_needed != 1 else ""} — no more, no fewer.
2. Every word MUST be from the official BIP-39 English word list (2048 words).
3. Do NOT repeat any of the seed words the user supplied.
4. Separate words with a single space — no commas, no numbers, no punctuation.
5. No preamble, explanation, reasoning, labels, markdown, or newlines.
6. The output is machine-parsed: any extra token will cause a validation failure.

═══ FORMAT ═══
word1 word2 word3 ... word{n_needed}

That is the entire response. Nothing else.
"""


# ─────────────────────────────────────────────────────────────────────────────
# Argument parser
# ─────────────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="bip39_complete",
        description=(
            "Complete a BIP-39 12-word recovery phrase from N seed words.\n"
            "Use --words N to pick N random BIP-39 seed words automatically."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # Input: either positional words OR --words N (mutually exclusive)
    input_group = p.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "seed_words",
        nargs="*",
        metavar="WORD",
        default=None,
        help=(
            "Explicit BIP-39 seed words (1–11).  "
            "Mutually exclusive with --words."
        ),
    )
    input_group.add_argument(
        "--words",
        "-w",
        type=int,
        metavar="N",
        default=None,
        dest="random_n",
        help=(
            "Pick N words at random from the BIP-39 word list and use them "
            "as seed words (1–11).  Re-sampled each round when used with --rounds."
        ),
    )

    p.add_argument(
        "--rounds",
        "-r",
        type=int,
        default=1,
        metavar="N",
        help="Number of independent 12-word phrases to generate (default: 1).",
    )
    p.add_argument(
        "--model",
        "-m",
        default=None,
        metavar="[PROVIDER:]MODEL",
        help=(
            "Model spec: 'openrouter:mistralai/mistral-7b-instruct', "
            "'google:gemini-2.0-flash', 'bedrock:sonnet', …  "
            "Omit to use the best available free OpenRouter model."
        ),
    )
    p.add_argument(
        "--api-key",
        default=None,
        metavar="KEY",
        help=(
            "API key for the chosen provider.  Falls back to OPENROUTER_API_KEY, "
            "GOOGLE_API_KEY, or ~/.ryu/config.yml."
        ),
    )
    p.add_argument(
        "--show-cost",
        action="store_true",
        help="Print token counts and estimated USD cost for each attempt.",
    )
    p.add_argument(
        "--output",
        "-o",
        default=None,
        metavar="FILE",
        help=(
            "Append each validated 12-word phrase to FILE (one per line). "
            "The file is created if it does not exist."
        ),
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

    def bold(self, t: str) -> str:   return self._c("1", t)
    def dim(self, t: str) -> str:    return self._c("2", t)
    def green(self, t: str) -> str:  return self._c("32", t)
    def cyan(self, t: str) -> str:   return self._c("36", t)
    def yellow(self, t: str) -> str: return self._c("33", t)
    def red(self, t: str) -> str:    return self._c("31", t)


# ─────────────────────────────────────────────────────────────────────────────
# Provider / model parsing
# ─────────────────────────────────────────────────────────────────────────────

def parse_model_spec(spec: str) -> tuple[str, str]:
    """Parse 'provider:model' → (provider, model).  Bare names default to bedrock."""
    if ":" not in spec:
        return "bedrock", spec
    provider, _, model = spec.partition(":")
    return provider.lower().strip(), model.strip()


def _resolve_api_key(provider: str, cli_key: str | None) -> str:
    if cli_key:
        return cli_key
    env_map = {
        "openrouter": "OPENROUTER_API_KEY",
        "google":     "GOOGLE_API_KEY",
        "gemini":     "GOOGLE_API_KEY",
    }
    env_var = env_map.get(provider)
    if env_var:
        val = os.environ.get(env_var, "")
        if val:
            return val
    return os.environ.get("OPENROUTER_API_KEY", "")


# ─────────────────────────────────────────────────────────────────────────────
# Validation
# ─────────────────────────────────────────────────────────────────────────────

def validate_completion(
    seed_words: list[str],
    completion_text: str,
    wordlist: frozenset[str],
    fmt: _Fmt,
) -> tuple[bool, list[str], str]:
    """Validate the model's completion.

    Returns (ok, completed_words, error_message).
    Checks:
      - Every generated token is a valid BIP-39 word.
      - seed_words + generated_words == exactly 12 words total.
    """
    raw_tokens = completion_text.strip().split()

    # Filter tokens that look like BIP-39 words (lowercase alpha only)
    generated = [t.strip(".,!?\"'").lower() for t in raw_tokens]
    generated = [t for t in generated if t]  # drop empties

    n_seed = len(seed_words)
    n_needed = 12 - n_seed
    total = n_seed + len(generated)

    # ── Check 1: all generated words are valid BIP-39 words ──────────────────
    invalid = [w for w in generated if w not in wordlist]
    if invalid:
        bad_str = ", ".join(f'"{w}"' for w in invalid[:5])
        return False, generated, (
            f"non-BIP-39 token(s): {bad_str}"
            + (f" (+{len(invalid)-5} more)" if len(invalid) > 5 else "")
        )

    # ── Check 2: total word count must not be fewer than 12 ────────────────────
    # If the model produced *more* words than needed but all are valid BIP-39
    # words, truncate the surplus silently rather than forcing a retry.
    if total < 12:
        return False, generated, (
            f"wrong total length: got {total} words "
            f"({n_seed} seed + {len(generated)} generated), need 12"
        )

    if total > 12:
        generated = generated[:n_needed]  # truncate surplus

    return True, generated, ""


# ─────────────────────────────────────────────────────────────────────────────
# LLM completion calls
# ─────────────────────────────────────────────────────────────────────────────

def _call_freebie(
    seed_words: list[str],
    max_tokens: int,
    system: str,
    api_key: str,
    fmt: _Fmt,
    show_cost: bool,
) -> str:
    if not api_key:
        raise ValueError(
            "No OpenRouter API key found.  Set OPENROUTER_API_KEY or pass --api-key."
        )
    client = FreebieClient(api_key=api_key)
    result = client.complete(
        messages=[{"role": "user", "content": " ".join(seed_words)}],
        system=system,
        max_tokens=max_tokens,
        temperature=0.2,
    )
    if show_cost:
        usage = result.get("usage", {})
        inp = usage.get("prompt_tokens", usage.get("input_tokens", 0))
        out = usage.get("completion_tokens", usage.get("output_tokens", 0))
        model_used = result.get("model_used", "?")
        print(fmt.dim(f"    [freebie] model={model_used} ↑{inp} ↓{out}"), file=sys.stderr)
    return result["content"].strip()


def _call_ryu(
    seed_words: list[str],
    max_tokens: int,
    system: str,
    provider: str,
    model: str,
    api_key: str,
    fmt: _Fmt,
    show_cost: bool,
) -> str:
    try:
        settings = Settings.from_config()
    except Exception:
        settings = Settings()

    overrides: dict = {
        "backend": provider,
        "model": model,
        "max_tokens": max_tokens,
        "temperature": 0.2,
    }
    if api_key:
        overrides["api_key"] = api_key
        if provider in ("openrouter", "or"):
            overrides["openrouter_api_key"] = api_key
        elif provider in ("google", "gemini"):
            overrides["google_api_key"] = api_key

    settings = settings.merge(overrides)
    client = RyuClient(settings)
    resp = client.chat(" ".join(seed_words), system=system)

    if show_cost:
        cost_str = f"  ${resp.cost:.6f}" if resp.cost > 0 else ""
        print(fmt.dim(f"    [{provider}:{model}] ↑{resp.input_tokens} ↓{resp.output_tokens}{cost_str}"), file=sys.stderr)

    return resp.text.strip()


# ─────────────────────────────────────────────────────────────────────────────
# Single-phrase generation with retry loop
# ─────────────────────────────────────────────────────────────────────────────

def generate_phrase(
    seed_words: list[str],
    wordlist: frozenset[str],
    model_spec: str | None,
    api_key_cli: str | None,
    fmt: _Fmt,
    show_cost: bool,
    round_num: int,
    total_rounds: int,
) -> str | None:
    """Generate and validate a 12-word BIP-39 phrase from *seed_words*.

    Retries up to _MAX_RETRIES times on validation failure.
    Returns the full 12-word phrase string, or None if all attempts fail.
    """
    n_seed    = len(seed_words)
    n_needed  = 12 - n_seed
    # Add a small buffer so the model can produce enough tokens even if it
    # emits occasional punctuation that we strip (we validate count, not tokens)
    max_tokens = n_needed + 4

    system = _build_system_prompt(n_seed, n_needed)

    round_label = f"[{round_num}/{total_rounds}]" if total_rounds > 1 else ""

    for attempt in range(1, _MAX_RETRIES + 1):
        attempt_label = f"attempt {attempt}/{_MAX_RETRIES}"
        if attempt == 1:
            print(
                fmt.dim(f"{round_label} seed: {fmt.cyan(' '.join(seed_words))} — generating {n_needed} words…"),
                file=sys.stderr,
            )
        else:
            print(fmt.yellow(f"{round_label} retrying ({attempt_label})…"), file=sys.stderr)

        try:
            if model_spec is None:
                api_key = _resolve_api_key("openrouter", api_key_cli)
                raw = _call_freebie(seed_words, max_tokens, system, api_key, fmt, show_cost)
            else:
                provider, model = parse_model_spec(model_spec)
                api_key = _resolve_api_key(provider, api_key_cli)
                raw = _call_ryu(seed_words, max_tokens, system, provider, model, api_key, fmt, show_cost)

        except FreebieExhaustedError as exc:
            print(fmt.red(f"  error: all free models exhausted — {exc}"), file=sys.stderr)
            return None
        except Exception as exc:
            print(fmt.red(f"  error on {attempt_label}: {exc}"), file=sys.stderr)
            if attempt == _MAX_RETRIES:
                return None
            continue

        ok, generated, err = validate_completion(seed_words, raw, wordlist, fmt)

        if ok:
            phrase = " ".join(seed_words + generated)
            print(
                fmt.dim(
                    f"{round_label} validated: "
                    f"{n_seed} seed + {len(generated)} generated = 12 ✓"
                ),
                file=sys.stderr,
            )
            return phrase
        else:
            print(
                fmt.yellow(
                    f"  validation failed ({attempt_label}): {err}\n"
                    f"  raw response: {raw!r}"
                ),
                file=sys.stderr,
            )

    print(
        fmt.red(f"{round_label} gave up after {_MAX_RETRIES} attempts."),
        file=sys.stderr,
    )
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    # argparse quirk: positional nargs="*" is always present but may be []
    # when the mutually-exclusive --words is used.
    explicit_words: list[str] = [w.strip().lower() for w in (args.seed_words or []) if w.strip()]

    # If neither branch produced words, the mutually-exclusive group would have
    # already errored.  But guard against the nargs="*" [] case when --words
    # was NOT given.
    if args.random_n is None and not explicit_words:
        parser.error("Provide seed WORD(s) or use --words N to sample randomly.")

    fmt   = _Fmt(enabled=not args.no_color)
    rounds: int = max(1, args.rounds)

    # Load BIP-39 word list once
    try:
        wordlist = load_bip39_wordlist()
    except (FileNotFoundError, ValueError) as exc:
        print(fmt.red(f"error: {exc}"), file=sys.stderr)
        sys.exit(1)

    # Validate explicit seed words against the word list
    if explicit_words:
        bad_seeds = [w for w in explicit_words if w not in wordlist]
        if bad_seeds:
            print(
                fmt.red(f"error: not valid BIP-39 words: {', '.join(bad_seeds)}"),
                file=sys.stderr,
            )
            sys.exit(1)
        if not (1 <= len(explicit_words) <= 11):
            print(
                fmt.red(f"error: supply 1–11 seed words (got {len(explicit_words)})."),
                file=sys.stderr,
            )
            sys.exit(1)

    if args.random_n is not None and not (1 <= args.random_n <= 11):
        print(
            fmt.red(f"error: --words must be between 1 and 11 (got {args.random_n})."),
            file=sys.stderr,
        )
        sys.exit(1)

    # ── Main generation loop ──────────────────────────────────────────────────
    results: list[str] = []
    failed  = 0

    try:
        for r in range(1, rounds + 1):
            # Determine seed words for this round
            if args.random_n is not None:
                seed_words = sample_seed_words(args.random_n, wordlist)
            else:
                seed_words = explicit_words

            phrase = generate_phrase(
                seed_words     = seed_words,
                wordlist       = wordlist,
                model_spec     = args.model,
                api_key_cli    = args.api_key,
                fmt            = fmt,
                show_cost      = args.show_cost,
                round_num      = r,
                total_rounds   = rounds,
            )

            if phrase is None:
                failed += 1
            else:
                results.append(phrase)

    except KeyboardInterrupt:
        print(fmt.red("\ninterrupted."), file=sys.stderr)
        sys.exit(130)

    # ── Output ────────────────────────────────────────────────────────────────
    # Only validated 12-word phrases reach stdout; everything else is stderr.
    for phrase in results:
        print(phrase)

    # Optionally write results to a file (one phrase per line, append mode).
    if results and args.output:
        out_path = Path(args.output)
        with out_path.open("a", encoding="utf-8") as fh:
            for phrase in results:
                fh.write(phrase + "\n")
        print(
            fmt.dim(f"wrote {len(results)} phrase(s) → {out_path}"),
            file=sys.stderr,
        )

    if failed:
        print(
            fmt.red(f"\n{failed}/{rounds} round(s) failed validation after {_MAX_RETRIES} retries."),
            file=sys.stderr,
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
