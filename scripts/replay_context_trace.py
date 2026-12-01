#!/usr/bin/env python3
"""Replay a Ryu trace under the append-only + budget-triggered compaction policy.

Reads ``api_call`` records (``input_tokens`` uncached, ``cache_read_tokens``,
``cache_write_tokens``) and ``context_evict`` tool calls, then compares what the
session actually billed with a simulation where history is never edited below
the trigger and is reset to a summary once it crosses it.

Model (deliberately simple, every constant is a flag):

* growth per call = rise in billed prompt between consecutive calls; a drop
  (an eviction or a compaction) contributes 0 growth because append-only keeps
  that content.
* every call reads the previous prompt from cache and pays fresh only for the
  growth; the first call after a compaction pays the whole prompt fresh.
* compaction fires when the prompt would exceed ``trigger``: one extra summary
  call (whole prompt as cache read + ``--summary`` output tokens) and a reset to
  ``base + summary``.
* billed units = fresh + cache_write * write_price + cache_read * read_price.
* ``--rederive F``: after a compaction the model re-reads a fraction F of the
  discarded history (files it still needs). That much is added back to the
  prompt, paid fresh, on the first call after the reset. With F=0 the model
  charges nothing for re-derivation and is therefore biased toward low
  triggers; sweep F before trusting a low ``--at``.

Usage: ``python scripts/replay_context_trace.py TRACE.jsonl [--window 200000 ...]``
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load(path: Path) -> tuple[list[dict], int]:
    api, evictions = [], 0
    for line in path.read_text().splitlines():
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if rec.get("kind") == "api_call":
            api.append(rec)
        elif rec.get("kind") == "tool_call" and rec.get("name") == "context_evict":
            evictions += 1
    return api, evictions


def prompt_of(rec: dict) -> int:
    return int(rec.get("input_tokens", 0)) + int(rec.get("cache_read_tokens", 0)) + int(rec.get("cache_write_tokens", 0))


def simulate(
    prompts: list[int], trigger: int, base: int, summary: int, read: float, rederive: float = 0.0
) -> dict:
    billed = raw = 0.0
    compactions = 0
    current = 0
    cold = True
    prev_actual = None
    for p in prompts:
        growth = p if prev_actual is None else max(0, p - prev_actual)
        prev_actual = p
        nxt = current + growth
        if current and nxt > trigger:
            billed += current * read + summary
            raw += current
            compactions += 1
            refetched = int(rederive * max(0, current - base))
            current, cold = base + summary + refetched, True
            nxt = current + growth
        if cold:
            billed += nxt
            cold = False
        else:
            billed += current * read + growth
        raw += nxt
        current = nxt
    return {"billed": billed, "raw": raw, "compactions": compactions}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("trace", type=Path)
    ap.add_argument("--window", type=int, default=200_000)
    ap.add_argument("--reserve", type=int, default=16_000, help="output reserve after the max_tokens clamp")
    ap.add_argument("--old-reserve", type=int, default=64_000)
    ap.add_argument("--at", type=float, default=0.80)
    ap.add_argument("--summary", type=int, default=2_000)
    ap.add_argument("--read-price", type=float, default=0.10)
    ap.add_argument("--write-price", type=float, default=1.25)
    ap.add_argument("--rederive", type=float, default=0.0, help="fraction of discarded history re-read after a compaction")
    ap.add_argument("--sweep", action="store_true", help="print billed units across trigger fractions")
    args = ap.parse_args()

    api, evictions = load(args.trace)
    prompts = [prompt_of(r) for r in api]
    fresh = sum(int(r.get("input_tokens", 0)) for r in api)
    read = sum(int(r.get("cache_read_tokens", 0)) for r in api)
    write = sum(int(r.get("cache_write_tokens", 0)) for r in api)
    actual_billed = fresh + write * args.write_price + read * args.read_price
    base = min(prompts) if prompts else 0

    print(f"calls {len(api)}  evictions {evictions}  max prompt {max(prompts):,}  baseline {base:,}")
    print(f"actual: raw prompt {sum(prompts):,}  billed units {actual_billed:,.0f}  (read share {read / max(1, sum(prompts)):.2%})")
    for label, reserve in (("old reserve", args.old_reserve), ("clamped reserve", args.reserve)):
        usable = args.window - reserve
        trigger = int(usable * args.at)
        sim = simulate(prompts, trigger, base, args.summary, args.read_price, args.rederive)
        cut = 1 - sim["billed"] / actual_billed if actual_billed else 0.0
        print(
            f"append-only, {label} {reserve:,}: usable {usable:,} trigger {trigger:,}  "
            f"compactions {sim['compactions']}  raw prompt {sim['raw']:,.0f}  "
            f"billed units {sim['billed']:,.0f}  ({cut:.1%} below actual)"
        )
    if args.sweep:
        usable = args.window - args.reserve
        print(f"sweep (reserve {args.reserve:,}, rederive {args.rederive:.0%}):")
        for at in (0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80):
            sim = simulate(prompts, int(usable * at), base, args.summary, args.read_price, args.rederive)
            cut = 1 - sim["billed"] / actual_billed if actual_billed else 0.0
            print(f"  at {at:.2f}: compactions {sim['compactions']:>3}  billed {sim['billed']:>12,.0f}  ({cut:.1%} below actual)")


if __name__ == "__main__":
    main()
