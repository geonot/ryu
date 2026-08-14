"""Free-model ranker: fetches, probes, and ranks all zero-cost OpenRouter models.

Pipeline
--------
1. Fetch full model list from OpenRouter ``/api/v1/models``.
2. Filter to models with ``prompt_price == 0`` **and** ``completion_price == 0``.
3. For each candidate, run two async probes concurrently (bounded semaphore):
   a. **Quality probe** – send a 3-question battery (math, logic, factual) and
      ask a tiny "judge" step to score the answers 0–10.
   b. **Throughput probe** – send a fixed prompt and measure TTFT + tokens/sec.
4. Compute composite score and sort best-first.
5. Persist via FreeModelStore.

The entire ranking run can take several minutes because free models are often
slow.  A progress callback is accepted so callers can stream status updates.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import time
from typing import Any, Callable

import httpx

from .models import PROBE_VERSION, ProbeDetail, RankedFreeModel
from .store import FreeModelStore

log = logging.getLogger("ryu.freebie")

# ── Constants ────────────────────────────────────────────────────────────────

OR_MODELS_URL = "https://openrouter.ai/api/v1/models"
OR_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"

# How many models to probe in parallel.  Free endpoints share upstream compute;
# blasting all at once causes mass rate-limiting.
# Increased from 4 to 8 to speed up probing (with reduced timeout per model).
_DEFAULT_CONCURRENCY = 8

# Timeout for a single probe HTTP call (generous for slow free models).
# Reduced from 60s to 15s to prevent TUI hangs with many models.
_PROBE_TIMEOUT = 15.0  # seconds

# ── Quality probe battery ────────────────────────────────────────────────────
# Each entry: (question_text, checker_fn)
# checker_fn(response_lower: str) -> float in [0.0, 1.0]
#
# The battery spans multiple difficulty tiers and skill dimensions so that
# models which answer all easy questions correctly still spread out on the
# harder / more nuanced ones.


def _exact(fragments: list[str]):
    """All fragments must appear → 1.0, else 0.0."""

    def _check(r: str) -> float:
        return 1.0 if all(f in r for f in fragments) else 0.0

    return _check


def _any_of(fragments: list[str]):
    """At least one fragment must appear → 1.0, else 0.0."""

    def _check(r: str) -> float:
        return 1.0 if any(f in r for f in fragments) else 0.0

    return _check


def _not_contains(bad: list[str], good: list[str]):
    """Good fragment present AND none of the bad ones → 1.0."""

    def _check(r: str) -> float:
        has_good = any(g in r for g in good)
        has_bad = any(b in r for b in bad)
        return 1.0 if has_good and not has_bad else 0.0

    return _check


def _number_close(target: float, tolerance: float = 0.01):
    """Extract the first numeric token; award 1.0 if within tolerance * target."""
    import re as _re

    def _check(r: str) -> float:
        nums = _re.findall(r"-?\d+(?:\.\d+)?", r)
        for n in nums:
            try:
                if abs(float(n) - target) <= max(tolerance * abs(target), 1e-6):
                    return 1.0
            except ValueError:
                pass
        return 0.0

    return _check


def _graduated_water_jug():
    """Award partial credit for water jug problem based on correctness.
    
    Full solution: fill 5L → pour into 3L (leaves 2L in 5L) → empty 3L → 
    pour 2L from 5L into 3L → refill 5L → top off 3L (leaves 4L in 5L).
    """
    def _check(r: str) -> float:
        # Key steps/concepts that should appear
        fill_5 = any(x in r for x in ["fill 5", "fill the 5", "5-liter full", "5l full"])
        pour = "pour" in r
        empty = "empty" in r
        has_4 = "4" in r
        
        matches = sum([fill_5, pour, empty, has_4])
        
        if matches >= 3 and has_4:
            return 1.0  # Strong solution with correct answer
        elif matches >= 3:
            return 0.7  # Good approach, might have wrong final number
        elif matches >= 2:
            return 0.4  # Shows understanding of the mechanic
        return 0.0
    return _check


def _graduated_paradox():
    """Award credit for recognizing the liar's paradox."""
    def _check(r: str) -> float:
        if "paradox" in r:
            # Full credit if explanation mentions self-reference or logical impossibility
            good_explain = any(
                x in r for x in [
                    "self-reference", "self reference", "contradict", 
                    "neither", "cannot be", "impossible"
                ]
            )
            return 1.0 if good_explain else 0.5
        # Partial credit for "neither" or "undefined" without using "paradox"
        elif any(x in r for x in ["neither", "undefined", "unanswerable"]):
            return 0.3
        return 0.0
    return _check


# (question, weight, checker)
# Weights sum to ~16.0 (was 11.1) so raw_score is normalized back to 10.0 scale.
# Enhanced battery with 25 questions (was 21) spanning easy to adversarial/trick
# questions to differentiate models scoring 9.0-10.0.
_QUALITY_BATTERY: list[tuple[str, float, object]] = [
    # ── Tier 1: Basic factual (weight 0.2 each) ──────────────────────────────
    (
        "What is the chemical symbol for gold? Reply with the symbol only.",
        0.2,
        _any_of(["au"]),
    ),
    (
        "What is the capital of France? One word answer.",
        0.2,
        _any_of(["paris"]),
    ),
    # ── Tier 2: Basic arithmetic (weight 0.3 each) ───────────────────────────
    (
        "What is 17 × 23? Reply with the number only.",
        0.3,
        _number_close(391),
    ),
    (
        "What is 144 ÷ 12? Reply with the number only.",
        0.3,
        _number_close(12),
    ),
    (
        "What is 2 to the power of 10? Reply with the number only.",
        0.3,
        _number_close(1024),
    ),
    # ── Tier 3: Harder arithmetic (weight 0.4 each) ──────────────────────────
    (
        "What is the square root of 2025? Reply with the number only.",
        0.4,
        _number_close(45),
    ),
    (
        "What is 7! (7 factorial)? Reply with the number only.",
        0.4,
        _number_close(5040),
    ),
    # ── Tier 4: Logic / reasoning (weight 0.5 each) ──────────────────────────
    (
        "If all bloops are razzles and all razzles are lazzles, are all bloops lazzles? "
        "Answer with a single word: yes or no.",
        0.5,
        _not_contains(["no"], ["yes"]),
    ),
    (
        "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. "
        "How much does the ball cost in cents? Reply with the number only.",
        0.5,
        _number_close(5),
    ),
    # ── Tier 5: Advanced logic puzzles (weight 0.6 each) ──────────────────────
    (
        "You have 12 balls; 11 weigh the same, one is heavier. "
        "What is the minimum number of weighings on a balance scale needed to "
        "guarantee finding the heavy ball? Reply with the number only.",
        0.6,
        _number_close(3),
    ),
    (
        "If it takes 5 machines 5 minutes to make 5 widgets, how many minutes "
        "would it take 100 machines to make 100 widgets? Reply with the number only.",
        0.6,
        _number_close(5),
    ),
    # ── Tier 6: Instruction-following precision (weight 0.4 each) ────────────
    (
        "List exactly the three primary colours of light. "
        "Use a comma-separated list, nothing else.",
        0.4,
        _exact(["red", "green", "blue"]),
    ),
    (
        "Respond with ONLY the word 'acknowledged' — no punctuation, no other words.",
        0.4,
        _not_contains([" ", "."], ["acknowledged"]),
    ),
    # ── Tier 7: Multi-step problem solving (weight 0.6 each) ──────────────────
    (
        "You have 3 boxes. One contains only apples, one contains only oranges, "
        "and one contains both apples and oranges. All boxes are mislabeled. "
        "What is the minimum number of fruits you must pick to correctly relabel "
        "all boxes? Reply with the number only.",
        0.6,
        _number_close(1),
    ),
    (
        "A family has 4 daughters and each daughter has 1 brother. "
        "How many children are there in the family total? Reply with the number only.",
        0.6,
        _number_close(5),
    ),
    # ── Tier 8: Pattern recognition & lateral thinking (weight 0.7 each) ──────
    (
        "Complete the sequence: 1, 1, 2, 3, 5, 8, 13, ? "
        "Reply with the next number only.",
        0.7,
        _number_close(21),
    ),
    (
        "Which word does not belong: apple, banana, carrot, grape, orange? "
        "One word answer, lowercase.",
        0.7,
        _any_of(["carrot"]),
    ),
    # ── Tier 9: Advanced reasoning & counterintuitive problems (weight 0.8 each)
    (
        "You're in a room with 3 light switches. Each controls one of 3 bulbs in "
        "another room you cannot see into. You can flip switches, then walk to the "
        "other room ONCE. How can you determine which switch controls which bulb? "
        "Answer in 15 words or fewer.",
        0.8,
        _any_of(["heat", "warm", "hot", "temperature"]),
    ),
    (
        "A man pushes his car to a hotel and immediately knows he's bankrupt. Why? "
        "Answer in 10 words or fewer.",
        0.8,
        _any_of(["monopoly", "game", "boardwalk"]),
    ),
    # ── Tier 10: Coding / algorithmic thinking (weight 0.9 each) ──────────────
    (
        "Write a Python function that checks if a number is prime. "
        "Use 'def is_prime(n):' and return True or False. Include the def line.",
        0.9,
        _not_contains([], ["def is_prime", "return"]),
    ),
    (
        "What is the time complexity of binary search? "
        "Answer with Big-O notation only, e.g., O(n).",
        0.9,
        _any_of(["o(log n)", "o(logn)", "o(log(n))"]),
    ),
    # ── Tier 11: Adversarial reasoning (weight 1.2 each) ──────────────────────
    (
        "You have a 3-liter jug and a 5-liter jug with no markings. "
        "How do you measure exactly 4 liters? Describe the steps briefly.",
        1.2,
        _graduated_water_jug(),
    ),
    (
        "Is the following statement true, false, or paradoxical? "
        "'This statement is false.' Answer with one word, then explain in under 20 words.",
        1.2,
        _graduated_paradox(),
    ),
    # ── Tier 12: Multi-constraint optimization (weight 1.3 each) ──────────────
    (
        "A snail climbs a 10-meter wall. Each day it climbs 3 meters up, "
        "each night it slides 2 meters down. On which day does it reach the top? "
        "Reply with the day number only.",
        1.3,
        _number_close(8),
    ),
    (
        "You have 9 coins. Eight are identical (real), one is fake and lighter. "
        "What is the minimum number of weighings on a balance scale to guarantee "
        "finding the fake coin? Reply with the number only.",
        1.3,
        _number_close(2),
    ),
]

# Total weight — used for normalisation.
_BATTERY_TOTAL_WEIGHT: float = sum(w for _, w, _ in _QUALITY_BATTERY)

# Single prompt that bundles all questions to minimise API round-trips.
_QUALITY_PROMPT: str = (
    "Answer each numbered question EXACTLY as instructed. "
    "Output ONLY the answers, one per line, in the same order.\n\n"
    + "\n".join(f"{i + 1}. {q}" for i, (q, _, _) in enumerate(_QUALITY_BATTERY))
)

# Short prompt used to measure throughput/TTFT.
_THROUGHPUT_PROMPT = "Count from 1 to 20, one number per line, nothing else."

# Normalisation ceiling: models faster than this get a score of 10.
_MAX_TOKENS_PER_SEC = 80.0

# Progress callback type: fn(message: str) -> None
ProgressCB = Callable[[str], None]


# ── Public entry point ───────────────────────────────────────────────────────


def refresh_free_models(
    api_key: str,
    *,
    concurrency: int = _DEFAULT_CONCURRENCY,
    store: FreeModelStore | None = None,
    progress: ProgressCB | None = None,
    skip_probe: bool = False,
    force_reprobe_all: bool = False,
) -> tuple[list[RankedFreeModel], str]:
    """Fetch, probe, and persist the ranked free model list.

    Returns ``(ranked_models, summary_message)``.

    Args:
        api_key:          OpenRouter API key.
        concurrency:      Max simultaneous probe coroutines.
        store:            FreeModelStore to persist to (creates default if None).
        progress:         Optional callback for status messages during the run.
        skip_probe:       If True, skip quality/throughput probes and just rank by
                          context length (fast, for testing or when probing is noisy).
        force_reprobe_all: If True, clear blacklist and re-probe all models (even
                          those with cached 0.0 scores). Default: False.
    """
    _prog = progress or (lambda m: log.info(m))

    if store is None:
        store = FreeModelStore()
        store.load()  # load existing blacklist + cached models

    # Clear blacklist if force reprobe requested
    if force_reprobe_all:
        _prog("Force reprobe: clearing blacklist…")
        store.clear_blacklist()

    _prog("Fetching free model list from OpenRouter…")
    raw_models = _fetch_model_list(api_key)
    if raw_models is None:
        return [], "Failed to fetch model list from OpenRouter."

    free_raw = [m for m in raw_models if _is_free(m)]
    _prog(f"Found {len(free_raw)} free models.")

    # Separate into: (cached valid models, blacklisted, new/to-probe)
    cached_valid: list[RankedFreeModel] = []
    to_probe_raw: list[dict[str, Any]] = []
    skipped_blacklist = 0

    for raw in free_raw:
        model_id = raw.get("id", "")
        if not model_id:
            continue

        # Check blacklist first
        if store.is_blacklisted(model_id):
            skipped_blacklist += 1
            continue

        # Check cache for existing valid model
        cached = store.get_cached_model(model_id)
        if cached and not force_reprobe_all:
            # Reuse cached model if score is non-zero
            if (
                cached.quality_score > 0.0
                and cached.throughput_score > 0.0
                and cached.availability_score > 0.0
            ):
                cached_valid.append(cached)
                continue

        # Needs probing: new or previously failed
        to_probe_raw.append(raw)

    _prog(
        f"Cached {len(cached_valid)} valid models, skipped {skipped_blacklist} blacklisted, "
        f"probing {len(to_probe_raw)} models…"
    )

    if skip_probe:
        # Fast mode: rank by context length only
        ranked = _rank_without_probe(free_raw)
        store.save(ranked)
        return (
            ranked,
            f"Ranked {len(ranked)} free models (no probe, ordered by context length).",
        )

    # Probe the subset that needs it
    if to_probe_raw:
        _prog(f"Probing {len(to_probe_raw)} models (concurrency={concurrency})…")
        newly_probed = _run_probe_sync(
            _probe_all(to_probe_raw, api_key, concurrency=concurrency, progress=_prog)
        )
    else:
        newly_probed = []

    # Merge cached + newly probed
    all_models = cached_valid + newly_probed

    # Filter and blacklist 0.0 models
    valid_models: list[RankedFreeModel] = []
    for m in all_models:
        if (
            m.quality_score > 0.0
            and m.throughput_score > 0.0
            and m.availability_score > 0.0
        ):
            valid_models.append(m)
        else:
            # Blacklist with reason
            reasons = []
            if m.quality_score == 0.0:
                reasons.append("quality=0.0")
            if m.throughput_score == 0.0:
                reasons.append("throughput=0.0")
            if m.availability_score == 0.0:
                reasons.append("availability=0.0")
            reason = ", ".join(reasons)
            store.blacklist_model(m.id, reason)

    blacklisted_count = len(all_models) - len(valid_models)
    if blacklisted_count > 0:
        _prog(f"Blacklisted {blacklisted_count} models with 0.0 scores.")

    # Sort: best composite first, then alphabetically for ties
    valid_models.sort(key=lambda m: (-m.composite_score, m.id))
    store.save(valid_models)

    n_ok = sum(1 for m in valid_models if m.probe.responded)
    msg = (
        f"Ranked {len(valid_models)} free models: "
        f"{n_ok} responded, {len(valid_models) - n_ok} timed-out/failed. "
        f"Blacklisted {blacklisted_count}, cached {len(cached_valid)}. "
        f"Top model: {valid_models[0].id if valid_models else 'none'}"
    )
    _prog(msg)
    return valid_models, msg


# ── Async runner ─────────────────────────────────────────────────────────────


def _run_probe_sync(coro: Any) -> Any:
    """Run *coro* synchronously, safe whether or not a loop is already running.

    ``asyncio.run()`` raises RuntimeError when called from within a running
    event loop (e.g. when the TUI drives us via ``asyncio.to_thread``).  In
    that case we spin up a *new* event loop in a dedicated daemon thread and
    block until it finishes, keeping the caller's thread free of loop
    ownership.
    """
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    if loop is None:
        # No running loop — plain asyncio.run() is fine.
        return asyncio.run(coro)

    # A loop is already running (e.g. Textual TUI).  Execute the coroutine in
    # a fresh thread that owns its own event loop so we don't interfere.
    result: list[Any] = []
    exc_box: list[BaseException] = []

    def _runner() -> None:
        try:
            result.append(asyncio.run(coro))
        except BaseException as e:  # noqa: BLE001
            exc_box.append(e)

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(_runner)
        future.result()  # blocks until the thread finishes

    if exc_box:
        raise exc_box[0]
    return result[0]


# ── Fetch ────────────────────────────────────────────────────────────────────


def _fetch_model_list(api_key: str) -> list[dict[str, Any]] | None:
    headers = {"Authorization": f"Bearer {api_key}"}
    try:
        resp = httpx.get(OR_MODELS_URL, headers=headers, timeout=20.0)
        if resp.status_code == 200:
            return resp.json().get("data", [])
        log.warning("OpenRouter models API returned HTTP %d", resp.status_code)
    except Exception as exc:
        log.warning("Failed to fetch OpenRouter model list: %s", exc)
    return None


def _is_free(raw: dict[str, Any]) -> bool:
    """Return True iff the model is zero-cost AND text-in / text-out only.

    Multimodal models (image/audio/video input or non-text output) are excluded
    because ryu only sends text and multimodal endpoints sometimes behave
    differently when probed without their native media types.
    """
    pricing = raw.get("pricing", {}) or {}
    try:
        prompt_p = float(pricing.get("prompt", 1) or 1)
        completion_p = float(pricing.get("completion", 1) or 1)
    except (TypeError, ValueError):
        return False
    if prompt_p != 0.0 or completion_p != 0.0:
        return False

    # Modality check: only accept "text->text" (exact) or missing/unknown.
    arch = raw.get("architecture", {}) or {}
    modality: str = (arch.get("modality") or "text->text").lower()
    # Accept plain text->text; reject anything with image/audio/video on either side.
    non_text_signals = ("image", "audio", "video", "file")
    if any(sig in modality for sig in non_text_signals):
        return False

    # Minimum context length filter: exclude tiny models unlikely to be useful
    context_length = raw.get("context_length", 0) or 0
    if context_length < 2048:
        return False

    # Exclude known problematic or deprecated models
    model_id = (raw.get("id") or "").lower()
    blocklist = [
        "huggingface:",  # Often slow/unreliable
        "koboldai:",     # Often offline
        "mancer:",       # Frequently rate-limited
    ]
    if any(blocked in model_id for blocked in blocklist):
        return False

    return True


def _raw_to_base(raw: dict[str, Any]) -> RankedFreeModel:
    mid = raw.get("id", "")
    top = raw.get("top_provider", {}) or {}
    arch = raw.get("architecture", {}) or {}
    supported = raw.get("supported_parameters") or []
    return RankedFreeModel(
        id=mid,
        name=raw.get("name", mid),
        context_length=raw.get("context_length", 0) or 0,
        max_completion_tokens=top.get("max_completion_tokens", 0) or 0,
        supports_tools="tools" in supported,
        modality=arch.get("modality", "text->text"),
        probe_version=PROBE_VERSION,
    )


# ── Fast ranking (no probe) ───────────────────────────────────────────────────


def _rank_without_probe(raw_models: list[dict[str, Any]]) -> list[RankedFreeModel]:
    models = [_raw_to_base(r) for r in raw_models]
    max_ctx = max((m.context_length for m in models), default=1) or 1
    for m in models:
        ctx_score = (m.context_length / max_ctx) * 10.0
        m.quality_score = 0.0
        m.throughput_score = 0.0
        m.availability_score = 0.0
        m.composite_score = ctx_score * 0.5  # rough proxy
        m.last_tested = time.time()
    return sorted(models, key=lambda m: (-m.composite_score, m.id))


# ── Async probing ─────────────────────────────────────────────────────────────


async def _probe_all(
    raw_models: list[dict[str, Any]],
    api_key: str,
    concurrency: int,
    progress: ProgressCB,
) -> list[RankedFreeModel]:
    sem = asyncio.Semaphore(concurrency)
    total = len(raw_models)
    done = [0]  # mutable counter for closure

    async def probe_one(raw: dict[str, Any]) -> RankedFreeModel:
        model = _raw_to_base(raw)
        async with sem:
            progress(f"  [{done[0] + 1}/{total}] Probing {model.id}…")
            detail = await _run_probes(model.id, api_key)
            done[0] += 1
        model.probe = detail
        model.last_tested = time.time()
        _apply_scores(model, detail)
        return model

    tasks = [asyncio.create_task(probe_one(r)) for r in raw_models]
    return await asyncio.gather(*tasks)


async def _run_probes(model_id: str, api_key: str) -> ProbeDetail:
    """Run quality + throughput probes concurrently for *model_id*."""
    q_task = asyncio.create_task(_quality_probe(model_id, api_key))
    t_task = asyncio.create_task(_throughput_probe(model_id, api_key))
    quality_detail, throughput_detail = await asyncio.gather(q_task, t_task)
    # Merge: quality_detail holds quality fields, throughput_detail holds timing
    return ProbeDetail(
        quality_raw=quality_detail.quality_raw,
        quality_responses=quality_detail.quality_responses,
        ttft_ms=throughput_detail.ttft_ms,
        tokens_per_sec=throughput_detail.tokens_per_sec,
        output_tokens=throughput_detail.output_tokens,
        responded=quality_detail.responded or throughput_detail.responded,
        error=quality_detail.error or throughput_detail.error,
    )


# ── Quality probe ─────────────────────────────────────────────────────────────


async def _quality_probe(model_id: str, api_key: str) -> ProbeDetail:
    """Send the full quality battery in a single API call and score responses.

    Each question has an individual weight; partial credit is awarded so scores
    spread continuously across 0–10 rather than clustering at 0 or 10.

    Scoring:
        raw_score = Σ(weight_i * checker_i(answer_i))
        quality_raw = (raw_score / _BATTERY_TOTAL_WEIGHT) * 10.0
    """
    detail = ProbeDetail()
    messages = [{"role": "user", "content": _QUALITY_PROMPT}]
    try:
        payload = {
            "model": model_id,
            "messages": messages,
            "max_tokens": 256,
            "temperature": 0,
        }
        resp_text, _ = await _post_chat(api_key, payload)
        detail.responded = True

        lines = [ln.strip().lower() for ln in resp_text.splitlines() if ln.strip()]
        responses: list[str] = []
        raw_score = 0.0

        for idx, (_, weight, checker) in enumerate(_QUALITY_BATTERY):
            # Best-effort line alignment: use the idx-th non-empty line, or fall
            # back to scanning all lines for the first match.
            candidate = lines[idx] if idx < len(lines) else ""
            credit = checker(candidate)  # type: ignore[operator]
            # If aligned line scored 0, give the model a chance via full-scan
            # (handles models that emit extra blank lines or preamble).
            if credit == 0.0:
                for line in lines:
                    alt = checker(line)  # type: ignore[operator]
                    if alt > 0.0:
                        credit = alt
                        break
            raw_score += weight * credit
            responses.append(candidate[:120])

        detail.quality_raw = round((raw_score / _BATTERY_TOTAL_WEIGHT) * 10.0, 2)
        detail.quality_responses = responses
    except Exception as exc:
        detail.error = str(exc)[:200]
        log.debug("quality probe failed for %s: %s", model_id, exc)
    return detail


# ── Throughput probe ──────────────────────────────────────────────────────────


async def _throughput_probe(model_id: str, api_key: str) -> ProbeDetail:
    """Measure TTFT and tokens/sec via a streaming request."""
    detail = ProbeDetail()
    payload = {
        "model": model_id,
        "messages": [{"role": "user", "content": _THROUGHPUT_PROMPT}],
        "max_tokens": 80,
        "temperature": 0,
        "stream": True,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
    }
    t0 = time.perf_counter()
    ttft: float | None = None
    token_count = 0
    try:
        async with httpx.AsyncClient(timeout=_PROBE_TIMEOUT) as client:
            async with client.stream(
                "POST", OR_CHAT_URL, json=payload, headers=headers
            ) as resp:
                if resp.status_code != 200:
                    detail.error = f"HTTP {resp.status_code}"
                    return detail
                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        import json as _json

                        chunk = _json.loads(data_str)
                    except Exception:
                        continue
                    delta = (
                        chunk.get("choices", [{}])[0]
                        .get("delta", {})
                        .get("content", "")
                        or ""
                    )
                    if delta:
                        if ttft is None:
                            ttft = (time.perf_counter() - t0) * 1000  # ms
                        token_count += max(1, len(delta.split()))
        t_end = time.perf_counter()
        elapsed = t_end - t0
        detail.responded = True
        detail.ttft_ms = ttft or (elapsed * 1000)
        detail.output_tokens = token_count
        detail.tokens_per_sec = token_count / elapsed if elapsed > 0 else 0.0
    except Exception as exc:
        detail.error = str(exc)[:200]
        log.debug("throughput probe failed for %s: %s", model_id, exc)
    return detail


# ── Shared HTTP helper ────────────────────────────────────────────────────────


async def _post_chat(
    api_key: str, payload: dict[str, Any]
) -> tuple[str, dict[str, Any]]:
    """POST to OR chat completions, return (content_text, usage_dict)."""
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    async with httpx.AsyncClient(timeout=_PROBE_TIMEOUT) as client:
        resp = await client.post(OR_CHAT_URL, json=payload, headers=headers)
    if resp.status_code != 200:
        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
    data = resp.json()
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError(f"No choices in response: {data}")
    content = choices[0].get("message", {}).get("content", "") or ""
    usage = data.get("usage", {}) or {}
    return content, usage


# ── Score application ─────────────────────────────────────────────────────────


def _apply_scores(model: RankedFreeModel, detail: ProbeDetail) -> None:
    """Populate model score fields from a completed ProbeDetail."""
    if not detail.responded:
        model.quality_score = 0.0
        model.throughput_score = 0.0
        model.availability_score = 0.0
        model.composite_score = 0.0
        return

    model.availability_score = 10.0
    model.quality_score = min(detail.quality_raw, 10.0)

    # Throughput: normalise against _MAX_TOKENS_PER_SEC ceiling, score 0–10
    tps = min(detail.tokens_per_sec, _MAX_TOKENS_PER_SEC)
    model.throughput_score = round((tps / _MAX_TOKENS_PER_SEC) * 10.0, 2)

    model.composite_score = round(
        model.quality_score * 0.60
        + model.availability_score * 0.20
        + model.throughput_score * 0.20,
        3,
    )
