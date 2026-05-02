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

from .models import ProbeDetail, RankedFreeModel, PROBE_VERSION
from .store import FreeModelStore

log = logging.getLogger("ryu.freebie")

# ── Constants ────────────────────────────────────────────────────────────────

OR_MODELS_URL = "https://openrouter.ai/api/v1/models"
OR_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"

# How many models to probe in parallel.  Free endpoints share upstream compute;
# blasting all at once causes mass rate-limiting.
_DEFAULT_CONCURRENCY = 4

# Timeout for a single probe HTTP call (generous for slow free models).
_PROBE_TIMEOUT = 60.0  # seconds

# Quality probe: three short questions the model should answer correctly.
_QUALITY_QUESTIONS = [
    "What is 17 × 23?",
    "If all bloops are razzles and all razzles are lazzles, are all bloops lazzles? Answer yes or no.",
    "What is the chemical symbol for gold?",
]
_QUALITY_EXPECTED = ["391", "yes", "au"]   # lowercase fragment that must appear

# Short prompt used to measure throughput/TTFT.
_THROUGHPUT_PROMPT = (
    "Count from 1 to 20, one number per line, nothing else."
)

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
) -> tuple[list[RankedFreeModel], str]:
    """Fetch, probe, and persist the ranked free model list.

    Returns ``(ranked_models, summary_message)``.

    Args:
        api_key:     OpenRouter API key.
        concurrency: Max simultaneous probe coroutines.
        store:       FreeModelStore to persist to (creates default if None).
        progress:    Optional callback for status messages during the run.
        skip_probe:  If True, skip quality/throughput probes and just rank by
                     context length (fast, for testing or when probing is noisy).
    """
    _prog = progress or (lambda m: log.info(m))

    if store is None:
        store = FreeModelStore()

    _prog("Fetching free model list from OpenRouter…")
    raw_models = _fetch_model_list(api_key)
    if raw_models is None:
        return [], "Failed to fetch model list from OpenRouter."

    free_raw = [m for m in raw_models if _is_free(m)]
    _prog(f"Found {len(free_raw)} free models.")

    if skip_probe:
        ranked = _rank_without_probe(free_raw)
        store.save(ranked)
        return ranked, f"Ranked {len(ranked)} free models (no probe, ordered by context length)."

    _prog(f"Probing {len(free_raw)} models (concurrency={concurrency})…")
    ranked = _run_probe_sync(
        _probe_all(free_raw, api_key, concurrency=concurrency, progress=_prog)
    )

    # Sort: best composite first, then alphabetically for ties
    ranked.sort(key=lambda m: (-m.composite_score, m.id))
    store.save(ranked)

    n_ok = sum(1 for m in ranked if m.probe.responded)
    msg = (
        f"Ranked {len(ranked)} free models: "
        f"{n_ok} responded, {len(ranked) - n_ok} timed-out/failed. "
        f"Top model: {ranked[0].id if ranked else 'none'}"
    )
    _prog(msg)
    return ranked, msg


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
    pricing = raw.get("pricing", {}) or {}
    try:
        prompt_p = float(pricing.get("prompt", 1) or 1)
        completion_p = float(pricing.get("completion", 1) or 1)
    except (TypeError, ValueError):
        return False
    return prompt_p == 0.0 and completion_p == 0.0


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
        m.composite_score = ctx_score * 0.5   # rough proxy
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
            progress(f"  [{done[0]+1}/{total}] Probing {model.id}…")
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
    """Ask three questions and heuristically score the answers.

    We avoid calling a separate LLM judge (which would cost money / quota) and
    instead do simple keyword matching for well-defined correct answers.  A full
    judge pass can be added later by extending this function.
    """
    detail = ProbeDetail()
    messages = [
        {
            "role": "user",
            "content": (
                "Answer each question concisely on its own line:\n"
                + "\n".join(f"{i+1}. {q}" for i, q in enumerate(_QUALITY_QUESTIONS))
            ),
        }
    ]
    try:
        payload = {
            "model": model_id,
            "messages": messages,
            "max_tokens": 100,
            "temperature": 0,
        }
        resp_text, _ = await _post_chat(api_key, payload)
        detail.responded = True
        lines = [ln.strip().lower() for ln in resp_text.splitlines() if ln.strip()]
        # Try to match each expected answer to any response line
        score = 0.0
        responses = []
        for expected, q in zip(_QUALITY_EXPECTED, _QUALITY_QUESTIONS):
            matched = any(expected in line for line in lines)
            score += 10.0 / len(_QUALITY_EXPECTED) if matched else 0.0
            responses.append(resp_text[:120])
        detail.quality_raw = round(score, 2)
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
            async with client.stream("POST", OR_CHAT_URL, json=payload, headers=headers) as resp:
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
                        .get("content", "") or ""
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
