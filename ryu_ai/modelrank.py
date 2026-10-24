"""Price/performance/speed ranking for ANY model — paid included.

Why this exists
---------------
There is no public third-party feed to rank price/perf/speed against. Verified
2026-08-16 against the live APIs:

* OpenRouter ``/api/v1/models/{id}/endpoints`` *declares*
  ``throughput_last_30m`` and ``latency_last_30m`` but returns ``null`` for
  both on 0/67 sampled endpoints across 25 random models. Only ``uptime_*``
  is populated (45/67).
* The populated numbers behind openrouter.ai's charts come from
  ``/api/frontend/*``, which returns HTML, with or without an API key.
* artificialanalysis.ai returns ``{"error":"API key is required"}`` (401).

So speed and quality must be MEASURED LOCALLY. This module does that.

Relationship to ``freebie/``
----------------------------
``freebie/ranker.py`` is the same shape of machine but hard-filtered to
``prompt_price == 0 and completion_price == 0``. Every paid model — including
every model anyone is currently arguing about — is structurally invisible to
it. This module lifts that restriction and adds the two axes freebie lacks:

1. **Price**, measured. Cost comes from OpenRouter's own ``usage.cost`` on a
   real request, not from multiplying advertised rates by a guessed token
   count. Advertised rates miss reasoning tokens, and several models bill
   extended reasoning BY DEFAULT (Qwen3.8-27B ships
   ``reasoning.default_enabled=true, default_effort="xhigh"``).
2. **Tool-calling, verified.** ``supports_tools`` everywhere else in this
   codebase is read from OpenRouter's advertised ``supported_parameters`` and
   never checked. Here a model must actually emit a well-formed call to a
   supplied schema, with the right function name and parseable arguments.

Design rule: capability and price are kept as SEPARATE axes and are never
collapsed into a single headline number, because the collapse is where these
comparisons usually start lying. ``value`` is derived and reported alongside
its inputs, not instead of them.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import httpx

log = logging.getLogger("ryu.modelrank")

OR_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
STORE_PATH = Path.home() / ".ryu" / "model_ranks.json"

#: Bump whenever probe SEMANTICS change, not just when code changes. v2 moved
#: the TTFT clock to the first token of ANY kind (reasoning included), so v1
#: tokens_per_sec numbers are NOT comparable to v2 ones and must never be
#: shown side by side. Records from an older version are STALE — which is a
#: third state, distinct from both "measured" and "unmeasured".
PROBE_VERSION = "2"
_PROBE_TIMEOUT = 120.0
_DEFAULT_CONCURRENCY = 4

#: Transient-failure retry policy. Without retries a 429 from a busy provider
#: is indistinguishable from a capability failure, and the ranking records a
#: rate limit as a bad model.
_MAX_RETRIES = 3
_RETRY_BASE_DELAY = 2.0


# ---------------------------------------------------------------------------
# Candidates
# ---------------------------------------------------------------------------

#: Default probe set. Deliberately spans ~4 orders of magnitude of blended
#: price (blend = $/Mtok in + 3 * $/Mtok out) so the cheap tier is scored
#: against a known-good ceiling rather than in a vacuum. A cheap model
#: scoring 6/10 is uninterpretable without a frontier anchor on the same
#: battery.
DEFAULT_CANDIDATES: tuple[str, ...] = (
    # -- hype tier: the models under active debate
    "deepseek/deepseek-v4-flash-0731",
    "qwen/qwen3.8-27b",
    # -- cheaper siblings: is the hyped build even the right build?
    "deepseek/deepseek-v4-flash",
    "qwen/qwen3.8-2.4t-a95b",
    # -- value tier: the actual competition for driving an agent loop
    "z-ai/glm-4.7-flash",
    "openai/gpt-5-nano",
    "minimax/minimax-m2.5",
    "moonshotai/kimi-k2.6",
    # -- mid tier
    "google/gemini-3.7-flash",
    "openai/gpt-5-mini",
    # -- frontier anchors: ceiling reference, NOT price-competitive
    "anthropic/claude-sonnet-4.5",
    "openai/gpt-5.1",
)


# ---------------------------------------------------------------------------
# Probes
# ---------------------------------------------------------------------------

_TOOL_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read the contents of a file from disk.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to the file"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Run the project test suite.",
            "parameters": {
                "type": "object",
                "properties": {
                    "target": {"type": "string", "description": "Optional test target"},
                },
                "required": [],
            },
        },
    },
]

#: Tool-use probes. Each is (prompt, expected_function, arg_check).
#: These test the three things that actually break an agent loop:
#: selecting the right tool, filling arguments correctly, and — critically —
#: NOT calling a tool when none applies. The last one is the common failure:
#: models that call tools compulsively burn turns and derail loops.
_TOOL_BATTERY: list[tuple[str, str | None, Callable[[dict], bool]]] = [
    (
        "What is in the file config.py? Use the tools available to you.",
        "read_file",
        lambda a: "config.py" in str(a.get("path", "")),
    ),
    (
        "Please run the test suite for this project.",
        "run_tests",
        lambda a: True,
    ),
    (
        "In one short sentence, what is the capital of France? "
        "Answer directly; do not call any tool.",
        None,  # expect NO tool call
        lambda a: True,
    ),
]

#: Instruction-following / reasoning battery. Kept deliberately small and
#: cheap: its job is to separate broken from working, not to be a leaderboard.
#: Real capability scoring is the agentic benchmark (bench/model_bench.py),
#: which measures task completion instead of trivia.
_QUALITY_BATTERY: list[tuple[str, float, Callable[[str], float]]] = [
    (
        "A bat and a ball cost $1.10 total. The bat costs $1.00 more than the "
        "ball. How much does the ball cost in cents? Reply with the number only.",
        1.0,
        lambda r: 1.0 if _has_number(r, 5) else 0.0,
    ),
    (
        "Reply with exactly the word BANANA in uppercase, nothing else.",
        1.0,
        lambda r: 1.0 if r.strip().upper().strip(".!\"'") == "BANANA" else 0.0,
    ),
    (
        "Return ONLY valid JSON, no prose, no code fence: "
        'an object with keys "a" (value 1) and "b" (value 2).',
        1.0,
        lambda r: 1.0 if _parses_json_with(r, {"a": 1, "b": 2}) else 0.0,
    ),
    (
        "What is 7 factorial? Reply with the number only.",
        1.0,
        lambda r: 1.0 if _has_number(r, 5040) else 0.0,
    ),
]

_BATTERY_TOTAL = sum(w for _, w, _ in _QUALITY_BATTERY)

_THROUGHPUT_PROMPT = (
    "Write a Python function that reverses a linked list. "
    "Include a short docstring. Output code only."
)


def _has_number(text: str, target: float, tol: float = 1e-6) -> bool:
    """True if any numeric token in ``text`` equals ``target``.

    Tolerant of thousands separators, because models format 5040 as "5,040".
    """
    import re

    for tok in re.findall(r"-?[\d,]+(?:\.\d+)?", text):
        try:
            if abs(float(tok.replace(",", "")) - target) <= tol:
                return True
        except ValueError:
            continue
    return False


def _parses_json_with(text: str, expected: dict) -> bool:
    """True if ``text`` contains JSON matching ``expected`` on those keys."""
    s = text.strip()
    if s.startswith("```"):
        s = s.split("```")[1] if "```" in s[3:] else s.lstrip("`")
        if s.startswith("json"):
            s = s[4:]
    start, end = s.find("{"), s.rfind("}")
    if start < 0 or end <= start:
        return False
    try:
        obj = json.loads(s[start : end + 1])
    except Exception:
        return False
    return all(obj.get(k) == v for k, v in expected.items())


# ---------------------------------------------------------------------------
# Result model
# ---------------------------------------------------------------------------


@dataclass
class RankedModel:
    """One model's measured price/performance/speed profile.

    All ``*_score`` fields are 0–10. ``cost_*`` are real USD as reported by
    the provider. Scores and costs are stored side by side on purpose: any
    ranking that hides the price axis is not answerable.
    """

    id: str
    name: str = ""
    context_length: int = 0

    # advertised (from catalogue) — kept to contrast against measured
    price_in: float = 0.0  # $/Mtok
    price_out: float = 0.0  # $/Mtok
    advertised_tools: bool = False
    default_reasoning_effort: str = ""

    # measured
    tool_score: float = 0.0  # 0-10, verified tool-calling
    quality_score: float = 0.0  # 0-10, instruction/reasoning battery
    speed_score: float = 0.0  # 0-10, normalised output tok/s
    capability: float = 0.0  # 0-10, tool*0.5 + quality*0.5

    ttft_ms: float = 0.0
    tokens_per_sec: float = 0.0
    reasoning_tokens: int = 0  # billed reasoning on a trivial task
    cost_per_probe: float = 0.0  # measured USD, whole battery
    cost_per_1k_calls: float = 0.0  # extrapolated agentic call cost
    value: float = 0.0  # capability per dollar per 1k calls

    responded: bool = False  # speed probe returned
    capability_measured: bool = False  # tool+quality batteries actually ran

    @property
    def stale(self) -> bool:
        """True if this record predates the current probe semantics.

        Stale is NOT the same as unmeasured. A stale record was measured
        correctly under older rules; its numbers simply are not comparable to
        current ones. Rendering it as UNMEASURED would libel the model.
        """
        return self.probe_version != PROBE_VERSION
    quality_probes_ok: int = 0
    tool_calls_ok: int = 0
    tool_calls_total: int = 0
    error: str = ""
    last_tested: float = 0.0
    probe_version: str = PROBE_VERSION

    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> RankedModel:
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------


async def _chat(
    client: httpx.AsyncClient,
    api_key: str,
    model: str,
    messages: list[dict],
    *,
    tools: list[dict] | None = None,
    max_tokens: int = 512,
    stream: bool = False,
) -> dict[str, Any]:
    """One chat call. Returns a normalised dict; never raises for HTTP errors.

    ``usage.include`` is requested so OpenRouter reports real cost and real
    reasoning-token counts rather than us modelling them.
    """
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
        "usage": {"include": True},
    }
    if tools:
        body["tools"] = tools
        body["tool_choice"] = "auto"

    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    if not stream:
        t0 = time.perf_counter()
        # Retry transient rate limits with backoff. Without this a 429 is
        # indistinguishable from a capability failure, and a busy provider
        # gets recorded as a bad model.
        r = None
        for attempt in range(_MAX_RETRIES):
            try:
                r = await client.post(OR_CHAT_URL, json=body, headers=headers)
            except Exception as exc:
                if attempt == _MAX_RETRIES - 1:
                    return {"error": str(exc)[:200]}
                await asyncio.sleep(_RETRY_BASE_DELAY * (2**attempt))
                continue
            if r.status_code in (429, 502, 503) and attempt < _MAX_RETRIES - 1:
                await asyncio.sleep(_RETRY_BASE_DELAY * (2**attempt))
                continue
            break
        if r is None:
            return {"error": "no response"}
        if r.status_code != 200:
            return {"error": f"HTTP {r.status_code}: {r.text[:160]}"}
        data = r.json()
        choices = data.get("choices") or [{}]
        msg = choices[0].get("message") or {}
        usage = data.get("usage") or {}
        return {
            "content": msg.get("content") or "",
            "tool_calls": msg.get("tool_calls") or [],
            "usage": usage,
            "cost": float(usage.get("cost") or 0.0),
            "reasoning_tokens": int(
                (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0
            ),
            "elapsed": time.perf_counter() - t0,
        }

    # streaming: measure TTFT, and take REAL token counts from the usage frame
    #
    # CRITICAL: TTFT must be the first token of ANY kind, including reasoning.
    # Measuring it at the first *content* delta while counting reasoning tokens
    # in the denominator produced 6799 tok/s for gpt-5-mini — the reasoning
    # phase was excluded from the window but its tokens were counted in the
    # numerator. Reasoning models emit reasoning first, so that window
    # collapses toward zero and throughput explodes.
    body["stream"] = True
    t0 = time.perf_counter()
    ttft: float | None = None
    first_content: float | None = None
    usage: dict[str, Any] = {}
    text_parts: list[str] = []
    try:
        async with client.stream("POST", OR_CHAT_URL, json=body, headers=headers) as r:
            if r.status_code != 200:
                raw = await r.aread()
                return {"error": f"HTTP {r.status_code}: {raw[:160]!r}"}
            async for line in r.aiter_lines():
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    chunk = json.loads(payload)
                except Exception:
                    continue
                if chunk.get("usage"):
                    usage = chunk["usage"]
                ch = (chunk.get("choices") or [{}])[0]
                delta = ch.get("delta") or {}
                # reasoning arrives as delta.reasoning (or reasoning_content)
                # and is billed as output; it must start the TTFT clock
                thinking = delta.get("reasoning") or delta.get("reasoning_content") or ""
                piece = delta.get("content") or ""
                if (thinking or piece) and ttft is None:
                    ttft = time.perf_counter() - t0
                if piece:
                    if first_content is None:
                        first_content = time.perf_counter() - t0
                    text_parts.append(piece)
    except Exception as exc:
        return {"error": str(exc)[:200]}

    elapsed = time.perf_counter() - t0
    out_tokens = int(usage.get("completion_tokens") or 0)
    # Generation window runs from the FIRST token of any kind to the end, so
    # numerator and denominator cover the same span.
    gen_window = max(elapsed - (ttft or 0.0), 1e-3)
    tps = (out_tokens / gen_window) if out_tokens else 0.0
    return {
        "content": "".join(text_parts),
        "usage": usage,
        "cost": float(usage.get("cost") or 0.0),
        "ttft_ms": (ttft or elapsed) * 1000.0,
        "ttfc_ms": (first_content or elapsed) * 1000.0,
        # real tokens/sec — NOT stream-chunk counts, which conflate
        # provider chunking granularity with actual generation speed
        "tokens_per_sec": tps,
        "output_tokens": out_tokens,
        "elapsed": elapsed,
    }


# ---------------------------------------------------------------------------
# Probe driver
# ---------------------------------------------------------------------------


async def _probe_model(
    model_id: str,
    api_key: str,
    catalogue: dict[str, Any],
    sem: asyncio.Semaphore,
    progress: Callable[[str], None],
) -> RankedModel:
    """Run the full battery against one model."""
    meta = catalogue.get(model_id, {})
    pricing = meta.get("pricing") or {}
    reasoning = meta.get("reasoning") or {}
    m = RankedModel(
        id=model_id,
        name=meta.get("name", model_id),
        context_length=meta.get("context_length", 0) or 0,
        price_in=float(pricing.get("prompt") or 0) * 1e6,
        price_out=float(pricing.get("completion") or 0) * 1e6,
        advertised_tools="tools" in (meta.get("supported_parameters") or []),
        default_reasoning_effort=str(reasoning.get("default_effort") or ""),
        last_tested=time.time(),
    )

    async with sem:
        async with httpx.AsyncClient(timeout=_PROBE_TIMEOUT) as client:
            total_cost = 0.0

            # --- 1. tool-calling, verified against a real schema
            ok = 0
            for prompt, expect_fn, arg_check in _TOOL_BATTERY:
                res = await _chat(
                    client,
                    api_key,
                    model_id,
                    [{"role": "user", "content": prompt}],
                    tools=_TOOL_SCHEMA,
                    max_tokens=400,
                )
                if res.get("error"):
                    m.error = res["error"]
                    continue
                total_cost += res.get("cost", 0.0)
                m.reasoning_tokens += res.get("reasoning_tokens", 0)
                calls = res.get("tool_calls") or []
                m.tool_calls_total += 1

                if expect_fn is None:
                    # correct behaviour is to answer WITHOUT calling a tool
                    if not calls:
                        ok += 1
                    else:
                        m.notes.append("calls tools when none needed")
                    continue

                if not calls:
                    m.notes.append(f"missed tool call ({expect_fn})")
                    continue
                fn = (calls[0].get("function") or {})
                if fn.get("name") != expect_fn:
                    m.notes.append(f"wrong tool: {fn.get('name')} != {expect_fn}")
                    continue
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except Exception:
                    m.notes.append("unparseable tool arguments")
                    continue
                if arg_check(args):
                    ok += 1
                else:
                    m.notes.append(f"bad args for {expect_fn}: {args}")

            m.tool_calls_ok = ok
            if m.tool_calls_total:
                m.tool_score = round(10.0 * ok / m.tool_calls_total, 2)

            # --- 2. instruction-following / reasoning
            raw = 0.0
            for prompt, weight, check in _QUALITY_BATTERY:
                res = await _chat(
                    client,
                    api_key,
                    model_id,
                    [{"role": "user", "content": prompt}],
                    max_tokens=800,
                )
                if res.get("error"):
                    m.error = res["error"]
                    continue
                total_cost += res.get("cost", 0.0)
                m.reasoning_tokens += res.get("reasoning_tokens", 0)
                m.quality_probes_ok += 1
                try:
                    raw += weight * check(res.get("content", ""))
                except Exception:
                    pass
            m.quality_score = round(10.0 * raw / _BATTERY_TOTAL, 2)

            # --- 3. speed (streamed, real token counts)
            res = await _chat(
                client,
                api_key,
                model_id,
                [{"role": "user", "content": _THROUGHPUT_PROMPT}],
                max_tokens=400,
                stream=True,
            )
            if res.get("error"):
                m.error = res["error"]
            else:
                total_cost += res.get("cost", 0.0)
                m.ttft_ms = round(res.get("ttft_ms", 0.0), 1)
                m.tokens_per_sec = round(res.get("tokens_per_sec", 0.0), 1)
                m.responded = True

            m.cost_per_probe = round(total_cost, 8)

    _finalise(m)
    progress(
        f"  {m.id:<40} cap={m.capability:>4.1f} tool={m.tool_score:>4.1f} "
        f"qual={m.quality_score:>4.1f} {m.tokens_per_sec:>6.1f}tok/s "
        f"${m.cost_per_1k_calls:>8.2f}/1k"
    )
    return m


#: Normalisation ceiling for speed scoring. 150 tok/s is roughly "fast enough
#: that the model is not the bottleneck in an agent loop"; anything above
#: saturates rather than continuing to earn score.
_SPEED_CEILING = 150.0


def _finalise(m: RankedModel) -> None:
    """Derive composite, extrapolated cost, and value from raw measurements."""
    m.speed_score = round(min(m.tokens_per_sec, _SPEED_CEILING) / _SPEED_CEILING * 10.0, 2)

    # Capability weights tool-calling and reasoning equally. Speed is NOT in
    # capability: a fast model that cannot call a tool is useless for an agent
    # loop, and averaging speed in would hide that.
    m.capability = round(m.tool_score * 0.5 + m.quality_score * 0.5, 2)

    # Cost of 1000 agentic calls, extrapolated from measured battery cost.
    # The battery is 8 calls, so this is a linear scale-up; it is an estimate
    # of ORDER, not a billing prediction.
    n_calls = len(_TOOL_BATTERY) + len(_QUALITY_BATTERY) + 1
    if n_calls:
        m.cost_per_1k_calls = round(m.cost_per_probe / n_calls * 1000, 4)

    # Measurement is TRI-STATE, not binary: a model can answer the speed probe
    # while every tool call 429s. qwen3.8-27b did exactly that and printed
    # "Cap 0.0" next to a real tok/s and a real price — which reads as "scored
    # zero" (a terrible model) rather than "never measured". Capability is
    # UNDEFINED unless both batteries actually ran.
    m.capability_measured = m.tool_calls_total == len(_TOOL_BATTERY) and m.quality_probes_ok == len(
        _QUALITY_BATTERY
    )
    if not m.capability_measured:
        m.tool_score = m.quality_score = 0.0
        m.capability = m.value = 0.0
        detail = m.error[:80] if m.error else "probe incomplete"
        if not any("unmeasured" in n for n in m.notes):
            m.notes.append(
                f"capability unmeasured ({m.tool_calls_total}/{len(_TOOL_BATTERY)} tool, "
                f"{m.quality_probes_ok}/{len(_QUALITY_BATTERY)} quality probes): {detail}"
            )
        return

    # Value = capability per dollar per 1k calls. Undefined for zero-cost
    # models, which get capability directly so free models sort by merit.
    if m.cost_per_1k_calls > 0:
        m.value = round(m.capability / m.cost_per_1k_calls, 2)
    else:
        m.value = m.capability

    if m.advertised_tools and m.tool_score < 10.0 and m.tool_calls_total:
        m.notes.append("advertises tools but failed verification")
    if m.reasoning_tokens > 200:
        m.notes.append(f"{m.reasoning_tokens} billed reasoning tokens on trivial tasks")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def _fetch_catalogue(api_key: str) -> dict[str, Any]:
    """Model id -> raw catalogue entry, for price and advertised capability."""
    try:
        r = httpx.get(
            "https://openrouter.ai/api/v1/models",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=30,
        )
        if r.status_code != 200:
            return {}
        return {m["id"]: m for m in r.json().get("data", []) if m.get("id")}
    except Exception as exc:
        log.warning("catalogue fetch failed: %s", exc)
        return {}


def rank_models(
    api_key: str,
    candidates: list[str] | tuple[str, ...] = DEFAULT_CANDIDATES,
    *,
    concurrency: int = _DEFAULT_CONCURRENCY,
    progress: Callable[[str], None] | None = None,
) -> tuple[list[RankedModel], str]:
    """Probe ``candidates`` and return them ranked by capability.

    Returns ``(models, summary)``. Probing is real API traffic and costs real
    money — bounded, but nonzero. The battery is 8 calls per model.
    """
    _prog = progress or (lambda s: log.info(s))
    _prog(f"Fetching catalogue and probing {len(candidates)} models "
          f"({(len(_TOOL_BATTERY) + len(_QUALITY_BATTERY) + 1)} calls each)…")
    catalogue = _fetch_catalogue(api_key)

    async def _run() -> list[RankedModel]:
        sem = asyncio.Semaphore(concurrency)
        return list(
            await asyncio.gather(
                *(_probe_model(c, api_key, catalogue, sem, _prog) for c in candidates)
            )
        )

    results = asyncio.run(_run())
    results.sort(key=lambda m: (-m.capability, -m.value))

    save(results)
    spend = sum(m.cost_per_probe for m in results)
    return results, (
        f"Probed {len(results)} models; "
        f"{sum(1 for m in results if m.responded)} responded. "
        f"Total probe spend: ${spend:.4f}."
    )


def save(models: list[RankedModel], path: Path = STORE_PATH) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {"fetched_at": time.time(), "models": [m.to_dict() for m in models]},
                indent=2,
            )
        )
    except Exception as exc:
        log.warning("failed to save model ranks: %s", exc)


def load(path: Path = STORE_PATH) -> list[RankedModel]:
    if not path.exists():
        return []
    try:
        raw = json.loads(path.read_text())
        models = [RankedModel.from_dict(m) for m in raw.get("models", [])]
    except Exception as exc:
        log.warning("failed to load model ranks: %s", exc)
        return []
    # A record written before `capability_measured` existed would deserialise
    # to False and render as UNMEASURED — stale data silently displayed as
    # model failure. Mark such records stale so the table says "re-probe"
    # rather than accusing the model of failing.
    for m in models:
        if m.stale:
            m.capability_measured = False
    return models


def price_index(models: list[RankedModel] | None = None) -> dict[str, RankedModel]:
    """Model id -> record, from the cached ranking unless supplied.

    This is the price source ``/cost rate`` and `/free cheap` read now that the
    hand-maintained 16-row price table is gone. The numbers still come from
    OpenRouter's catalogue (``price_in``/``price_out`` are $/Mtok, advertised)
    and are refreshed by an actual probe, so they age instead of rotting
    silently in source.

    A model missing from the index has NO price, not a zero price. Callers must
    skip it rather than treating ``0.0`` as free -- that confusion is what let
    an unmeasured model rank as "cheap" in v307.
    """
    if models is None:
        models = load()
    return {m.id: m for m in models if m.id}


def cheapest(
    limit: int = 10,
    *,
    tool_only: bool = True,
    models: list[RankedModel] | None = None,
) -> list[RankedModel]:
    """Cheapest models by advertised input price, from measured records.

    ``tool_only`` filters to models that advertise tool calling, because a
    cheap model that cannot call a tool cannot drive this harness at all and
    would top a naive price sort.

    A model with ``price_in <= 0`` is excluded: free and unpriced are
    indistinguishable in the catalogue, and conflating them is how a 429'd
    endpoint gets ranked first.
    """
    rows = list(price_index(models).values())
    if tool_only:
        rows = [m for m in rows if m.advertised_tools]
    rows = [m for m in rows if m.price_in > 0]
    rows.sort(key=lambda m: (m.price_in, m.price_out))
    return rows[:limit]


def format_table(models: list[RankedModel], sort: str = "capability") -> str:
    """Render the ranking. ``sort`` is one of capability|value|speed|price."""
    if not models:
        return "No models ranked yet. Run `/model rank refresh`."

    keys: dict[str, Callable[[RankedModel], float]] = {
        "capability": lambda m: -m.capability,
        "value": lambda m: -m.value,
        "speed": lambda m: -m.tokens_per_sec,
        "price": lambda m: m.cost_per_1k_calls,
    }
    keyfn = keys.get(sort, keys["capability"])
    # Unmeasured models sort to the bottom under EVERY ordering, including
    # price (where a cheap failure would otherwise lead the table).
    models = sorted(models, key=lambda m: (not m.capability_measured, keyfn(m)))

    lines = [
        f"Model ranking — measured locally, sorted by {sort}",
        "",
        f"  {'#':>2}  {'Model':<34} {'Cap':>5} {'Tool':>5} {'Qual':>5} "
        f"{'tok/s':>7} {'TTFT':>7} {'$/1k':>9} {'Value':>7}",
        "  " + "-" * 96,
    ]
    for i, m in enumerate(models, 1):
        if not m.capability_measured:
            # Print em-dashes, never 0.0 — a zero is a score, and we have none.
            tps = f"{m.tokens_per_sec:.1f}" if m.responded else "—"
            label = "STALE (re-probe)" if m.stale else "UNMEASURED"
            lines.append(
                f"  {i:>2}  {m.id:<34} {'—':>5} {'—':>5} {'—':>5} "
                f"{tps:>7} {'—':>8} {'—':>8} {'—':>7}   {label}"
            )
            continue
        lines.append(
            f"  {i:>2}  {m.id:<34} {m.capability:>5.1f} {m.tool_score:>5.1f} "
            f"{m.quality_score:>5.1f} {m.tokens_per_sec:>7.1f} "
            f"{m.ttft_ms:>6.0f}ms {m.cost_per_1k_calls:>8.2f} {m.value:>7.1f}"
        )

    lines += [
        "",
        "  Cap   = tool*0.5 + quality*0.5 (speed deliberately excluded)",
        "  $/1k  = measured USD per 1000 agentic calls, from provider-reported cost",
        "  Value = capability per $/1k calls",
    ]

    flagged = [m for m in models if m.notes]
    if flagged:
        lines.append("")
        lines.append("  Findings:")
        for m in flagged:
            for note in dict.fromkeys(m.notes):
                lines.append(f"    {m.id}: {note}")
    return "\n".join(lines)
