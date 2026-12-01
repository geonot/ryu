"""Image generation — one interface over Venice, Google Gemini, and OpenRouter.

Why one tool and three payload builders
--------------------------------------
Text generation already routes through five backends behind one call. Image
generation has the same shape of problem (pick a vendor, spend money, get
bytes back) and the same three properties that made a single ``image_generate``
tool the right call instead of three provider-specific ones:

1. **The model should not have to know which key exists.** Picking a provider
   is a config concern, not a reasoning step, and a model that guesses wrong
   burns a turn on a 401.
2. **The result is always the same artifact** — one or more image files on
   disk plus a path. Only the wire format differs, and that difference is
   mechanical.
3. **Blast radius is identical.** All three write a file and spend credit, so
   they belong behind one permission capability and one sandbox check.

The three payloads genuinely differ, so each gets a builder rather than a
lowest-common-denominator abstraction that would silently drop ``seed`` or
``negative_prompt`` on the two vendors that support them:

===========================  ==================================================
provider                     request
===========================  ==================================================
``venice``                   ``POST /image/generate`` → JSON, ``images`` is a
                             list of base64 strings; native width/height,
                             ``variants``, ``negative_prompt``, ``seed``.
``google``                   ``generateContent`` with
                             ``responseModalities: [TEXT, IMAGE]``; bytes ride
                             in ``parts[].inlineData``; sizing is an aspect
                             ratio, not pixels.
``openrouter``               OpenAI-dialect ``chat/completions`` with
                             ``modalities: [image, text]``; bytes come back as
                             a data URI in ``message.images``.
===========================  ==================================================

Only providers with a configured key are ever selected automatically, and a
requested provider with no key fails with a message naming the exact config
field and environment variables — the same "tell the operator what to type"
contract the permission and sandbox layers follow.
"""

from __future__ import annotations

import base64
import binascii
import logging
import os
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

log = logging.getLogger("ryu.images")

PROVIDERS: tuple[str, ...] = ("venice", "google", "openrouter")

DEFAULT_MODELS: dict[str, str] = {
    "venice": "venice-sd35",
    "google": "gemini-2.5-flash-image",
    "openrouter": "google/gemini-2.5-flash-image",
}

ENDPOINTS: dict[str, str] = {
    "venice": "https://api.venice.ai/api/v1/image/generate",
    "google": "https://generativelanguage.googleapis.com/v1beta",
    "openrouter": "https://openrouter.ai/api/v1/chat/completions",
}

#: Config attribute plus the environment variables that can carry each key.
#: Order matters: an explicit config value always beats the environment.
ENV_VARS: dict[str, tuple[str, ...]] = {
    "venice": ("VENICE_API_KEY",),
    "google": ("GOOGLE_API_KEY", "GEMINI_API_KEY"),
    "openrouter": ("OPENROUTER_API_KEY",),
}

#: Named sizes. ``venice`` takes pixels, ``google`` takes an aspect ratio, so
#: the presets are the common denominator the caller actually thinks in.
SIZE_PRESETS: dict[str, tuple[int, int]] = {
    "square": (1024, 1024),
    "portrait": (832, 1216),
    "landscape": (1216, 832),
    "tall": (768, 1344),
    "wide": (1344, 768),
}

#: Gemini's accepted aspect ratios. A ``WxH`` request is snapped to the
#: nearest of these rather than rejected: the caller asked for a shape.
_GOOGLE_RATIOS: tuple[str, ...] = (
    "1:1",
    "3:2",
    "2:3",
    "3:4",
    "4:3",
    "9:16",
    "16:9",
    "21:9",
)

_MIME_EXT: dict[str, str] = {
    "image/png": "png",
    "image/jpeg": "jpg",
    "image/jpg": "jpg",
    "image/webp": "webp",
}

MAX_COUNT = 4
_MIN_DIM, _MAX_DIM = 256, 1536
DEFAULT_TIMEOUT = 300.0

#: Per-model hard ceiling on either dimension, transcribed from the API's own
#: rejection (``width and height for the <model> model must each be at most
#: N``). Only models observed to reject >N belong here: a model wrongly listed
#: would silently shrink legitimate output, so an unknown id falls through to
#: ``_MAX_DIM`` and is corrected by a 400 if the guess is too generous.
MODEL_MAX_DIM: dict[str, int] = {
    "venice-sd35": 1280,
    "lustify-sdxl": 1280,
    "lustify-v7": 1280,
    "lustify-v8": 1280,
    "wai-Illustrious": 1280,
    "z-image-turbo": 1280,
}


def model_max_dim(model: str) -> int:
    """Largest edge *model* accepts, or ``_MAX_DIM`` when it is unconstrained."""
    return MODEL_MAX_DIM.get((model or "").strip(), _MAX_DIM)


class ImageError(Exception):
    """A generation failure, phrased for the model to act on."""


@dataclass
class ImageResult:
    """Generated bytes plus what produced them."""

    images: list[tuple[bytes, str]] = field(default_factory=list)
    provider: str = ""
    model: str = ""
    width: int = 0
    height: int = 0
    text: str = ""
    cost: float | None = None
    elapsed: float = 0.0


# ---------------------------------------------------------------------------
# Credentials and routing
# ---------------------------------------------------------------------------


def config_key(config: Any, provider: str) -> str:
    """Resolve one provider's key: config field, compat map, then env."""
    dedicated = getattr(config, f"{provider}_api_key", "") if config is not None else ""
    if dedicated:
        return str(dedicated)
    if provider == "venice" and config is not None:
        # Venice is routinely configured through the compat map; reading only
        # ``venice_api_key`` reported "no key" to users who plainly had one.
        keys = getattr(config, "compat_api_keys", None) or {}
        if isinstance(keys, dict):
            for name in ("venice", "VENICE_API_KEY"):
                if keys.get(name):
                    return str(keys[name])
    for env in ENV_VARS[provider]:
        value = os.environ.get(env, "")
        if value:
            return value
    return ""


def available(config: Any) -> list[str]:
    """Providers usable right now, in preference order."""
    return [p for p in PROVIDERS if config_key(config, p)]


def _missing_key_message(provider: str) -> str:
    field_name = f"{provider}_api_key"
    envs = " or ".join(f"${e}" for e in ENV_VARS[provider])
    return (
        f"No {provider} API key. Set `{field_name}` (or the {provider} entry of "
        f"`compat_api_keys`) in ~/.ryu/config.yml, or export {envs}."
    )


def resolve_provider(requested: str, model: str, config: Any) -> str:
    """Decide which vendor serves the request.

    Precedence, each step justified by a real ambiguity:

    1. An explicit, valid ``provider`` — including one with no key, because a
       silent fallback would bill the wrong account.
    2. The model id itself. OpenRouter ids carry a vendor prefix
       (``google/gemini-…``); Gemini ids start with ``gemini-``. Guessing from
       the name is what makes ``model:`` alone work.
    3. ``image_provider`` in config.
    4. The session's own backend, when it is an image provider. Staying on the
       vendor already paying for the tokens is the least surprising default.
    5. The first provider that has a key.
    """
    want = (requested or "").strip().lower()
    if want in PROVIDERS:
        # An explicit provider is a billing decision. If its key is missing we
        # say so here rather than silently serving from another account.
        if not config_key(config, want):
            raise ImageError(_missing_key_message(want))
        return want
    if want not in ("", "auto", "default"):
        raise ImageError(
            f"Unknown image provider '{requested}'. Valid: auto, {', '.join(PROVIDERS)}."
        )

    model_id = (model or "").strip().lower()
    if model_id:
        if "/" in model_id and model_id.split("/")[0] in ("google", "anthropic", "openai", "black-forest-labs", "bytedance"):
            if config_key(config, "openrouter"):
                return "openrouter"
        if model_id.startswith("gemini"):
            if config_key(config, "google"):
                return "google"

    configured = str(getattr(config, "image_provider", "") or "").strip().lower()
    if configured in PROVIDERS:
        return configured
    if configured and configured not in ("auto", "default"):
        log.warning("config image_provider=%r is not valid; ignoring", configured)

    backend = str(getattr(config, "backend", "") or "").strip().lower()
    if backend in PROVIDERS and config_key(config, backend):
        return backend

    for candidate in PROVIDERS:
        if config_key(config, candidate):
            return candidate
    raise ImageError(
        "No image provider is configured. Add one of `venice_api_key`, "
        "`google_api_key`, `openrouter_api_key` to ~/.ryu/config.yml "
        "(or export VENICE_API_KEY / GOOGLE_API_KEY / OPENROUTER_API_KEY), "
        "or name a provider explicitly as `provider`."
    )


# ---------------------------------------------------------------------------
# Sizes
# ---------------------------------------------------------------------------


def parse_size(size: str, *, max_dim: int | None = None) -> tuple[int, int]:
    """Interpret ``square|portrait|landscape|tall|wide`` or ``WxH``.

    With *max_dim*, an empty request means "the biggest square this model
    allows" rather than the 1024 preset: pricing is per generation, not per
    pixel, so a smaller default buys nothing.
    """
    limit = max_dim or _MAX_DIM
    text = (size or "").strip().lower()
    if not text:
        if max_dim:
            return (limit // 8) * 8, (limit // 8) * 8
        return SIZE_PRESETS["square"]
    if text in SIZE_PRESETS:
        w, h = SIZE_PRESETS[text]
        # Presets are shapes, not promises: scale down to the model ceiling
        # keeping the aspect, or the provider rejects them with a 400.
        if max(w, h) > limit:
            scale = limit / max(w, h)
            w, h = max(_MIN_DIM, int(w * scale)), max(_MIN_DIM, int(h * scale))
        return (w // 8) * 8, (h // 8) * 8
    m = re.fullmatch(r"(\d{2,5})\s*[x*]\s*(\d{2,5})", text)
    if not m:
        raise ImageError(
            f"Unrecognised size '{size}'. Use one of "
            f"{', '.join(SIZE_PRESETS)} or 'WxH' (e.g. '1024x1024')."
        )
    # Clamp to the model ceiling, not the global one: a request above it would
    # otherwise come back as a 400 after the caller had already committed.
    w = max(_MIN_DIM, min(limit, int(m.group(1))))
    h = max(_MIN_DIM, min(limit, int(m.group(2))))
    # Generators require multiples of 8; rounding down is unnoticeable and
    # avoids a provider-side 400 on a hand-written size.
    return (w // 8) * 8, (h // 8) * 8


def google_aspect_ratio(width: int, height: int) -> str:
    """Snap a pixel size to the nearest ratio Gemini accepts."""
    target = width / height if height else 1.0
    best = _GOOGLE_RATIOS[0]
    best_delta = float("inf")
    for ratio in _GOOGLE_RATIOS:
        a, b = (int(x) for x in ratio.split(":"))
        delta = abs(target - a / b)
        if delta < best_delta:
            best, best_delta = ratio, delta
    return best


# ---------------------------------------------------------------------------
# HTTP + payload builders
# ---------------------------------------------------------------------------


def _http_post(url: str, *, headers: dict[str, str], json: dict[str, Any], timeout: float) -> httpx.Response:
    """Single seam for tests: every request goes through here."""
    return httpx.post(url, headers=headers, json=json, timeout=timeout)


def _fail(provider: str, resp: httpx.Response) -> ImageError:
    body = (resp.text or "").strip()
    snippet = body[:400] if body else "(empty body)"
    if resp.status_code in (401, 403):
        return ImageError(
            f"{provider} rejected the API key ({resp.status_code}). {snippet}"
        )
    if resp.status_code == 402:
        return ImageError(
            f"{provider} says the account cannot afford image output ({resp.status_code}): {snippet}"
        )
    return ImageError(f"{provider} image request failed ({resp.status_code}): {snippet}")


def _b64_bytes(raw: str) -> bytes:
    """Decode base64 that may be urlsafe, unpadded, or a data URI."""
    payload = raw
    if payload.startswith("data:"):
        _, _, payload = payload.partition(",")
    payload = payload.strip()
    padded = payload + "=" * (-len(payload) % 4)
    # The alphabet must be chosen, not discovered by trial: b64decode with
    # validate=False silently DROPS '-' and '_' (they are not in the standard
    # alphabet), yielding short garbage instead of raising. A urlsafe payload
    # decoded as standard therefore returns b'' rather than failing loudly.
    for decoder in (
        (base64.urlsafe_b64decode, base64.b64decode)
        if ("-" in payload or "_" in payload)
        else (base64.b64decode, base64.urlsafe_b64decode)
    ):
        try:
            return decoder(padded)
        except (binascii.Error, ValueError):
            continue
    raise ImageError("Provider returned image data that is not valid base64.")


def _mime_from_data(uri_or_mime: str, default: str = "image/png") -> str:
    if uri_or_mime.startswith("data:") and ";" in uri_or_mime:
        return uri_or_mime[5:].split(";")[0] or default
    return uri_or_mime if uri_or_mime.startswith("image/") else default


def _generate_venice(
    prompt: str,
    *,
    model: str,
    key: str,
    width: int,
    height: int,
    count: int,
    negative_prompt: str,
    seed: int | None,
    timeout: float,
) -> tuple[list[tuple[bytes, str]], str, float | None]:
    payload: dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "width": width,
        "height": height,
        "format": "png",
        "variants": max(1, count),
        # The endpoint defaults safe_mode to true, which post-processes the
        # result through a moderation pass that returns it downscaled and
        # resampled back up — visibly soft, regardless of model or prompt.
        # Sending false explicitly keeps the pixels the sampler produced.
        "safe_mode": False,
    }
    if negative_prompt:
        payload["negative_prompt"] = negative_prompt
    if seed is not None:
        payload["seed"] = seed

    resp = _http_post(
        ENDPOINTS["venice"],
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        json=payload,
        timeout=timeout,
    )
    if resp.status_code != 200:
        raise _fail("venice", resp)
    try:
        data = resp.json()
    except ValueError:
        raise ImageError("venice returned a non-JSON response.") from None

    raw_images = data.get("images") or []
    out: list[tuple[bytes, str]] = []
    for item in raw_images:
        if isinstance(item, dict):
            b64 = item.get("b64_json") or item.get("image") or item.get("data") or ""
        else:
            b64 = item
        if b64:
            out.append((_b64_bytes(str(b64)), "image/png"))
    if not out:
        raise ImageError(f"venice returned no images: {str(data)[:300]}")
    return out, "", None


def _generate_google(
    prompt: str,
    *,
    model: str,
    key: str,
    width: int,
    height: int,
    count: int,
    timeout: float,
) -> tuple[list[tuple[bytes, str]], str, float | None]:
    url = f"{ENDPOINTS['google']}/models/{model}:generateContent"
    body: dict[str, Any] = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"responseModalities": ["TEXT", "IMAGE"]},
    }
    if (width, height) != SIZE_PRESETS["square"]:
        body["generationConfig"]["imageConfig"] = {"aspectRatio": google_aspect_ratio(width, height)}

    images: list[tuple[bytes, str]] = []
    texts: list[str] = []
    for _ in range(max(1, count)):
        resp = _http_post(
            url,
            headers={"x-goog-api-key": key, "Content-Type": "application/json"},
            json=body,
            timeout=timeout,
        )
        if resp.status_code == 400 and "imageConfig" in body["generationConfig"]:
            # Older image endpoints reject the sizing block outright. Sizing is
            # a preference; dropping it beats losing the generation.
            body["generationConfig"].pop("imageConfig", None)
            resp = _http_post(
                url,
                headers={"x-goog-api-key": key, "Content-Type": "application/json"},
                json=body,
                timeout=timeout,
            )
        if resp.status_code != 200:
            raise _fail("google", resp)
        data = resp.json()
        for candidate in data.get("candidates") or []:
            for part in (candidate.get("content") or {}).get("parts") or []:
                inline = part.get("inlineData") or part.get("inline_data") or {}
                blob = inline.get("data")
                if blob:
                    mime = _mime_from_data(str(inline.get("mimeType") or inline.get("mime_type") or ""))
                    images.append((_b64_bytes(str(blob)), mime))
                elif part.get("text"):
                    texts.append(str(part["text"]))
    if not images:
        blocked = str(data)[:300] if images == [] else ""
        raise ImageError(
            "google returned no image data (the model may have refused the "
            f"prompt, or the model id does not support image output): {blocked}"
        )
    return images, "\n".join(t.strip() for t in texts if t.strip()), None


def _generate_openrouter(
    prompt: str,
    *,
    model: str,
    key: str,
    count: int,
    timeout: float,
) -> tuple[list[tuple[bytes, str]], str, float | None]:
    body: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "modalities": ["image", "text"],
    }
    images: list[tuple[bytes, str]] = []
    texts: list[str] = []
    cost: float | None = None
    for _ in range(max(1, count)):
        resp = _http_post(
            ENDPOINTS["openrouter"],
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json=body,
            timeout=timeout,
        )
        if resp.status_code != 200:
            raise _fail("openrouter", resp)
        data = resp.json()
        usage = data.get("usage") or {}
        if isinstance(usage.get("cost"), (int, float)):
            cost = (cost or 0.0) + float(usage["cost"])
        message = (data.get("choices") or [{}])[0].get("message") or {}
        for item in message.get("images") or []:
            url = ""
            if isinstance(item, dict):
                url = (item.get("image_url") or {}).get("url") or item.get("url") or ""
            elif isinstance(item, str):
                url = item
            if url:
                images.append((_b64_bytes(url), _mime_from_data(url)))
        # Some upstreams return image parts inside `content` instead.
        content = message.get("content")
        if isinstance(content, list):
            for part in content:
                if not isinstance(part, dict):
                    continue
                if part.get("type") in ("image_url", "output_image", "image"):
                    url = (part.get("image_url") or {}).get("url") or part.get("url") or ""
                    if url:
                        images.append((_b64_bytes(url), _mime_from_data(url)))
                elif part.get("type") == "text" and part.get("text"):
                    texts.append(str(part["text"]))
        elif isinstance(content, str) and content.strip():
            texts.append(content.strip())
    if not images:
        raise ImageError(
            "openrouter returned no image data: the chosen model may be "
            "text-only, or the account may be under the image-output balance "
            "floor. Try `model: google/gemini-2.5-flash-image`."
        )
    return images, "\n".join(t.strip() for t in texts if t.strip()), cost


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def generate(
    prompt: str,
    *,
    config: Any = None,
    provider: str = "auto",
    model: str = "",
    size: str = "",
    count: int = 1,
    negative_prompt: str = "",
    seed: int | None = None,
    timeout: float = DEFAULT_TIMEOUT,
) -> ImageResult:
    """Generate one or more images. Raises :class:`ImageError` on failure."""
    text_prompt = (prompt or "").strip()
    if not text_prompt:
        raise ImageError("`prompt` is required — describe the image to generate.")

    chosen = resolve_provider(provider, model, config)
    key = config_key(config, chosen)
    if not key:
        raise ImageError(_missing_key_message(chosen))

    model_id = (model or "").strip() or str(getattr(config, "image_model", "") or "").strip()
    if not model_id:
        model_id = DEFAULT_MODELS[chosen]
    # Venice enforces a per-model pixel ceiling; the other two take an aspect
    # ratio, so the cap is meaningless there and `size` keeps its preset.
    width, height = parse_size(size, max_dim=model_max_dim(model_id) if chosen == "venice" else None)
    n = max(1, min(MAX_COUNT, int(count or 1)))

    started = time.monotonic()
    if chosen == "venice":
        images, note, cost = _generate_venice(
            text_prompt,
            model=model_id,
            key=key,
            width=width,
            height=height,
            count=n,
            negative_prompt=negative_prompt,
            seed=seed,
            timeout=timeout,
        )
    elif chosen == "google":
        images, note, cost = _generate_google(
            text_prompt, model=model_id, key=key, width=width, height=height, count=n, timeout=timeout
        )
    else:
        images, note, cost = _generate_openrouter(
            text_prompt, model=model_id, key=key, count=n, timeout=timeout
        )

    return ImageResult(
        images=images,
        provider=chosen,
        model=model_id,
        width=width,
        height=height,
        text=note,
        cost=cost,
        elapsed=time.monotonic() - started,
    )


# ---------------------------------------------------------------------------
# Saving
# ---------------------------------------------------------------------------


def _slug(text: str, limit: int = 40) -> str:
    words = re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")
    return (words[:limit].rstrip("-") or "image")


def _default_dir(config: Any) -> Path:
    root = getattr(config, "data_root", None) or (Path.cwd() / ".ryu")
    return Path(root) / "images"


def save(result: ImageResult, *, path: str = "", prompt: str = "", config: Any = None) -> list[Path]:
    """Write every image in *result*; return the paths in order.

    ``path`` may be a directory (existing, or trailing separator), an exact
    filename (single image only), or empty for ``<data_root>/images``.
    """
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    stem = f"{stamp}-{_slug(prompt)}"

    target = Path(path).expanduser() if path else _default_dir(config)
    exact: Path | None = None
    if path and not str(path).endswith(("/", os.sep)) and not target.is_dir():
        if target.suffix:
            exact = target
            target = target.parent
        # else: a bare name with no suffix is treated as a directory
    target.mkdir(parents=True, exist_ok=True)

    written: list[Path] = []
    for i, (data, mime) in enumerate(result.images, start=1):
        ext = _MIME_EXT.get(mime, "png")
        if exact is not None:
            # The first image keeps the requested name — that is what the user
            # means by `hero.png`. Only the extras get numbered.
            dest = exact if i == 1 else exact.with_name(f"{exact.stem}-{i}{exact.suffix}")
        else:
            suffix = f"-{i}" if len(result.images) > 1 else ""
            dest = target / f"{stem}{suffix}.{ext}"
            # Auto-names are per-second; a repeat of the same prompt must not
            # clobber the earlier image. An explicit filename may overwrite.
            n = 2
            while dest.exists():
                dest = target / f"{stem}{suffix}-{n}.{ext}"
                n += 1
        dest.write_bytes(data)
        written.append(dest)
    return written
