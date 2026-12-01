"""Tests for ``image_generate`` — provider routing, payload shapes, decoding.

No test touches the network: every request goes through
``images._http_post``, which is monkeypatched with a scripted fake. That seam
exists precisely so the three payload builders — the part that would rot
silently against a live API — are assertable offline.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

import pytest

from ryu_ai import images
from ryu_ai.config import Config

PNG = b"\x89PNG\r\n\x1a\n" + b"fake-image-bytes"
B64 = base64.b64encode(PNG).decode()


class FakeResponse:
    def __init__(self, status_code: int, payload: dict | str) -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = payload if isinstance(payload, str) else json.dumps(payload)

    def json(self) -> dict:
        if isinstance(self._payload, str):
            raise ValueError("not json")
        return self._payload


@pytest.fixture
def cfg(tmp_path: Path) -> Config:
    c = Config()
    c.openrouter_api_key = ""
    c.google_api_key = ""
    c.venice_api_key = "VENICE_ADMIN_KEY_test"
    c.data_root = tmp_path / ".ryu"
    return c


@pytest.fixture
def captured(monkeypatch):
    """Capture requests and reply from a per-provider queue."""
    calls: list[dict] = []
    replies: list[FakeResponse] = []

    def fake_post(url, *, headers, json, timeout):
        calls.append({"url": url, "headers": headers, "json": json, "timeout": timeout})
        return replies.pop(0) if replies else FakeResponse(200, {})

    monkeypatch.setattr(images, "_http_post", fake_post)
    return calls, replies


# -- routing ----------------------------------------------------------------


def test_auto_prefers_the_only_configured_provider(cfg, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert images.resolve_provider("auto", "", cfg) == "venice"


def test_model_id_infers_provider(cfg):
    cfg.openrouter_api_key = "sk-or-test"
    cfg.google_api_key = "g-test"
    assert images.resolve_provider("auto", "google/gemini-2.5-flash-image", cfg) == "openrouter"
    assert images.resolve_provider("auto", "gemini-2.5-flash-image", cfg) == "google"


def test_explicit_provider_wins_over_available_keys(cfg, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "g-test")
    assert images.resolve_provider("google", "", cfg) == "google"


def test_explicit_provider_without_key_errors_rather_than_falls_back(cfg, monkeypatch):
    """Silently falling back would bill an account the user did not choose."""
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(images.ImageError) as exc:
        images.resolve_provider("google", "", cfg)
    assert "google_api_key" in str(exc.value)


def test_session_backend_is_a_preferred_default(cfg, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    cfg.google_api_key = "g-test"
    cfg.backend = "google"
    assert images.resolve_provider("auto", "", cfg) == "google"


def test_config_image_provider_beats_the_backend(cfg, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    cfg.google_api_key = "g-test"
    cfg.backend = "venice"
    cfg.image_provider = "google"
    assert images.resolve_provider("auto", "", cfg) == "google"


def test_venice_key_is_found_in_compat_map(cfg):
    cfg.venice_api_key = ""
    cfg.compat_api_keys = {"venice": "VENICE_ADMIN_KEY_compat"}
    assert images.config_key(cfg, "venice") == "VENICE_ADMIN_KEY_compat"


def test_unknown_provider_name_is_rejected(cfg):
    with pytest.raises(images.ImageError) as exc:
        images.resolve_provider("midjourney", "", cfg)
    assert "Unknown image provider" in str(exc.value)


def test_no_keys_at_all_explains_every_option(cfg, monkeypatch):
    cfg.venice_api_key = ""
    for env in ("VENICE_API_KEY", "GOOGLE_API_KEY", "GEMINI_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(env, raising=False)
    with pytest.raises(images.ImageError) as exc:
        images.resolve_provider("auto", "", cfg)
    msg = str(exc.value)
    assert "venice_api_key" in msg and "OPENROUTER_API_KEY" in msg


# -- sizes ------------------------------------------------------------------


def test_size_presets_and_explicit_pixels():
    assert images.parse_size("") == (1024, 1024)
    assert images.parse_size("portrait") == (832, 1216)
    assert images.parse_size("1216x832") == (1216, 832)
    assert images.parse_size("1024X1024") == (1024, 1024)


def test_size_is_clamped_and_snapped_to_multiple_of_eight():
    w, h = images.parse_size("9000x100")
    assert w <= images._MAX_DIM and h >= images._MIN_DIM
    assert w % 8 == 0 and h % 8 == 0


def test_size_garbage_is_actionable():
    with pytest.raises(images.ImageError) as exc:
        images.parse_size("big-ish")
    assert "square" in str(exc.value)


def test_google_ratio_snapping():
    assert images.google_aspect_ratio(1024, 1024) == "1:1"
    assert images.google_aspect_ratio(1216, 832) == "3:2"
    assert images.google_aspect_ratio(832, 1216) == "2:3"


# -- Venice -----------------------------------------------------------------


def test_venice_payload_and_decode(cfg, captured, tmp_path):
    calls, replies = captured
    replies.append(FakeResponse(200, {"images": [B64, B64]}))
    out = images.generate("a red apple", config=cfg, count=2, size="square", seed=7,
                          negative_prompt="blurry")
    assert len(out.images) == 2
    assert out.images[0][0] == PNG
    req = calls[0]
    assert req["url"] == images.ENDPOINTS["venice"]
    assert req["headers"]["Authorization"].endswith("VENICE_ADMIN_KEY_test")
    assert req["json"]["variants"] == 2
    assert req["json"]["seed"] == 7
    assert req["json"]["negative_prompt"] == "blurry"
    assert req["json"]["width"] == 1024
    assert out.cost is None


def test_venice_always_disables_safe_mode(cfg, captured):
    """safe_mode defaults to true server-side, which returns the image
    downscaled and resampled back up. The payload must always say false."""
    calls, replies = captured
    replies.append(FakeResponse(200, {"images": [B64]}))
    images.generate("x", config=cfg)
    assert calls[0]["json"]["safe_mode"] is False


def test_venice_default_size_is_the_model_ceiling(cfg, captured):
    """Billing is per generation, so an omitted size asks for the largest
    square the model accepts rather than the 1024 preset."""
    calls, replies = captured
    replies.append(FakeResponse(200, {"images": [B64]}))
    images.generate("x", config=cfg, model="lustify-v8")
    assert (calls[0]["json"]["width"], calls[0]["json"]["height"]) == (1280, 1280)


def test_venice_default_size_falls_back_when_model_is_uncapped(cfg, captured):
    calls, replies = captured
    replies.append(FakeResponse(200, {"images": [B64]}))
    images.generate("x", config=cfg, model="krea-2-turbo")
    assert calls[0]["json"]["width"] == images._MAX_DIM


def test_venice_explicit_size_is_clamped_to_the_model_ceiling(cfg, captured):
    """An over-limit request would 400 after the caller committed, so clamp it."""
    calls, replies = captured
    replies.append(FakeResponse(200, {"images": [B64]}))
    images.generate("x", config=cfg, model="lustify-v8", size="1536x832")
    assert (calls[0]["json"]["width"], calls[0]["json"]["height"]) == (1280, 832)


def test_model_max_dim_covers_every_capped_family():
    assert images.model_max_dim("lustify-v8") == 1280
    assert images.model_max_dim("venice-sd35") == 1280
    assert images.model_max_dim("some-unlisted-model") == images._MAX_DIM


def test_venice_variants_default_model_and_saved_files(cfg, captured, tmp_path):
    calls, replies = captured
    replies.append(FakeResponse(200, {"images": [B64]}))
    result = images.generate("apple", config=cfg)
    assert calls[0]["json"]["model"] == "venice-sd35"
    written = images.save(result, path=str(tmp_path / "imgs"), prompt="apple", config=cfg)
    assert len(written) == 1 and written[0].read_bytes() == PNG
    assert written[0].suffix == ".png"


def test_venice_data_uri_and_urlsafe_base64_decode():
    assert images._b64_bytes("data:image/png;base64," + B64) == PNG
    urlsafe = base64.urlsafe_b64encode(b"\xfb\xff\xfe").decode()
    assert images._b64_bytes(urlsafe) == b"\xfb\xff\xfe"


def test_venice_401_names_the_key(cfg, captured):
    calls, replies = captured
    replies.append(FakeResponse(401, {"error": "bad key"}))
    with pytest.raises(images.ImageError) as exc:
        images.generate("x", config=cfg)
    assert "rejected the API key" in str(exc.value)


def test_venice_empty_image_list_is_an_error(cfg, captured):
    calls, replies = captured
    replies.append(FakeResponse(200, {"images": []}))
    with pytest.raises(images.ImageError) as exc:
        images.generate("x", config=cfg)
    assert "no images" in str(exc.value)


# -- Google -----------------------------------------------------------------


def test_google_payload_and_decode(cfg, captured):
    cfg.google_api_key = "g-test"
    calls, replies = captured
    replies.append(
        FakeResponse(
            200,
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"text": "here you go"},
                                {"inlineData": {"mimeType": "image/png", "data": B64}},
                            ]
                        }
                    }
                ]
            },
        )
    )
    out = images.generate("a cat", config=cfg, provider="google", size="landscape")
    assert out.provider == "google"
    assert out.images == [(PNG, "image/png")]
    assert "here you go" in out.text
    req = calls[0]
    assert req["url"].endswith("/models/gemini-2.5-flash-image:generateContent")
    assert req["headers"]["x-goog-api-key"] == "g-test"
    assert req["json"]["generationConfig"]["responseModalities"] == ["TEXT", "IMAGE"]
    assert req["json"]["generationConfig"]["imageConfig"]["aspectRatio"] == "3:2"


def test_google_drops_image_config_on_400_and_retries(cfg, captured):
    cfg.google_api_key = "g-test"
    calls, replies = captured
    replies.append(FakeResponse(400, {"error": "unknown field imageConfig"}))
    replies.append(
        FakeResponse(
            200,
            {"candidates": [{"content": {"parts": [{"inlineData": {"mimeType": "image/webp", "data": B64}}]}}]},
        )
    )
    out = images.generate("a cat", config=cfg, provider="google", size="portrait")
    assert len(calls) == 2
    assert "imageConfig" not in calls[1]["json"]["generationConfig"]
    assert out.images[0][1] == "image/webp"


def test_google_no_image_is_an_explicit_error(cfg, captured):
    cfg.google_api_key = "g-test"
    calls, replies = captured
    replies.append(FakeResponse(200, {"candidates": [{"content": {"parts": [{"text": "I cannot do that"}]}}]}))
    with pytest.raises(images.ImageError) as exc:
        images.generate("x", config=cfg, provider="google")
    assert "no image data" in str(exc.value)


# -- OpenRouter -------------------------------------------------------------


def test_openrouter_payload_modalities_and_cost(cfg, captured):
    cfg.openrouter_api_key = "sk-or-test"
    calls, replies = captured
    replies.append(
        FakeResponse(
            200,
            {
                "choices": [{"message": {"content": "done", "images": [{"image_url": {"url": "data:image/png;base64," + B64}}]}}],
                "usage": {"cost": 0.042},
            },
        )
    )
    out = images.generate("a dog", config=cfg, provider="openrouter")
    assert out.provider == "openrouter"
    assert out.images == [(PNG, "image/png")]
    assert out.cost == pytest.approx(0.042)
    req = calls[0]
    assert req["json"]["modalities"] == ["image", "text"]
    assert req["json"]["model"] == "google/gemini-2.5-flash-image"


def test_openrouter_402_surfaces_the_balance_problem(cfg, captured):
    cfg.openrouter_api_key = "sk-or-test"
    calls, replies = captured
    replies.append(FakeResponse(402, {"error": {"message": "requires at least $1.00 in balance"}}))
    with pytest.raises(images.ImageError) as exc:
        images.generate("x", config=cfg, provider="openrouter")
    assert "cannot afford" in str(exc.value)


def test_openrouter_count_hits_the_endpoint_once_per_image(cfg, captured):
    cfg.openrouter_api_key = "sk-or-test"
    calls, replies = captured
    payload = {"choices": [{"message": {"images": [{"image_url": {"url": "data:image/png;base64," + B64}}]}}]}
    replies.extend([FakeResponse(200, payload), FakeResponse(200, payload)])
    out = images.generate("x", config=cfg, provider="openrouter", count=2)
    assert len(calls) == 2
    assert len(out.images) == 2


def test_count_is_capped(cfg, captured):
    cfg.openrouter_api_key = "sk-or-test"
    calls, replies = captured
    payload = {"choices": [{"message": {"images": [{"image_url": {"url": "data:image/png;base64," + B64}}]}}]}
    replies.extend([FakeResponse(200, payload) for _ in range(images.MAX_COUNT)])
    images.generate("x", config=cfg, provider="openrouter", count=99)
    assert len(calls) == images.MAX_COUNT


# -- saving -----------------------------------------------------------------


def _result(n: int = 1) -> images.ImageResult:
    return images.ImageResult(images=[(PNG, "image/png")] * n, provider="venice", model="m", width=8, height=8)


@pytest.mark.parametrize("name", ["wide", "tall", "portrait", "landscape", "square"])
def test_named_sizes_respect_model_max_dim(name):
    limit = images.model_max_dim("venice-sd35")
    assert limit == 1280
    w, h = images.parse_size(name, max_dim=limit)
    pw, ph = images.SIZE_PRESETS[name]
    assert max(w, h) <= limit and w % 8 == 0 and h % 8 == 0
    assert abs(w / h - pw / ph) < 0.02
    if max(pw, ph) <= limit:
        assert (w, h) == (pw, ph)


def test_save_defaults_into_data_root(cfg):
    written = images.save(_result(), prompt="Two Owls!", config=cfg)
    assert written[0].parent == cfg.data_root / "images"
    assert "two-owls" in written[0].name


def test_save_exact_filename_for_single_image(tmp_path):
    dest = tmp_path / "hero.png"
    assert images.save(_result(), path=str(dest)) == [dest]
    assert dest.read_bytes() == PNG


def test_save_exact_filename_multi_image_numbers_them(tmp_path):
    dest = tmp_path / "hero.png"
    written = images.save(_result(3), path=str(dest))
    assert [p.name for p in written] == ["hero.png", "hero-2.png", "hero-3.png"]


def test_save_directory_suffixes_files_when_multiple(tmp_path):
    written = images.save(_result(2), path=str(tmp_path) + "/", prompt="x")
    assert len(written) == 2
    assert written[0].name.endswith("-1.png") and written[1].name.endswith("-2.png")


def test_save_auto_name_never_overwrites(tmp_path, monkeypatch):
    from datetime import datetime as real_dt

    class Frozen(real_dt):
        @classmethod
        def now(cls, tz=None):
            return real_dt(2026, 12, 1, 12, 0, 0, tzinfo=tz)

    monkeypatch.setattr(images, "datetime", Frozen)
    first = images.save(images.ImageResult(images=[(b"FIRST", "image/png")]), path=str(tmp_path) + "/", prompt="same")
    second = images.save(images.ImageResult(images=[(b"SECOND", "image/png")]), path=str(tmp_path) + "/", prompt="same")
    assert first[0] != second[0]
    assert first[0].read_bytes() == b"FIRST" and second[0].read_bytes() == b"SECOND"
    assert len(list(tmp_path.iterdir())) == 2


# -- tool wiring ------------------------------------------------------------


def _executor(tmp_path):
    from types import SimpleNamespace

    from ryu_ai.tools import ToolExecutor

    defs = json.loads((Path(__file__).parent.parent / "ryu_ai" / "tools.json").read_text())
    agent = SimpleNamespace(
        config=SimpleNamespace(tools=defs, data_root=tmp_path, venice_api_key="k", backend="venice",
                               image_provider="", image_model="", compat_api_keys={}),
        api=None,
        messages=[],
        context_mgr=None,
        _undo_history={},
    )
    return ToolExecutor(agent)


def test_tool_is_registered_and_validates(tmp_path):
    te = _executor(tmp_path)
    assert "image_generate" in te._handlers
    missing = te.exec_tool({"name": "image_generate", "input": {}})
    assert "prompt" in missing and missing.startswith("Error")

    bad = te.exec_tool({"name": "image_generate", "input": {"prompt": "x", "count": "many"}})
    assert bad.startswith("Error") and "count" in bad

    unknown = te.exec_tool({"name": "image_generate", "input": {"prompt": "x", "nonsense": 1}})
    assert "unexpected argument" in unknown


def test_tool_reports_paths(tmp_path, captured):
    calls, replies = captured
    replies.append(FakeResponse(200, {"images": [B64]}))
    te = _executor(tmp_path)
    out = te.exec_tool({"name": "image_generate", "input": {"prompt": "an owl", "path": str(tmp_path / "o")}})
    assert out.startswith("Generated 1 image via venice")
    assert str(tmp_path / "o") in out
    assert (tmp_path / "o").is_dir()


def test_tool_error_keeps_the_error_prefix(tmp_path, captured):
    calls, replies = captured
    replies.append(FakeResponse(401, "nope"))
    te = _executor(tmp_path)
    out = te.exec_tool({"name": "image_generate", "input": {"prompt": "x"}})
    assert out.startswith("Error:")
