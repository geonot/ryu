"""Tests for streaming response support (task 2).

Definition of done:
  * the TUI renders assistant text incrementally on at least one backend,
  * non-streaming backends are unaffected,
  * tool_use/tool_result pairing is preserved across a streamed turn.

The riskiest bug this feature can introduce is *duplicated* assistant text:
the stream renders tokens as they arrive, and then ``_handle_response``
renders the same text again from the final response. The
``test_streamed_text_is_not_duplicated`` case pins that.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from .conftest import FakeBackend


class StreamingFake(FakeBackend):
    """A backend that emits text in chunks, like the real SDK stream."""

    chunks = ["Hel", "lo, ", "world!"]

    def supports_streaming(self) -> bool:
        return True

    def stream_message(self, messages, system=None, tools_override=None, on_token=None):
        if on_token is not None:
            for c in self.chunks:
                on_token(c)
        return self.send_message(messages, system, tools_override)


def test_default_stream_message_emits_full_text_once():
    """Non-streaming backends keep working: one callback with the whole text."""
    be = FakeBackend([{"content": [{"type": "text", "text": "complete answer"}], "stop_reason": "end_turn"}])
    seen: list[str] = []
    resp = be.stream_message([{"role": "user", "content": "x"}], on_token=seen.append)
    assert seen == ["complete answer"]
    assert resp["stop_reason"] == "end_turn"


def test_default_stream_message_without_callback():
    """on_token is optional; the response must still come back intact."""
    be = FakeBackend([{"content": [{"type": "text", "text": "hi"}], "stop_reason": "end_turn"}])
    assert be.stream_message([{"role": "user", "content": "x"}])["content"][0]["text"] == "hi"


def test_default_stream_message_concatenates_multiple_text_blocks():
    be = FakeBackend(
        [
            {
                "content": [
                    {"type": "text", "text": "part one "},
                    {"type": "text", "text": "part two"},
                ],
                "stop_reason": "end_turn",
            }
        ]
    )
    seen: list[str] = []
    be.stream_message([{"role": "user", "content": "x"}], on_token=seen.append)
    assert seen == ["part one part two"]


def test_default_stream_message_skips_callback_for_tool_only_turn():
    """A pure tool_use turn has no text; on_token must not fire with ''."""
    be = FakeBackend(
        [
            {
                "content": [{"type": "tool_use", "id": "t1", "name": "bash", "input": {}}],
                "stop_reason": "tool_use",
            }
        ]
    )
    seen: list[str] = []
    be.stream_message([{"role": "user", "content": "x"}], on_token=seen.append)
    assert seen == []


def test_base_backend_reports_no_streaming():
    assert FakeBackend().supports_streaming() is False


def test_stream_message_returns_same_shape_as_send_message():
    """Streaming is additive: the response contract is unchanged."""
    payload = {
        "content": [
            {"type": "text", "text": "thinking"},
            {"type": "tool_use", "id": "t1", "name": "bash", "input": {"command": "ls"}},
        ],
        "stop_reason": "tool_use",
    }
    a = FakeBackend([dict(payload)]).send_message([])
    b = FakeBackend([dict(payload)]).stream_message([], on_token=lambda _c: None)
    assert a == b


def test_anthropic_stream_uses_final_message_for_tool_blocks():
    """Tool blocks must come from get_final_message(), never from text deltas.

    Reassembling tool_use from partial JSON deltas is where hand-rolled
    streaming breaks tool_use/tool_result pairing; this pins that we run the
    final message through the same _to_ryu_response as the blocking path.
    """
    from ryu_ai.backends import AnthropicBackend

    class FinalMsg:
        content = [
            type("T", (), {"type": "text", "text": "let me check"})(),
            type("U", (), {"type": "tool_use", "id": "tu_1", "name": "bash", "input": {"command": "ls"}})(),
        ]
        stop_reason = "tool_use"
        usage = None

    class Stream:
        text_stream = ["let ", "me ", "check"]

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def get_final_message(self):
            return FinalMsg()

    class Native(AnthropicBackend):
        @property
        def backend_name(self) -> str:
            return "test-native"

    class _Exc(Exception):
        pass

    class Messages:
        def stream(self, **kwargs):
            return Stream()

    class Client:
        messages = Messages()

    be = Native.__new__(Native)
    be.client = Client()
    be._build_request = lambda m, s, t: {"model": "claude-x", "messages": m}
    be._prepare_request = lambda: None
    be.MAX_RETRIES = 1
    be._anthropic = type(
        "SDK",
        (),
        {
            "AuthenticationError": _Exc,
            "RateLimitError": _Exc,
            "APIStatusError": _Exc,
            "APIConnectionError": _Exc,
            "APITimeoutError": _Exc,
        },
    )

    seen: list[str] = []
    resp = be.stream_message([{"role": "user", "content": "x"}], on_token=seen.append)

    assert "".join(seen) == "let me check"
    tool_uses = [b for b in resp["content"] if b["type"] == "tool_use"]
    assert tool_uses and tool_uses[0]["id"] == "tu_1"
    assert tool_uses[0]["input"] == {"command": "ls"}
    assert resp["stop_reason"] == "tool_use"


pytest.importorskip("textual")
tui = pytest.importorskip("tui")

from ryu_ai.core import Ryu  # noqa: E402

from .eval.conftest import make_eval_ryu  # noqa: E402


@pytest.fixture
def tui_app(base_config, monkeypatch, chdir_tmp):
    monkeypatch.setenv("HOME", str(chdir_tmp))
    monkeypatch.setattr(tui, "_SETTINGS_PATH", chdir_tmp / ".ryu" / "tui_settings.json")
    monkeypatch.setattr(Ryu, "_build_system_blocks", lambda self: "SYSTEM")

    def factory(responses: list[dict[str, Any]], backend_cls=None):
        ryu = make_eval_ryu(base_config, responses)
        if backend_cls is not None:
            api = backend_cls(responses)
            ryu.api = api
            ryu.context_mgr.api = api
        monkeypatch.setattr(tui, "Ryu", lambda *a, **k: ryu)
        return tui.RyuTUI()

    return factory


def _texts(app) -> list[str]:
    pane = app.query_one("#conversation", tui.ConversationPane)
    return [str(getattr(c, "text", "") or "") for c in pane.children if isinstance(c, tui.MessageBlock)]


async def _drive(app, text: str):
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        await app._process_message(text).wait()
        await pilot.pause()
        return _texts(app)


def _run(coro):
    return asyncio.run(coro)


def test_streamed_text_is_not_duplicated(tui_app):
    """The core regression: stream renders tokens, _handle_response must not
    render the same text a second time."""

    async def main():
        app = tui_app(
            [{"content": [{"type": "text", "text": "Hello, world!"}], "stop_reason": "end_turn"}],
            backend_cls=StreamingFake,
        )
        texts = await _drive(app, "hi")
        assert texts.count("Hello, world!") == 1, texts

    _run(main())


def test_streamed_text_reaches_the_pane(tui_app):
    async def main():
        app = tui_app(
            [{"content": [{"type": "text", "text": "Hello, world!"}], "stop_reason": "end_turn"}],
            backend_cls=StreamingFake,
        )
        assert any("Hello, world!" in t for t in await _drive(app, "hi"))

    _run(main())


def test_non_streaming_backend_still_renders(tui_app):
    """Backends without streaming must be completely unaffected."""

    async def main():
        app = tui_app([{"content": [{"type": "text", "text": "plain response"}], "stop_reason": "end_turn"}])
        texts = await _drive(app, "hi")
        assert any("plain response" in t for t in texts)
        assert texts.count("plain response") == 1

    _run(main())


def test_tool_pairing_preserved_across_streamed_turn(tui_app):
    """Definition of done: tool_use/tool_result stay paired when streaming."""

    async def main():
        app = tui_app(
            [
                {
                    "content": [
                        {"type": "text", "text": "checking"},
                        {"type": "tool_use", "id": "tu_1", "name": "bash", "input": {"command": "echo hi"}},
                    ],
                    "stop_reason": "tool_use",
                },
                {"content": [{"type": "text", "text": "done"}], "stop_reason": "end_turn"},
            ],
            backend_cls=StreamingFake,
        )
        await _drive(app, "run it")

        use_ids, result_ids = set(), set()
        for msg in app.ryu.messages:
            if not isinstance(msg.get("content"), list):
                continue
            for b in msg["content"]:
                if not isinstance(b, dict):
                    continue
                if b.get("type") == "tool_use":
                    use_ids.add(b.get("id"))
                elif b.get("type") == "tool_result":
                    result_ids.add(b.get("tool_use_id"))
        assert use_ids and not (use_ids - result_ids), f"orphaned: {use_ids - result_ids}"

    _run(main())


def test_stream_error_does_not_leave_empty_block(tui_app):
    """A mid-stream failure must surface an error and clean up the block."""

    class Exploding(StreamingFake):
        def stream_message(self, messages, system=None, tools_override=None, on_token=None):
            if on_token:
                on_token("partial")
            raise RuntimeError("stream exploded (scripted)")

    async def main():
        app = tui_app(
            [{"content": [{"type": "text", "text": "never"}], "stop_reason": "end_turn"}],
            backend_cls=Exploding,
        )
        texts = await _drive(app, "hi")
        assert any("API error" in t for t in texts), texts
        assert app._stream_block is None
        assert not app._processing

    _run(main())


def test_scrollback_records_streamed_text_once(tui_app):
    """Appending per token would write hundreds of partial duplicates."""

    async def main():
        app = tui_app(
            [{"content": [{"type": "text", "text": "Hello, world!"}], "stop_reason": "end_turn"}],
            backend_cls=StreamingFake,
        )
        await _drive(app, "hi")
        recs = [
            r
            for r in (app.ryu.sessions.active.scrollback or [])
            if isinstance(r, dict) and r.get("role") == "assistant"
        ]
        assert sum(1 for r in recs if r.get("content") == "Hello, world!") == 1, recs

    _run(main())


def test_tui_round_caches_ir_prefetches_and_traces_tools(tui_app, monkeypatch):
    """TUI loop parity with core.py: single IR build per round, readonly prefetch,
    tool_call traces, and shared compaction snapshot."""
    from ryu_ai.core import Ryu

    async def main():
        app = tui_app(
            [
                {
                    "content": [
                        {"type": "tool_use", "id": "t1", "name": "file_overview", "input": {"path": "."}},
                        {"type": "tool_use", "id": "t2", "name": "task_list", "input": {}},
                    ],
                    "stop_reason": "tool_use",
                },
                {"content": [{"type": "text", "text": "all done"}], "stop_reason": "end_turn"},
            ],
            backend_cls=StreamingFake,
        )
        builds = {"n": 0}
        real_parts = Ryu._build_system_parts

        def counting_parts(self):
            builds["n"] += 1
            return real_parts(self)

        monkeypatch.setattr(Ryu, "_build_system_parts", counting_parts)

        prefetched: list[int] = []
        real_pf = app.ryu.tool_executor.prefetch_readonly

        def spy_pf(uses):
            prefetched.append(len(uses))
            return real_pf(uses)

        monkeypatch.setattr(app.ryu.tool_executor, "prefetch_readonly", spy_pf)

        traces: list[tuple[str, dict[str, Any]]] = []
        app.ryu._emit_trace = lambda kind, **kw: traces.append((kind, kw))

        await _drive(app, "check project")

        # 2 API round-trips => exactly 2 _build_system_parts calls (1 per round, not 2).
        assert builds["n"] == 2, f"expected 2 IR builds for 2 rounds, got {builds['n']}"
        assert prefetched == [2]
        api_events = [kw for k, kw in traces if k == "api_call"]
        tool_events = [kw for k, kw in traces if k == "tool_call"]
        assert len(api_events) == 2
        assert [e["name"] for e in tool_events] == ["file_overview", "task_list"]

    _run(main())


# ---------------------------------------------------------------------------
# RyuClient.stream must go through Backend._build_request
# ---------------------------------------------------------------------------


class _FakeCompletions:
    """Records the kwargs the SDK would have received, then streams two chunks."""

    def __init__(self):
        self.kwargs = []

    def create(self, **kwargs):
        self.kwargs.append(kwargs)
        chunks = [
            _chunk("hel"),
            _chunk("lo"),
        ]
        return _StreamCtx(chunks)


def _chunk(text):
    from types import SimpleNamespace

    return SimpleNamespace(
        choices=[SimpleNamespace(delta=SimpleNamespace(content=text), finish_reason=None)]
    )


class _StreamCtx:
    def __init__(self, chunks):
        self._chunks = chunks

    def __enter__(self):
        return iter(self._chunks)

    def __exit__(self, *exc):
        return False


def _stream_client(routing=None, model="glm-flash", profile="venice"):
    """An RyuClient whose backend is an OpenAIBackend with a stub SDK client."""
    from types import SimpleNamespace

    from ryu_ai.backends import OpenAIBackend
    from ryu_ai.client import RyuClient
    from ryu_ai.profiles import get_profile

    backend = object.__new__(OpenAIBackend)
    backend.profile = get_profile(profile)
    backend.config = SimpleNamespace(
        model=model,
        max_tokens=100,
        tools=[],
        reasoning_effort="",
        routing=routing or {},
    )
    backend.supports_tools = True
    completions = _FakeCompletions()
    backend.client = SimpleNamespace(chat=SimpleNamespace(completions=completions))

    client = object.__new__(RyuClient)
    client._messages = []
    client._settings = SimpleNamespace(system="")
    client._backend = backend
    client._ensure_backend = lambda: backend
    return client, completions


def test_client_stream_uses_the_request_builder():
    """Streaming used to hand-roll its own payload, so it silently dropped
    routing, reasoning_effort, tools and alias expansion. Two encode paths is
    the same drift class as the three retry loops the refactor deleted."""
    client, completions = _stream_client(routing={"order": ["anthropic"]}, profile="openrouter")
    assert "".join(client.stream("hi")) == "hello"
    kwargs = completions.kwargs[0]
    assert kwargs["stream"] is True
    # The routing block survives -- it did not before.
    assert kwargs["extra_body"] == {"provider": {"order": ["anthropic"]}}


def test_client_stream_does_not_send_tools():
    """The caller only consumes delta.content and never rebuilds tool calls."""
    client, completions = _stream_client()
    list(client.stream("hi"))
    assert "tools" not in completions.kwargs[0]


def test_client_stream_records_history_without_an_empty_turn():
    client, _ = _stream_client()
    list(client.stream("hi"))
    assert client._messages[0] == {"role": "user", "content": "hi"}
    assert client._messages[1]["content"][0]["text"] == "hello"


def test_client_stream_failure_drops_the_unanswered_user_turn():
    client, completions = _stream_client()

    def boom(**kwargs):
        raise RuntimeError("upstream died")

    completions.create = boom
    try:
        list(client.stream("hi"))
    except RuntimeError:
        pass
    assert client._messages == []


def test_client_stream_falls_back_for_non_openai_backends():
    """Anthropic and test doubles stream via the base single-shot path."""
    from types import SimpleNamespace

    from ryu_ai.client import ChatResponse, RyuClient

    class _NonOpenAI:
        backend_name = "anthropic"

        def send_message(self, messages, system=None, tools_override=None):
            return {"content": [{"type": "text", "text": "whole"}], "stop_reason": "end_turn"}

    client = object.__new__(RyuClient)
    client._messages = []
    client._settings = SimpleNamespace(system="")
    client._backend = _NonOpenAI()
    client._ensure_backend = client._backend
    client._ensure_backend = lambda: client._backend
    assert "".join(client.stream("hi")) == "whole"
    assert isinstance(client._messages[-1], dict)
    assert ChatResponse is not None
