"""persist=false: show the result, then swap it for an id stub.

The contract these tests pin:

1. The model ALWAYS sees the full result in the turn that produced it. Hiding
   it up front just turns one result into a fetch loop.
2. It is persisted to ``.ryu/out/tool_results/<id>.txt`` so it is recoverable.
3. One assistant turn later — after the model has demonstrably read it — the
   body is replaced by a short id stub.
4. ``fetch_result`` revives it by id.
5. There is no head+tail "keep half" behaviour. Half a result is the worst of
   both: the interesting line is gone, and the bytes are still in context.

WHY THE ORDER MATTERS (cost). ryu marks a moving cache breakpoint at the tail
of the last message, so providers cache the longest matching PREFIX. Rewriting
a message at position k preserves the cache for [0,k) and misses everything
after it. Stubbing old results (small k) would invalidate almost the entire
cached prefix — that is why "clear results after N turns" loses money. Stubbing
the result the model read ONE TURN AGO (k at the tail) invalidates only that
single new turn, which is being billed fresh anyway. Same mechanism, opposite
end of the list, opposite cost.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from ryu_ai.tools import ToolExecutor

TOOLS = json.loads((Path(__file__).resolve().parent.parent / "ryu_ai" / "tools.json").read_text())


def _executor(tmp_path: Path) -> ToolExecutor:
    agent = SimpleNamespace(
        config=SimpleNamespace(
            tools=TOOLS,
            data_root=tmp_path,
            dangerous_commands="yolo",
            shell_timeout=30,
            permission_mode="yolo",
            sandbox="none",
            get_effective_commands=lambda: {
                "build": "",
                "run": "",
                "test": "",
                "lint": "",
                "lint_fix": "",
            },
        ),
        api=None,
        messages=[],
        context_mgr=None,
        _undo_history={},
    )
    return ToolExecutor(agent)


def _big(n: int = 600) -> str:
    return "\n".join(f"{i:04d} " + "x" * 40 for i in range(n))


def _results(tmp_path: Path) -> list[Path]:
    return sorted((tmp_path / "out" / "tool_results").glob("*.txt"))


def test_bash_result_is_returned_in_full(tmp_path):
    """No elision: the whole body reaches the model, including the last line."""
    te = _executor(tmp_path)
    body = _big()
    inline = te.prepare_result("bash", {}, "t1", body)
    assert inline == body
    assert "0000 " in inline and "0599" in inline
    assert "bytes omitted" not in inline


def test_persisted_result_is_redacted_and_private(tmp_path):
    te = _executor(tmp_path)
    secret = "sk-ant-api03-" + "A" * 40
    rid, path = te.persist_result(f"ANTHROPIC_API_KEY={secret}\nok\n", "bash")
    stored = Path(path)
    assert secret not in stored.read_text()
    assert "ok" in stored.read_text()
    assert stored.stat().st_mode & 0o777 == 0o600


def test_bash_result_is_persisted_under_tool_results(tmp_path):
    te = _executor(tmp_path)
    body = _big()
    rid, path = te.persist_result(body, "bash")
    stored = _results(tmp_path)
    assert len(stored) == 1
    assert stored[0].name == f"{rid}.txt"
    assert stored[0].read_text() == body
    assert str(stored[0]) == path


def test_stub_is_queued_not_applied_immediately(tmp_path):
    """The model must be able to read the result before it is swapped out."""
    te = _executor(tmp_path)
    te.prepare_result("bash", {}, "t1", _big())
    assert "t1" in te._stub_queue

    messages = [{"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": _big()}]}]
    te.apply_stubs(messages)
    content = messages[0]["content"][0]["content"]
    assert content.startswith("[ryu:result ")
    assert "fetch_result" in content
    assert len(content) < 2_500, "the stub keeps only a short excerpt of the body"


def test_apply_stubs_consumes_the_queue_once(tmp_path):
    te = _executor(tmp_path)
    te.prepare_result("bash", {}, "t1", _big())
    messages = [{"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": _big()}]}]
    assert te.apply_stubs(messages) == 1
    assert te.apply_stubs(messages) == 0
    assert te._stub_queue == {}


def test_stub_names_the_id_that_fetch_result_accepts(tmp_path):
    te = _executor(tmp_path)
    body = _big()
    te.prepare_result("bash", {}, "t1", body)
    stub = te._stub_queue["t1"]
    rid = stub.split("[ryu:result ", 1)[1].split("]", 1)[0]
    revived = te._exec_fetch_result({"id": rid})
    assert body in revived
    assert f"[ryu:result {rid}]" in revived


def test_fetch_result_accepts_a_unique_prefix(tmp_path):
    te = _executor(tmp_path)
    body = _big()
    rid, _ = te.persist_result(body, "bash")
    assert body in te._exec_fetch_result({"id": rid[:8]})


def test_fetch_result_reports_a_missing_id_usefully(tmp_path):
    te = _executor(tmp_path)
    te.persist_result(_big(), "bash")
    out = te._exec_fetch_result({"id": "deadbeefdeadbeef"})
    assert out.startswith("Error: no stored result with id")
    assert "Recent ids" in out


def test_fetch_result_requires_an_id(tmp_path):
    out = _executor(tmp_path)._exec_fetch_result({})
    assert out.startswith("Error: No id provided")


def test_file_reads_persist_by_default(tmp_path):
    """Reads get cited later; they stay in context unless told otherwise."""
    te = _executor(tmp_path)
    assert te.should_persist("multi_file_read", {})
    assert te.should_persist("file_overview", {})
    te.prepare_result("multi_file_read", {}, "t1", _big())
    assert te._stub_queue == {}


def test_bulk_tools_do_not_persist_by_default(tmp_path):
    te = _executor(tmp_path)
    for name in ("bash", "search_files", "job", "test", "lint", "git"):
        assert not te.should_persist(name, {}), name


def test_explicit_persist_overrides_the_tool_default(tmp_path):
    te = _executor(tmp_path)
    assert te.should_persist("bash", {"persist": True})
    assert not te.should_persist("multi_file_read", {"persist": False})


def test_a_call_that_opts_in_keeps_its_body(tmp_path):
    te = _executor(tmp_path)
    te.prepare_result("bash", {"persist": True}, "t1", _big())
    assert te._stub_queue == {}
    assert _results(tmp_path) == []


def test_small_results_are_left_alone(tmp_path):
    """A 3-line tool result costs less than the stub that would replace it."""
    te = _executor(tmp_path)
    small = "ok\n" + "y" * 100
    assert te.prepare_result("bash", {}, "t1", small) == small
    assert te._stub_queue == {}


def test_results_just_over_the_old_gate_stay_inline(tmp_path):
    """The churn case: ~3KB bash output must not become stub -> fetch -> stub.

    Measured over the 500 results actually resident in the store: median 3.0KB
    and 76% under 4KB. Stubbing those cost one fetch round trip each — and a
    round trip re-sends the whole conversation to reclaim ~2KB, which is why the
    gate moved to 4KB.
    """
    te = _executor(tmp_path)
    body = "x" * 3_000  # over the previous 2_000 gate, under the new one
    assert te.prepare_result("bash", {}, "t1", body) == body
    assert te._stub_queue == {}, "a 3KB result must not be queued for stubbing"
    assert _results(tmp_path) == [], "and must not be written to the store at all"


def test_the_gate_is_above_the_measured_median(tmp_path):
    """Anchor the constant to the measurement it was derived from.

    Stubbing a result costs a round trip; keeping it costs its bytes. The gate
    should sit above the population's median so the majority of results — the
    cheap ones — never enter the stub/fetch loop.
    """
    te = _executor(tmp_path)
    assert te._STUB_MIN_BYTES >= 4_000, "the gate must clear the 3.0KB measured median"
    median = "m" * 3_027
    assert te.prepare_result("bash", {}, "t1", median) == median


def test_a_result_over_the_gate_is_still_stubbed(tmp_path):
    """The fix must not disable stubbing — big output still leaves history."""
    te = _executor(tmp_path)
    body = "x" * (te._STUB_MIN_BYTES + 500)
    inline = te.prepare_result("bash", {}, "t1", body)
    assert inline == body, "the model still sees the full text once"
    assert "t1" in te._stub_queue
    assert _results(tmp_path), "and the text is recoverable from the store"


def test_oversized_result_is_capped_inline_but_stored_whole(tmp_path):
    """Past the transport limit the model gets a prefix AND a way to page."""
    te = _executor(tmp_path)
    body = "z" * (te._MAX_INLINE_RESULT_BYTES + 5_000)
    inline = te.prepare_result("bash", {}, "t1", body)
    assert len(inline) < len(body)
    assert "Full text:" in inline
    stored = _results(tmp_path)[0].read_text()
    assert stored == body


def test_stub_is_smaller_than_what_it_replaces(tmp_path):
    te = _executor(tmp_path)
    te.prepare_result("bash", {}, "t1", _big())
    assert len(te._stub_queue["t1"]) < te._STUB_MIN_BYTES


def test_duplicate_bodies_share_one_stored_file(tmp_path):
    """Content-addressed: re-running the same command does not grow the store."""
    te = _executor(tmp_path)
    body = _big()
    a, _ = te.persist_result(body, "bash")
    b, _ = te.persist_result(body, "bash")
    assert a == b
    assert len(_results(tmp_path)) == 1


def test_result_store_is_pruned(tmp_path):
    """.ryu must not become a second audit log."""
    te = _executor(tmp_path)
    keep = te._RESULTS_KEEP
    for i in range(keep + 5):
        te.persist_result(f"body-{i}-" + "q" * 50, "bash")
    assert len(_results(tmp_path)) == keep


def test_stubbed_body_is_not_read_residency(tmp_path):
    """A stub must never serve as the text of a later read: it is a reference.

    If it did, the next read of that file would diff the real file against the
    stub and answer with a bogus "changed" diff whose every added line is the
    file. The guard is checked on the stub's own prefix, so this fails if the
    stub mark ever drifts out of the read-residency skip list.
    """
    f = tmp_path / "single.py"
    f.write_text("\n".join(f"line{i}" for i in range(50)) + "\n")

    te = _executor(tmp_path)
    # A read opted OUT of persistence is the case that stubs a file body.
    te.prepare_result(
        "multi_file_read",
        {"files": [{"path": str(f)}], "persist": False},
        "t1",
        f"--- {f} ---\n{_big()}",
    )
    assert te._stub_queue["t1"].startswith(te._STUB_MARK)
    stub = te._stub_queue["t1"]
    # The first call returns the real text; stub it the way the loop does.
    te.apply_stubs(
        [{"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": stub}]}]
    )
    te.messages = [
        {
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": "t1",
                    "name": "multi_file_read",
                    "input": {"files": [{"path": str(f)}]},
                }
            ],
        },
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": stub}]},
    ]
    assert te._resident_reads() == {}

    # And the observable consequence: a re-read serves the file, not a diff
    # against the stub.
    out = te.exec_tool({"id": "t2", "name": "multi_file_read", "input": {"files": [{"path": str(f)}]}})
    assert "line49" in out
    assert "changed since your read" not in out
    assert te._STUB_MARK not in out


def test_bash_output_has_no_head_tail_split(tmp_path):
    """The head+tail behaviour is gone, not merely disabled."""
    import subprocess

    te = _executor(tmp_path)
    out = te._format_bash_output(
        subprocess.CompletedProcess(args="x", returncode=0, stdout=_big(), stderr="")
    )
    assert out == _big()
    assert "bytes omitted" not in out


def test_fetch_result_schema_is_advertised():
    spec = next(t for t in TOOLS if t["name"] == "fetch_result")
    assert spec["input_schema"]["required"] == ["id"]


def test_persist_is_advertised_on_bash():
    spec = next(t for t in TOOLS if t["name"] == "bash")
    assert "persist" in spec["input_schema"]["properties"]


def test_model_sees_the_full_body_once_then_the_stub(base_config, monkeypatch, chdir_tmp):
    """End-to-end ordering guarantee through the real agent loop.

    The point of the whole design: the request that follows the tool call must
    carry the FULL text (otherwise the model is fetching what it just ran), and
    the request after that must carry the stub. This is asserted on snapshots
    taken at send time, because the loop rewrites the live message list.
    """
    import copy

    from ryu_ai.context import ContextManager
    from ryu_ai.core import Ryu
    from ryu_ai.sessions import SessionManager
    from ryu_ai.tools import ToolExecutor

    from .conftest import FakeBackend

    body = _big(400)

    captured: list[list] = []

    class _Snapshotting(FakeBackend):
        def __init__(self, responses):
            super().__init__(responses)
            self._responses = list(responses)

        def send_message(self, messages, system=None, tools_override=None):
            captured.append(copy.deepcopy(messages))
            self.calls.append({"messages": messages, "system": system, "tools_override": tools_override})
            return self._responses.pop(0)

    responses = [
        {
            "content": [{"type": "tool_use", "id": "b1", "name": "bash", "input": {"command": "big"}}],
            "stop_reason": "tool_use",
        },
        # The model reads the body and carries on — the ordinary case. This
        # second tool call is what forces a third request, which is where the
        # stub must already be in place.
        {
            "content": [{"type": "tool_use", "id": "b2", "name": "bash", "input": {"command": "small"}}],
            "stop_reason": "tool_use",
        },
        {"content": [{"type": "text", "text": "done"}], "stop_reason": "end_turn"},
    ]

    ryu = object.__new__(Ryu)
    ryu.config = base_config
    ryu.config.tools = []
    ryu.allow_user_input = False
    ryu.api = _Snapshotting(responses)
    ryu.session_cost = 0.0
    ryu.active_package = None
    ryu._system_prompt_cache = "SYSTEM"
    ryu._system_prompt_mtime = 0.0
    ryu.sessions = SessionManager(ContextManager(base_config, ryu.api))
    ryu.messages = []
    ryu._undo_history = {}
    ryu.system_mode = "code"
    ryu.tool_executor = ToolExecutor(ryu)
    monkeypatch.setattr(Ryu, "_build_system_blocks", lambda self: "SYSTEM")
    # The real bash handler would run a subprocess; the body shape is what matters.
    monkeypatch.setattr(
        ryu.tool_executor, "exec_tool", lambda tu: body if tu["id"] == "b1" else "ok"
    )

    ryu.send_user_message("run it")

    def _result_text(msgs):
        for m in msgs:
            c = m.get("content")
            if not isinstance(c, list):
                continue
            for b in c:
                if isinstance(b, dict) and b.get("type") == "tool_result" and b.get("tool_use_id") == "b1":
                    return b.get("content")
        return None

    # Request #2 follows the tool call: full text, and it is on disk.
    second = _result_text(captured[1])
    assert second == body
    stored = list((chdir_tmp / ".ryu" / "out" / "tool_results").glob("*.txt"))
    assert len(stored) == 1
    assert stored[0].read_text() == body

    # Request #3 follows the model's acknowledgement: stub.
    third = _result_text(captured[2])
    assert third.startswith("[ryu:result ")
    assert len(third) < 2_500
    rid = third.split("[ryu:result ", 1)[1].split("]", 1)[0]
    assert body in ryu.tool_executor._exec_fetch_result({"id": rid})
