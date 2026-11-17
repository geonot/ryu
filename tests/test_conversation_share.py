"""Tests for conversation export / import / share.

The archive on disk is a private implementation detail (ids, index file). What
these tests pin down is the *portable* surface:

* an export is a self-describing envelope that survives a round-trip
* importing assigns a fresh local id, so a shared archive can never clobber
  the recipient's own conversation 3
* anything that is not our archive is rejected with ``Error:`` rather than
  imported as junk
* the Markdown transcript is readable (roles, tool markers) and bounded
"""

from __future__ import annotations

import json

import pytest

from ryu_ai.conversations import (
    ARCHIVE_KIND,
    ConversationStore,
    export_envelope,
    parse_archive,
    to_markdown,
)


def _store(tmp_path, name="conversations"):
    return ConversationStore(tmp_path / name)


def _msgs(*texts):
    return [{"role": "user", "content": [{"type": "text", "text": t}]} for t in texts]


def _seed(store, name="demo", tokens=42):
    return store.save(
        _msgs("fix the parser"),
        [{"kind": "message", "role": "user", "content": "fix the parser"}],
        name=name,
        tokens=tokens,
    )


def test_export_envelope_is_self_describing(tmp_path):
    s = _store(tmp_path)
    cid = _seed(s)
    ok, text = s.export_archive(cid)
    assert ok
    payload = json.loads(text)
    assert payload["kind"] == ARCHIVE_KIND
    assert payload["version"] == 1
    assert payload["meta"]["name"] == "demo"
    assert payload["messages"][0]["role"] == "user"
    assert payload["exported_at"]


def test_export_to_file(tmp_path):
    s = _store(tmp_path)
    cid = _seed(s)
    target = tmp_path / "out" / "conv.json"
    ok, msg = s.export_archive(cid, target)
    assert ok
    assert target.exists()
    assert "conv.json" in msg
    assert json.loads(target.read_text())["kind"] == ARCHIVE_KIND


def test_export_unknown_id_reports_error(tmp_path):
    ok, msg = _store(tmp_path).export_archive("404")
    assert not ok
    assert msg.startswith("Error:")


def test_round_trip_onto_a_second_machine(tmp_path):
    """The whole point: export here, import there, message history intact."""
    home = _store(tmp_path, "home")
    cid = _seed(home)
    _ok, text = home.export_archive(cid)

    work = _store(tmp_path, "work")
    new_id, msg = work.import_archive(json.loads(text))
    assert new_id is not None
    assert not msg.startswith("Error:")

    conv = work.load(new_id)
    assert conv.messages == _msgs("fix the parser")
    assert conv.scrollback[0]["content"] == "fix the parser"
    assert conv.meta.name == "demo"
    assert conv.meta.tokens == 42


def test_import_never_overwrites_local_ids(tmp_path):
    """Colliding ids are the common failure mode; the archive must lose, not us."""
    home = _store(tmp_path, "home")
    theirs = _seed(home, name="theirs")

    mine = _store(tmp_path, "mine")
    mine_id = _seed(mine, name="mine")
    assert mine_id == theirs  # same numeric id in both stores

    _ok, text = home.export_archive(theirs)
    new_id, _msg = mine.import_archive(json.loads(text))
    assert new_id is not None
    assert new_id != mine_id
    assert mine.load(mine_id).meta.name == "mine"  # untouched
    assert mine.load(new_id).meta.name == "theirs"
    assert len(mine.list()) == 2


def test_import_twice_creates_two_entries(tmp_path):
    """Import is additive, not idempotent — the user asked for a copy."""
    home = _store(tmp_path, "home")
    _ok, text = home.export_archive(_seed(home))
    mine = _store(tmp_path, "mine")
    a, _ = mine.import_archive(json.loads(text))
    b, _ = mine.import_archive(json.loads(text))
    assert a != b
    assert len(mine.list()) == 2


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"kind": "something-else", "version": 1, "messages": []},
        {"kind": ARCHIVE_KIND, "version": 99, "messages": []},
        {"kind": ARCHIVE_KIND, "version": 1, "messages": "not a list"},
        {"kind": ARCHIVE_KIND, "version": 1, "messages": [], "scrollback": {}},
        [1, 2, 3],
        "plain text",
        None,
    ],
)
def test_import_rejects_foreign_or_malformed_payloads(tmp_path, payload):
    store = _store(tmp_path)
    new_id, msg = store.import_archive(payload)
    assert new_id is None
    assert msg.startswith("Error:")
    assert store.list() == []


def test_import_rejects_an_empty_archive(tmp_path):
    """A structurally valid but contentless envelope is not worth an index row."""
    payload = {"kind": ARCHIVE_KIND, "version": 1, "meta": {}, "messages": [], "scrollback": []}
    new_id, msg = _store(tmp_path).import_archive(payload)
    assert new_id is None
    assert "no messages" in msg


def test_import_file_missing_and_corrupt(tmp_path):
    store = _store(tmp_path)
    new_id, msg = store.import_archive_file(tmp_path / "nope.json")
    assert new_id is None and msg.startswith("Error:")

    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    new_id, msg = store.import_archive_file(bad)
    assert new_id is None and msg.startswith("Error:")
    assert store.list() == []


def test_import_tolerates_metadata_from_a_newer_build(tmp_path):
    """Unknown/extra meta fields are decoration — the messages must still land."""
    payload = {
        "kind": ARCHIVE_KIND,
        "version": 1,
        "meta": {"name": "future", "created_at": "2024-01-01T00:00:00+00:00", "colour": "purple"},
        "messages": _msgs("hello"),
        "scrollback": [],
    }
    store = _store(tmp_path)
    new_id, _ = store.import_archive(payload)
    assert new_id is not None
    assert store.load(new_id).messages == _msgs("hello")


def test_parse_archive_fills_missing_meta(tmp_path):
    payload = {"kind": ARCHIVE_KIND, "version": 1, "messages": _msgs("x"), "scrollback": []}
    conv = parse_archive(payload)
    assert conv is not None
    assert conv.meta.id == ""  # assigned on import
    assert conv.meta.created_at and conv.meta.updated_at


def test_export_envelope_roundtrips_through_parse(tmp_path):
    s = _store(tmp_path)
    conv = s.load(_seed(s))
    parsed = parse_archive(export_envelope(conv))
    assert parsed.messages == conv.messages
    assert parsed.scrollback == conv.scrollback


def test_markdown_labels_roles_and_marks_tool_calls(tmp_path):
    s = _store(tmp_path)
    msgs = [
        {"role": "user", "content": "where is the config?"},
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Checking."},
                {"type": "tool_use", "name": "grep", "input": {"q": "x"}},
            ],
        },
    ]
    cid = s.save(msgs, [], name="cfg hunt")
    _ok, doc = s.share_markdown(cid)
    assert doc.startswith("# cfg hunt")
    assert "**User**" in doc
    assert "**Ryu**" in doc
    assert "where is the config?" in doc
    assert "[tool: grep]" in doc
    # A transcript is evidence: the arguments are the point, not noise.
    assert '"q": "x"' in doc
    assert "```json" in doc


def test_markdown_to_file_and_unknown_id(tmp_path):
    s = _store(tmp_path)
    cid = _seed(s)
    target = tmp_path / "notes.md"
    ok, msg = s.share_markdown(cid, target)
    assert ok and target.exists()
    assert "notes.md" in msg

    ok, msg = s.share_markdown("404")
    assert not ok and msg.startswith("Error:")


def test_markdown_never_truncates(tmp_path):
    """Sharing is for evidence, not for a tweet: long content survives intact.

    A session that ran long is exactly the one worth sharing in full, so the
    transcript must reproduce every character.
    """
    s = _store(tmp_path)
    long = "y" * 50_000
    cid = s.save(_msgs(long, long, long, long), [])
    doc = to_markdown(s.load(cid))
    assert doc.count("y" * 50_000) == 4
    assert "truncated" not in doc.lower()


def test_markdown_keeps_tool_results(tmp_path):
    """Tool output is half the story — dropping it misrepresents the run."""
    s = _store(tmp_path)
    msgs = [
        {
            "role": "assistant",
            "content": [
                {"type": "tool_use", "id": "t1", "name": "bash", "input": {"command": "ls -la"}},
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": "total 8\ndrwxr-xr-x 2 me me"},
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "t2", "content": "no such file", "is_error": True},
            ],
        },
    ]
    cid = s.save(msgs, [])
    doc = to_markdown(s.load(cid))
    assert '"command": "ls -la"' in doc
    assert "total 8" in doc
    assert "drwxr-xr-x 2 me me" in doc
    assert "[result (error)]" in doc
    assert "no such file" in doc


def test_markdown_keeps_thinking_and_unknown_blocks(tmp_path):
    """Future block types degrade to a fenced dump, never to silence."""
    s = _store(tmp_path)
    msgs = [
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "deliberating"},
                {"type": "hologram", "payload": "future"},
                {"type": "image", "source": {"media_type": "image/png"}},
            ],
        }
    ]
    cid = s.save(msgs, [])
    doc = to_markdown(s.load(cid))
    assert "deliberating" in doc
    assert '"payload": "future"' in doc
    assert "[hologram]" in doc
    assert "[image: image/png]" in doc


def test_markdown_of_conversation_without_messages(tmp_path):
    s = _store(tmp_path)
    cid = s.save([], [{"kind": "message", "role": "user", "content": "scrollback only"}])
    doc = to_markdown(s.load(cid))
    assert "no messages recorded" in doc


# --- command surface -------------------------------------------------------


class _FakeRyu:
    """Just enough of Ryu for ``_cmd_conversation``'s share/export paths."""

    def __init__(self, root):
        self.conversations = ConversationStore(root)
        self._active_conversation_id = None

    from ryu_ai.core import Ryu

    _cmd_conversation = Ryu._cmd_conversation


def test_command_export_import_share(tmp_path):
    home = _FakeRyu(tmp_path / "home")
    home.conversations.save(_msgs("shared work"), [], name="pairing")
    archive = tmp_path / "archive.json"

    out = home._cmd_conversation(f"export 1 {archive}")
    assert "Exported conversation 1" in out
    assert archive.exists()

    work = _FakeRyu(tmp_path / "work")
    out = work._cmd_conversation(f"import {archive}")
    assert "Imported conversation 1" in out
    assert "/conversations restore 1" in out
    assert work.conversations.load("1").meta.name == "pairing"

    md = tmp_path / "pairing.md"
    out = work._cmd_conversation(f"share 1 {md}")
    assert "Markdown transcript" in out
    assert "shared work" in md.read_text()


def test_command_export_without_path_prints_envelope(tmp_path):
    r = _FakeRyu(tmp_path)
    r.conversations.save(_msgs("print me"), [])
    out = r._cmd_conversation("export 1")
    assert json.loads(out)["kind"] == ARCHIVE_KIND


def test_command_usage_and_errors(tmp_path):
    r = _FakeRyu(tmp_path)
    assert "Usage: /conversations export" in r._cmd_conversation("export")
    assert "Usage: /conversations import" in r._cmd_conversation("import")
    assert "Usage: /conversations share" in r._cmd_conversation("share")
    assert r._cmd_conversation("import /nope/missing.json").startswith("Error:")
    assert r._cmd_conversation("share 9").startswith("Error:")


def test_registry_documents_the_new_subcommands():
    from ryu_ai import commands as cmdreg

    cmd = cmdreg.get("conversations")
    names = {s.name for s in cmd.subs}
    assert {"export", "import", "share"} <= names
    assert cmdreg.resolve_sub(cmd, "dump 1") == ("export", "1")
    assert cmdreg.resolve_sub(cmd, "md 1") == ("share", "1")
