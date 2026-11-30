"""Tests for the persistent conversation archive (ConversationStore).

Covers the contract the TUI depends on:

* conversations are addressable by short id and survive a round-trip
* ``list()`` reads only the index (cheap) and orders newest-first
* both halves of the state (API messages + render scrollback) are restored
* corrupt / partial files degrade instead of raising
* the legacy single-blob scrollback is migrated exactly once
"""

from __future__ import annotations

import json

from ryu_ai.conversations import ConversationStore, derive_summary


def _store(tmp_path):
    return ConversationStore(tmp_path / "conversations")


def _msgs(text="hello world"):
    return [{"role": "user", "content": [{"type": "text", "text": text}]}]


def test_save_assigns_sequential_ids(tmp_path):
    s = _store(tmp_path)
    assert s.save(_msgs("first"), []) == "1"
    assert s.save(_msgs("second"), []) == "2"


def test_truncated_index_is_rebuilt_not_wiped(tmp_path):
    s = _store(tmp_path)
    for text in ("one", "two", "three"):
        s.save(_msgs(text), [])
    s.index_path.write_text(s.index_path.read_text()[:-3])
    assert sorted(m.id for m in s.list()) == ["1", "2", "3"]
    assert s.save(_msgs("four"), []) == "4"
    assert sorted(m.id for m in s.list()) == ["1", "2", "3", "4"]
    assert len(list(s.root.glob("index.corrupt-*.json.bak"))) == 1


def test_missing_index_is_rebuilt_from_payloads(tmp_path):
    s = _store(tmp_path)
    s.save(_msgs("one"), [])
    s.save(_msgs("two"), [])
    s.index_path.unlink()
    assert sorted(m.id for m in s.list()) == ["1", "2"]
    assert s.save(_msgs("three"), []) == "3"
    assert sorted(m.id for m in s.list()) == ["1", "2", "3"]


def test_empty_store_lists_nothing(tmp_path):
    s = _store(tmp_path)
    assert s.list() == []
    assert s.save(_msgs("one"), []) == "1"


def test_non_object_index_does_not_crash(tmp_path):
    s = _store(tmp_path)
    s.save(_msgs("one"), [], name="alpha")
    s.index_path.write_text("[]")
    assert [m.id for m in s.list()] == ["1"]
    assert s.resolve("alpha").id == "1"
    assert s.save(_msgs("two"), []) == "2"
    assert json.loads(s.index_path.read_text())["conversations"]


def test_round_trip_preserves_both_halves(tmp_path):
    s = _store(tmp_path)
    scroll = [{"kind": "message", "role": "user", "content": "hi"}]
    cid = s.save(_msgs("fix the parser"), scroll, tokens=99)
    conv = s.load(cid)
    assert conv is not None
    assert conv.messages == _msgs("fix the parser")
    assert conv.scrollback == scroll
    assert conv.meta.tokens == 99


def test_empty_conversation_is_not_archived(tmp_path):
    s = _store(tmp_path)
    assert s.save([], []) is None
    assert s.list() == []


def test_saving_with_existing_id_updates_in_place(tmp_path):
    s = _store(tmp_path)
    cid = s.save(_msgs("a"), [])
    again = s.save(_msgs("a") * 3, [], conv_id=cid)
    assert again == cid
    assert len(s.list()) == 1
    assert s.load(cid).meta.message_count == 3


def test_list_is_newest_first(tmp_path):
    s = _store(tmp_path)
    a = s.save(_msgs("older"), [])
    b = s.save(_msgs("newer"), [])
    ids = [m.id for m in s.list()]
    assert ids.index(b) < ids.index(a)


def test_list_does_not_read_payloads(tmp_path):
    """Listing must stay cheap: deleting payload files leaves the index usable."""
    s = _store(tmp_path)
    cid = s.save(_msgs("summary text here"), [])
    (s.root / f"{cid}.json").unlink()
    entries = s.list()
    assert len(entries) == 1
    assert entries[0].summary == "summary text here"


def test_metadata_has_display_fields(tmp_path):
    s = _store(tmp_path)
    cid = s.save(_msgs("do a thing"), [])
    meta = s.list()[0]
    assert meta.id == cid
    assert meta.summary == "do a thing"
    assert meta.age().endswith(("s", "m", "h", "d"))
    assert len(meta.when()) >= 10


def test_summary_prefers_first_user_turn(tmp_path):
    msgs = [
        {"role": "user", "content": [{"type": "text", "text": "the real intent"}]},
        {"role": "assistant", "content": "some reply"},
        {"role": "user", "content": [{"type": "text", "text": "later turn"}]},
    ]
    assert derive_summary(msgs, []) == "the real intent"


def test_summary_falls_back_to_scrollback(tmp_path):
    scroll = [{"kind": "message", "role": "user", "content": "from scrollback"}]
    assert derive_summary([], scroll) == "from scrollback"


def test_summary_strips_steering_marker_and_truncates():
    long = "[steering] " + ("x" * 200)
    out = derive_summary([{"role": "user", "content": long}], [])
    assert not out.startswith("[steering]")
    assert len(out) <= 72


def test_resolve_by_id_and_unique_name_prefix(tmp_path):
    s = _store(tmp_path)
    cid = s.save(_msgs("x"), [], name="parser-work")
    assert s.resolve(cid).id == cid
    assert s.resolve("parser").id == cid
    assert s.resolve("nope") is None


def test_resolve_ambiguous_prefix_returns_none(tmp_path):
    s = _store(tmp_path)
    s.save(_msgs("a"), [], name="alpha-one")
    s.save(_msgs("b"), [], name="alpha-two")
    assert s.resolve("alpha") is None


def test_rename_and_delete(tmp_path):
    s = _store(tmp_path)
    cid = s.save(_msgs("x"), [])
    assert s.rename(cid, "renamed")
    assert s.list()[0].name == "renamed"
    assert s.delete(cid)
    assert s.list() == []
    assert s.load(cid) is None


def test_delete_unknown_is_false(tmp_path):
    assert _store(tmp_path).delete("404") is False


def test_deleted_id_is_not_reused_while_payload_orphaned(tmp_path):
    """A payload whose index entry vanished must not be overwritten."""
    s = _store(tmp_path)
    s.save(_msgs("keep"), [])
    (s.root / "index.json").unlink()
    assert s.save(_msgs("new"), []) == "2"


def test_corrupt_index_is_rebuilt_from_payloads(tmp_path):
    s = _store(tmp_path)
    s.save(_msgs("x"), [])
    (s.root / "index.json").write_text("{not json")
    assert [m.id for m in s.list()] == ["1"]


def test_corrupt_payload_returns_none(tmp_path):
    s = _store(tmp_path)
    cid = s.save(_msgs("x"), [])
    (s.root / f"{cid}.json").write_text("<<<garbage")
    assert s.load(cid) is None


def test_unserialisable_values_do_not_abort_save(tmp_path):
    s = _store(tmp_path)
    cid = s.save(_msgs("x"), [{"kind": "tool", "widget": object()}])
    assert cid is not None
    assert s.load(cid) is not None


def test_index_entry_tolerates_unknown_fields(tmp_path):
    s = _store(tmp_path)
    s.save(_msgs("x"), [])
    raw = json.loads((s.root / "index.json").read_text())
    raw["conversations"][0]["from_the_future"] = True
    (s.root / "index.json").write_text(json.dumps(raw))
    assert len(s.list()) == 1


def test_scrollback_is_bounded(tmp_path):
    from ryu_ai.conversations import MAX_RECORDS

    s = _store(tmp_path)
    big = [{"kind": "message", "role": "user", "content": str(i)} for i in range(MAX_RECORDS + 250)]
    cid = s.save(_msgs("x"), big)
    records = s.load(cid).scrollback
    assert len(records) == MAX_RECORDS
    assert records[-1]["content"] == str(MAX_RECORDS + 249)


def test_legacy_scrollback_imported_once(tmp_path):
    s = _store(tmp_path)
    legacy = tmp_path / "scrollback"
    legacy.mkdir()
    (legacy / "session_0.json").write_text(
        json.dumps({"name": "main", "records": [{"kind": "message", "role": "user", "content": "old work"}]})
    )
    cid = s.import_legacy_scrollback(legacy)
    assert cid is not None
    assert s.load(cid).scrollback[0]["content"] == "old work"
    assert s.import_legacy_scrollback(legacy) is None
    assert len(s.list()) == 1


def test_legacy_import_is_idempotent_if_source_reappears(tmp_path):
    """An older build still running rewrites session_0.json on its own timer.

    The marker file — not merely the rename — is what stops that from importing
    duplicate history on every startup.
    """
    s = _store(tmp_path)
    legacy = tmp_path / "scrollback"
    legacy.mkdir()
    blob = json.dumps({"records": [{"kind": "message", "role": "user", "content": "x"}]})
    (legacy / "session_0.json").write_text(blob)
    assert s.import_legacy_scrollback(legacy) is not None
    (legacy / "session_0.json").write_text(blob)
    assert s.import_legacy_scrollback(legacy) is None
    assert len(s.list()) == 1


def test_legacy_import_ignores_missing_or_empty(tmp_path):
    s = _store(tmp_path)
    legacy = tmp_path / "scrollback"
    legacy.mkdir()
    assert s.import_legacy_scrollback(legacy) is None
    (legacy / "session_0.json").write_text(json.dumps({"records": []}))
    assert s.import_legacy_scrollback(legacy) is None
