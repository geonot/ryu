"""Guard against config fields that nothing reads.

THE BUG CLASS THIS GUARDS (partially): ``free_auto_failover`` was defined,
set by ``/free auto on``, and asserted by three tests -- and read by nothing
on the send path. It was a dead flag for three review cycles while the suite
stayed green, because the tests certified STATE MUTATION rather than EFFECT.

WHAT THIS TEST CATCHES: the crude form -- a config field that no line of code
references at all (neither ``.field`` nor the string literal ``"field"``).

WHAT IT DOES NOT CATCH, AND WHY THAT MATTERS: it would NOT have caught
``free_auto_failover``. That field *was* read -- by ``/free auto`` for display
-- it just never reached the execution path. A reader-grep cannot distinguish
"read to report state" from "read to change behaviour", and pretending
otherwise would make this test a false comfort of exactly the kind that hid
the original defect.

The real guard for the subtle form is behavioural: see
``test_free_failover.py::test_flag_changes_send_path_behavior``, which asserts
that flipping the flag changes what a failing send does. Add the analogous
test whenever a new flag gates behaviour. This file catches only the case
where nobody wrote even that.
"""

from __future__ import annotations

import re
from pathlib import Path

from ryu_ai.config import Config

ROOT = Path(__file__).resolve().parent.parent


def _source_texts() -> dict[Path, str]:
    """Every first-party source file that could read a config field."""
    files = list((ROOT / "ryu_ai").rglob("*.py"))
    tui = ROOT / "tui.py"
    if tui.exists():
        files.append(tui)
    return {p: p.read_text() for p in files}


def _config_fields() -> list[str]:
    return [f for f in Config.__dataclass_fields__ if not f.startswith("_")]


def _is_read(field: str, texts: dict[Path, str]) -> bool:
    """True if *field* is referenced anywhere as an attribute or a string key.

    The declaration line in ``config.py`` (``    field: type = ...``) has no
    leading dot and no quotes, so it cannot match either pattern -- a field is
    only "read" if some line actually dereferences it.
    """
    attr = re.compile(rf"\.{re.escape(field)}\b")
    literal = re.compile(rf"""["']{re.escape(field)}["']""")
    return any(attr.search(text) or literal.search(text) for text in texts.values())


def test_every_config_field_is_read_somewhere():
    """No config field may exist that no code path references.

    Catches the crude dead-flag form. Read the module docstring for what it
    deliberately does not catch.
    """
    texts = _source_texts()
    unread = [f for f in _config_fields() if not _is_read(f, texts)]
    assert not unread, (
        "Config fields referenced nowhere (dead config): "
        + ", ".join(sorted(unread))
        + "\nEither wire them into a code path or delete them. A field that "
        "nothing reads is a promise the code does not keep."
    )


def test_guard_has_fields_to_check():
    """Sanity: the introspection found the dataclass. Guards against a silent
    no-op if Config stops being a dataclass."""
    assert len(_config_fields()) > 40


def test_free_auto_failover_has_a_behavioural_reader():
    """The specific field that was dead must be read on a send path.

    This is the targeted half of the guard: it asserts the field appears in
    ``core.py`` (where ``_send_message`` lives), not merely in a slash handler.
    """
    core = (ROOT / "ryu_ai" / "core.py").read_text()
    assert "free_auto_failover" in core
