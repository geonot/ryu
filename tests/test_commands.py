"""Tests for the consolidated slash-command registry.

The point of the registry is that help, dispatch, and completion are all
derived from one table. These tests enforce exactly that: every registered
command must be dispatchable, every alias must fold to a canonical command,
and help must not be able to document something that does not route.
"""

from __future__ import annotations

import pytest

from ryu_ai import commands as cmdreg
from ryu_ai.core import Ryu

# ── registry integrity ────────────────────────────────────────────────────


def test_every_command_has_a_handler_on_ryu():
    """Help can no longer document a command that does not dispatch.

    This is the regression the registry exists to prevent: the old
    hand-written help string advertised `/free-refresh`, which was never
    routed anywhere.
    """
    missing = [c.name for c in cmdreg.COMMANDS if not hasattr(Ryu, c.handler)]
    assert not missing, f"commands with no handler method: {missing}"


def test_no_duplicate_command_names_or_aliases():
    seen: dict[str, str] = {}
    for cmd in cmdreg.COMMANDS:
        for token in (cmd.name, *cmd.aliases):
            assert token not in seen or seen[token] == cmd.name, (
                f"token '{token}' claimed by both {seen.get(token)} and {cmd.name}"
            )
            seen[token] = cmd.name


def test_every_command_belongs_to_a_declared_group():
    groups = {name for name, _ in cmdreg.GROUPS}
    for cmd in cmdreg.COMMANDS:
        assert cmd.group in groups, f"{cmd.name} has undeclared group '{cmd.group}'"


def test_alias_expansions_point_at_real_commands():
    for alias, expansion in cmdreg.ALIAS_EXPANSIONS.items():
        head = expansion.split()[0]
        assert cmdreg.get(head) is not None, (
            f"alias '{alias}' expands to unknown command '{head}'"
        )


def test_normalisers_point_at_real_commands():
    for _, replacement in cmdreg.NORMALISERS:
        head = replacement.split()[0]
        assert cmdreg.get(head) is not None


def test_subcommand_aliases_do_not_collide_within_a_command():
    for cmd in cmdreg.COMMANDS:
        seen: set[str] = set()
        for sub in cmd.subs:
            for token in (sub.name, *sub.aliases):
                if not token:
                    continue
                assert token not in seen, f"/{cmd.name}: duplicate sub token '{token}'"
                seen.add(token)


def test_every_handler_accepts_an_argument_string():
    """Uniform handler contract: ``handler(arg)`` for every command.

    The dispatcher passes the argument string unconditionally, so a handler
    that forgot to accept one used to blow up with a TypeError only when
    someone typed that specific command.
    """
    import inspect

    bad: list[str] = []
    for cmd in cmdreg.COMMANDS:
        fn = getattr(Ryu, cmd.handler)
        params = list(inspect.signature(fn).parameters.values())
        # drop `self` for plain functions; staticmethods have none
        if params and params[0].name == "self":
            params = params[1:]
        positional = [
            p for p in params
            if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
        ]
        if not positional and not any(p.kind == p.VAR_POSITIONAL for p in params):
            bad.append(f"{cmd.name} -> {cmd.handler}")
    assert not bad, f"handlers that cannot accept an argument string: {bad}"


def test_wants_progress_handlers_accept_progress_callback():
    import inspect

    for cmd in cmdreg.COMMANDS:
        if not cmd.wants_progress:
            continue
        sig = inspect.signature(getattr(Ryu, cmd.handler))
        assert "progress_callback" in sig.parameters, (
            f"/{cmd.name} declares wants_progress but {cmd.handler} has no "
            "progress_callback parameter"
        )


# ── resolution ────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "line,expected_cmd,expected_arg",
    [
        # plurals fold onto the singular namespace
        ("/models", "model", "list"),
        ("/backends", "backend", "list"),
        ("/packages", "package", "list"),
        ("/sessions", "session", "list"),
        # legacy spellings survive
        ("/freebie", "free", "status"),
        ("/clear", "context", "clear"),
        ("/geo us", "route", "geo us"),
        ("/region list", "route", "region list"),
        # cross-namespace normalisation: free/cheap belong to /free
        ("/models free", "free", "list"),
        ("/model free", "free", "list"),
        ("/models cheap", "free", "cheap"),
        # short aliases
        ("/s new scratch", "session", "new scratch"),
        ("/m opus", "model", "opus"),
        ("/f refresh", "free", "refresh"),
        # arguments survive intact
        ("/free refresh force", "free", "refresh force"),
        ("/drive --rounds 5 build the thing", "drive", "--rounds 5 build the thing"),
    ],
)
def test_resolve(line, expected_cmd, expected_arg):
    res = cmdreg.resolve(line)
    assert res.ok, f"{line} did not resolve"
    assert res.command.name == expected_cmd
    assert res.arg == expected_arg


def test_non_slash_text_does_not_resolve():
    assert not cmdreg.resolve("just a normal message").ok
    assert not cmdreg.is_command("hello")


def test_unknown_command_suggests_nearest():
    res = cmdreg.resolve("/thin")
    assert not res.ok
    assert "/think" in res.suggestions


def test_unknown_command_with_no_near_match_suggests_nothing_absurd():
    res = cmdreg.resolve("/zzzzzzzz")
    assert not res.ok
    assert res.suggestions == []


# ── subcommand resolution ─────────────────────────────────────────────────


def test_resolve_sub_folds_aliases():
    cmd = cmdreg.get("session")
    assert cmdreg.resolve_sub(cmd, "ls") == ("list", "")
    assert cmdreg.resolve_sub(cmd, "switch 3") == ("go", "3")
    assert cmdreg.resolve_sub(cmd, "sw 3") == ("go", "3")


def test_resolve_sub_passes_through_non_subcommands():
    """`/model opus` must still mean "set model", not "unknown subcommand"."""
    cmd = cmdreg.get("model")
    sub, rest = cmdreg.resolve_sub(cmd, "opus")
    assert sub == ""
    assert rest == "opus"


def test_resolve_sub_on_empty_arg():
    assert cmdreg.resolve_sub(cmdreg.get("free"), "") == ("", "")


# ── completion ────────────────────────────────────────────────────────────


def test_completion_of_command_prefix():
    out = dict(cmdreg.completions("/fr"))
    assert "/free " in out


def test_completion_of_subcommand():
    out = dict(cmdreg.completions("/free re"))
    assert "/free refresh " in out
    assert "/free reset " in out


def test_completion_ignores_non_slash_input():
    assert cmdreg.completions("hello") == []


def test_completion_of_bare_slash_lists_everything():
    out = cmdreg.completions("/", limit=100)
    names = {c.strip() for c, _ in out}
    assert "/free" in names and "/model" in names and "/help" in names


# ── help ──────────────────────────────────────────────────────────────────


def test_help_overview_is_grouped_and_mentions_every_command():
    text = cmdreg.help_text()
    for cmd in cmdreg.COMMANDS:
        assert cmd.slash in text, f"{cmd.slash} missing from /help"


def test_help_detail_includes_usage_and_aliases():
    text = cmdreg.help_text("free")
    assert "/free" in text
    assert "refresh" in text
    assert "/freebie" in text  # alias is advertised


def test_help_for_unknown_topic_suggests():
    text = cmdreg.help_text("fre")
    assert "/free" in text


def test_help_frontier_filter_only_shows_frontier():
    text = cmdreg.help_text("frontier")
    assert "/trace" in text
    assert "/danger" not in text


def test_help_all_expands_subcommands():
    text = cmdreg.help_text("all")
    assert "refresh" in text
    assert "rename" in text
