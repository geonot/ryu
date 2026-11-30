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


def test_no_two_commands_share_a_handler():
    """Two registry entries pointing at one handler means one surface is a
    decoy. `/stats` was declared twice (project + system) against the same
    `_cmd_stats`, so help advertised two commands that ran identical code."""
    seen: dict[str, str] = {}
    clash: list[str] = []
    for cmd in cmdreg.COMMANDS:
        if cmd.handler in seen:
            clash.append(f"{seen[cmd.handler]} and {cmd.name} both -> {cmd.handler}")
        seen[cmd.handler] = cmd.name
    assert not clash, f"commands sharing a handler: {clash}"


def test_every_handler_is_defined_exactly_once():
    """Within one class body, a later `def` silently replaces an earlier one.
    That is dead code that still passes every registry check -- and it is how
    the audit-log instrument shipped documented-but-unreachable: `_cmd_stats`
    existed twice on Ryu and the trace version shadowed the toolstats one.

    Property getter/setter pairs and nested closures are legal and excluded;
    only a repeat of the same name in one class body is a shadow.
    """
    import ast
    from pathlib import Path

    src = Path(__file__).parent.parent / "ryu_ai" / "core.py"
    tree = ast.parse(src.read_text())
    shadows: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef):
            continue
        seen: dict[str, int] = {}
        for item in node.body:
            if not isinstance(item, ast.FunctionDef):
                continue
            decos = {ast.unparse(d) for d in item.decorator_list}
            if any(d == "property" or d.endswith(('.setter', '.deleter')) for d in decos):
                continue
            seen[item.name] = seen.get(item.name, 0) + 1
        shadows += [f"{node.name}.{name} x{n}" for name, n in seen.items() if n > 1]
    assert not shadows, f"methods shadowed within one class body: {shadows}"


def test_every_command_belongs_to_a_declared_group():
    groups = {name for name, _ in cmdreg.GROUPS}
    for cmd in cmdreg.COMMANDS:
        assert cmd.group in groups, f"{cmd.name} has undeclared group '{cmd.group}'"


def test_alias_expansions_point_at_real_commands():
    for alias, expansion in cmdreg.ALIAS_EXPANSIONS.items():
        head = expansion.split()[0]
        assert cmdreg.get(head) is not None, f"alias '{alias}' expands to unknown command '{head}'"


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
        if params and params[0].name == "self":
            params = params[1:]
        positional = [p for p in params if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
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
            f"/{cmd.name} declares wants_progress but {cmd.handler} has no progress_callback parameter"
        )


@pytest.mark.parametrize(
    "line,expected_cmd,expected_arg",
    [
        ("/models", "model", "list"),
        ("/backends", "backend", "list"),
        ("/packages", "package", "list"),
        ("/sessions", "session", "list"),
        ("/freebie", "free", "status"),
        ("/clear", "context", "clear"),
        ("/geo us", "route", "geo us"),
        ("/region list", "route", "region list"),
        ("/models free", "free", "list"),
        ("/model free", "free", "list"),
        ("/models cheap", "free", "cheap"),
        ("/s new scratch", "session", "new scratch"),
        ("/m opus", "model", "opus"),
        ("/f refresh", "free", "refresh"),
        ("/free refresh force", "free", "refresh force"),
        ("/drive --rounds 5 build the thing", "drive", "--rounds 5 build the thing"),
        ("/auth subscription", "auth", "subscription"),
        ("/auth", "auth", ""),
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


def test_completion_of_command_prefix():
    out = dict(cmdreg.completions("/fr"))
    assert "/free " in out


def test_completion_of_subcommand():
    out = dict(cmdreg.completions("/free re"))
    assert "/free refresh " in out
    assert "/free reset " in out


@pytest.mark.parametrize("alias", ["clear", "compact", "evict", "new"])
def test_expansion_only_aliases_complete_and_suggest(alias):
    assert f"/{alias} " in dict(cmdreg.completions(f"/{alias[:3]}", limit=100))
    assert f"/{alias}" in cmdreg.suggest(alias[:-1], limit=5)
    assert cmdreg.resolve(f"/{alias}").command is not None


def test_completion_ignores_non_slash_input():
    assert cmdreg.completions("hello") == []


def test_completion_of_bare_slash_lists_everything():
    out = cmdreg.completions("/", limit=100)
    names = {c.strip() for c, _ in out}
    assert "/free" in names and "/model" in names and "/help" in names


def test_help_overview_is_grouped_and_mentions_every_command():
    text = cmdreg.help_text()
    for cmd in cmdreg.COMMANDS:
        assert cmd.slash in text, f"{cmd.slash} missing from /help"


def test_help_detail_includes_usage_and_aliases():
    text = cmdreg.help_text("free")
    assert "/free" in text
    assert "refresh" in text
    assert "/freebie" in text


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


def _stats_ryu(tmp_path, log_rows=None):
    import json
    import types

    rows = log_rows or []
    if rows:
        with (tmp_path / "audit.log").open("w") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
    ryu = Ryu.__new__(Ryu)
    ryu.config = types.SimpleNamespace(data_root=tmp_path)
    ryu.tracer = types.SimpleNamespace(format_stats=lambda: "TRACE-AGGREGATES")
    return ryu


def _bash_entry(command, ts="2026-11-10T00:00:00+00:00", tool="bash"):
    return {
        "ts": ts,
        "session": "s1",
        "origin": "live",
        "tool": tool,
        "input": {"command": command} if command else {},
        "error": False,
    }


def test_stats_bare_still_reports_trace_aggregates(tmp_path):
    """The trace surface is the documented default and must not regress when
    the audit-log instrument is folded into the same namespace."""
    assert _stats_ryu(tmp_path)._cmd_stats("") == "TRACE-AGGREGATES"


def test_stats_tools_reaches_the_audit_instrument(tmp_path):
    """REGRESSION. `/stats` was declared twice in the registry and
    `_cmd_stats` was defined twice on Ryu; the trace definition came last and
    shadowed the audit one, so this report was documented but unreachable."""
    ryu = _stats_ryu(tmp_path, [_bash_entry("grep -rn foo .")])
    out = ryu._cmd_stats("tools")
    assert "tool-selection stats" in out
    assert "bypass" in out and "composition" in out and "regret" in out


def test_stats_tools_takes_a_window(tmp_path):
    ryu = _stats_ryu(tmp_path, [_bash_entry("grep -rn foo .")])
    assert "last 30d" in ryu._cmd_stats("tools days 30").splitlines()[0]
    assert "all time" in ryu._cmd_stats("tools all").splitlines()[0]


def test_stats_accepts_the_old_window_flags(tmp_path):
    """`/stats days 30` kept working across the merge -- a command that
    silently changes its meaning is a worse bug than one that is missing."""
    ryu = _stats_ryu(tmp_path, [_bash_entry("grep -rn foo .")])
    assert "last 30d" in ryu._cmd_stats("days 30").splitlines()[0]
    assert "all time" in ryu._cmd_stats("all").splitlines()[0]
    assert "all time" in ryu._cmd_stats("all-time").splitlines()[0]


def test_stats_unknown_window_is_reported_not_silently_defaulted(tmp_path):
    ryu = _stats_ryu(tmp_path, [_bash_entry("grep -rn foo .")])
    assert "Unknown window 'bogus'" in ryu._cmd_stats("tools bogus")


def test_stats_rejects_a_zero_day_window(tmp_path):
    ryu = _stats_ryu(tmp_path, [_bash_entry("grep -rn foo .")])
    assert "at least 1 day" in ryu._cmd_stats("tools days 0")


def test_stats_tools_reads_the_project_audit_log(tmp_path):
    """`_toolstats` reached for `config.project_dir`, which does not exist.
    It never crashed because no route reached it -- the whole method was dead."""
    ryu = _stats_ryu(tmp_path, [_bash_entry("grep -rn foo ."), _bash_entry("", tool="search_files")])
    out = ryu._cmd_stats("tools")
    assert "search" in out and "50.0%" in out
