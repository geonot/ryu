"""/init, /reset, and generated tool guidance for custom prompts."""

from __future__ import annotations

import json
import tarfile

from ryu_ai import project_init as pi
from ryu_ai.toolsets import resolve


def _registry():
    t = json.load(open(pi.Path(pi.__file__).parent / "tools.json"))
    return t if isinstance(t, list) else t["tools"]


# ── tool guidance ───────────────────────────────────────────────────────────


def test_guidance_only_names_active_tools():
    g = pi.tool_guidance({"bash", "multi_file_read"})
    assert "multi_file_read" in g
    assert "search_files" not in g
    assert "str_replace_based_edit_tool" not in g


def test_guidance_for_coding_set_steers_off_bash():
    sel, _ = resolve("coding", _registry())
    g = pi.tool_guidance({t["name"] for t in sel})
    for name in ("multi_file_read", "search_files", "multi_file_edit", "test"):
        assert f"`{name}`" in g
    assert "Reserve `bash`" in g


def test_guidance_tells_the_model_how_to_run_long_work():
    """A custom prompt replaces the stock one; it must still teach background jobs."""
    sel, _ = resolve("kit", _registry())
    names = {t["name"] for t in sel}
    assert {"bash", "job"} <= names
    g = pi.tool_guidance(names)
    assert "background=true" in g
    assert "`job`" in g
    assert "sleep" in g


def test_job_guidance_requires_bash_too():
    """The rule describes bash(background=true); it must not fire without bash."""
    g = pi.tool_guidance({"job", "multi_file_read"})
    assert "background=true" not in g


def test_guidance_never_mentions_unregistered_tools():
    import re

    reg = _registry()
    names = {t["name"] for t in reg}
    params = {p for t in reg for p in t.get("input_schema", {}).get("properties", {})}
    g = pi.tool_guidance(names)
    for ref in re.findall(r"`([a-z_]+)`", g):
        if "_" in ref:
            assert ref in names or ref in params, f"guidance references unknown tool/param {ref}"


def test_empty_toolset_gives_empty_guidance():
    assert pi.tool_guidance(set()) == ""


def test_strip_legacy_tools_section():
    legacy = "You are X.\n\n## Available Tools\n- **bash**: Execute shell commands\n- **save**: y"
    assert pi.strip_legacy_tools_section(legacy) == "You are X."
    assert pi.strip_legacy_tools_section("plain") == "plain"


# ── scan ────────────────────────────────────────────────────────────────────


def _sample_repo(root):
    (root / "pyproject.toml").write_text("[project]\nname='x'\n[project.scripts]\nx = 'pkg.cli:main'\n")
    (root / "README.md").write_text("# X\nDoes things.")
    src = root / "pkg"
    src.mkdir()
    (src / "cli.py").write_text("def main():\n    # TODO: handle empty input\n    return 1\n")
    (src / "engine.py").write_text("class Engine:\n    def run(self):\n        pass\n" + "x = 1\n" * 120)
    (src / "util.py").write_text("def helper():\n    pass\n" + "y = 2\n" * 100)
    tests = root / "tests"
    tests.mkdir()
    (tests / "test_util.py").write_text("def test_helper():\n    pass\n")
    nm = root / "node_modules"
    nm.mkdir()
    (nm / "junk.js").write_text("module.exports = 1")


def test_scan_is_cheap_and_collects_no_comments(tmp_path):
    _sample_repo(tmp_path)
    scan = pi.scan_project(tmp_path)
    assert scan.project_type == "python" and scan.has_tests
    assert not hasattr(scan, "todos")
    assert "TODO" not in scan.render()
    assert "CODEBASE ANALYSIS" not in scan.render()
    assert all("node_modules" not in str(p) for p in scan.code_files)


def test_analyze_codebase_reports_structure(tmp_path):
    _sample_repo(tmp_path)
    scan = pi.scan_project(tmp_path)
    scan.analysis = pi.analyze_codebase(scan)
    a = scan.analysis
    assert "Layout" in a and "pkg/" in a
    assert "script x = pkg.cli:main" in a
    untested = a.split("no matching test file")[1].split("\n\n")[0]
    assert "pkg/engine.py" in untested  # sizeable, no test file
    assert "pkg/util.py" not in untested  # covered by test_util.py
    assert "class Engine" in a  # AST overview of a central file
    assert "TODO" not in a
    assert "CODEBASE ANALYSIS" in scan.render()
    assert "CODEBASE ANALYSIS" in pi.build_init_prompt(scan)


def test_analyze_respects_budget(tmp_path):
    _sample_repo(tmp_path)
    scan = pi.scan_project(tmp_path)
    assert len(pi.analyze_codebase(scan, budget_chars=600)) <= 600


def test_parse_init_response_tolerates_fences():
    raw = '```json\n{"domain": "d", "system_prompt": "You are...", "tasks": [{"title": "t"}, {"x": 1}]}\n```'
    d = pi.parse_init_response(raw)
    assert d["domain"] == "d" and len(d["tasks"]) == 1


def test_parse_init_response_rejects_garbage():
    assert pi.parse_init_response("sorry, I can't") is None
    assert pi.parse_init_response('{"system_prompt": ""}') is None


# ── reset ───────────────────────────────────────────────────────────────────


def _populate(root):
    (root / "tasks").mkdir(parents=True)
    (root / "tasks" / "1.task").write_text("title: x")
    (root / "memory.json").write_text("{}")
    (root / "system_prompt.txt").write_text("p")
    (root / "conversations").mkdir()
    (root / "conversations" / "c1.json").write_text("{}")
    (root / "config.yml").write_text("project_name: keep\n")
    (root / "audit.log").write_text("log")


def test_reset_plan_flags(tmp_path):
    _populate(tmp_path)
    names = {p.name for p in pi.reset_plan(tmp_path)}
    assert {"tasks", "memory.json", "system_prompt.txt", "conversations"} <= names
    assert {"config.yml", "audit.log"} <= names  # deleted by default now
    kept_logs = {p.name for p in pi.reset_plan(tmp_path, keep_logs=True)}
    assert "audit.log" not in kept_logs and "config.yml" in kept_logs
    kept_cfg = {p.name for p in pi.reset_plan(tmp_path, keep_config=True)}
    assert "config.yml" not in kept_cfg and "audit.log" in kept_cfg
    assert "backups" not in names


def test_backup_and_delete(tmp_path):
    _populate(tmp_path)
    archive = pi.backup_and_delete(tmp_path, pi.reset_plan(tmp_path, keep_config=True))
    assert not (tmp_path / "tasks").exists() and not (tmp_path / "memory.json").exists()
    assert not (tmp_path / "audit.log").exists()
    assert (tmp_path / "config.yml").exists()
    with tarfile.open(archive) as tar:
        assert "tasks/1.task" in tar.getnames()


# ── commands end-to-end ─────────────────────────────────────────────────────


def _make_ryu(base_config, tmp, send):
    """Build a Ryu without __init__ (no network / home-dir side effects).

    data_root is pinned to the tmp dir explicitly: the base_config fixture is
    constructed *before* chdir_tmp, so its default data_root is the real repo's
    .ryu/ — and /reset confirm would delete it.
    """
    from ryu_ai.context import ContextManager
    from ryu_ai.core import Ryu
    from ryu_ai.memory import MemoryStore
    from ryu_ai.metadata import MetadataStore
    from ryu_ai.sessions import SessionManager
    from ryu_ai.tools import ToolExecutor

    from .conftest import FakeBackend

    base_config.data_root = tmp / ".ryu"
    base_config.ensure_dirs()
    sel, _ = resolve("coding", _registry())
    base_config.tools = sel
    ryu = object.__new__(Ryu)
    ryu.config = base_config
    ryu.allow_user_input = False
    ryu.api = FakeBackend()
    ryu.api.send_message = send
    ryu.session_cost = 0.0
    ryu.active_package = None
    ryu._system_prompt_cache = None
    ryu._system_prompt_mtime = 0.0
    ryu.sessions = SessionManager(ContextManager(base_config, ryu.api))
    ryu.messages = []
    ryu._undo_history = {}
    ryu._active_conversation_id = None
    ryu.system_mode = "code"
    ryu.memory = MemoryStore(base_config.data_root)
    ryu.metadata = MetadataStore(tmp)
    ryu.tool_executor = ToolExecutor(ryu)
    return ryu


def test_init_and_reset_commands(base_config, chdir_tmp):
    (chdir_tmp / "go.mod").write_text("module example.com/x\n")
    (chdir_tmp / "main.go").write_text("package main\n// FIXME: leaks goroutines\nfunc main() {}\n")
    reply = {
        "domain": "Go services",
        "system_prompt": "You are an expert Go engineer on x.",
        "tasks": [{"title": "Fix goroutine leak in main.go", "description": "d", "priority": "high"}],
    }
    ryu = _make_ryu(base_config, chdir_tmp, lambda *a, **k: {"content": [{"type": "text", "text": json.dumps(reply)}]})
    root = chdir_tmp / ".ryu"

    out = ryu.handle_slash_command("/init")
    assert "System prompt" in out, out
    assert (root / "system_prompt.txt").read_text().startswith("You are an expert Go engineer")
    assert "project_type: go" in (root / "config.yml").read_text()
    assert list((root / "tasks").glob("*.task"))

    # guidance is appended at build time from the live set, never stored
    system = ryu._build_system_prompt()
    assert "## Tool Use" in system and "`multi_file_read`" in system
    assert "## Tool Use" not in (root / "system_prompt.txt").read_text()

    assert "already exists" in ryu.handle_slash_command("/initialize")

    dry = ryu.handle_slash_command("/reset")
    assert "would delete" in dry and (root / "system_prompt.txt").exists()

    done = ryu.handle_slash_command("/reset confirm --no-config")
    assert "Reset complete" in done, done
    assert not (root / "system_prompt.txt").exists()
    assert not list((root / "tasks").glob("*.task")) if (root / "tasks").exists() else True
    assert (root / "config.yml").exists()
    assert list((root / "backups").glob("reset-*.tar.gz"))
    assert ryu.system_mode == "code"


def test_init_falls_back_when_model_fails(base_config, chdir_tmp):
    def boom(*a, **k):
        raise RuntimeError("no network")

    ryu = _make_ryu(base_config, chdir_tmp, boom)
    out = ryu.handle_slash_command("/init --no-tasks")
    assert "fallback" in out
    assert (chdir_tmp / ".ryu" / "system_prompt.txt").read_text().startswith("You are an expert")


def test_init_analyze_feeds_analysis_to_model(base_config, chdir_tmp):
    _sample_repo(chdir_tmp)
    seen = {}

    def send(messages, **k):
        seen["prompt"] = messages[0]["content"][0]["text"]
        return {"content": [{"type": "text", "text": json.dumps({"domain": "d", "system_prompt": "You are X."})}]}

    ryu = _make_ryu(base_config, chdir_tmp, send)
    out = ryu.handle_slash_command("/init --analyze")
    assert "Codebase analysis" in out
    assert "CODEBASE ANALYSIS" in seen["prompt"] and "class Engine" in seen["prompt"]

    ryu.handle_slash_command("/init --force")
    assert "CODEBASE ANALYSIS" not in seen["prompt"]


def test_reset_default_removes_config_and_logs(base_config, chdir_tmp):
    ryu = _make_ryu(base_config, chdir_tmp, lambda *a, **k: {})
    root = chdir_tmp / ".ryu"
    (root / "config.yml").write_text("project_name: x\n")
    (root / "audit.log").write_text("log")
    (root / "memory.json").write_text("{}")
    dry = ryu.handle_slash_command("/reset")
    assert "config.yml" in dry and "audit.log" in dry
    ryu.handle_slash_command("/reset confirm")
    assert not (root / "config.yml").exists() and not (root / "audit.log").exists()
    assert list((root / "backups").glob("reset-*.tar.gz"))


# ── entry-point detection across supported interpreters ─────────────────────
def test_entry_points_detected_from_pyproject(tmp_path):
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "x"\n\n[project.scripts]\nx = "pkg.cli:main"\n'
    )
    assert pi._declared_entry_points(tmp_path) == ["script x = pkg.cli:main"]


def test_entry_points_use_tomli_fallback_before_311(tmp_path, monkeypatch):
    """requires-python is >=3.10, where `tomllib` does not exist.

    The old code did a bare `import tomllib` inside a `try` with a bare
    `except: pass`, so on 3.10 entry-point detection silently returned nothing
    and no test could distinguish it from "this project declares no scripts".

    Simulate the interpreter rather than needing a 3.10 runner. Putting None in
    sys.modules makes `import tomllib` raise ImportError, which is precisely
    what 3.10 does -- merely monkeypatching version_info would not, because
    tomllib still imports on the interpreter running the suite.
    """
    import tomllib

    monkeypatch.setitem(pi.sys.modules, "tomllib", None)
    monkeypatch.setitem(pi.sys.modules, "tomli", tomllib)
    monkeypatch.setattr(pi.sys, "version_info", (3, 10, 0))
    (tmp_path / "pyproject.toml").write_text('[project.scripts]\nx = "pkg.cli:main"\n')
    assert pi._declared_entry_points(tmp_path) == ["script x = pkg.cli:main"]


# ── one source for tool knowledge ───────────────────────────────────────────
#
# Templates carry behaviour; `tool_guidance()` carries tool facts. Before this
# split the stock prompt hand-maintained the same rules, and that duplicate was
# what let a `coding` model be told to delegate with a tool its set had removed.

TEMPLATES = pi.Path(pi.__file__).parent / "templates"


def test_templates_that_name_tools_use_the_placeholder():
    """The stock and orchestrator prompts must not hand-maintain tool lists."""
    for name in ("system_prompt.txt", "orchestrator_prompt.txt"):
        text = (TEMPLATES / name).read_text()
        assert "{{ tool_guidance }}" in text, f"{name} must defer tool facts to the generated block"


def test_stock_prompt_has_no_duplicate_tool_bullets():
    """Regression: the stock prompt listed the same tool rules the generator emits."""
    text = (TEMPLATES / "system_prompt.txt").read_text()
    # These sentences came from the hand-written list that has been removed.
    assert "Never `sed -i`, `echo >`, heredocs" not in text
    assert "No `cd` prefixes; the working directory persists" not in text
    # And the generator still says both, so nothing was lost with the deletion.
    g = pi.tool_guidance({"multi_file_edit", "bash", "multi_file_read", "search_files"})
    assert "sed -i" in g


def test_orchestrator_prompt_defers_the_projects_actions_to_guidance():
    """The action list moved into the generator; the prompt says where it lives."""
    text = (TEMPLATES / "orchestrator_prompt.txt").read_text()
    assert "{{ tool_guidance }}" in text
    assert "Tool Use" in text, "the prompt must point at the generated block"
    # The hand-maintained list is gone (it drifted from the schema).
    assert "`queue` / `deliver` — park work" not in text


def test_guidance_names_every_projects_action():
    """The generator is now the only description of `projects`, so it must be complete.

    `mark` and `queue` were previously described only in the orchestrator
    template; dropping that list without widening this rule silently removed
    them from the model's knowledge.
    """
    g = pi.tool_guidance({"projects"})
    for action in ("list", "status", "transcript", "dispatch", "queue", "deliver", "history", "mark"):
        assert f"`{action}`" in g, f"projects action {action!r} is undocumented"


def test_guidance_covers_run_and_fetch_result():
    """`run` and `fetch_result` were described only in the deleted template lines."""
    g = pi.tool_guidance({"run", "fetch_result", "bash"})
    assert "`run`" in g
    assert "`fetch_result`" in g


def test_guidance_omits_bash_footer_and_finish_hint_when_absent():
    g = pi.tool_guidance({"git", "multi_file_read"})
    assert "Reserve `bash`" not in g
    assert "`finish`" not in g


def test_guidance_covers_every_registered_tool():
    reg = _registry()
    names = {t["name"] for t in reg}
    g = pi.tool_guidance(names)
    missing = sorted(n for n in names if f"`{n}`" not in g and f"`{n}(" not in g)
    assert missing == [], f"tools omitted from tool_guidance: {missing}"


def test_filter_handles_numbered_items_call_syntax_and_empty_headings():
    prompt = (
        "1. **Keep** — plain step.\n"
        "2. **Review** — call `task_list` first.\n"
        "- Drop `task_update(note=...)` and `context_evict(files=[...])`.\n"
        "\n"
        "## Persistent memory\n"
        "- Use `memory_list` and `memory_get`.\n"
    )
    known = {"task_list", "task_update", "context_evict", "memory_list", "memory_get"}
    out = pi.filter_prompt_for_tools(prompt, active=set(), known=known)
    assert "Keep" in out
    assert "task_list" not in out
    assert "task_update" not in out
    assert "context_evict" not in out
    assert "## Persistent memory" not in out


def test_all_templates_have_zero_absent_tool_leaks_across_builtin_sets():
    from ryu_ai import toolsets

    reg = _registry()
    known = {t["name"] for t in reg}
    for tpl_name in ("system_prompt.txt", "planner_prompt.txt", "session_kickoff.txt"):
        raw = (TEMPLATES / tpl_name).read_text()
        for set_name in toolsets.known_sets():
            sel, _ = toolsets.resolve(set_name, reg)
            active = {t["name"] for t in sel}
            filtered = pi.filter_prompt_for_tools(raw, active, known)
            leaks = {ref for ref in pi._TOOL_REF_RE.findall(filtered) if ref in known and ref not in active}
            assert not leaks, f"{tpl_name} in {set_name} leaked absent tools: {sorted(leaks)}"
