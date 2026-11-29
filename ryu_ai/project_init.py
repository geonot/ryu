"""Project bootstrap (``/init``), metadata reset (``/reset``), and the
tool-guidance section appended to custom system prompts.

Why tool guidance lives here and is generated, not templated
------------------------------------------------------------
A custom ``.ryu/system_prompt.txt`` *replaces* the stock system prompt, and
the stock prompt is where every "PREFER multi_file_read over cat" rule lived.
The old replacement was a static, hand-maintained list that named tools the
active set did not contain (``update_metadata`` never existed) and gave no
preference rules at all.  The audit log showed the result: 100% bash bypass
for search, read and test.  The section is now derived from the tools the
model is actually shown, so it cannot drift from the live tool set.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tarfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

# ── tool guidance ───────────────────────────────────────────────────────────

LEGACY_TOOLS_MARKER = "\n\n## Available Tools\n- **bash**: Execute shell commands"
GUIDANCE_HEADER = "## Tool Use"

# (tools that must ALL be active, rule text). Order = priority in the prompt.
_RULES: list[tuple[tuple[str, ...], str]] = [
    (
        ("multi_file_read",),
        "Read one or many files with `multi_file_read` (batch files and line ranges in one call) — "
        "never `cat`/`head`/`tail`/`sed -n` through bash.",
    ),
    (
        ("file_overview",),
        "Understand structure with `file_overview` (classes, functions, line ranges, dir trees) "
        "before reading whole files — not `ls -R`/`find`/`tree`.",
    ),
    (
        ("search_files",),
        "Search code with `search_files` (literal, regex, or symbol mode) — not `grep`/`rg` through bash.",
    ),
    (
        ("git",),
        "Use `git` for inspection (status, diff, log, show, blame) and standard mutations (add, commit, "
        "checkout, switch, branch, stash, pull, fetch, push, merge, rebase, restore, reset) — it bounds "
        "output, summarises status, and enforces safety guardrails.",
    ),
    (
        ("multi_file_edit",),
        "Edit, create, insert, or undo in one or many files with `multi_file_edit` (supports str_replace, "
        "create, insert, undo, replace_all) — NEVER use `sed -i`, `awk`, "
        "`echo >`, heredocs, or ad-hoc `python -c` through bash to rewrite files.",
    ),
    (
        ("test",),
        "Run tests with `test` (configured command; optional `target` for subprojects, extra `args` like `-k name`) — not bash.",
    ),
    (("build",), "Build with `build` (optional `target` for subprojects), not bash."),
    (("lint",), "Lint with `lint` (grouped summary, optional `target` and `fix`) — not raw linter output through bash."),
    (
        ("finish",),
        "Complete finished work with `finish` (runs verification and commits; bumps VERSION/CHANGELOG if VERSION exists, otherwise commits cleanly).",
    ),
    (
        ("bash", "job"),
        "Start long or timeout-prone work with `bash(background=true)` or pass `async=true` on any tool call "
        "— returns a job id immediately — then inspect/stop with `job` (`list`/`status`/`logs`/`kill`). "
        "Completions are pushed automatically; never `sleep` to wait or re-run it.",
    ),
    (
        ("image_generate",),
        "Generate images with `image_generate` — it routes to Venice/Gemini/OpenRouter, "
        "decodes each vendor's own response shape, and writes real files. Not a hand-rolled "
        "curl/httpx call through bash.",
    ),
    (
        ("projects",),
        "Coordinate sibling ryu terminals with `projects` — one process per project. "
        "`list`/`local`/`open` inspect or open projects; `status`/`transcript` read one; "
        "`dispatch` sends work (`projects=[...]` to fan out); `task` writes a task directly "
        "into a peer's `.ryu/tasks`; `queue`/`pending`/`drop`/`deliver` park, inspect, clear, "
        "or flush work for offline peers; `history` tracks deliveries; `mark` closes a dispatch. "
        "Use it instead of starting a second agent for work that belongs in another project's tree.",
    ),
    (
        ("sequence",),
        "Use `sequence` to chain dependent or conditional branching steps (guards, success/failure branches, switch); "
        "issue independent tool calls in parallel in one turn.",
    ),
    (("run",), "Run the project with `run` (configured command; optional `target`), not bash."),
    (
        ("fetch_result",),
        "Re-read elided tool output with `fetch_result` (`id` from the `[ryu:result <id>]` stub) instead of re-running the command.",
    ),
    (
        ("orchestrate",),
        "Run dependency-ordered multi-project DAG workflows with `orchestrate` (`list`/`check`/`show`/`run`/`history`).",
    ),
    (
        ("update_metadata",),
        "Store terse project-level facts that render every turn with `update_metadata` (`set`/`list`/`delete`).",
    ),
    (
        ("set_system",),
        "Switch to a custom domain prompt for non-coding work (writing, research, analysis) with `set_system`.",
    ),
    (
        ("get_user_input",),
        "Ask the user with `get_user_input` only for ambiguous intent — never for facts you can read from the repo or permission to do what was asked.",
    ),
]

_GROUP_LINES: list[tuple[str, tuple[str, ...]]] = [
    ("Tasks", ("task_create", "task_list", "task_get", "task_update", "task_delete", "task_complete")),
    ("Memory", ("memory", "memory_list", "memory_get")),
    ("Context", ("context_evict", "compact", "clear_context")),
    ("Agents", ("agent_create", "agent_dispatch", "agent_collect", "agent_send", "agent_list", "agent_get", "advisory")),
    ("Drives", ("drive_start", "drive_status", "drive_close")),
]


def tool_guidance(tool_names: set[str] | list[str]) -> str:
    """Render the tool-use section for exactly the tools the model can see."""
    names = set(tool_names)
    if not names:
        return ""
    lines = [GUIDANCE_HEADER, ""]
    rules = [text for needs, text in _RULES if all(n in names for n in needs)]
    if rules:
        lines.append("Dedicated tools are faster, cheaper in context, and audited. Use them:")
        lines += [f"- {r}" for r in rules]
        if "bash" in names:
            lines.append(
                "- Reserve `bash` for what no dedicated tool covers: package managers, running arbitrary programs, "
                "pipelines, and one-off system commands. Do not prefix commands with `cd` — the working directory persists."
            )
        lines.append("")
    for label, group in _GROUP_LINES:
        present = [g for g in group if g in names]
        if present:
            lines.append(f"- **{label}**: " + ", ".join(f"`{p}`" for p in present))
    return "\n".join(lines).rstrip()


_TOOL_REF_RE = re.compile(r"`([a-z][a-z0-9_]*)(?:\([^`]*\))?`")
_LIST_ITEM_RE = re.compile(r"^\s*(?:-\s+|\d+\.\s+)")


def filter_prompt_for_tools(prompt: str, active: set[str] | list[str], known: set[str] | None = None) -> str:
    """Drop instruction list items that name only tools the model cannot see.

    The stock and planner templates are hand-written, so they drift from the
    registry: measured against the live sets, the stock prompt still told a
    ``coding`` model to delegate with ``agent_create``/``agent_dispatch`` and to
    use ``update_metadata``, and a ``kit`` model was named 16 tools it did not
    have. An instruction naming an absent tool is worse than no instruction: it
    spends a turn discovering the tool is missing.

    Only *list items* (``- ...`` bullets and ``1. ...`` numbered items) are
    candidates, and an item survives when it references at least one tool that
    IS active. Lines naming no known tool (principles, prose) are always kept
    -- the filter must never delete guidance it does not understand. If
    filtering drops every item under a ``## `` heading so nothing remains
    before the next heading, that orphaned heading is dropped too.

    ``known`` is the full registry, used to tell a tool reference from a bare
    backticked word (e.g. ``\u0060job\u0060`` the tool vs a directory name). It defaults to
    ``active``, which is safe but cannot recognise a tool the set omits.
    """
    active_names = {n for n in active if n}
    known_names = {n for n in (known or active_names) if n}
    if not known_names:
        return prompt

    kept: list[str] = []
    dropped_in_section = False
    section_heading_idx: int | None = None
    section_has_body = False

    def _prune_empty_section() -> None:
        nonlocal section_heading_idx, dropped_in_section, section_has_body
        if section_heading_idx is not None and dropped_in_section and not section_has_body:
            del kept[section_heading_idx:]
            while kept and kept[-1].strip() == "" and len(kept) >= 2 and kept[-2].strip() == "":
                kept.pop()
        section_heading_idx = None
        dropped_in_section = False
        section_has_body = False

    for line in prompt.splitlines(keepends=True):
        stripped = line.lstrip()
        if stripped.startswith("## "):
            _prune_empty_section()
            section_heading_idx = len(kept)
            kept.append(line)
            continue
        if _LIST_ITEM_RE.match(line):
            refs = {t for t in _TOOL_REF_RE.findall(line) if t in known_names}
            if refs and not (refs & active_names):
                dropped_in_section = True
                continue
        if stripped:
            section_has_body = True
        kept.append(line)

    _prune_empty_section()
    return "".join(kept)


def strip_legacy_tools_section(prompt: str) -> str:
    """Drop the old static '## Available Tools' list baked into custom prompts."""
    idx = prompt.find(LEGACY_TOOLS_MARKER)
    return prompt[:idx].rstrip() if idx != -1 else prompt


# ── project scan ────────────────────────────────────────────────────────────

_MARKERS: list[tuple[str, str]] = [
    ("Cargo.toml", "rust"),
    ("go.mod", "go"),
    ("pom.xml", "java"),
    ("build.gradle", "java"),
    ("CMakeLists.txt", "cpp"),
    ("pyproject.toml", "python"),
    ("setup.py", "python"),
    ("requirements.txt", "python"),
    ("package.json", "node"),
]

_SKIP_DIRS = {
    ".git",
    ".ryu",
    "node_modules",
    "target",
    "build",
    "dist",
    "__pycache__",
    ".venv",
    "venv",
    "env",
    ".tox",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    "lib",
    "lib64",
    "include",
    "bin",
    ".idea",
    ".vscode",
    "vendor",
    ".next",
    "coverage",
    "site-packages",
}
_CODE_EXT = {
    ".py",
    ".rs",
    ".go",
    ".js",
    ".ts",
    ".tsx",
    ".jsx",
    ".java",
    ".kt",
    ".c",
    ".h",
    ".cpp",
    ".hpp",
    ".cc",
    ".rb",
    ".php",
    ".cs",
    ".swift",
    ".scala",
    ".sh",
    ".lua",
    ".zig",
    ".vue",
    ".svelte",
}
_MAX_FILES = 5000


@dataclass
class ProjectScan:
    root: Path
    name: str
    project_type: str = ""
    markers: list[str] = field(default_factory=list)
    ext_counts: dict[str, int] = field(default_factory=dict)
    n_files: int = 0
    top_level: list[str] = field(default_factory=list)
    readme: str = ""
    manifest: str = ""
    has_tests: bool = False
    has_ci: bool = False
    git: str = ""
    truncated: bool = False
    code_files: list[Path] = field(default_factory=list)
    analysis: str = ""

    def summary(self) -> str:
        """Short human-facing header (no excerpts)."""
        top_ext = sorted(self.ext_counts.items(), key=lambda kv: -kv[1])[:8]
        return "\n".join(
            [
                f"Project: {self.name}  ({self.root})",
                f"Type: {self.project_type or 'unknown'}  markers: {', '.join(self.markers) or 'none'}",
                f"Files: {self.n_files}{'+' if self.truncated else ''}  " + "  ".join(f"{e}:{n}" for e, n in top_ext),
                f"Tests: {'yes' if self.has_tests else 'NONE FOUND'}   CI: {'yes' if self.has_ci else 'no'}",
            ]
        )

    def render(self) -> str:
        """Full model-facing scan."""
        lines = [self.summary(), "Top level: " + ", ".join(self.top_level[:40])]
        if self.git:
            lines.append(f"Git:\n{self.git}")
        if self.manifest:
            lines.append(f"Manifest excerpt:\n{self.manifest}")
        if self.readme:
            lines.append(f"README excerpt:\n{self.readme}")
        if self.analysis:
            lines.append(f"CODEBASE ANALYSIS:\n{self.analysis}")
        return "\n".join(lines)


def _git(root: Path, *args: str) -> str:
    try:
        p = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, timeout=10)
        return p.stdout.strip() if p.returncode == 0 else ""
    except Exception:
        return ""


def _is_test_path(rel: Path) -> bool:
    low = str(rel).lower()
    return "test" in low or "spec" in low


def scan_project(root: Path | None = None) -> ProjectScan:
    """Cheap, deterministic snapshot of a repo — no model calls, no file contents
    beyond the manifest and README."""
    root = (root or Path.cwd()).resolve()
    scan = ProjectScan(root=root, name=root.name)

    for marker, ptype in _MARKERS:
        if (root / marker).exists():
            scan.markers.append(marker)
            scan.project_type = scan.project_type or ptype
    if scan.project_type == "node" and (root / "package.json").exists():
        try:
            pkg = json.loads((root / "package.json").read_text())
            deps = {**pkg.get("dependencies", {}), **pkg.get("devDependencies", {})}
            if any(k in deps for k in ("next", "nuxt", "@sveltejs/kit", "remix")):
                scan.project_type = "web-fullstack"
            scan.name = pkg.get("name") or scan.name
        except Exception:
            pass

    for m in scan.markers[:1]:
        try:
            scan.manifest = (root / m).read_text(errors="replace")[:1200]
        except OSError:
            pass

    for cand in ("README.md", "README.rst", "README.txt", "README"):
        p = root / cand
        if p.exists():
            scan.readme = p.read_text(errors="replace")[:2000]
            break

    scan.top_level = sorted(
        (p.name + ("/" if p.is_dir() else "")) for p in root.iterdir() if not p.name.startswith(".")
    )
    scan.has_ci = (root / ".github" / "workflows").is_dir() or (root / ".gitlab-ci.yml").exists()

    for path in _walk(root):
        scan.n_files += 1
        if scan.n_files > _MAX_FILES:
            scan.truncated = True
            break
        ext = path.suffix.lower()
        if ext:
            scan.ext_counts[ext] = scan.ext_counts.get(ext, 0) + 1
        if _is_test_path(path.relative_to(root)):
            scan.has_tests = True
        if ext in _CODE_EXT:
            scan.code_files.append(path)

    if (root / ".git").exists():
        branch = _git(root, "rev-parse", "--abbrev-ref", "HEAD")
        log = _git(root, "log", "--oneline", "-8")
        dirty = _git(root, "status", "--short")
        parts = [f"  branch: {branch}"] if branch else []
        if log:
            parts.append("  recent commits:\n" + "\n".join("    " + ln for ln in log.splitlines()))
        if dirty:
            parts.append(f"  uncommitted: {len(dirty.splitlines())} file(s)")
        scan.git = "\n".join(parts)
    return scan


def _walk(root: Path):
    stack = [root]
    while stack:
        d = stack.pop()
        try:
            entries = sorted(d.iterdir())
        except OSError:
            continue
        for p in entries:
            if p.is_symlink():
                continue
            if p.is_dir():
                if p.name not in _SKIP_DIRS and not p.name.startswith(".") and not p.name.endswith(".egg-info"):
                    stack.append(p)
            elif p.is_file():
                yield p


# ── --analyze: codebase inspection ──────────────────────────────────────────

_ENTRY_NAMES = {
    "__main__.py",
    "main.py",
    "cli.py",
    "app.py",
    "manage.py",
    "server.py",
    "wsgi.py",
    "asgi.py",
    "main.rs",
    "lib.rs",
    "main.go",
    "index.js",
    "index.ts",
    "main.ts",
    "main.js",
    "server.js",
    "server.ts",
    "app.js",
    "app.ts",
    "Main.java",
    "main.c",
    "main.cpp",
}
_OVERVIEW_EXT = {".py", ".js", ".ts", ".jsx", ".tsx", ".rs"}


def _line_count(p: Path) -> int:
    try:
        with p.open("rb") as f:
            return sum(1 for _ in f)
    except OSError:
        return 0


def _declared_entry_points(root: Path) -> list[str]:
    out: list[str] = []
    pyproject = root / "pyproject.toml"
    if pyproject.exists():
        try:
            # tomllib arrived in 3.11. requires-python is >=3.10 and CI tests
            # 3.10, where the old bare `import tomllib` raised ImportError and
            # was swallowed by the except below -- entry-point detection
            # silently did nothing on that interpreter. Guarding on
            # sys.version_info (rather than try/except) is also what lets mypy
            # check the branch that actually applies to its configured target.
            if sys.version_info >= (3, 11):
                import tomllib
            else:
                import tomli as tomllib

            data = tomllib.loads(pyproject.read_text())
            for k, v in data.get("project", {}).get("scripts", {}).items():
                out.append(f"script {k} = {v}")
        except Exception:
            pass
    pkg = root / "package.json"
    if pkg.exists():
        try:
            data = json.loads(pkg.read_text())
            if data.get("main"):
                out.append(f"main: {data['main']}")
            b = data.get("bin")
            if isinstance(b, str):
                out.append(f"bin: {b}")
            elif isinstance(b, dict):
                out += [f"bin {k}: {v}" for k, v in b.items()]
            for k, v in list(data.get("scripts", {}).items())[:12]:
                out.append(f"npm run {k}: {v}")
        except Exception:
            pass
    return out


def analyze_codebase(scan: ProjectScan, budget_chars: int = 14_000, max_overviews: int = 10) -> str:
    """Structural inspection of the code itself — no model calls.

    Produces: module layout by directory, size distribution and hotspots,
    entry points, test-to-source mapping (which modules have no test file),
    and AST-level overviews (classes/functions/line ranges) of the most
    central files. Output is capped at *budget_chars* so a huge repo cannot
    blow the /init request.
    """
    from .file_overview import file_structure_overview

    root = scan.root
    files = scan.code_files
    if not files:
        return "No source files found."

    sized = [(p, _line_count(p)) for p in files]
    src = [(p, n) for p, n in sized if not _is_test_path(p.relative_to(root))]
    tests = [(p, n) for p, n in sized if _is_test_path(p.relative_to(root))]
    src_lines = sum(n for _, n in src)
    test_lines = sum(n for _, n in tests)
    sections: list[str] = []

    sections.append(
        f"Source: {len(src)} files / {src_lines:,} lines.  Tests: {len(tests)} files / {test_lines:,} lines"
        f"  (test:source line ratio {test_lines / src_lines:.2f})"
        if src_lines
        else ""
    )

    # Layout: lines per directory
    by_dir: dict[str, list[int]] = {}
    for p, n in src:
        d = str(p.parent.relative_to(root)) or "."
        by_dir.setdefault(d, []).append(n)
    layout = sorted(by_dir.items(), key=lambda kv: -sum(kv[1]))[:15]
    sections.append(
        "Layout (source dirs by size):\n"
        + "\n".join(f"  {d + '/':<40} {len(ns):>4} files {sum(ns):>8,} lines" for d, ns in layout)
    )

    # Hotspots
    big = sorted(src, key=lambda t: -t[1])[:12]
    sections.append(
        "Largest source files:\n" + "\n".join(f"  {str(p.relative_to(root)):<50} {n:>7,} lines" for p, n in big)
    )

    # Entry points
    entries = _declared_entry_points(root)
    entries += [str(p.relative_to(root)) for p, _ in src if p.name in _ENTRY_NAMES][:10]
    if entries:
        sections.append("Entry points:\n" + "\n".join(f"  {e}" for e in entries))

    # Test coverage by module name
    test_stems = " ".join(p.stem.lower() for p, _ in tests)
    untested = [
        (p, n)
        for p, n in big + sorted(src, key=lambda t: -t[1])[12:40]
        if n >= 80 and p.stem.lower() not in test_stems and p.name not in ("__init__.py",)
    ]
    if tests and untested:
        sections.append(
            "Sizeable modules with no matching test file (by name):\n"
            + "\n".join(f"  {str(p.relative_to(root))}  ({n:,} lines)" for p, n in untested[:12])
        )
    elif not tests:
        sections.append("No test files at all.")

    # AST overviews of central files: entry points first, then largest.
    picked: list[Path] = []
    for p, _ in src:
        if p.name in _ENTRY_NAMES and p.suffix in _OVERVIEW_EXT:
            picked.append(p)
    for p, _ in big:
        if p.suffix in _OVERVIEW_EXT and p not in picked:
            picked.append(p)
    used = sum(len(s) for s in sections)
    overviews: list[str] = []
    per_file = max(800, (budget_chars - used) // max(1, min(max_overviews, len(picked))))
    for p in picked[:max_overviews]:
        if used >= budget_chars:
            break
        try:
            ov = file_structure_overview(p).replace(f"## {p.name}", f"## {p.relative_to(root)}", 1)
        except Exception:
            continue
        if len(ov) > per_file:
            ov = ov[:per_file].rsplit("\n", 1)[0] + "\n  …"
        overviews.append(ov)
        used += len(ov)
    if overviews:
        sections.append("Structure of central files:\n" + "\n\n".join(overviews))

    return "\n\n".join(s for s in sections if s)[:budget_chars]


# ── /init model call ────────────────────────────────────────────────────────

INIT_META_PROMPT = """You are configuring an AI coding agent for a specific software project.
Below is an automated scan of the repository. Produce JSON only — no prose, no code fences.

SCAN:
{scan}

{extra}Return exactly this JSON shape:
{{
  "domain": "<short expertise label, e.g. 'Rust async networking'>",
  "system_prompt": "<the agent's system prompt>",
  "tasks": [{{"title": "<=80 chars", "description": "what + definition of done", "priority": "high|medium|low"}}]
}}

system_prompt requirements:
- {words} words, second person ("You are ..."), specific to THIS project: its purpose, language,
  architecture and layout as evidenced by the scan, conventions visible in the manifest/README,
  how to build/test, and what "done" means here (tests pass, lint clean).{arch}
- It is inserted as the "## Project" section of a global harness prompt that already covers
  working style, reporting, task tracking, delegation to subagents, context and memory use.
  Do NOT repeat any of that, and do NOT list tools or describe tool usage.
- Every sentence must change behaviour. No generic filler ("be careful", "do your best"), no hype,
  no restating what the scan already shows, no methodology the assistant would follow anyway.
- Do not tell the assistant to explain its reasoning or summarise its steps: it is to work quietly
  and report the outcome with the evidence that proves it.

tasks requirements:
- 0-8 tasks, only ones clearly evidenced by the scan{task_src}. Never invent features.
- Empty list if nothing is evident.
"""


def build_init_prompt(scan: ProjectScan, focus: str = "") -> str:
    analyzed = bool(scan.analysis)
    return INIT_META_PROMPT.format(
        scan=scan.render(),
        extra=f"USER FOCUS: {focus}\n\n" if focus else "",
        words="220-350" if analyzed else "150-250",
        arch=(
            "\n- Use CODEBASE ANALYSIS to name the real modules, their responsibilities and how they\n"
            "  connect, the entry points, and where tests live — so the agent can navigate without rediscovery."
            if analyzed
            else ""
        ),
        task_src=(
            ": untested sizeable modules, oversized files that resist change, missing tests/README/CI, uncommitted work"
            if analyzed
            else ": missing tests, README or CI, uncommitted work"
        ),
    )


def parse_init_response(text: str) -> dict[str, Any] | None:
    """Pull the JSON object out of a model reply, tolerating code fences/preamble."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict) or not str(data.get("system_prompt", "")).strip():
        return None
    tasks = data.get("tasks") or []
    data["tasks"] = [t for t in tasks if isinstance(t, dict) and str(t.get("title", "")).strip()][:8]
    return data


def fallback_prompt(scan: ProjectScan) -> str:
    """Deterministic prompt used when the model call fails or returns garbage."""
    lang = scan.project_type or "software"
    return (
        f"You are an expert {lang} engineer working on the `{scan.name}` project at {scan.root}.\n\n"
        "Before changing code, understand the relevant structure and existing conventions, and match them. "
        "Keep changes small, focused and correct. After every change, run the project's tests and linter "
        "and fix what you broke before moving on. Work is done when tests pass, lint is clean, and the "
        "change is committed with a clear message. Track multi-step work as tasks, and record durable "
        "decisions and pitfalls in memory."
    )


# ── /reset ──────────────────────────────────────────────────────────────────

# Everything under .ryu/ that ryu creates. Deleted by default.
RESET_STATE: tuple[str, ...] = (
    "tasks",
    "memory.json",
    "system_prompt.txt",
    "system_mode.txt",
    "metadata.json",
    "context",
    "conversations",
    "scrollback",
    "checkpoints",
    "agents",
    "sessions",
)
RESET_LOGS: tuple[str, ...] = ("trace", "audit.log", "audit.log.1")  # kept with --no-logs
RESET_CONFIG: tuple[str, ...] = ("config.yml", "permissions.yml")  # kept with --no-config
BACKUP_DIR = "backups"  # never deleted


def reset_plan(data_root: Path, keep_logs: bool = False, keep_config: bool = False) -> list[Path]:
    names = RESET_STATE + (() if keep_logs else RESET_LOGS) + (() if keep_config else RESET_CONFIG)
    return [data_root / n for n in names if (data_root / n).exists()]


def kept_items(keep_logs: bool, keep_config: bool) -> list[str]:
    kept = [f"{BACKUP_DIR}/"]
    if keep_logs:
        kept += ["trace/", "audit.log"]
    if keep_config:
        kept += list(RESET_CONFIG)
    return kept


def _size(p: Path) -> int:
    if p.is_file():
        return p.stat().st_size
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def describe_plan(paths: list[Path]) -> list[str]:
    out = []
    for p in paths:
        n = sum(1 for _ in p.rglob("*")) if p.is_dir() else 1
        out.append(f"  {p.name + ('/' if p.is_dir() else ''):<20} {n:>5} item(s)  {_size(p) / 1024:>9.1f} KB")
    return out


def backup_and_delete(data_root: Path, paths: list[Path], backup: bool = True) -> Path | None:
    """Tar the targets into .ryu/backups/ (unless disabled), then delete them."""
    archive = None
    if backup and paths:
        bdir = data_root / BACKUP_DIR
        bdir.mkdir(parents=True, exist_ok=True)
        archive = bdir / f"reset-{datetime.now().strftime('%Y%m%d-%H%M%S')}.tar.gz"
        with tarfile.open(archive, "w:gz") as tar:
            for p in paths:
                tar.add(p, arcname=p.name)
    for p in paths:
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
        else:
            p.unlink(missing_ok=True)
    return archive
