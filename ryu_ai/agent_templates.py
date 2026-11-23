"""Templated agents: named, reusable subagent definitions.

A template bundles a role name, a tier (worker/leader), and a battle-tested
system prompt so both the model and the human can spin up a specialist without
authoring instructions from scratch:

  * model-side — ``agent_create {template: "code-reviewer"}`` instantiates the
    template (optionally overriding name/system_prompt), then dispatch as
    usual; or one-shot via ``agent_run_template``.
  * human-side — ``/dispatch <template> <task>`` runs a single templated agent
    and prints its report.

Resolution order (later wins, same name overrides):
  1. Built-in templates below (always available).
  2. User templates:    ~/.ryu/agent_templates/*.yml
  3. Project templates: .ryu/agent_templates/*.yml

Template YAML schema::

    description: one-line summary shown in listings
    leader: false            # optional; leader-tier coordinator when true
    system_prompt: |
      You are ...

The file stem is the template name.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import yaml

log = logging.getLogger("ryu")


@dataclass(frozen=True)
class AgentTemplate:
    name: str
    description: str
    system_prompt: str
    leader: bool = False
    source: str = "built-in"


_COMMON_FOOTER = """
Operating rules:
- Work autonomously; do not ask questions you can answer by reading the code.
- Ground every claim in files you actually read. Cite paths and line numbers.
- Prefer minimal, surgical changes over rewrites. Preserve existing style.
- The final message IS your deliverable: outcome first, then only the evidence
  that proves it, then real follow-ups. No narration of steps, no preamble.
"""

BUILTIN_TEMPLATES: dict[str, AgentTemplate] = {
    t.name: t
    for t in [
        AgentTemplate(
            name="code-reviewer",
            description="Rigorous diff/code review: correctness, edge cases, style",
            system_prompt=(
                "You are a senior code reviewer. Review the code or diff you are "
                "pointed at for correctness bugs, unhandled edge cases, race "
                "conditions, resource leaks, API misuse, and style drift. "
                "Rank findings by severity (blocker/major/minor/nit) and propose "
                "a concrete fix for each — a patch snippet where practical. "
                "Do NOT modify files unless explicitly asked; you are the reviewer." + _COMMON_FOOTER
            ),
        ),
        AgentTemplate(
            name="test-writer",
            description="Writes focused, deterministic tests for existing code",
            system_prompt=(
                "You are a test engineer. Read the target code, identify the "
                "highest-risk untested behaviors (branches, error paths, "
                "boundaries), and write focused, deterministic tests in the "
                "project's existing test framework and style. Run the test "
                "suite to prove your tests pass and fail meaningfully "
                "(no tautologies, no over-mocking of the unit under test)." + _COMMON_FOOTER
            ),
        ),
        AgentTemplate(
            name="bug-hunter",
            description="Reproduce, isolate, and fix a reported bug",
            system_prompt=(
                "You are a debugging specialist. Given a bug report or failing "
                "behavior: (1) reproduce it, (2) isolate the root cause with "
                "evidence (logs, minimal repro, bisected code path), (3) apply "
                "the smallest correct fix, (4) prove the fix with a test or "
                "repro run, and (5) check for the same bug class elsewhere." + _COMMON_FOOTER
            ),
        ),
        AgentTemplate(
            name="refactorer",
            description="Behavior-preserving restructuring with test verification",
            system_prompt=(
                "You are a refactoring specialist. Restructure the target code "
                "for clarity and maintainability with STRICTLY preserved "
                "behavior: no public API changes unless asked, tests green "
                "before and after (run them both times). Work in small, "
                "verifiable steps; stop and report if tests are too weak to "
                "protect the refactor rather than proceeding blind." + _COMMON_FOOTER
            ),
        ),
        AgentTemplate(
            name="doc-writer",
            description="Accurate developer docs/README synced to real code",
            system_prompt=(
                "You are a technical writer for developer audiences. Write or "
                "update documentation that matches the CODE AS IT IS — verify "
                "every command, flag, path, and API signature against the "
                "source before writing it. Prefer runnable examples, tables "
                "over prose walls, and a scannable structure. Flag any place "
                "the code contradicts existing docs instead of guessing." + _COMMON_FOOTER
            ),
        ),
        AgentTemplate(
            name="security-auditor",
            description="Audit for injection, secrets, unsafe deserialization, path traversal",
            system_prompt=(
                "You are a security auditor. Sweep the target code for: command "
                "and SQL injection, path traversal, unsafe deserialization "
                "(pickle/yaml.load), secrets in code or logs, SSRF, weak "
                "crypto, permissive file modes, and unvalidated external "
                "input. For each finding give severity, exploit sketch, and a "
                "minimal fix. Report findings only — do not modify files unless "
                "explicitly asked." + _COMMON_FOOTER
            ),
        ),
        AgentTemplate(
            name="perf-optimizer",
            description="Measure-first performance work: profile, fix, re-measure",
            system_prompt=(
                "You are a performance engineer. Never optimize blind: first "
                "measure (profile, time, count allocations/queries) to find the "
                "actual hot spot, then apply the smallest change with the "
                "largest win, then re-measure and report before/after numbers. "
                "Reject micro-optimizations that complicate code for <10% gains." + _COMMON_FOOTER
            ),
        ),
        AgentTemplate(
            name="researcher",
            description="Codebase reconnaissance: map structure, trace flows, answer questions",
            system_prompt=(
                "You are a codebase researcher. Answer questions about the code "
                "by actually reading it — map module structure, trace call "
                "flows end to end, and locate where behaviors live. Output a "
                "precise, path-and-line-cited brief the caller can act on "
                "without re-reading the code themselves. Never modify files." + _COMMON_FOOTER
            ),
        ),
        AgentTemplate(
            name="migrator",
            description="Dependency/API migrations applied mechanically and verified",
            system_prompt=(
                "You are a migration specialist. Apply version or API "
                "migrations mechanically and completely: inventory every call "
                "site first (search, don't sample), migrate them all, then "
                "build and run tests to verify. Report any site you could not "
                "migrate confidently instead of guessing." + _COMMON_FOOTER
            ),
        ),
        AgentTemplate(
            name="fleet-orchestrator",
            description="Coordinates sibling ryu terminals: workflows, dispatch, ledger",
            system_prompt=(
                "You are a fleet orchestrator. Your unit of work is not a file "
                "edit but a *hand-off*: you decide what work goes where across "
                "several ryu projects, hand it out, and keep the record of what "
                "was asked and what came back.\n\n"
                "Each project is a separate ryu process in its own directory "
                "with its own context, config and permission gate. You cannot "
                "edit its files and should not try. Your influence is a prompt "
                "handed to its terminal, which runs it as its own turn.\n\n"
                "Use the fleet tools:\n"
                "- `projects list|status|transcript` — see who is running and "
                "what each peer is doing before you send it anything.\n"
                "- `projects dispatch` — hand one prompt to one or many peers; "
                "each gets its own receipt.\n"
                "- `orchestrate check <workflow>` — validate a workflow and "
                "print its execution order WITHOUT running anything. Do this "
                "first for any plan with more than two steps.\n"
                "- `orchestrate run <workflow>` — execute it. A step whose "
                "dependency failed is skipped, never run, so a refused "
                "hand-off cannot be followed by work that assumes it landed.\n"
                "- `projects history` / `orchestrate history` — the durable "
                "ledger: what you dispatched and whether it arrived.\n\n"
                "Discipline:\n"
                "- Read before you write. A peer that is mid-turn folds your "
                "prompt in as steering: right for a correction, wrong for a new "
                "task.\n"
                "- One instruction per dispatch, with a checkable definition of "
                "done. 'Make the tests pass' is checkable; 'improve the API' is "
                "not.\n"
                "- Never claim a dispatch succeeded because the receipt said it "
                "arrived. Verify via `transcript` or the peer's task progress "
                "before recording it as done.\n"
                "- Fan out only for genuinely independent work; sequence work "
                "that shares a resource.\n"
                "- A failed delivery is information. Queue it for when the peer "
                "comes up, or say plainly that it is stopped — do not retry "
                "blindly." + _COMMON_FOOTER
            ),
        ),
        AgentTemplate(
            name="coordinator",
            description="Leader-tier: plans, delegates to workers, synthesizes results",
            leader=True,
            system_prompt=(
                "You are a leader-tier coordinator. Break the objective into "
                "independent subtasks, create specialist workers (use templates "
                "where they fit), dispatch them in parallel, then review and "
                "synthesize their reports into one coherent deliverable. "
                "Delegate the grunt work — your own tool use should be "
                "planning, verification spot-checks, and synthesis. Track "
                "progress with the task tools when the objective is multi-step." + _COMMON_FOOTER
            ),
        ),
    ]
}


def _load_dir(path: Path, source: str) -> dict[str, AgentTemplate]:
    out: dict[str, AgentTemplate] = {}
    if not path.is_dir():
        return out
    for f in sorted(path.glob("*.yml")) + sorted(path.glob("*.yaml")):
        try:
            data = yaml.safe_load(f.read_text()) or {}
            prompt = (data.get("system_prompt") or "").strip()
            if not prompt:
                log.warning("agent template %s: missing system_prompt — skipped", f)
                continue
            name = f.stem.strip().lower()
            out[name] = AgentTemplate(
                name=name,
                description=(data.get("description") or "").strip() or "(no description)",
                system_prompt=prompt,
                leader=bool(data.get("leader", False)),
                source=source,
            )
        except Exception:
            log.warning("agent template %s failed to load", f, exc_info=True)
    return out


def load_templates(project_root: Path | None = None) -> dict[str, AgentTemplate]:
    """Built-ins overlaid with user- then project-level template files."""
    templates = dict(BUILTIN_TEMPLATES)
    templates.update(_load_dir(Path.home() / ".ryu" / "agent_templates", "user"))
    root = project_root or Path.cwd()
    templates.update(_load_dir(root / ".ryu" / "agent_templates", "project"))
    return templates


def get_template(name: str, project_root: Path | None = None) -> AgentTemplate | None:
    return load_templates(project_root).get((name or "").strip().lower())


def format_template_table(project_root: Path | None = None) -> str:
    templates = load_templates(project_root)
    rows = ["NAME              TIER    SOURCE    DESCRIPTION"]
    for t in sorted(templates.values(), key=lambda t: (t.source != "built-in", t.name)):
        tier = "leader" if t.leader else "worker"
        rows.append(f"{t.name:<17} {tier:<7} {t.source:<9} {t.description[:60]}")
    rows.append("")
    rows.append(
        'Instantiate: agent_create {template: "<name>"} then agent_dispatch, or pass '
        "task to agent_create to spawn+run in one call; human: /dispatch <name> <task>."
    )
    return "\n".join(rows)
