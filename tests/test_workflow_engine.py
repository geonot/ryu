"""The native workflow engine: ordering, retries, failure propagation, parsing.

The properties worth pinning are the ones that make a multi-project workflow
safe to run unattended:

  * ordering is a pure function of the graph, so a plan and its dry-run agree;
  * a step whose dependency did not succeed is SKIPPED, never run — this is what
    stops downstream work from building on a dispatch that never landed;
  * a refused dispatch raises, so retries and skips actually engage;
  * a malformed file produces a message naming the offending step, not a
    traceback.

Command steps use ``sys.executable -c`` so the suite is portable and does not
depend on ``/bin/true`` existing.
"""

from __future__ import annotations

import sys

import pytest

from ryu_ai import projects, workflow
from ryu_ai.workflow import PlanError, StepStatus, WorkflowError


def _py(code: str) -> list[str]:
    """An argv that runs *code* in a fresh interpreter."""
    return [sys.executable, "-c", code]


def _wf(*entries: dict) -> str:
    """Build a workflow YAML document from step dicts (order preserved)."""
    import yaml

    return yaml.safe_dump({"steps": list(entries)}, sort_keys=False)


# ── ordering ─────────────────────────────────────────────────────────────


def test_order_is_topological_and_deterministic():
    """Ready steps are taken alphabetically, so order is a function of the graph."""
    text = _wf(
        {"name": "c", "command": _py("pass"), "depends_on": ["b"]},
        {"name": "a", "command": _py("pass")},
        {"name": "b", "command": _py("pass"), "depends_on": ["a"]},
    )
    plan = workflow.parse_workflow(text)
    assert plan.order == ("a", "b", "c")
    # Independent roots come out alphabetically, whatever the file order.
    text2 = _wf(
        {"name": "zulu", "command": _py("pass")},
        {"name": "alpha", "command": _py("pass")},
    )
    assert workflow.parse_workflow(text2).order == ("alpha", "zulu")


def test_define_order_does_not_change_schedule():
    forward = _wf(
        {"name": "one", "command": _py("pass")},
        {"name": "two", "command": _py("pass"), "depends_on": ["one"]},
    )
    reverse = _wf(
        {"name": "two", "command": _py("pass"), "depends_on": ["one"]},
        {"name": "one", "command": _py("pass")},
    )
    assert workflow.parse_workflow(forward).order == workflow.parse_workflow(reverse).order


def test_cycle_is_refused_naming_the_steps():
    text = _wf(
        {"name": "a", "command": _py("pass"), "depends_on": ["b"]},
        {"name": "b", "command": _py("pass"), "depends_on": ["a"]},
    )
    with pytest.raises(PlanError, match="cycle"):
        workflow.parse_workflow(text)


def test_unknown_dependency_is_refused():
    text = _wf({"name": "a", "command": _py("pass"), "depends_on": ["ghost"]})
    with pytest.raises(PlanError, match="ghost"):
        workflow.parse_workflow(text)


def test_duplicate_step_name_is_refused():
    text = _wf(
        {"name": "dup", "command": _py("pass")},
        {"name": "dup", "command": _py("pass")},
    )
    with pytest.raises(PlanError, match="duplicate"):
        workflow.parse_workflow(text)


def test_empty_plan_is_refused():
    with pytest.raises(PlanError, match="at least one step"):
        workflow.parse_workflow("steps: []")


# ── execution ────────────────────────────────────────────────────────────


def test_command_step_runs_and_reports_output():
    plan = workflow.parse_workflow(_wf({"name": "hello", "command": _py("print('hi there')")}))
    report = workflow.run_plan(plan)
    assert report.ok
    assert "hi there" in report.results["hello"].detail


def test_nonzero_exit_fails_the_step():
    plan = workflow.parse_workflow(
        _wf({"name": "boom", "command": _py("raise SystemExit(3)")})
    )
    report = workflow.run_plan(plan)
    assert not report.ok
    result = report.results["boom"]
    assert result.status is StepStatus.FAILED
    assert "exited 3" in result.error


def test_failed_dependency_skips_downstream_and_spares_independent_branch():
    """The core safety property: one failure blocks only its dependents."""
    text = _wf(
        {"name": "good", "command": _py("pass")},
        {"name": "bad", "command": _py("raise SystemExit(1)")},
        {"name": "needs-bad", "command": _py("pass"), "depends_on": ["bad"]},
        {"name": "needs-good", "command": _py("pass"), "depends_on": ["good"]},
        {"name": "needs-skip", "command": _py("pass"), "depends_on": ["needs-bad"]},
    )
    report = workflow.run_plan(workflow.parse_workflow(text))

    assert report.results["good"].status is StepStatus.SUCCEEDED
    assert report.results["bad"].status is StepStatus.FAILED
    assert report.results["needs-bad"].status is StepStatus.SKIPPED
    assert report.results["needs-skip"].status is StepStatus.SKIPPED, "a skipped dep must propagate"
    assert report.results["needs-good"].status is StepStatus.SUCCEEDED, "independent branch must still run"
    assert report.results["needs-bad"].attempts == 0, "a skipped step must not even attempt"
    assert not report.ok


def test_retries_exhaust_and_report_attempt_count():
    text = _wf({"name": "flaky", "command": _py("raise SystemExit(1)"), "retries": 2})
    report = workflow.run_plan(workflow.parse_workflow(text))
    result = report.results["flaky"]
    assert result.status is StepStatus.FAILED
    assert result.attempts == 3, "retries=2 means at most three attempts"


def test_retry_recovers_a_transient_failure(tmp_path):
    """A step that fails once then succeeds must end SUCCEEDED."""
    marker = tmp_path / "once"
    code = (
        f"import pathlib,sys\n"
        f"p = pathlib.Path({str(marker)!r})\n"
        f"if not p.exists():\n    p.write_text('x')\n    sys.exit(1)\n"
    )
    text = _wf({"name": "flaky", "command": _py(code), "retries": 1})
    report = workflow.run_plan(workflow.parse_workflow(text))
    assert report.results["flaky"].status is StepStatus.SUCCEEDED
    assert report.results["flaky"].attempts == 2


def test_retry_delay_is_injectable():
    slept: list[float] = []
    text = _wf({"name": "flaky", "command": _py("raise SystemExit(1)"), "retries": 1})
    workflow.run_plan(workflow.parse_workflow(text), retry_delay=0.5, sleep=slept.append)
    assert slept == [0.5]


def test_command_runs_in_the_given_cwd(tmp_path):
    plan = workflow.parse_workflow(
        _wf({"name": "pwd", "command": _py("import os;print(os.getcwd())")}),
        cwd=tmp_path,
    )
    report = workflow.run_plan(plan)
    assert str(tmp_path) in report.results["pwd"].detail


def test_missing_binary_is_a_workflow_error_not_a_crash():
    plan = workflow.parse_workflow(
        _wf({"name": "nope", "command": ["definitely-not-a-real-binary-xyz"]})
    )
    report = workflow.run_plan(plan)
    assert report.results["nope"].status is StepStatus.FAILED
    assert "could not run" in report.results["nope"].error


# ── dispatch steps ───────────────────────────────────────────────────────


def test_dispatch_step_is_marked_and_described_without_running():
    text = _wf({"name": "handoff", "project": "alpha", "prompt": "do the thing"})
    plan = workflow.parse_workflow(text)
    assert plan.step("handoff").is_dispatch
    rows = workflow.describe_plan(plan)
    assert rows[0]["kind"] == "dispatch"
    assert rows[0]["depends_on"] == []


def test_refused_dispatch_fails_and_skips_dependents(monkeypatch):
    """A peer that is not running must fail the step, not silently succeed."""
    monkeypatch.setattr(
        projects,
        "send_prompt",
        lambda project, prompt, timeout=3.0: {
            "ok": False,
            "error": f"No running instance for project {project!r}",
        },
    )
    text = _wf(
        {"name": "send", "project": "alpha", "prompt": "go"},
        {"name": "after", "command": _py("pass"), "depends_on": ["send"]},
    )
    report = workflow.run_plan(workflow.parse_workflow(text))
    assert report.results["send"].status is StepStatus.FAILED
    assert "refused" in report.results["send"].error or "No running" in report.results["send"].error
    assert report.results["after"].status is StepStatus.SKIPPED


def test_delivered_dispatch_records_receipt(monkeypatch):
    monkeypatch.setattr(
        projects, "send_prompt", lambda project, prompt, timeout=3.0: {"ok": True, "busy": False}
    )
    plan = workflow.parse_workflow(_wf({"name": "send", "project": "alpha", "prompt": "go"}))
    report = workflow.run_plan(plan)
    assert report.ok
    assert "delivered: alpha" in report.results["send"].detail


def test_busy_dispatch_is_reported_as_steering(monkeypatch):
    monkeypatch.setattr(
        projects, "send_prompt", lambda project, prompt, timeout=3.0: {"ok": True, "busy": True}
    )
    plan = workflow.parse_workflow(_wf({"name": "send", "project": "alpha", "prompt": "go"}))
    assert "steering" in workflow.run_plan(plan).results["send"].detail


# ── parsing ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "text",
    [
        "not a mapping",
        "steps: not-a-list",
        "steps:\n  - 42\n",
        "steps:\n  - name: a\n",
        "steps:\n  - name: a\n    command: ['true']\n    project: b\n    prompt: x\n",
        "steps:\n  - name: a\n    command: []\n",
        "steps:\n  - name: a\n    command: 'true'\n",
        "steps:\n  - name: ''\n    command: ['true']\n",
        "steps:\n  - name: a\n    command: ['true']\n    depends_on: nope\n",
        "steps:\n  - name: a\n    command: ['true']\n    retries: -1\n",
        "steps:\n  - name: a\n    command: ['true']\n    retries: 'two'\n",
        "steps:\n  - name: a\n    command: ['true']\n    depends_on: [a, a]\n",
        "steps:\n  - name: a\n    command: ['true']\n    unknown_key: 1\n",
        "steps:\n  - name: a\n    project: alpha\n",
        "steps:\n  - name: a\n    project: alpha\n    prompt: ''\n",
        "steps:\n  - name: a\n    project: alpha\n    prompt: go\n    timeout: 5\n",
    ],
)
def test_malformed_workflows_are_rejected_with_plan_errors(text):
    with pytest.raises(PlanError):
        workflow.parse_workflow(text)


def test_invalid_yaml_names_the_source():
    with pytest.raises(PlanError, match="invalid YAML in demo.yaml"):
        workflow.parse_workflow("steps: [unclosed", source="demo.yaml")


def test_self_dependency_is_a_plan_error_not_a_valueerror():
    """Step raises ValueError for this; the parser must translate it."""
    text = _wf({"name": "a", "command": _py("pass"), "depends_on": ["a"]})
    with pytest.raises(PlanError, match="cannot depend on itself"):
        workflow.parse_workflow(text)


def test_yaml_true_argument_becomes_bool_and_is_rejected():
    """YAML 1.1: a bare ``true`` is a bool, which is not a valid argv token."""
    text = "steps:\n  - name: a\n    command: [echo, true]\n"
    with pytest.raises(PlanError, match="list of strings"):
        workflow.parse_workflow(text)


def test_quoted_true_argument_is_accepted():
    text = 'steps:\n  - name: a\n    command: [echo, "true"]\n'
    plan = workflow.parse_workflow(text)
    assert plan.step("a").name == "a"


def test_command_output_tail_is_bounded():
    """A huge output must not be carried whole into the report."""
    code = "print('x' * 50000)"
    plan = workflow.parse_workflow(_wf({"name": "loud", "command": _py(code)}))
    detail = workflow.run_plan(plan).results["loud"].detail
    assert len(detail) < 3000
    assert detail.startswith("…")


# ── files and discovery ──────────────────────────────────────────────────


def test_workflow_dir_and_listing(tmp_path):
    wdir = workflow.workflow_dir(tmp_path)
    assert wdir == tmp_path / "workflows"
    assert workflow.list_workflows(tmp_path) == []
    wdir.mkdir(parents=True)
    (wdir / "release.yaml").write_text("steps:\n  - name: a\n    command: ['true']\n")
    (wdir / "nightly.yml").write_text("steps:\n  - name: b\n    command: ['true']\n")
    names = [n for n, _ in workflow.list_workflows(tmp_path)]
    assert names == ["nightly", "release"]


def test_resolve_workflow_file_by_name_path_and_suffix(tmp_path):
    wdir = workflow.workflow_dir(tmp_path)
    wdir.mkdir(parents=True)
    target = wdir / "release.yaml"
    target.write_text("steps:\n  - name: a\n    command: ['true']\n")

    assert workflow.resolve_workflow_file(tmp_path, "release") == target
    assert workflow.resolve_workflow_file(tmp_path, "release.yaml") == target
    assert workflow.resolve_workflow_file(tmp_path, str(target)) == target


def test_resolve_workflow_file_names_what_is_available(tmp_path):
    wdir = workflow.workflow_dir(tmp_path)
    wdir.mkdir(parents=True)
    (wdir / "release.yaml").write_text("steps:\n  - name: a\n    command: ['true']\n")
    with pytest.raises(PlanError, match="release"):
        workflow.resolve_workflow_file(tmp_path, "missing")


def test_load_workflow_reads_from_disk(tmp_path):
    path = tmp_path / "wf.yaml"
    path.write_text(_wf({"name": "a", "command": _py("pass")}))
    plan = workflow.load_workflow(path)
    assert plan.order == ("a",)


def test_load_workflow_missing_file_is_a_plan_error(tmp_path):
    with pytest.raises(PlanError, match="not found"):
        workflow.load_workflow(tmp_path / "nope.yaml")


# ── rendering ────────────────────────────────────────────────────────────


def test_report_render_marks_every_step():
    text = _wf(
        {"name": "ok", "command": _py("pass")},
        {"name": "bad", "command": _py("raise SystemExit(1)")},
        {"name": "skip", "command": _py("pass"), "depends_on": ["bad"]},
    )
    rendered = workflow.run_plan(workflow.parse_workflow(text)).render()
    assert "✓ ok" in rendered
    assert "✗ bad" in rendered
    assert "· skip" in rendered
    assert "1/3 steps succeeded" in rendered


def test_plan_render_shows_kind_and_dependencies():
    text = _wf(
        {"name": "handoff", "project": "alpha", "prompt": "go"},
        {"name": "after", "command": _py("pass"), "depends_on": ["handoff"]},
    )
    rendered = workflow.render_plan(workflow.parse_workflow(text), source="demo")
    assert "dispatch" in rendered and "command" in rendered
    assert "after handoff" in rendered


def test_report_to_dict_is_json_shaped():
    text = _wf({"name": "ok", "command": _py("pass")})
    payload = workflow.run_plan(workflow.parse_workflow(text)).to_dict()
    assert payload["ok"] is True
    assert payload["steps"][0]["name"] == "ok"
    assert payload["steps"][0]["status"] == "succeeded"


def test_workflow_error_is_the_public_base():
    assert issubclass(PlanError, WorkflowError)
    assert issubclass(WorkflowError, Exception)


def test_directory_of_a_workflow_step_is_not_the_process_cwd(tmp_path, monkeypatch):
    """cwd is captured at parse time, not read from the process at run time."""
    monkeypatch.chdir(tmp_path)
    other = tmp_path / "other"
    other.mkdir()
    plan = workflow.parse_workflow(
        _wf({"name": "pwd", "command": _py("import os;print(os.getcwd())")}), cwd=other
    )
    assert str(other) in workflow.run_plan(plan).results["pwd"].detail


# ── the orchestration overview ──────────────────────────────────────────
class _Event:
    """Stand-in for fleet.LoopEvent (same attribute shape)."""

    def __init__(self, kind, target="", detail="", clock="12:00:00"):
        self.kind, self.target, self.detail, self.clock = kind, target, detail, clock


def test_overview_has_a_loop_section_even_when_empty(tmp_path):
    """An empty loop must say so rather than omit the section.

    The section is the point of the window: a reader looking for "did the
    orchestrator pick the work back up?" has to find the answer, including when
    the answer is "nothing has run yet".
    """
    text = workflow.render_overview(tmp_path / ".ryu")
    assert "loop" in text
    assert "no turns yet" in text


def test_overview_renders_turn_finished_and_new_instructions(tmp_path):
    events = [
        _Event("turn_finished", "/p/api", "42 msgs"),
        _Event("instructions_sent", "/p/api", "add /health"),
    ]
    text = workflow.render_overview(tmp_path / ".ryu", loop_events=events)
    assert "turn finished" in text
    assert "new instructions" in text
    assert "api" in text
    assert "add /health" in text


def test_overview_unknown_event_kind_still_renders(tmp_path):
    """A kind the renderer does not know must not vanish or crash."""
    text = workflow.render_overview(tmp_path / ".ryu", loop_events=[_Event("something_new", "/p/x", "")])
    assert "something_new" in text


def test_overview_keeps_the_ledger_section(tmp_path):
    """Adding the loop must not drop the dispatch record."""
    text = workflow.render_overview(tmp_path / ".ryu", ledger_summary="  2 dispatched, 1 open")
    assert "ledger" in text
    assert "2 dispatched" in text
