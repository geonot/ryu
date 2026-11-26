"""The meta project: its dispatch ledger and its scaffold.

Two halves, both answering questions the live ``projects`` probe cannot:

* the **ledger** is durable — ``dispatch`` records every attempt, so "did that
  ever land?" stays answerable after the peer's terminal has exited;
* the **queue** holds work for a project that is not running yet, delivered on
  demand rather than by a background thread.

The scaffold turns a directory into an orchestrator: persona prompt, marker,
and a config that deliberately inherits the user's model instead of pinning one.
"""

from __future__ import annotations

import pytest

from ryu_ai import fleet
from ryu_ai.fleet import FleetLedger


@pytest.fixture
def ledger(tmp_path):
    return FleetLedger(tmp_path / ".ryu")


# ── ledger: history ─────────────────────────────────────────────────────
def test_empty_ledger_says_so(ledger):
    assert "empty" in ledger.summary()


def test_record_keeps_both_success_and_failure(ledger):
    """A failure is the fact that makes a later "did it land?" answerable."""
    ledger.record("api", "fix auth", ok=True)
    ledger.record("web", "add tests", ok=False, error="no running instance")
    entries = ledger.history()
    assert len(entries) == 2
    assert entries[0].ok is True
    assert entries[1].ok is False
    assert entries[1].error == "no running instance"


def test_history_is_newest_last_and_bounded(ledger):
    for i in range(5):
        ledger.record("api", f"task {i}", ok=True)
    assert [e.prompt for e in ledger.history(limit=2)] == ["task 3", "task 4"]


def test_summary_counts_open_and_never_landed(ledger):
    ledger.record("api", "worked", ok=True)
    ledger.record("web", "failed", ok=False, error="offline")
    text = ledger.summary()
    assert "2 open" in text
    assert "1 never landed" in text


def test_mark_done_by_index_closes_newest(ledger):
    ledger.record("api", "one", ok=True)
    ledger.record("web", "two", ok=True)
    assert ledger.mark_done(1) == 1
    open_prompts = [e.prompt for e in ledger.history() if not e.done]
    assert open_prompts == ["one"], "index 1 must be the most recent, not the oldest"


def test_mark_done_by_target(ledger):
    ledger.record("api", "one", ok=True)
    ledger.record("web", "two", ok=True)
    assert ledger.mark_done(target="web") == 1
    assert [e.target for e in ledger.history() if not e.done] == ["api"]


def test_mark_done_skips_already_done(ledger):
    ledger.record("api", "one", ok=True)
    ledger.mark_done(1)
    assert ledger.mark_done(target="api") == 0


def test_ledger_survives_a_new_instance(tmp_path):
    """Durability is the whole point: the record outlives the process."""
    first = FleetLedger(tmp_path / ".ryu")
    first.record("api", "survives", ok=True)
    assert [e.prompt for e in FleetLedger(tmp_path / ".ryu").history()] == ["survives"]


def test_corrupt_ledger_degrades_to_empty(tmp_path):
    data = tmp_path / ".ryu"
    data.mkdir(parents=True)
    (data / "fleet.json").write_text("{not json")
    assert "empty" in FleetLedger(data).summary()


# ── ledger: queue ───────────────────────────────────────────────────────
def test_queue_is_pending_until_delivered(ledger):
    ledger.queue("api", "later work")
    assert [p.target for p in ledger.pending()] == ["api"]


def test_queue_dedupes_identical_work(ledger):
    """Re-queuing after a failed delivery is common and must not duplicate."""
    ledger.queue("api", "same prompt")
    ledger.queue("api", "same prompt")
    assert len(ledger.pending()) == 1


def test_queue_keeps_distinct_prompts_for_one_target(ledger):
    ledger.queue("api", "first")
    ledger.queue("api", "second")
    assert len(ledger.pending()) == 2


def test_pending_filters_by_target(ledger):
    ledger.queue("api", "a")
    ledger.queue("web", "b")
    assert [p.prompt for p in ledger.pending("web")] == ["b"]


def test_drop_forgets_queued_work(ledger):
    ledger.queue("api", "a")
    ledger.queue("web", "b")
    assert ledger.drop("api") == 1
    assert [p.target for p in ledger.pending()] == ["web"]


def test_deliver_leaves_unreachable_work_queued(ledger):
    """Nothing is listening on 'nowhere', so the item stays with an attempt count."""
    ledger.queue("nowhere-at-all", "keep me")
    results = ledger.deliver()
    assert len(results) == 1
    assert results[0]["ok"] is False
    pending = ledger.pending()
    assert len(pending) == 1, "unreachable work must not be dropped"
    assert pending[0].attempts == 1


def test_deliver_bumps_attempts_instead_of_flooding_the_ledger(ledger):
    """An unreachable target is recorded on the queue item, not as history.

    ``deliver`` is meant to be called repeatedly (after each project you start).
    Writing a ledger entry per poll would bury the one dispatch that matters
    under identical "still offline" rows, so the attempt counter carries that
    fact instead and a ledger entry is written when delivery is actually tried.
    """
    ledger.queue("nowhere-at-all", "keep me")
    ledger.deliver()
    ledger.deliver()
    pending = ledger.pending()
    assert len(pending) == 1, "unreachable work must not be dropped"
    assert pending[0].attempts == 2
    assert ledger.history() == [], "polls must not spam the ledger"


def test_deliver_records_when_a_send_is_attempted(monkeypatch, ledger):
    """Once a target resolves, the attempt IS history: it either landed or it failed."""
    import ryu_ai.projects as projects

    class _FakeInst:
        name = "api"

    monkeypatch.setattr(projects, "_resolve", lambda target: _FakeInst())
    monkeypatch.setattr(
        projects, "send_prompt", lambda target, prompt, timeout=3.0: {"ok": False, "error": "refused"}
    )
    ledger.queue("api", "do the thing")
    results = ledger.deliver()
    assert results[0]["ok"] is False
    history = ledger.history()
    assert len(history) == 1
    assert history[0].prompt == "do the thing"
    assert history[0].error == "refused"


def test_deliver_with_empty_queue_is_a_noop(ledger):
    assert ledger.deliver() == []


# ── scaffold ────────────────────────────────────────────────────────────
def test_scaffold_writes_persona_marker_and_config(tmp_path):
    ok, detail = fleet.scaffold(tmp_path)
    assert ok, detail
    data = tmp_path / ".ryu"
    assert (data / "system_prompt.txt").is_file()
    assert (data / "orchestrator.json").is_file()
    assert (data / "config.yml").is_file()


def test_scaffold_marks_the_project(tmp_path):
    assert not fleet.is_meta_project(tmp_path)
    fleet.scaffold(tmp_path)
    assert fleet.is_meta_project(tmp_path)


def test_scaffold_config_inherits_the_model(tmp_path):
    """A meta project must follow your model choice, not pin one."""
    fleet.scaffold(tmp_path)
    text = (tmp_path / ".ryu" / "config.yml").read_text()
    assert "model:" not in text
    assert "backend:" not in text
    assert "project_type: orchestrator" in text
    assert "tool_set: orchestrator" in text


def test_orchestrator_project_auto_selects_orchestrator_toolset(tmp_path, home_for_ryu, monkeypatch):
    """An orchestrator project auto-activates the orchestrator toolset and keeps it over default_package."""
    from ryu_ai.config import Config
    from ryu_ai import toolsets

    fleet.scaffold(tmp_path)
    # Also verify fallback when legacy config only has project_type: orchestrator (no tool_set line).
    (tmp_path / ".ryu" / "config.yml").write_text("project_name: orch\nproject_type: orchestrator\n")
    cfg = Config.load(project_config_path=tmp_path / ".ryu" / "config.yml")
    assert cfg.tool_set == "orchestrator"
    cfg.apply_default_package()
    assert cfg.tool_set == "orchestrator"
    names = {t["name"] for t in cfg.tools}
    assert names == toolsets.expand(toolsets.ORCHESTRATOR)
    assert {"sequence", "tool_help", "effort", "context_evict", "update_metadata", "projects", "orchestrate"} <= names
    assert not ({"build", "run", "test", "lint", "multi_file_edit"} & names)


def test_scaffold_persona_mentions_the_tools_it_should_use(tmp_path):
    """The persona must reach the model with the projects actions documented.

    The actions used to be hand-listed in the prompt, which is exactly what
    drifted from the schema. Tool knowledge now arrives through the
    ``{{ tool_guidance }}`` placeholder, substituted at build time from the live
    set -- so the guarantee is checked where it is actually assembled.
    """
    from ryu_ai.project_init import tool_guidance

    fleet.scaffold(tmp_path)
    prompt = (tmp_path / ".ryu" / "system_prompt.txt").read_text()
    assert "{{ tool_guidance }}" in prompt, "the persona must defer tool facts to the generated block"
    guidance = tool_guidance({"projects", "tool_help"})
    for action in ("dispatch", "queue", "deliver", "history", "mark"):
        assert f"`{action}`" in guidance, f"projects action {action!r} is undocumented"


def test_scaffold_refuses_to_clobber_an_existing_prompt(tmp_path):
    """Pointing this at a real project must not replace its prompt."""
    data = tmp_path / ".ryu"
    data.mkdir()
    (data / "system_prompt.txt").write_text("hand crafted, load bearing")
    ok, detail = fleet.scaffold(tmp_path)
    assert ok is False
    assert "already exists" in detail
    assert (data / "system_prompt.txt").read_text() == "hand crafted, load bearing"


def test_scaffold_force_overwrites(tmp_path):
    data = tmp_path / ".ryu"
    data.mkdir()
    (data / "system_prompt.txt").write_text("old")
    ok, _ = fleet.scaffold(tmp_path, force=True)
    assert ok
    assert "orchestrator for a fleet" in (data / "system_prompt.txt").read_text()


def test_scaffold_rejects_a_non_directory(tmp_path):
    ok, detail = fleet.scaffold(tmp_path / "nope")
    assert ok is False
    assert "not a directory" in detail


def test_meta_status_reports_a_non_meta_project(tmp_path):
    assert "not a meta project" in fleet.meta_status(tmp_path)


def test_meta_status_reports_the_ledger(tmp_path):
    fleet.scaffold(tmp_path)
    assert "Meta project" in fleet.meta_status(tmp_path)


def test_scaffolded_project_builds_with_the_persona(tmp_path, home_for_ryu, monkeypatch):
    """End-to-end: the persona reaches the system prompt ryu actually builds.

    Runs from *inside* the meta project, because that is how one is used —
    ``project_root`` comes from the working directory, not from ``config_path``.
    """
    from ryu_ai.core import Ryu

    fleet.scaffold(tmp_path)
    monkeypatch.chdir(tmp_path)
    ryu = Ryu(allow_user_input=False)
    stable = ryu._build_system_parts()[0]
    assert "orchestrator for a fleet" in stable


@pytest.fixture
def home_for_ryu(tmp_path, monkeypatch):
    home = tmp_path / "home"
    (home / ".ryu").mkdir(parents=True)
    (home / ".ryu" / "config.yml").write_text(
        "backend: openrouter\nmodel: test-model\nopenrouter_api_key: test-key\nlog_level: ERROR\n"
    )
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr("pathlib.Path.home", classmethod(lambda cls: home))
    return home


# ── ledger: the loop ─────────────────────────────────────────────────────
def test_loop_events_are_recorded_in_order(ledger):
    """A finished turn and the instructions that follow it are both events.

    The orchestration window shows this sequence, so the two halves have to be
    distinguishable records — neither is a dispatch, and idleness cannot tell
    "finished the work" from "finished a turn".
    """
    ledger.note("turn_finished", "/p/api", "42 msgs")
    ledger.note("instructions_sent", "/p/api", "add /health")
    events = ledger.events()
    assert [e.kind for e in events] == ["turn_finished", "instructions_sent"]
    assert all(e.target == "/p/api" for e in events)
    assert events[1].detail == "add /health"


def test_loop_events_survive_a_new_instance(tmp_path):
    FleetLedger(tmp_path / ".ryu").note("turn_finished", "/p/api", "")
    assert [e.kind for e in FleetLedger(tmp_path / ".ryu").events()] == ["turn_finished"]


def test_events_are_bounded_and_newest_last(ledger):
    for i in range(fleet._MAX_EVENTS + 25):
        ledger.note("turn_finished", "/p/api", str(i))
    events = ledger.events(limit=fleet._MAX_EVENTS + 100)
    assert len(events) <= fleet._MAX_EVENTS
    assert events[-1].detail == str(fleet._MAX_EVENTS + 24), "newest must be last"


def test_events_do_not_disturb_the_dispatch_ledger(ledger):
    ledger.record(target="/p/api", prompt="do it", ok=True)
    ledger.note("turn_finished", "/p/api", "")
    assert len(ledger.history()) == 1
    assert ledger._read()["ledger"], "events must not clobber the dispatch history"


def test_a_legacy_ledger_file_without_events_still_reads(tmp_path):
    import json

    path = tmp_path / ".ryu" / "fleet.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"ledger": [], "queue": []}))
    ledger = FleetLedger(tmp_path / ".ryu")
    assert ledger.events() == []
    ledger.note("turn_finished", "/p", "")
    assert len(ledger.events()) == 1


# ── keeping a scaffolded persona current ────────────────────────────────
def test_refresh_brings_a_legacy_persona_up_to_the_template(tmp_path):
    """Existing orchestrators were scaffolded by an older ryu.

    Their marker predates ``prompt_digest``, so there is no way to know whether
    the file was edited — and an absent digest therefore means "adopt it", which
    is the whole migration path. A project scaffolded *now* and then edited is
    the case the digest guards, and that is covered separately.
    """
    import json

    fleet.scaffold(tmp_path)
    prompt = tmp_path / ".ryu" / "system_prompt.txt"
    prompt.write_text("stale persona from an older ryu\n")
    marker_path = tmp_path / ".ryu" / "orchestrator.json"
    marker = json.loads(marker_path.read_text())
    marker.pop("prompt_digest")
    marker_path.write_text(json.dumps(marker))

    ok, detail = fleet.refresh_prompt(tmp_path)
    assert ok, detail
    template = (fleet.Path(fleet.__file__).parent / "templates" / "orchestrator_prompt.txt").read_text()
    assert prompt.read_text() == template
    assert json.loads(marker_path.read_text())["prompt_digest"] == fleet.prompt_digest(template)


def test_refresh_leaves_a_hand_edited_persona_alone(tmp_path):
    fleet.scaffold(tmp_path)
    prompt = tmp_path / ".ryu" / "system_prompt.txt"
    prompt.write_text(prompt.read_text() + "\n\nA rule this project depends on.\n")

    ok, detail = fleet.refresh_prompt(tmp_path)
    assert not ok
    assert "left alone" in detail
    assert "A rule this project depends on" in prompt.read_text()


def test_refresh_is_idempotent_and_reports_so(tmp_path):
    fleet.scaffold(tmp_path)
    first = fleet.refresh_prompt(tmp_path)
    assert first[0] and "already current" in first[1]
    assert fleet.refresh_prompt(tmp_path) == first


def test_refresh_refuses_a_non_meta_project(tmp_path):
    ok, detail = fleet.refresh_prompt(tmp_path)
    assert not ok
    assert "not a meta project" in detail


def test_scaffold_records_the_prompt_digest(tmp_path):
    """Without the digest, refresh cannot tell its own copy from a hand edit."""
    import json

    fleet.scaffold(tmp_path)
    marker = json.loads((tmp_path / ".ryu" / "orchestrator.json").read_text())
    template = (fleet.Path(fleet.__file__).parent / "templates" / "orchestrator_prompt.txt").read_text()
    assert marker["prompt_digest"] == fleet.prompt_digest(template)
