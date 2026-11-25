"""The prompts must stay short, and must say what a reply looks like.

Every persona in the harness is a system prompt, and every sentence in one is
paid for on every turn. They grew by accretion — the stock prompt reached 915
words of prose while never once saying how the agent should *report*, which is
why turns ended in narration of steps already visible in the tool log.

These tests pin the two properties that keep it from happening again:

1. A word ceiling per template, tuned to the current text, so growth is a
   deliberate act rather than a diff nobody notices.
2. A reporting contract — outcome first, evidence, no narration — present in
   every prompt that drives an agent, including the two auto-drive personas
   that live in Python rather than in ``templates/``.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from ryu_ai import autodrive
from ryu_ai.agent_templates import _COMMON_FOOTER, BUILTIN_TEMPLATES

TEMPLATES = Path(__file__).resolve().parent.parent / "ryu_ai" / "templates"

#: Ceiling per template. Deliberately a little above the current size: the test
#: is a tripwire for a paragraph of new prose, not a straitjacket on a sentence.
#:
#: ``orchestrator_prompt.txt`` is deliberately ABSENT. Every other template drives
#: one turn of one task, so terseness is the goal. The orchestrator prompt drives
#: the whole loop — how to size a brief, when a finished turn needs re-tasking,
#: when to re-brief a drifting peer, when to clear context — and those are
#: behaviours an unattended run depends on. Cutting them to hit a word count
#: trades real capability for a number nobody reads. It should be exactly as long
#: as it needs to be to make the loop work.
BUDGETS = {
    "system_prompt.txt": 650,
    "planner_prompt.txt": 220,
    "worker_prompt.txt": 170,
    "driver_prompt.txt": 320,
    "crashover_prompt.txt": 175,
    "task_expand_prompt.txt": 210,
}


@pytest.mark.parametrize("name,budget", sorted(BUDGETS.items()))
def test_template_stays_within_its_word_budget(name: str, budget: int):
    words = len((TEMPLATES / name).read_text().split())
    assert words <= budget, f"{name} is {words} words, budget {budget} — trim it or raise the budget deliberately"


def test_stock_prompt_has_a_reporting_contract():
    text = (TEMPLATES / "system_prompt.txt").read_text()
    assert "## Reporting" in text
    assert "outcome" in text.lower()
    assert "do not announce" in text.lower() or "don't narrate" in text.lower()


@pytest.mark.parametrize("name", ["planner_prompt.txt", "worker_prompt.txt", "driver_prompt.txt"])
def test_agent_personas_state_the_report_shape(name: str):
    """Each of these drives a turn, so each must say the final message is the
    deliverable and that steps are not narrated."""
    text = (TEMPLATES / name).read_text().lower()
    assert "outcome" in text or "evidence" in text
    assert "preamble" in text or "narrat" in text or "no restating" in text


def test_auto_drive_personas_match_the_templates():
    """``autodrive`` falls back to its own in-Python strings when config gives
    no template; those must carry the same reporting contract."""
    for persona in (autodrive.DRIVER_SYSTEM, autodrive.WORKER_SYSTEM):
        low = persona.lower()
        assert "no narration" in low or "no restating" in low
    assert "[[GOAL ACHIEVED]]" in autodrive.DRIVER_SYSTEM
    assert "[[GOAL UNREACHABLE]]" in autodrive.DRIVER_SYSTEM


def test_subagent_template_footer_asks_for_outcome_not_log():
    assert "outcome first" in _COMMON_FOOTER.lower()
    assert "no narration" in _COMMON_FOOTER.lower()
    assert len(BUILTIN_TEMPLATES) >= 10
