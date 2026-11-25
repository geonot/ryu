"""The prompts must say what a reply looks like.

Every persona in the harness is a system prompt, and every sentence in one is
paid for on every turn. They grew by accretion — the stock prompt reached 915
words of prose while never once saying how the agent should *report*, which is
why turns ended in narration of steps already visible in the tool log.

Word-count budgets were tried and removed. They were a proxy: a ceiling on
length does not measure whether a prompt makes the agent effective, and hitting
one is as easily achieved by deleting a needed instruction as by tightening
prose. What actually keeps a prompt honest is that its claims are testable, so
these tests assert *content* — the reporting contract, and that every persona
which drives a turn states it — rather than counting words.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from ryu_ai import autodrive
from ryu_ai.agent_templates import _COMMON_FOOTER, BUILTIN_TEMPLATES

TEMPLATES = Path(__file__).resolve().parent.parent / "ryu_ai" / "templates"

#: No word budgets. See the module docstring: a ceiling measures length, not
#: effectiveness, and is as easily met by deleting a needed rule as by writing
#: a tighter one. The content assertions below are the real guardrail.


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
