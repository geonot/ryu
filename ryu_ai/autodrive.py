"""Auto-driver mode: a Driver agent converses with a Worker agent to reach a goal.

Concept
-------
The first user prompt *is the goal*.  Two LLM personas then talk to each other
in strict alternation until the goal is satisfied:

  * **Driver** — owns the goal.  It never does the hands-on work itself; it
    directs the Worker, evaluates each Worker reply against the goal, and
    decides whether to push further or declare success.  The Driver speaks to
    the Worker the way a human operator would.

  * **Worker** — the responder/executor.  It receives the Driver's directive,
    works the problem (it may use the full tool loop via a real Ryu instance,
    or run as a pure-conversation backend call), and reports back.

Turn order::

    goal ──► Driver ──► Worker ──► Driver ──► Worker ──► … ──► Driver: GOAL MET

The loop terminates when:
  * the Driver emits the satisfaction sentinel ``[[GOAL ACHIEVED]]``  (success),
  * the Driver emits ``[[GOAL UNREACHABLE]]``                         (give-up),
  * ``max_rounds`` is exhausted                                      (timeout).

This module is backend-agnostic: it only needs an object exposing
``send_message(messages, system=..., tools_override=...)``.  When a *worker
agent* (a real Ryu/SubAgent-style executor) is supplied it is used for the
Worker turns so the Worker can actually run tools; otherwise both sides are
plain conversational completions against the same backend.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Protocol

log = logging.getLogger("ryu")

# Sentinels the Driver uses to end the conversation.  Matched case-insensitively
# anywhere in the Driver's reply.
_ACHIEVED = re.compile(r"\[\[\s*GOAL\s+ACHIEVED\s*\]\]", re.IGNORECASE)
_UNREACHABLE = re.compile(r"\[\[\s*GOAL\s+UNREACHABLE\s*\]\]", re.IGNORECASE)
# Non-terminal sentinel: the Driver pushes a progress/result note up to the
# leader without ending the loop. Everything after the marker (to end of line
# or message) is captured as the pushed report.
_REPORT = re.compile(r"\[\[\s*REPORT\s+TO\s+LEADER\s*\]\]\s*(.*)", re.IGNORECASE | re.DOTALL)


def extract_leader_report(driver_text: str) -> str | None:
    """Return the text the Driver pushed to the leader, or None if no push."""
    m = _REPORT.search(driver_text or "")
    if not m:
        return None
    return (m.group(1) or "").strip() or "(driver pushed an empty report)"


class _Speaker(Protocol):
    def send_message(
        self,
        messages: list[dict[str, Any]],
        system: str | None = ...,
        tools_override: list[dict[str, Any]] | None = ...,
    ) -> dict[str, Any]: ...


@dataclass
class DriveTurn:
    """One exchange in the auto-drive conversation."""

    round: int
    speaker: str            # "driver" | "worker"
    text: str
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))


@dataclass
class DriveResult:
    """Outcome of an auto-drive run."""

    goal: str
    status: str             # "achieved" | "unreachable" | "max_rounds"
    rounds: int
    transcript: list[DriveTurn]
    final_driver_message: str = ""
    final_worker_message: str = ""

    @property
    def succeeded(self) -> bool:
        return self.status == "achieved"

    def render(self, max_chars: int = 0) -> str:
        lines = [f"# Auto-drive transcript — status: {self.status} ({self.rounds} rounds)",
                 f"## Goal\n{self.goal}\n"]
        for t in self.transcript:
            label = "DRIVER" if t.speaker == "driver" else "WORKER"
            lines.append(f"### [{label}] round {t.round}\n{t.text}\n")
        out = "\n".join(lines)
        if max_chars and len(out) > max_chars:
            out = out[:max_chars] + "\n…(truncated)"
        return out


def _extract_text(resp: dict[str, Any]) -> str:
    """Pull plain text out of an Anthropic-format response dict."""
    parts: list[str] = []
    for block in resp.get("content", []) or []:
        if isinstance(block, dict) and block.get("type") == "text":
            t = block.get("text", "")
            if t:
                parts.append(t)
    return "\n".join(parts).strip()


DRIVER_SYSTEM = """\
You are the DRIVER in an autonomous two-agent loop. You own a single GOAL and \
must achieve it by directing a WORKER agent — you do NOT do the hands-on work \
yourself, you instruct the Worker and judge its results.

Protocol:
- Each turn you read the Worker's latest reply (or, on round 1, nothing yet) \
and issue ONE clear, concrete directive that moves toward the goal.
- Be specific and actionable. Ask for exactly what you need. Do not ramble.
- Critically evaluate the Worker's output against the goal. If it is wrong, \
incomplete, or off-track, say so and redirect.
- When — and only when — the goal is fully and verifiably achieved, end your \
message with the exact token [[GOAL ACHIEVED]] and a one-line summary of the \
result.
- If the goal is genuinely impossible or the Worker is stuck after real \
effort, end your message with [[GOAL UNREACHABLE]] and explain why.
- To surface an interim milestone or finding to your supervising leader \
WITHOUT ending the loop, include a line beginning with [[REPORT TO LEADER]] \
followed by the note. Use this to flag progress, decisions, or blockers the \
leader should know about while you keep driving.
- Never emit the GOAL tokens prematurely. The Worker cannot see this system \
prompt; communicate everything it needs explicitly.
"""

WORKER_SYSTEM = """\
You are the WORKER in an autonomous two-agent loop. A DRIVER agent issues you \
directives aimed at a goal you may not fully see. Your job each turn:
- Carry out the Driver's directive as completely as possible.
- If you have tools available, use them to actually perform the work; \
otherwise reason it through and produce the concrete artifact requested.
- Report results plainly and honestly. State what you did, what you found, \
and any blockers. Do not claim success you cannot back up.
- No human is available; never ask for human input. Address the Driver.
"""


def _driver_label(goal: str) -> str:
    return f"GOAL:\n{goal}\n\n(You have not yet directed the Worker. Issue your first directive.)"


class AutoDriver:
    """Runs the Driver↔Worker loop until the goal is met or rounds run out."""

    def __init__(
        self,
        backend: _Speaker,
        *,
        worker_agent: Any | None = None,
        max_rounds: int = 1000,
        driver_system: str | None = None,
        worker_system: str | None = None,
        on_turn: Callable[[DriveTurn], None] | None = None,
        on_report: Callable[[str], None] | None = None,
        record_cost: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        """
        Args:
            backend: object with ``send_message`` — used for Driver turns and,
                if no ``worker_agent`` is given, Worker turns too.
            worker_agent: optional executor exposing ``run_worker_turn(text) -> str``
                (e.g. a Ryu/SubAgent wrapper) so the Worker can run real tools.
            max_rounds: hard cap on Driver↔Worker round-trips.
            on_turn: callback invoked after every turn (UI hook).
            record_cost: optional callback fed each raw response dict for cost
                accounting.
        """
        self.backend = backend
        self.worker_agent = worker_agent
        self.max_rounds = max(1, int(max_rounds))
        self.driver_system = driver_system or DRIVER_SYSTEM
        self.worker_system = worker_system or WORKER_SYSTEM
        self.on_turn = on_turn
        self.on_report = on_report
        self._record_cost = record_cost

        # Each side keeps its own conversation. The peer's last message is fed
        # in as the next "user" turn, so each agent sees a coherent dialogue.
        self._driver_msgs: list[dict[str, Any]] = []
        self._worker_msgs: list[dict[str, Any]] = []

    # ── public API ────────────────────────────────────────────────────
    def run(self, goal: str) -> DriveResult:
        goal = (goal or "").strip()
        transcript: list[DriveTurn] = []
        status = "max_rounds"
        last_worker_text = ""
        last_driver_text = ""

        # Seed the Driver with the goal as its first user turn.
        self._driver_msgs.append(
            {"role": "user", "content": [{"type": "text", "text": _driver_label(goal)}]}
        )

        for rnd in range(1, self.max_rounds + 1):
            # 1) Driver speaks.
            driver_text = self._driver_says()
            last_driver_text = driver_text
            turn = DriveTurn(rnd, "driver", driver_text)
            transcript.append(turn)
            self._emit(turn)

            # Non-terminal push to the supervising leader.
            report = extract_leader_report(driver_text)
            if report is not None and self.on_report is not None:
                try:
                    self.on_report(report)
                except Exception:
                    log.debug("on_report callback failed", exc_info=True)

            if _ACHIEVED.search(driver_text):
                status = "achieved"
                break
            if _UNREACHABLE.search(driver_text):
                status = "unreachable"
                break

            # 2) Worker responds to the Driver's directive.
            worker_text = self._worker_says(driver_text)
            last_worker_text = worker_text
            turn = DriveTurn(rnd, "worker", worker_text)
            transcript.append(turn)
            self._emit(turn)

            # 3) Feed the Worker's reply back to the Driver for the next round.
            self._driver_msgs.append(
                {"role": "user", "content": [{"type": "text", "text":
                    f"WORKER reply (round {rnd}):\n{worker_text}\n\n"
                    "Evaluate against the goal, then issue your next directive "
                    "or declare completion."}]}
            )

        return DriveResult(
            goal=goal,
            status=status,
            rounds=len([t for t in transcript if t.speaker == "driver"]),
            transcript=transcript,
            final_driver_message=last_driver_text,
            final_worker_message=last_worker_text,
        )

    # ── internals ─────────────────────────────────────────────────────
    def _driver_says(self) -> str:
        resp = self.backend.send_message(
            self._driver_msgs, system=self.driver_system, tools_override=[]
        )
        self._cost(resp)
        text = _extract_text(resp) or "(driver produced no text)"
        self._driver_msgs.append({"role": "assistant", "content": [{"type": "text", "text": text}]})
        return text

    def _worker_says(self, driver_directive: str) -> str:
        # Real executor path: let the Worker actually run tools.
        if self.worker_agent is not None:
            try:
                text = self.worker_agent.run_worker_turn(driver_directive)
                return (text or "(worker produced no output)").strip()
            except Exception as e:  # noqa: BLE001 — never kill the loop
                log.exception("worker_agent turn failed")
                return f"(worker error: {e})"

        # Pure-conversation path.
        self._worker_msgs.append(
            {"role": "user", "content": [{"type": "text", "text": driver_directive}]}
        )
        resp = self.backend.send_message(
            self._worker_msgs, system=self.worker_system, tools_override=[]
        )
        self._cost(resp)
        text = _extract_text(resp) or "(worker produced no text)"
        self._worker_msgs.append({"role": "assistant", "content": [{"type": "text", "text": text}]})
        return text

    def _emit(self, turn: DriveTurn) -> None:
        if self.on_turn is None:
            return
        try:
            self.on_turn(turn)
        except Exception:
            log.debug("on_turn callback failed", exc_info=True)

    def _cost(self, resp: dict[str, Any]) -> None:
        if self._record_cost is None:
            return
        try:
            self._record_cost(resp)
        except Exception:
            log.debug("cost recording failed", exc_info=True)


class _SubAgentWorker:
    """Adapts a real Ryu instance into a tool-capable Worker for auto-drive.

    Each ``run_worker_turn`` runs a bounded subagent loop (via the leader's
    AgentOrchestrator) so the Worker can read/write files, run commands, etc.
    Conversation state persists across turns within one auto-drive run.
    """

    def __init__(self, ryu: Any, max_iterations: int = 30, worker_system: str | None = None) -> None:
        self._ryu = ryu
        self._orch = ryu.orchestrator
        self._max_iterations = max_iterations
        self._worker_system = worker_system or WORKER_SYSTEM
        self._agent_id: str | None = None

    def run_worker_turn(self, directive: str) -> str:
        if self._agent_id is None:
            created = self._orch.handle_tool(
                "agent_create",
                {"name": "autovv-worker", "system_prompt": self._worker_system},
                caller_id=None,
            )
            # handle_tool returns "Created agent aN ...": parse the id.
            m = re.search(r"\bagent\s+(a\d+)\b", created)
            if not m:
                return f"(failed to create worker agent: {created})"
            self._agent_id = m.group(1)
        return self._orch.handle_tool(
            "agent_send", {"agent_id": self._agent_id, "message": directive}, caller_id=None
        )


def run_auto_drive(
    ryu: Any,
    goal: str,
    *,
    max_rounds: int = 1000,
    use_tools: bool = True,
    on_turn: Callable[[DriveTurn], None] | None = None,
    on_report: Callable[[str], None] | None = None,
    transcript_path: Path | None = None,
) -> DriveResult:
    """Convenience entry point wiring auto-drive to a live Ryu instance.

    Args:
        ryu: a constructed :class:`ryu_ai.core.Ryu` instance.
        goal: the goal (first user prompt).
        max_rounds: cap on Driver↔Worker round-trips.
        use_tools: if True the Worker runs as a tool-capable subagent; if False
            both sides are plain conversational completions.
        on_turn: per-turn UI callback.
        transcript_path: if given, the full transcript is written here.
    """
    # Prefer operator-editable prompt templates from config; fall back to the
    # built-in defaults when a project ships no override.
    cfg = getattr(ryu, "config", None)
    driver_system = (getattr(cfg, "driver_prompt_template", "") or "").strip() or None
    worker_system = (getattr(cfg, "worker_prompt_template", "") or "").strip() or None

    worker = _SubAgentWorker(ryu, worker_system=worker_system) if use_tools else None
    driver = AutoDriver(
        ryu.api,
        worker_agent=worker,
        max_rounds=max_rounds,
        driver_system=driver_system,
        worker_system=worker_system,
        on_turn=on_turn,
        on_report=on_report,
        record_cost=getattr(ryu, "_record_cost", None),
    )
    result = driver.run(goal)
    if transcript_path is not None:
        try:
            transcript_path.parent.mkdir(parents=True, exist_ok=True)
            transcript_path.write_text(result.render(), encoding="utf-8")
        except Exception:
            log.debug("failed to write auto-drive transcript", exc_info=True)
    return result
