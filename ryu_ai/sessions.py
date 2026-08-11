"""Interactive top-level sessions: multiple human-driven primaries.

Design
------
Ryu historically had a *single* human-driven conversation: one ``messages``
list, one ``ContextManager``, one ``system_mode``.  Subagents (see
``agents.py``) have their own message lists but are non-interactive — you
dispatch them and read a read-only transcript.

A ``Session`` generalises the single primary into one of N interactive
top-level conversations that the human can switch between in the TUI's agents
pane.  Each session owns:

  * its own ``messages`` list (conversation + tool history sent to the API)
  * its own :class:`ContextManager` (independent eviction / effort / token state)
  * its own ``system_mode`` and ``_undo_history``
  * an opaque ``scrollback`` snapshot the front-end (TUI) uses to re-render the
    visible conversation widgets when you switch back to the session

The :class:`SessionManager` holds the sessions and tracks which one is
*active*.  ``Ryu`` delegates ``messages`` / ``context_mgr`` / ``system_mode`` /
``_undo_history`` to the active session via properties, so the entire
conversation loop in ``core.py`` keeps working untouched — it just operates on
whichever session is active.

Session 0 is always the original primary ("main") and cannot be closed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Session:
    """One interactive top-level conversation."""

    id: str
    name: str
    context_mgr: Any                      # ContextManager (own eviction/token state)
    messages: list[dict[str, Any]] = field(default_factory=list)
    system_mode: str = "code"
    undo_history: dict[str, list[str]] = field(default_factory=dict)
    # Opaque front-end scrollback snapshot. The TUI stores a list of render
    # records here when switching away, and replays them when switching back.
    # Core never inspects this — it only persists/relocates it.
    scrollback: list[Any] = field(default_factory=list)
    # Memo for the token estimate: (signature, tokens). The estimate walks the
    # whole conversation (json.dumps of every message), which the UI polls on a
    # timer — without this a long session pays that cost on every tick.
    _token_memo: tuple[Any, int] | None = field(default=None, repr=False, compare=False)

    def _token_signature(self) -> tuple:
        """Cheap proxy for 'has the conversation changed'.

        Message count plus the size of the last message. Tool results are
        appended (and the final block mutated as output streams in), so this
        catches every real change without serialising the whole history.
        """
        msgs = self.messages
        if not msgs:
            return (0, 0)
        last = msgs[-1]
        # Messages are dicts by contract, but stay defensive: a non-dict tail
        # simply yields a distinct signature rather than raising in a UI poll.
        content = last.get("content", "") if isinstance(last, dict) else last
        return (len(msgs), len(str(content)))

    def summary(self, count_tokens) -> dict[str, Any]:
        """Lightweight view for UI panels."""
        sig = self._token_signature()
        if self._token_memo is not None and self._token_memo[0] == sig:
            tokens = self._token_memo[1]
        else:
            try:
                tokens = count_tokens(self.messages)
            except Exception:
                tokens = 0
            self._token_memo = (sig, tokens)
        return {
            "id": self.id,
            "name": self.name,
            "messages": len(self.messages),
            "tokens": tokens,
            "system_mode": self.system_mode,
        }


class SessionManager:
    """Owns the set of interactive top-level sessions and the active one.

    The first session (id ``"0"``, name ``"main"``) wraps the objects the
    :class:`Ryu` instance was constructed with so existing behaviour is
    byte-for-byte preserved when only one session exists.
    """

    MAIN_ID = "0"

    def __init__(self, context_mgr: Any, name: str = "main") -> None:
        self._sessions: dict[str, Session] = {}
        self._order: list[str] = []
        self._active_id: str = self.MAIN_ID
        self._next_id: int = 1
        main = Session(id=self.MAIN_ID, name=name, context_mgr=context_mgr)
        self._sessions[self.MAIN_ID] = main
        self._order.append(self.MAIN_ID)

    # ── active session ─────────────────────────────────────────────────
    @property
    def active(self) -> Session:
        return self._sessions[self._active_id]

    @property
    def active_id(self) -> str:
        return self._active_id

    def is_main(self, session_id: str | None = None) -> bool:
        return (session_id or self._active_id) == self.MAIN_ID

    def get(self, session_id: str) -> Session | None:
        return self._sessions.get(session_id)

    def exists(self, session_id: str) -> bool:
        return session_id in self._sessions

    def switch(self, session_id: str) -> bool:
        """Make ``session_id`` active. Returns False if it does not exist."""
        if session_id not in self._sessions:
            return False
        self._active_id = session_id
        return True

    # ── lifecycle ──────────────────────────────────────────────────────
    def create(self, context_mgr: Any, name: str | None = None) -> Session:
        """Register a new session with a fresh ContextManager."""
        sid = str(self._next_id)
        self._next_id += 1
        sess = Session(
            id=sid,
            name=name or f"session-{sid}",
            context_mgr=context_mgr,
        )
        self._sessions[sid] = sess
        self._order.append(sid)
        return sess

    def close(self, session_id: str) -> tuple[bool, str]:
        """Remove a session. The main session can never be closed.

        Returns (ok, message). If the active session is closed, the active
        pointer falls back to the previous session in order (or main).
        """
        if session_id == self.MAIN_ID:
            return False, "Cannot close the main session."
        if session_id not in self._sessions:
            return False, f"No such session '{session_id}'."
        idx = self._order.index(session_id)
        del self._sessions[session_id]
        self._order.remove(session_id)
        if self._active_id == session_id:
            # Fall back to the prior session in display order, else main.
            fallback = self._order[idx - 1] if idx > 0 else self.MAIN_ID
            self._active_id = fallback if fallback in self._sessions else self.MAIN_ID
        return True, f"Closed session '{session_id}'."

    def rename(self, session_id: str, name: str) -> bool:
        sess = self._sessions.get(session_id)
        if not sess:
            return False
        sess.name = name
        return True

    # ── views ──────────────────────────────────────────────────────────
    def ordered(self) -> list[Session]:
        return [self._sessions[sid] for sid in self._order]

    def snapshot(self, count_tokens) -> list[dict[str, Any]]:
        """Ordered lightweight view of every session for UI panels."""
        out = []
        for sid in self._order:
            s = self._sessions[sid].summary(count_tokens)
            s["active"] = sid == self._active_id
            s["main"] = sid == self.MAIN_ID
            out.append(s)
        return out

    def __len__(self) -> int:
        return len(self._sessions)
