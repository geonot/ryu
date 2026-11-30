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
  * its own ``project_root`` — the directory tool execution, the sandbox write
    roots, project metadata and ``{{ cwd }}`` resolve against.  ``None`` means
    "this process's cwd", which is the single-project behaviour every previous
    version had.
  * an opaque ``scrollback`` snapshot the front-end (TUI) uses to re-render the
    visible conversation widgets when you switch back to the session

``project_root`` is the per-session root: the directory tool execution,
    the sandbox write roots, project metadata and ``{{ cwd }}`` resolve against.
    ``None`` means "this process's cwd", which is the single-project behaviour
    every previous version had.
  * an opaque ``scrollback`` snapshot the front-end (TUI) uses to re-render the
    visible conversation widgets when you switch back to the session

``data_root`` (``.ryu/``: memory, conversations, trace, audit) is **not** held
here. A project is a bundle of objects (see ``workspace.py``), so ``.ryu``
follows ``project_root`` and omitting it would let two projects share one memory
file and one audit log. The one exception is memory, which is two-tier: the
project store under ``<project>/.ryu`` plus a global store under ``~/.ryu``, so a
cross-cutting fact still reaches every project.

The :class:`SessionManager` holds the sessions and tracks which one is
*active*.  ``Ryu`` delegates ``messages`` / ``context_mgr`` / ``system_mode`` /
``_undo_history`` to the active session via properties, so the entire
conversation loop in ``core.py`` keeps working untouched — it just operates on
whichever session is active.

Session 0 is always the original primary ("main") and cannot be closed.
"""

from __future__ import annotations

import contextvars
import threading
from dataclasses import dataclass, field
from typing import Any


def _content_chars(content: Any) -> int:
    if isinstance(content, str):
        return len(content)
    if isinstance(content, list):
        return sum(_content_chars(b.get("text") or b.get("content") or "") if isinstance(b, dict) else 0 for b in content)
    return 0


def _char_estimate(messages: list) -> int:
    """Provisional count for a session nobody has tokenised yet: ~4 chars/token.

    Sums text lengths instead of ``str()``-ing each message: this runs on the
    UI thread, and serialising nested tool blocks cost ~20ms per refresh.
    """
    return sum(_content_chars(m.get("content")) if isinstance(m, dict) else 0 for m in messages) // 4


@dataclass
class Session:
    """One interactive top-level conversation."""

    id: str
    name: str
    context_mgr: Any
    messages: list[dict[str, Any]] = field(default_factory=list)
    system_mode: str = "code"
    undo_history: dict[str, list[str]] = field(default_factory=dict)
    scrollback: list[Any] = field(default_factory=list)
    #: Directory this session works in. ``None`` inherits the process root, so
    #: an unconfigured session behaves exactly as before this field existed.
    project_root: str | None = None
    #: ``(signature, tokens)`` of the last *accurate* count. A display read may
    #: return it for an older signature while a recount runs off-thread.
    _token_memo: tuple[Any, int] | None = field(default=None, repr=False, compare=False)
    #: Background recount in flight, or ``None``.
    _token_thread: Any = field(default=None, repr=False, compare=False)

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
        content = last.get("content", "") if isinstance(last, dict) else last
        return (len(msgs), len(str(content)))

    def display_tokens(self, count_tokens) -> int:
        """Token count for a UI surface, never tokenising on the caller's thread.

        Stale-while-revalidate over ``_token_memo``: a miss returns the last
        accurate count (or a char estimate if there is none) and starts one
        background recount. That keeps a long turn from flickering between the
        heuristic and the real figure: once counted, a session only ever shows
        accurate numbers, at most one recount behind.
        """
        sig = self._token_signature()
        memo = self._token_memo
        if memo is not None and memo[0] == sig:
            return memo[1]
        if memo is None:
            # Provisional: filed under no signature, so it is shown but never
            # mistaken for an accurate count of any history.
            memo = self._token_memo = (None, _char_estimate(self.messages))
        thread = self._token_thread
        if thread is None or not thread.is_alive():
            snapshot = list(self.messages)

            def run() -> None:
                try:
                    tokens = int(count_tokens(snapshot))
                except Exception:
                    return
                # The conversation moved on while we counted: this figure
                # describes an older history, so it must not be filed under
                # the new signature (or any signature but the one counted).
                if self._token_signature() == sig:
                    self._token_memo = (sig, tokens)

            ctx = contextvars.copy_context()
            thread = threading.Thread(target=ctx.run, args=(run,), daemon=True, name=f"ryu-tokens-{self.id}")
            self._token_thread = thread
            thread.start()
        return memo[1]

    def summary(self, count_tokens, *, background: bool = False) -> dict[str, Any]:
        """Lightweight view for UI panels.

        ``background=True`` is the display path (see :meth:`display_tokens`);
        the default counts synchronously so a headless caller gets an exact
        figure.
        """
        sig = self._token_signature()
        if background:
            tokens = self.display_tokens(count_tokens)
        elif self._token_memo is not None and self._token_memo[0] == sig:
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
            "project_root": self.project_root or "",
        }


class SessionManager:
    """Owns the set of interactive top-level sessions and the active one.

    The first session (id ``"0"``, name ``"main"``) wraps the objects the
    :class:`Ryu` instance was constructed with so existing behaviour is
    byte-for-byte preserved when only one session exists.
    """

    MAIN_ID = "0"

    def __init__(self, context_mgr: Any, name: str = "main", project_root: str | None = None) -> None:
        self._sessions: dict[str, Session] = {}
        self._order: list[str] = []
        self._active_id: str = self.MAIN_ID
        self._next_id: int = 1
        #: Root used for sessions that have no explicit one. Recorded at
        #: construction because ``Path.cwd()`` is ambient state: a test that
        #: changes directory (or a caller that does) must not silently move
        #: every session's project.
        self.default_root: str | None = project_root
        #: Called after the active session changes, for either reason it can:
        #: an explicit ``switch`` or a ``close`` that falls back.  Set by
        #: :class:`ryu_ai.core.Ryu` to re-point the caches that are keyed on the
        #: project (system prompt, sandbox, sticky cwd, task manager).  It lives
        #: here rather than in ``Ryu.switch_session`` because every caller
        #: mutates the active pointer through this class — a wrapper in ``Ryu``
        #: would be missable, and a missed call means tools running in the
        #: previous project while the UI shows the new one.
        self.on_switch: Any = None
        main = Session(
            id=self.MAIN_ID, name=name, context_mgr=context_mgr, project_root=project_root
        )
        self._sessions[self.MAIN_ID] = main
        self._order.append(self.MAIN_ID)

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
        if session_id == self._active_id:
            return True
        self._active_id = session_id
        self._notify_switch()
        return True

    def _notify_switch(self) -> None:
        """Tell the owner the active session changed.

        Deliberately swallows exceptions: a failing cache reset must not leave
        the session pointer half-switched, which would be worse than a stale
        cache.  The owner logs its own failures.
        """
        if callable(self.on_switch):
            try:
                self.on_switch(self.active)
            except Exception:
                pass

    def create(
        self, context_mgr: Any, name: str | None = None, project_root: str | None = None
    ) -> Session:
        """Register a new session with a fresh ContextManager."""
        sid = str(self._next_id)
        self._next_id += 1
        sess = Session(
            id=sid,
            name=name or f"session-{sid}",
            context_mgr=context_mgr,
            project_root=project_root if project_root is not None else self.default_root,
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
            fallback = self._order[idx - 1] if idx > 0 else self.MAIN_ID
            self._active_id = fallback if fallback in self._sessions else self.MAIN_ID
            self._notify_switch()
        return True, f"Closed session '{session_id}'."

    def rename(self, session_id: str, name: str) -> bool:
        sess = self._sessions.get(session_id)
        if not sess:
            return False
        sess.name = name
        return True

    def ordered(self) -> list[Session]:
        return [self._sessions[sid] for sid in self._order]

    def snapshot(self, count_tokens, *, background: bool = False) -> list[dict[str, Any]]:
        """Ordered lightweight view of every session for UI panels."""
        out = []
        for sid in self._order:
            s = self._sessions[sid].summary(count_tokens, background=background)
            s["active"] = sid == self._active_id
            s["main"] = sid == self.MAIN_ID
            out.append(s)
        return out

    def __len__(self) -> int:
        return len(self._sessions)
