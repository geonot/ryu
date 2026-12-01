"""Per-project state bundles, plus the one store that is deliberately global.

A project is not a directory any more — it is a *set of objects*: its own
config (so model, backend and every other setting are per project), its own
``.ryu`` (memory, conversations, trace, audit, permissions), its own metadata
and tasks, and its own backend client built from that config.

Why bundles rather than pointer swaps
------------------------------------
v408 gave each session a ``project_root`` and left ``data_root`` process-global.
That was wrong for what we actually want: two projects sharing one memory file
and one conversation list means a project's notes leak into every other project,
and a "switch model" in one terminal silently retargets another. Per-project
``data_root`` also means the audit log and permission grants are per project,
which is the safer default for a tool that executes commands.

The bundle is the unit. ``WorkspaceRegistry`` caches one per resolved root, so
switching back to a project reuses the same store objects — a fresh bundle would
mean re-reading memory.json and losing in-memory caches on every switch.

The global tier
---------------
Not every memory belongs to a project: "this machine's docker is slow",
"the user prefers tabs" and other cross-cutting facts are useless if scoped to
one checkout.  So memory is two-tier: a project store under
``<project>/.ryu/memory.json`` and a global store under ``~/.ryu/memory.json``.
Everything else (conversations, trace, audit, settings) is per project only.

Nothing here is eager: bundles are built on first use and cached, so opening a
second project costs one config parse rather than a full process start.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .backends import create_backend
from .config import MODEL_ALIASES, Config
from .conversations import ConversationStore
from .memory import MemoryStore
from .metadata import MetadataStore
from .trace import SessionTracer

__all__ = [
    "ProjectContext",
    "WorkspaceRegistry",
    "global_root",
    "config_path_for",
    "data_root_for",
    "persist_project_settings",
]


def global_root() -> Path:
    """User-scope ryu directory: ``~/.ryu``.

    Holds the global memory store and the registry files. Deliberately NOT
    honouring a relocated config home beyond ``HOME``, so that
    ``monkeypatch.setenv("HOME", ...)`` remains the single lever tests use.
    """
    return Path.home() / ".ryu"


def data_root_for(root: str | Path) -> Path:
    """The ``.ryu`` directory belonging to project *root*."""
    return Path(root).expanduser().resolve() / ".ryu"


def config_path_for(root: str | Path) -> Path:
    """The project config file, layered over ``~/.ryu/config.yml`` by Config.load."""
    return data_root_for(root) / "config.yml"


def _resolve_model_alias(cfg: Config, api: Any) -> None:
    """Map an alias (``sonnet``) to the backend's concrete model id.

    Factored out of ``Ryu.__init__`` so a project bundle built later resolves
    exactly as the boot project did — two projects on the same backend must not
    disagree about what ``sonnet`` means.
    """
    aliases = MODEL_ALIASES.get(api.backend_name, {})
    if cfg.model in aliases:
        cfg.model = aliases[cfg.model]
        return
    if cfg.model or not aliases:
        return
    default_alias = (
        "sonnet"
        if api.backend_name in ("bedrock", "aws")
        else "elephant"
        if api.backend_name == "openrouter"
        else "sonnet"
    )
    cfg.model = aliases.get(default_alias) or next(iter(aliases.values()))


@dataclass
class ProjectContext:
    """Every object that belongs to one project rather than to the process."""

    root: Path
    config: Config
    api: Any
    memory: MemoryStore
    conversations: ConversationStore
    tracer: SessionTracer
    metadata: MetadataStore
    memory_hub: Any = None

    @property
    def data_root(self) -> Path:
        return Path(self.config.data_root)


class WorkspaceRegistry:
    """Lazily build and cache one :class:`ProjectContext` per project root.

    ``mutator`` is applied to each freshly loaded config, which is how the TUI
    pushes its own defaults (chosen model, disabled tools) into *every* project
    rather than just the boot one.
    """

    def __init__(
        self,
        *,
        mutator: Callable[[Config], None] | None = None,
        allow_user_input: bool = True,
    ) -> None:
        self._mutator = mutator
        self._allow_user_input = allow_user_input
        self._contexts: dict[str, ProjectContext] = {}

    def _key(self, root: str | Path) -> str:
        return str(Path(root).expanduser().resolve())

    def get(self, root: str | Path) -> ProjectContext | None:
        return self._contexts.get(self._key(root))

    def open(self, root: str | Path, *, config_path: Path | None = None) -> ProjectContext:
        """Return the bundle for *root*, building it on first use."""
        key = self._key(root)
        existing = self._contexts.get(key)
        if existing is not None:
            return existing

        resolved = Path(key)
        cfg = Config.load(config_path or config_path_for(resolved))
        # The shipped default package has to be resolved before the mutator: a
        # front-end default (the TUI's ``opus``) is applied to an *untouched*
        # model, and without this a project opened after boot got ``opus``
        # stamped on a venice backend -- ``venice:opus`` on the wire. Boot did
        # it inside ``Ryu.__init__``; later opens did not.
        cfg.apply_default_package()
        if self._mutator is not None:
            self._mutator(cfg)
        # ``.ryu`` is the project's unless the project config said otherwise.
        # Config.load defaults data_root to Path.cwd()/".ryu", which is the boot
        # project — every other project must not inherit it.
        if "data_root" not in cfg.explicit:
            cfg.data_root = data_root_for(resolved)
        if not self._allow_user_input:
            cfg.tools = [t for t in cfg.tools if t.get("name") != "get_user_input"]
            cfg.all_tools = [t for t in cfg.all_tools if t.get("name") != "get_user_input"]

        api = create_backend(cfg)
        _resolve_model_alias(cfg, api)
        cfg.ensure_dirs()

        ctx = ProjectContext(
            root=resolved,
            config=cfg,
            api=api,
            memory=MemoryStore(cfg.data_root),
            conversations=ConversationStore(Path(cfg.data_root) / "conversations"),
            tracer=SessionTracer(Path(cfg.data_root) / "trace"),
            metadata=MetadataStore(resolved),
        )
        self._contexts[key] = ctx
        return ctx

    def close(self, root: str | Path) -> ProjectContext | None:
        """Forget *root*'s bundle so a later open reloads its config."""
        return self._contexts.pop(self._key(root), None)

    def roots(self) -> list[Path]:
        return [Path(k) for k in self._contexts]


#: Settings a session may write into its project config.
#:
#: An allowlist, deliberately, not "everything except secrets". A field-name
#: filter cannot tell ``max_context_token_count`` (safe, useful to override)
#: from ``claude_code_oauth_token`` (a credential), and getting that wrong
#: writes a key into a git repository. Only settings whose per-project value
#: is genuinely interesting are here; anything else stays where the user put
#: it in ~/.ryu/config.yml.
_PROJECT_SETTINGS = (
    "backend",
    "model",
    "auth",
    "reasoning_effort",
    "thinking_budget_tokens",
    "max_tokens",
    "max_context_token_count",
    "max_response_token_count",
    "max_compaction_token_count",
    "read_dedup",
    "prompt_cache",
    "tool_set",
    "permission_mode",
    "sandbox_mode",
    "sandbox_network",
)


def _format_scalar(value: Any) -> str:
    """Render *value* as a single-line YAML scalar (quoted when YAML requires)."""
    import yaml

    text = yaml.safe_dump(value, default_flow_style=True).strip()
    if text.endswith("..."):
        text = text[:-3].strip()
    return text


def persist_project_settings(root: str | Path, changes: dict[str, Any]) -> tuple[bool, str]:
    """Write *changes* into the project's ``.ryu/config.yml``.

    Only keys in :data:`_PROJECT_SETTINGS` are written, and only the keys the
    caller actually changed — never the whole config. Writing everything would
    freeze ``~/.ryu/config.yml`` values into the project (so a later global
    change would silently stop applying) and would copy API keys into a
    directory that is usually a git repository.

    The rewrite is **line-surgical**, not a parse-and-dump. A project config is
    a hand-maintained file that carries explanatory comments, and an earlier
    version of this function round-tripped it through ``yaml.safe_dump`` — which
    silently deleted those comments and reordered every key. That actually
    happened to ryu's own tracked ``.ryu/config.yml``. So: untouched lines are
    preserved byte for byte, and only the changed keys' values are replaced.

    After building the candidate text it is re-parsed and verified — the
    requested values must read back, and every other key must be unchanged.
    Anything unexpected aborts the write rather than committing a mangled file.

    Returns ``(ok, message)``.
    """
    writable = {k: v for k, v in changes.items() if k in _PROJECT_SETTINGS}
    if not writable:
        return False, "nothing to persist"
    for key, value in writable.items():
        if isinstance(value, (dict, list, tuple, set)):
            return False, f"'{key}' is structured; edit the project config by hand"
    path = config_path_for(root)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        original_text = path.read_text() if path.exists() else ""
        lines = original_text.splitlines()
        out: list[str] = []
        replaced: set[str] = set()
        for line in lines:
            head = line.partition(":")[0]
            is_top_level_key = line and not line[0].isspace() and not line.lstrip().startswith("#")
            if is_top_level_key and ":" in line and head.strip() in writable:
                key = head.strip()
                out.append(f"{key}: {_format_scalar(writable[key])}")
                replaced.add(key)
            else:
                out.append(line)
        for key in writable:
            if key not in replaced:
                out.append(f"{key}: {_format_scalar(writable[key])}")
        candidate = "\n".join(out).rstrip("\n") + "\n"

        # Verify before writing: the values must read back, and nothing else may
        # have moved. A failed check means the edit was not the one intended.
        import yaml

        before = yaml.safe_load(original_text) if original_text.strip() else {}
        after = yaml.safe_load(candidate)
        if not isinstance(after, dict):
            return False, "refusing to write: result would not be a YAML mapping"
        for key, value in writable.items():
            if after.get(key) != value:
                return False, f"refusing to write: {key} did not read back as expected"
        if isinstance(before, dict):
            for key, value in before.items():
                if key not in writable and after.get(key) != value:
                    return False, f"refusing to write: unrelated key '{key}' changed"

        from .locking import atomic_write_text

        atomic_write_text(path, candidate)
    except Exception as exc:  # noqa: BLE001 - persistence is best-effort
        return False, f"could not write {path}: {exc}"
    return True, str(path)
