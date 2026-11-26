"""Configuration, constants, and model alias tables."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class Package:
    """A named bundle of backend/model/routing settings.

    Defined under the ``packages:`` key in config YAML::

        packages:
          prime:
            backend: bedrock
            model: opus
            provider: anthropic
            geo: us
            region: us-east-2
          fast:
            backend: bedrock
            model: haiku
            geo: global

    Only fields explicitly present in the YAML are applied when the package
    is activated; omitted fields are left at their current values.
    """

    name: str
    backend: str | None = None
    model: str | None = None
    auth: str | None = None
    region: str | None = None
    max_tokens: int | None = None
    tool_set: str | None = None

    @classmethod
    def from_dict(cls, name: str, data: dict[str, Any]) -> Package:
        return cls(
            name=name,
            backend=data.get("backend"),
            model=data.get("model"),
            auth=data.get("auth"),
            region=data.get("region"),
            max_tokens=int(data["max_tokens"]) if "max_tokens" in data else None,
            tool_set=data.get("tool_set"),
        )

    def summary(self) -> str:
        """Return a compact one-line description of the package settings."""
        parts: list[str] = []
        if self.backend:
            parts.append(f"backend={self.backend}")
        if self.model:
            parts.append(f"model={self.model}")
        if self.auth:
            parts.append(f"auth={self.auth}")
        if self.region:
            parts.append(f"region={self.region}")
        if self.max_tokens:
            parts.append(f"max_tokens={self.max_tokens}")
        if self.tool_set:
            parts.append(f"tool_set={self.tool_set}")
        return ", ".join(parts) if parts else "(empty)"


log = logging.getLogger("ryu")

PROJECT_TYPE_PRESETS: dict[str, dict[str, str]] = {
    "rust": {
        "build_command": "cargo build",
        "test_command": "cargo test",
        "run_command": "cargo run",
        "lint_command": "cargo clippy",
        "lint_fix_command": "cargo clippy --fix --allow-dirty",
    },
    "python": {
        "build_command": "",
        "test_command": "pytest",
        "run_command": "python -m {module}",
        "lint_command": "ruff check .",
        "lint_fix_command": "ruff check . --fix",
    },
    "node": {
        "build_command": "npm run build",
        "test_command": "npm test",
        "run_command": "npm start",
        "lint_command": "npx eslint .",
        "lint_fix_command": "npx eslint . --fix",
    },
    "web-fullstack": {
        "build_command": "npm run build",
        "test_command": "npm test",
        "run_command": "npm run dev",
        "lint_command": "npx eslint .",
        "lint_fix_command": "npx eslint . --fix",
    },
    "go": {
        "build_command": "go build ./...",
        "test_command": "go test ./...",
        "run_command": "go run .",
        "lint_command": "go vet ./...",
        "lint_fix_command": "gofmt -w .",
    },
    "java": {
        "build_command": "mvn package -q",
        "test_command": "mvn test",
        "run_command": "java -jar target/*.jar",
        "lint_command": "mvn -q checkstyle:check",
        "lint_fix_command": "",
    },
    "cpp": {
        "build_command": "cmake --build build",
        "test_command": "ctest --test-dir build",
        "run_command": "./build/app",
        "lint_command": "clang-tidy",
        "lint_fix_command": "clang-tidy --fix",
    },
}

DANGEROUS_COMMAND_PATTERNS: list[str] = [
    r"\brm\b.*\s-[^\s]*r[^\s]*f",
    r"\brm\b.*\s-[^\s]*f[^\s]*r",
    r"\brm\b(?=.*--recursive)(?=.*(--force|\s-[^\s-]*f))",
    r"\brm\b(?=.*--force)(?=.*(--recursive|\s-[^\s-]*r))",
    r"\bfind\b.*\s-delete\b",
    r"\bmkfs\b",
    r"\bwipefs\b",
    r"\bshred\b\s",
    r"\bdd\s+(if|of)=",
    r":(){ :|:& };:",
    r">\s*/dev/(sd[a-z]|nvme\d)",
    r"\bgit\s+clean\b.*\s-[^\s]*[dx]",
    r"\bgit\s+reset\s+--hard\b",
    r"\bgit\s+push\b.*(--force\b|\s-f\b)",
    r"\bchmod\s+(-R|--recursive)\s+777\s+/\s*$",
    r"\bchown\s+(-R|--recursive)\s+.*\s+/\s*$",
    r"\btruncate\b.*\s-s\s*0",
]

_OPENROUTER_FALLBACK_ALIASES: dict[str, str] = {
    "fable": "anthropic/claude-fable-5",
    "opus": "anthropic/claude-opus-5",
    "sonnet": "anthropic/claude-sonnet-5",
    "haiku": "anthropic/claude-haiku-4.5",
    "opus-fast": "anthropic/claude-opus-5-fast",
    "kimi": "moonshotai/kimi-k2-thinking",
    "k2": "moonshotai/kimi-k2-thinking",
    "glm": "z-ai/glm-4.6",
    "gpt4o": "openai/gpt-4o",
    "deepseek": "deepseek/deepseek-v3.2",
    "deepseek-flash": "deepseek/deepseek-v4-flash-0731",
    "r1": "deepseek/deepseek-r1",
    "qwen": "qwen/qwen3-coder-plus",
    "minimax": "minimax/minimax-m2",
    "grok": "x-ai/grok-4.5",
    "nemotron": "nvidia/nemotron-3-super-120b-a12b:free",
    "gptoss": "openai/gpt-oss-20b:free",
    "elephant": "openrouter/elephant-alpha",
}

_MODEL_BEDROCK_ALIASES: dict[str, str] = {
    "opus": "claude-opus-4-6-v1",
    "sonnet": "claude-sonnet-4-6",
    "haiku": "claude-3-5-haiku-20241022-v1",
}

_GOOGLE_ALIASES: dict[str, str] = {
    "flash": "gemini-2.0-flash",
    "flash-lite": "gemini-2.0-flash-lite",
    "pro": "gemini-2.5-pro-preview-05-06",
}

_ANTHROPIC_AWS_ALIASES: dict[str, str] = {
    "fable": "claude-fable-5",
    "opus": "claude-opus-4-8",
    "sonnet": "claude-sonnet-4-8",
    "haiku": "claude-3-5-haiku-20241022",
}

_CLAUDE_CODE_ALIASES: dict[str, str] = {
    "fable": "claude-fable-5",
    "opus": "claude-opus-5",
    "sonnet": "claude-sonnet-5",
    "haiku": "claude-haiku-4-5",
    "opus-4-8": "claude-opus-4-8",
    "sonnet-4-6": "claude-sonnet-4-6",
}

_COMPAT_ALIASES: dict[str, str] = {
    "kimi": "kimi-k2-thinking",
    "k2": "kimi-k2-thinking",
    "glm": "glm-4.6",
    "deepseek": "deepseek-chat",
    "reasoner": "deepseek-reasoner",
}

ANTHROPIC_AWS_PRICING: dict[str, dict[str, float]] = {
    "claude-fable-5": {"input": 10.0, "output": 50.0, "cache_read": 1.0, "cache_write": 12.5},
    "claude-opus-5": {"input": 5.0, "output": 25.0, "cache_read": 0.5, "cache_write": 6.25},
    "claude-sonnet-5": {"input": 2.0, "output": 10.0, "cache_read": 0.2, "cache_write": 2.5},
    "claude-opus-4-8": {"input": 15.0, "output": 75.0, "cache_read": 1.5, "cache_write": 18.75},
    "claude-opus-4-6": {"input": 15.0, "output": 75.0, "cache_read": 1.5, "cache_write": 18.75},
    "claude-sonnet-4-6": {"input": 3.0, "output": 15.0, "cache_read": 0.3, "cache_write": 3.75},
    "claude-3-5-haiku-20241022": {"input": 0.8, "output": 4.0, "cache_read": 0.08, "cache_write": 1.0},
}

MODEL_ALIASES: dict[str, dict[str, str]] = {
    "openrouter": dict(_OPENROUTER_FALLBACK_ALIASES),
    "google": dict(_GOOGLE_ALIASES),
    "anthropic-aws": dict(_ANTHROPIC_AWS_ALIASES),
    "claude-code": dict(_CLAUDE_CODE_ALIASES),
    "compat": dict(_COMPAT_ALIASES),
}

THINK_LEVELS: list[str] = ["off", "low", "medium", "high", "max"]

THINK_BUDGETS: dict[str, int] = {
    "off": 0,
    "low": 2_000,
    "medium": 8_000,
    "high": 24_000,
    "max": 64_000,
}

DEFAULT_PACKAGES: dict[str, dict[str, Any]] = {
    # Anthropic, metered per token.
    "opus": {"backend": "anthropic", "auth": "api_key", "model": "claude-opus-4-8"},
    "sonnet": {"backend": "anthropic", "auth": "api_key", "model": "claude-sonnet-4-6", "tool_set": "base"},
    # Anthropic via a Claude Pro/Max subscription: same wire format, billed
    # against the usage window instead of per token.
    "claude-code": {"backend": "anthropic", "auth": "subscription", "model": "claude-opus-5"},
    "fable": {"backend": "anthropic", "auth": "subscription", "model": "claude-fable-5"},
    "fable-api": {"backend": "anthropic", "auth": "api_key", "model": "claude-fable-5"},
    # OpenAI-dialect endpoints: the backend *is* the endpoint now.
    "venice": {"backend": "venice", "model": "deepseek-v4-1-flash-1017", "tool_set": "coding"},
    "openai": {"backend": "openai", "model": "gpt-4o"},
    "google": {"backend": "google", "model": "gemini-2.5-pro"},
    "free": {"backend": "openrouter", "model": "nvidia/nemotron-3-super-120b-a12b:free", "tool_set": "min"},
    "deepseek-flash": {"backend": "openrouter", "model": "deepseek/deepseek-v4-flash-0731", "tool_set": "kit"},
}

#: Backends a user may select. ``anthropic`` carries both credential modes.
BACKEND_NAMES = ["openai", "google", "openrouter", "venice", "anthropic"]

AUTH_MODES = ["api_key", "subscription"]


@dataclass
class Config:
    backend: str = "venice"
    model: str = ""
    openrouter_api_key: str = ""
    anthropic_api_key: str = ""
    anthropic_workspace_id: str = ""
    claude_code_oauth_token: str = ""
    claude_code_credentials_path: str = ""
    claude_code_write_credentials: bool = True
    google_api_key: str = ""
    openai_api_key: str = ""
    venice_api_key: str = ""
    #: Default vendor for the ``image_generate`` tool: venice | google |
    #: openrouter. Empty means "infer" — model id first, then the session
    #: backend, then whichever image key is present. Naming a vendor that has
    #: no key is an error at call time, never a silent fallback: switching
    #: vendors quietly would bill an account the user did not choose.
    image_provider: str = ""
    #: Default image model for the resolved provider. Empty uses that
    #: provider's default (venice-sd35, gemini-2.5-flash-image). Model ids are
    #: provider-specific and partially unknown to us — Venice alone exposes ~50
    #: — so this is free-form rather than validated against a table that would
    #: go stale.
    image_model: str = ""
    compat_api_keys: dict[str, str] = field(default_factory=dict)
    reasoning_effort: str = ""
    thinking_budget_tokens: int = 0
    agent_dispatch_timeout: float = 60.0
    free_auto_failover: bool = False
    #: Terminal local fallback for the free-model waterfall. When True and
    #: every ranked free model has throttled, the turn is served by a local
    #: OpenAI-compatible server (Ollama by default) rather than failing. A
    #: local server has no rate limit and no cost, so it is the
    #: always-available floor for unattended runs. Off by default because it
    #: requires a running local server to be useful.
    free_fallback_local: bool = False
    #: Model id to request from the local fallback server (empty = the
    #: backend profile's default).
    free_local_model: str = ""
    #: When every ranked free model is cooling down after throttling, wait up
    #: to this many seconds (total, per request) for the soonest one to come
    #: back instead of failing the turn. 0 disables waiting. Rate limits are
    #: temporary; an overnight drive should outlast them, not die on them.
    free_max_wait: float = 300.0
    ensemble: list[str] = field(default_factory=list)
    #: Anthropic credential strategy: "api_key" (metered) or
    #: "subscription" (Claude Pro/Max usage window). Ignored elsewhere.
    auth: str = ""
    #: Point the selected backend at a different OpenAI-compatible endpoint.
    #: ``backend:`` chooses the wire dialect and credential shape; this chooses
    #: the URL. Empty means "use the backend's own endpoint". The escape hatch
    #: for self-hosted gateways that are not in the shipped endpoint table.
    base_url: str = ""
    #: Per-request upstream routing (openrouter only). OpenRouter's ``provider``
    #: object, sent verbatim as ``extra_body={"provider": ...}``::
    #:
    #:     routing:
    #:       order: [anthropic, google]
    #:       allow_fallbacks: false
    #:
    #: Distinct from ``free_auto_failover`` and ``ensemble``, which are
    #: backend-to-backend failover *inside* ryu. This one never leaves the
    #: request: OpenRouter picks the upstream, ryu just states a preference.
    routing: dict[str, Any] = field(default_factory=dict)
    #: Deprecated. Only accepted so an existing
    #: ``backend: compat`` + ``provider: <vendor>`` config keeps working; the
    #: loader folds it into ``backend``.
    provider: str = ""
    #: Fields explicitly present in user/project config. A default_package
    #: must not override an explicit choice.
    explicit: set[str] = field(default_factory=set)
    #: Name of the ``default_package`` actually resolved onto this config (see
    #: :meth:`apply_default_package`). Empty when none applied. Recorded rather
    #: than re-derived because ``Ryu`` reports it and a *second* application
    #: would overwrite a front-end's model choice made after the first.
    default_package_applied: str = ""
    max_tokens: int = 16_000
    max_context_token_count: int = 180_000
    max_response_token_count: int = 16_000
    max_compaction_token_count: int = 8_000
    #: Turns an open ``effort`` may go without touching any of its files before
    #: it is auto-closed and its pins released. 0 disables the sweep. Without
    #: it an effort whose ``end`` the model forgot pinned its files for the rest
    #: of the session, silently defeating eviction.
    effort_idle_turns: int = 3
    #: Answer a repeat read with "unchanged since …" or a diff instead of
    #: re-sending bytes that are still in context. Measured waste: ~60% of read
    #: events, ~20% of all context bytes. Set false to send every read in full —
    #: the kill-criterion lever if stubs ever cost more turns than they save.
    read_dedup: bool = True
    prompt_cache: bool = True
    data_root: Path = field(default_factory=lambda: Path.cwd() / ".ryu")
    system_prompt_template: str = ""
    planner_prompt_template: str = ""
    task_expand_prompt_template: str = ""
    custom_prompt_meta_template: str = ""
    crashover_prompt_template: str = ""
    driver_prompt_template: str = ""
    worker_prompt_template: str = ""
    session_kickoff_template: str = ""
    #: Open a new interactive session with the orient→review→plan briefing.
    #: Interactive only: a headless run (bench, eval, -x) must never be handed
    #: a turn it did not ask for. Off is the kill switch if the briefing ever
    #: costs more turns than it saves.
    session_kickoff: bool = True
    tools: list[dict[str, Any]] = field(default_factory=list)
    tool_set: str = "max"
    tool_sets: dict[str, Any] = field(default_factory=dict)
    tool_set_warnings: list[str] = field(default_factory=list)
    all_tools: list[dict[str, Any]] = field(default_factory=list)
    plugins: list[str] = field(default_factory=list)
    plugin_errors: list[str] = field(default_factory=list)
    plugin_handlers: dict[str, Any] = field(default_factory=dict)
    log_level: str = "WARNING"
    shell_timeout: int = 120
    api_read_timeout: float = 300.0
    api_connect_timeout: float = 30.0
    api_write_timeout: float = 120.0
    dangerous_commands: str = "warn"
    permission_mode: str = "yolo"
    sandbox_mode: str = "off"
    sandbox_write_roots: list[str] = field(default_factory=list)
    sandbox_network: bool = True
    sandbox_docker_image: str = ""
    packages: dict[str, Package] = field(default_factory=dict)
    # Loaded-and-applied on every Ryu() construction unless a user/project
    # config sets ``default_package`` explicitly. `venice` (compat provider,
    # one key, no content filter) with `deepseek-v4-1-flash-1017` is the shipped
    # default; override with `default_package: ""` to disable, or name any
    # other built-in package (fable, opus, kimi, ...).
    default_package: str = "venice"
    project_name: str = ""
    #: Where `/open`, `/goto` and `/start` create a project they do not know.
    #: Empty means ``$RYU_WORKSPACE``, else ``~/projects``. Setting it in
    #: ``~/.ryu/config.yml`` makes every terminal agree on one projects root.
    workspace_dir: str = ""
    project_type: str = ""
    build_command: str = ""
    run_command: str = ""
    test_command: str = ""
    lint_command: str = ""
    lint_fix_command: str = ""

    def get_context_dir(self) -> Path:
        return self.data_root / "context"

    def ensure_dirs(self) -> None:
        self.data_root.mkdir(parents=True, exist_ok=True)
        self.get_context_dir().mkdir(exist_ok=True)

    def load_plugins(self) -> list[str]:
        """Import ``self.plugins`` and append their tools to ``self.tools``.

        Built-in tool names are reserved: a plugin cannot shadow ``bash`` or
        ``save``. Errors are stored on ``self.plugin_errors`` (and returned)
        rather than raised, so a broken third-party module degrades to a
        warning instead of bricking startup.

        Idempotent: re-running drops previously registered plugin tools first,
        so a ``/reload`` cannot accumulate duplicates.
        """
        from .plugins import load_plugins as _load

        previous = set(self.plugin_handlers)
        if previous:
            self.tools = [t for t in self.tools if t.get("name") not in previous]

        builtin_names = {t.get("name") for t in self.tools if t.get("name")}
        result = _load(list(self.plugins or []), reserved_names=builtin_names)

        self.tools.extend(result.definitions)
        if self.all_tools:
            self.all_tools = [t for t in self.all_tools if t.get("name") not in previous]
            self.all_tools.extend(result.definitions)
        self.plugin_handlers = dict(result.handlers)
        self.plugin_errors = list(result.errors)
        for err in result.errors:
            log.warning("plugin load: %s", err)
        return self.plugin_errors

    def is_field_default(self, field_name: str) -> bool:
        """True if *field_name* still holds the dataclass default.

        Lets a front-end apply its own default (e.g. the TUI preferring
        ``opus``) without stomping a value the user deliberately wrote into
        ``~/.ryu/config.yml``. Comparing against the declared default is the
        only honest way to distinguish "unset" from "set to the same value" —
        and the latter should still win, since the user typed it.
        """
        fields = getattr(self, "__dataclass_fields__", {})
        f = fields.get(field_name)
        if f is None:
            return False
        from dataclasses import MISSING

        if f.default is MISSING:
            return False
        return getattr(self, field_name, None) == f.default

    def apply_default_package(self) -> Package | None:
        """Resolve the shipped ``default_package`` onto this config.

        Applied only when the operator did not choose a backend/model: a key in
        ``~/.ryu/config.yml`` or a project config always wins. Returns the
        package applied, or ``None``.

        Idempotent by design. This lives on ``Config`` because it used to be
        inlined in ``Ryu.__init__`` — so it ran for the boot project only. A
        project opened later was loaded by the workspace registry, then had a
        front-end default (the TUI's ``opus``) stamped on top of it, and the
        venice default never got a look in: the wire carried ``venice:opus``.
        Now the registry applies it before the mutator runs, and every later
        caller is a no-op — a second application would undo the very front-end
        choice the ordering exists to respect.
        """
        if self.default_package_applied:
            return None
        if not self.default_package:
            return None
        if self.explicit & {"backend", "model", "default_package"}:
            return None
        pkg = self.packages.get(self.default_package)
        if pkg is None:
            log.warning("default_package '%s' not found in packages config", self.default_package)
            return None
        if pkg.backend:
            self.backend = pkg.backend
        if pkg.model:
            self.model = pkg.model
        if pkg.tool_set and "tool_set" not in self.explicit:
            self.apply_tool_set(pkg.tool_set)
        self.default_package_applied = pkg.name
        return pkg

    def apply_tool_set(self, name: str | None = None) -> list[str]:
        """Filter ``self.tools`` down to the named tool set.

        Called at the end of ``load()`` (after plugins, so plugin tools are
        known and can be protected) and again by ``/toolset <name>`` at
        runtime.  ``self.all_tools`` retains the unfiltered registry, so
        switching sets is reversible without touching disk.

        Returns the warning list (also stored on ``tool_set_warnings``).
        """
        from . import toolsets

        if name is not None:
            self.tool_set = name
        if not self.all_tools:
            self.all_tools = list(self.tools)

        protected = set(self.plugin_handlers or {})
        filtered, warnings = toolsets.resolve(self.tool_set, self.all_tools, self.tool_sets, protected=protected)
        self.tools = filtered
        self.tool_set_warnings = warnings
        for w in warnings:
            log.warning("tool set: %s", w)
        return warnings

    def get_effective_commands(self) -> dict[str, str]:
        """Return build/run/test/lint commands, falling back to project_type preset."""
        preset = PROJECT_TYPE_PRESETS.get(self.project_type, {}) if self.project_type else {}
        return {
            "build": self.build_command or preset.get("build_command", ""),
            "run": self.run_command or preset.get("run_command", ""),
            "test": self.test_command or preset.get("test_command", ""),
            "lint": self.lint_command or preset.get("lint_command", ""),
            "lint_fix": self.lint_fix_command or preset.get("lint_fix_command", ""),
        }

    @classmethod
    def load(cls, project_config_path: Path | None = None) -> Config:
        cfg = cls()

        cfg.packages.update({name: Package.from_dict(name, data) for name, data in DEFAULT_PACKAGES.items()})

        user_config = Path.home() / ".ryu" / "config.yml"
        if not user_config.exists():
            raise FileNotFoundError(
                f"Required config file not found: {user_config}\n"
                "Run `ryu-setup` to create it interactively, or write "
                "~/.ryu/config.yml by hand."
            )

        user_data = yaml.safe_load(user_config.read_text()) or {}
        for k, v in user_data.items():
            if k == "packages" and isinstance(v, dict):
                cfg.packages.update({name: Package.from_dict(name, data or {}) for name, data in v.items()})
            elif hasattr(cfg, k):
                setattr(cfg, k, v)
                cfg.explicit.add(k)

        project_config = project_config_path or (Path.cwd() / ".ryu" / "config.yml")
        project_explicit: set[str] = set()
        if project_config.exists():
            project_data = yaml.safe_load(project_config.read_text()) or {}
            for k, v in project_data.items():
                if k == "packages" and isinstance(v, dict):
                    cfg.packages.update({name: Package.from_dict(name, data or {}) for name, data in v.items()})
                elif hasattr(cfg, k):
                    setattr(cfg, k, v)
                    cfg.explicit.add(k)
                    project_explicit.add(k)

        # Orchestrator projects default to the curated `orchestrator` toolset
        # unless the project config itself explicitly chose another tool_set.
        project_root = project_config.parent.parent if project_config.parent.name == ".ryu" else Path.cwd()
        is_orchestrator_project = (
            (cfg.project_type or "").strip().lower() == "orchestrator"
            or (project_root / ".ryu" / "orchestrator.json").is_file()
        )
        if is_orchestrator_project and "tool_set" not in project_explicit:
            cfg.tool_set = "orchestrator"
            cfg.explicit.add("tool_set")

        package_templates = Path(__file__).parent / "templates"
        system_template = package_templates / "system_prompt.txt"
        if system_template.exists():
            cfg.system_prompt_template = system_template.read_text()
        planner_template = package_templates / "planner_prompt.txt"
        if planner_template.exists():
            cfg.planner_prompt_template = planner_template.read_text()
        for tpl_name, attr_name in [
            ("task_expand_prompt.txt", "task_expand_prompt_template"),
            ("custom_prompt_meta.txt", "custom_prompt_meta_template"),
            ("crashover_prompt.txt", "crashover_prompt_template"),
            ("driver_prompt.txt", "driver_prompt_template"),
            ("worker_prompt.txt", "worker_prompt_template"),
            ("session_kickoff.txt", "session_kickoff_template"),
        ]:
            tpl_path = package_templates / tpl_name
            if tpl_path.exists():
                setattr(cfg, attr_name, tpl_path.read_text())

        package_tools = Path(__file__).parent / "tools.json"
        if package_tools.exists():
            try:
                cfg.tools = json.loads(package_tools.read_text())
            except Exception:
                cfg.tools = []

        cfg.load_plugins()

        cfg.apply_tool_set()

        level = getattr(logging, cfg.log_level.upper(), logging.WARNING)
        logging.basicConfig(
            level=level,
            format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%H:%M:%S",
        )
        log.setLevel(level)

        # Legacy translation: `backend: compat` + `provider: venice` was the
        # only way to name an endpoint before endpoints *were* backends. Fold
        # it into `backend` rather than letting the two drift apart -- that
        # drift is what produced "Unknown compat provider 'anthropic'".
        if (cfg.backend or "").strip().lower() in ("compat", "openai-compat", "oai"):
            legacy = (cfg.provider or "").strip().lower()
            if legacy:
                cfg.backend = {"moonshot": "moonshot", "kimi": "moonshot"}.get(legacy, legacy)
                log.warning(
                    "Config: 'backend: compat' + 'provider: %s' is deprecated; use 'backend: %s'.",
                    cfg.provider,
                    cfg.backend,
                )

        # ``provider``/``geo``/``bedrock_provider`` used to be coerced into each
        # other here, defaulting to the Bedrock vendor prefix "anthropic". That
        # single block is why switching to a compat endpoint without setting a
        # provider failed with "Unknown compat provider 'anthropic'".
        if (cfg.auth or "").strip().lower() not in ("", *AUTH_MODES):
            log.warning("Config: auth '%s' is not valid (%s); ignoring", cfg.auth, ", ".join(AUTH_MODES))
            cfg.auth = ""

        # ``routing`` is validated here, not at request time. A bad routing key
        # does not fail on its own -- the request succeeds, served by whatever
        # upstream the unapplied preference did not exclude -- and the symptom
        # is a surprising vendor on the bill. Fail at load, where it is cheap.
        from .profiles import normalise_routing

        try:
            cfg.routing = normalise_routing(cfg.routing) or {}
        except ValueError as e:
            raise ValueError(f"Invalid `routing:` block in config: {e}") from None

        _numeric_floors = {
            "max_tokens": 16_000,
            "max_context_token_count": 180_000,
            "max_response_token_count": 16_000,
            "max_compaction_token_count": 8_000,
        }
        for field_name, fallback in _numeric_floors.items():
            val = getattr(cfg, field_name, 0)
            if not isinstance(val, (int, float)) or val <= 0:
                log.warning(
                    "Config: %s=%r is invalid — using safe default %d. Set it in ~/.ryu/config.yml to tune.",
                    field_name,
                    val,
                    fallback,
                )
                setattr(cfg, field_name, fallback)

        return cfg
