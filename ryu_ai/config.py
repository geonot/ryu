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
    provider: str | None = None
    geo: str | None = None
    region: str | None = None
    max_tokens: int | None = None
    tool_set: str | None = None

    @classmethod
    def from_dict(cls, name: str, data: dict[str, Any]) -> Package:
        return cls(
            name=name,
            backend=data.get("backend"),
            model=data.get("model"),
            provider=data.get("provider"),
            geo=data.get("geo"),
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
        if self.provider:
            parts.append(f"provider={self.provider}")
        if self.geo:
            parts.append(f"geo={self.geo}")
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

BEDROCK_GEOGRAPHIES: list[str] = ["none", "us", "global"]
BEDROCK_REGIONS: list[str] = ["us-east-1", "us-east-2", "us-west-1", "us-west-2"]
BEDROCK_DEFAULT_GEO = "global"
BEDROCK_DEFAULT_REGION = "us-east-2"
BEDROCK_DEFAULT_PROVIDER = "anthropic"
BEDROCK_DEFAULT_MODEL = "claude-sonnet-4-6"

BEDROCK_PRICING: dict[str, dict[str, float]] = {
    "anthropic.claude-opus-4-6-v1": {"input": 15.0, "output": 75.0, "cache_read": 1.5, "cache_write": 18.75},
    "anthropic.claude-sonnet-4-6": {"input": 3.0, "output": 15.0, "cache_read": 0.3, "cache_write": 3.75},
    "anthropic.claude-3-5-haiku-20241022-v1": {"input": 0.8, "output": 4.0, "cache_read": 0.08, "cache_write": 1.0},
}

MODEL_ALIASES: dict[str, dict[str, str]] = {
    "openrouter": dict(_OPENROUTER_FALLBACK_ALIASES),
    "bedrock": dict(_MODEL_BEDROCK_ALIASES),
    "google": dict(_GOOGLE_ALIASES),
    "anthropic-aws": dict(_ANTHROPIC_AWS_ALIASES),
    "claude-code": dict(_CLAUDE_CODE_ALIASES),
    "compat": dict(_COMPAT_ALIASES),
}

BACKEND_NAMES = list(MODEL_ALIASES.keys())

THINK_LEVELS: list[str] = ["off", "low", "medium", "high", "max"]

THINK_BUDGETS: dict[str, int] = {
    "off": 0,
    "low": 2_000,
    "medium": 8_000,
    "high": 24_000,
    "max": 64_000,
}

DEFAULT_PACKAGES: dict[str, dict[str, Any]] = {
    "fable": {
        "backend": "claude-code",
        "model": "claude-fable-5",
        "provider": "anthropic",
    },
    "fable-api": {
        "backend": "anthropic-aws",
        "model": "claude-fable-5",
        "provider": "anthropic",
    },
    "opus": {
        "backend": "anthropic-aws",
        "model": "claude-opus-4-8",
        "provider": "anthropic",
    },
    "claude-code": {
        "backend": "claude-code",
        "model": "claude-opus-5",
        "provider": "anthropic",
    },
    "sonnet": {
        "backend": "claude-code",
        "model": "claude-sonnet-4-6",
        "provider": "anthropic",
        "tool_set": "base",
    },
    "kimi": {
        "backend": "compat",
        "model": "kimi-k2-thinking",
        "provider": "moonshot",
        "tool_set": "coding",
    },
    "glm": {
        "backend": "compat",
        "model": "glm-4.6",
        "provider": "zai",
        "tool_set": "coding",
    },
    "deepseek": {
        "backend": "compat",
        "model": "deepseek-chat",
        "provider": "deepseek",
        "tool_set": "coding",
    },
    "venice": {
        "backend": "compat",
        "model": "deepseek-v4-1-flash",
        "provider": "venice",
        "tool_set": "coding",
    },
    "fast": {
        "backend": "compat",
        "model": "llama-3.3-70b-versatile",
        "provider": "groq",
        "tool_set": "min",
    },
    "local": {
        "backend": "compat",
        "model": "qwen2.5-coder:14b",
        "provider": "ollama",
        "tool_set": "min",
    },
    "free": {
        "backend": "openrouter",
        "model": "nvidia/nemotron-3-super-120b-a12b:free",
        "tool_set": "min",
    },
    "deepseek-flash": {
        "backend": "openrouter",
        "model": "deepseek/deepseek-v4-flash-0731",
        "tool_set": "kit",
    },
}


@dataclass
class Config:
    backend: str = "claude-code"
    model: str = "claude-fable-5"
    openrouter_api_key: str = ""
    anthropic_api_key: str = ""
    anthropic_workspace_id: str = ""
    claude_code_oauth_token: str = ""
    claude_code_credentials_path: str = ""
    claude_code_write_credentials: bool = True
    google_api_key: str = ""
    google_api_keys: list[str] = field(default_factory=list)
    bedrock_api_key: str = ""
    aws_access_key_id: str = ""
    aws_secret_access_key: str = ""
    aws_session_token: str = ""
    aws_region: str = ""
    bedrock_endpoint_url: str = ""
    bedrock_regions: list[str] = field(default_factory=list)
    compat_api_keys: dict[str, str] = field(default_factory=dict)
    reasoning_effort: str = ""
    thinking_budget_tokens: int = 0
    agent_dispatch_timeout: float = 60.0
    free_auto_failover: bool = False
    ensemble: list[str] = field(default_factory=list)
    provider: str = "anthropic"
    geo: str = "global"
    bedrock_provider: str = ""
    bedrock_geo: str = ""
    max_tokens: int = 16_000
    max_context_token_count: int = 180_000
    max_response_token_count: int = 16_000
    max_compaction_token_count: int = 8_000
    memory_inject_token_budget: int = 700
    memory_inject_max_entries: int = 24
    prompt_cache: bool = True
    data_root: Path = field(default_factory=lambda: Path.cwd() / ".ryu")
    system_prompt_template: str = ""
    planner_prompt_template: str = ""
    task_expand_prompt_template: str = ""
    custom_prompt_meta_template: str = ""
    custom_prompt_tools_section_template: str = ""
    crashover_prompt_template: str = ""
    driver_prompt_template: str = ""
    worker_prompt_template: str = ""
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
    # one key, no content filter) with `deepseek-v4-1-flash` is the shipped
    # default; override with `default_package: ""` to disable, or name any
    # other built-in package (fable, opus, kimi, ...).
    default_package: str = "venice"
    project_name: str = ""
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

        project_config = project_config_path or (Path.cwd() / ".ryu" / "config.yml")
        if project_config.exists():
            project_data = yaml.safe_load(project_config.read_text()) or {}
            for k, v in project_data.items():
                if k == "packages" and isinstance(v, dict):
                    cfg.packages.update({name: Package.from_dict(name, data or {}) for name, data in v.items()})
                elif hasattr(cfg, k):
                    setattr(cfg, k, v)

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
            ("custom_prompt_tools_section.txt", "custom_prompt_tools_section_template"),
            ("crashover_prompt.txt", "crashover_prompt_template"),
            ("driver_prompt.txt", "driver_prompt_template"),
            ("worker_prompt.txt", "worker_prompt_template"),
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

        effective_provider = (cfg.bedrock_provider or cfg.provider or BEDROCK_DEFAULT_PROVIDER).strip().lower()
        cfg.provider = effective_provider
        cfg.bedrock_provider = effective_provider

        effective_geo = (cfg.bedrock_geo or cfg.geo or BEDROCK_DEFAULT_GEO).strip().lower()
        if effective_geo not in BEDROCK_GEOGRAPHIES:
            log.warning(
                "Config: geo '%s' is not valid (must be one of %s), defaulting to '%s'",
                effective_geo,
                BEDROCK_GEOGRAPHIES,
                BEDROCK_DEFAULT_GEO,
            )
            effective_geo = BEDROCK_DEFAULT_GEO
        cfg.geo = effective_geo
        cfg.bedrock_geo = effective_geo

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
