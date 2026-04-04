"""Configuration, constants, and model alias tables."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

log = logging.getLogger("ryu")

# ── Project type presets ──────────────────────────────────────────────────────
PROJECT_TYPE_PRESETS: dict[str, dict[str, str]] = {
    "rust": {
        "build_command": "cargo build",
        "test_command": "cargo test",
        "run_command": "cargo run",
    },
    "python": {
        "build_command": "",
        "test_command": "pytest",
        "run_command": "python -m {module}",
    },
    "node": {
        "build_command": "npm run build",
        "test_command": "npm test",
        "run_command": "npm start",
    },
    "web-fullstack": {
        "build_command": "npm run build",
        "test_command": "npm test",
        "run_command": "npm run dev",
    },
    "go": {
        "build_command": "go build ./...",
        "test_command": "go test ./...",
        "run_command": "go run .",
    },
    "java": {
        "build_command": "mvn package -q",
        "test_command": "mvn test",
        "run_command": "java -jar target/*.jar",
    },
    "cpp": {
        "build_command": "cmake --build build",
        "test_command": "ctest --test-dir build",
        "run_command": "./build/app",
    },
}

# Patterns considered dangerous for shell execution
DANGEROUS_COMMAND_PATTERNS: list[str] = [
    r"\brm\s+-[^\s]*r[^\s]*f",      # rm -rf variants
    r"\brm\s+-[^\s]*f[^\s]*r",      # rm -fr variants
    r"\bmkfs\b",
    r"\bdd\s+if=",
    r":(){ :|:& };:",                 # fork bomb
    r"> /dev/sd[a-z]",
    r"\bchmod\s+-R\s+777\s+/\s*$",
    r"\bchown\s+-R\s+.*\s+/\s*$",
]

# ── Backend registry: model short-name → technical name per backend ──
_EXE_DEV_ALIASES: dict[str, str] = {
    "opus": "claude-opus-4-6",
    "sonnet": "claude-sonnet-4-20250514",
    "haiku": "claude-3-5-haiku-20241022",
}

_GOOGLE_ALIASES: dict[str, str] = {
    "gemini": "gemini-2.0-pro",
    "gemini-pro": "gemini-1.5-pro",
    "gemini-flash": "gemini-1.5-flash",
    "gemini-2": "gemini-2.0-pro",
    "gemini-3": "gemini-3.1-pro-preview",
}

# Hardcoded fallback aliases for openrouter (used when live fetch fails)
_OPENROUTER_FALLBACK_ALIASES: dict[str, str] = {
    "opus": "anthropic/claude-opus-4-6",
    "sonnet": "anthropic/claude-sonnet-4-20250514",
    "haiku": "anthropic/claude-3.5-haiku",
    "gpt4o": "openai/gpt-4o",
    "deepseek": "deepseek/deepseek-chat-v3-0324",
    "r1": "deepseek/deepseek-r1",
    "qwen": "qwen/qwen3.6-plus:free",
}

# Default model per backend (used when config does not explicitly set one)
_BACKEND_DEFAULT_MODELS: dict[str, str] = {
    "exe.dev": "claude-sonnet-4-20250514",
    "openrouter": "qwen/qwen3.6-plus:free",
    "google": "gemini-2.0-pro",
    "bedrock": "us.anthropic.claude-sonnet-4-20250514-v1:0",
}

_MODEL_BEDROCK_ALIASES: dict[str, str] = {
    # Claude models via cross-region inference profiles (us.)
    "opus": "us.anthropic.claude-opus-4-6-v1",
    "sonnet": "us.anthropic.claude-sonnet-4-6",
    "sonnet4.5": "us.anthropic.claude-sonnet-4-5-20250929-v1:0",
    "sonnet4": "us.anthropic.claude-sonnet-4-20250514-v1:0",
    "sonnet37": "us.anthropic.claude-3-7-sonnet-20250219-v1:0",
    "haiku": "us.anthropic.claude-haiku-4-5-20251001-v1:0",
    "haiku35": "us.anthropic.claude-3-5-haiku-20241022-v1:0",
    "haiku3": "anthropic.claude-3-haiku-20240307-v1:0",  # Direct (no inference profile needed)
    "opus4.5": "us.anthropic.claude-opus-4-5-20251101-v1:0",
    "opus4.1": "us.anthropic.claude-opus-4-1-20250805-v1:0",
    # Amazon Nova
    "nova": "us.amazon.nova-pro-v1:0",
    "nova-lite": "us.amazon.nova-lite-v1:0",
    "nova-micro": "us.amazon.nova-micro-v1:0",
    # Llama - cross-region
    "llama": "us.meta.llama3-3-70b-instruct-v1:0",
    "llama3": "us.meta.llama3-3-70b-instruct-v1:0",
}

MODEL_ALIASES: dict[str, dict[str, str]] = {
    "exe.dev": _EXE_DEV_ALIASES,
    "google": _GOOGLE_ALIASES,
    "openrouter": dict(_OPENROUTER_FALLBACK_ALIASES),
    "bedrock": dict(_MODEL_BEDROCK_ALIASES),
}


def _resolve_default_model(backend: str) -> str:
    """Return the per-backend default model identifier."""
    return _BACKEND_DEFAULT_MODELS.get(backend.lower().strip(), "")



# ── Bedrock pricing ($/1M tokens, cross-region inference) ──
BEDROCK_PRICING: dict[str, dict[str, float]] = {
    # Claude Opus 4.6 (latest)
    "us.anthropic.claude-opus-4-6-v1": {
        "input": 15.00, "output": 75.00,
        "cache_read": 1.50, "cache_write": 18.75,
    },
    # Claude Sonnet 4.6 (latest, default)
    "us.anthropic.claude-sonnet-4-6": {
        "input": 3.00, "output": 15.00,
        "cache_read": 0.30, "cache_write": 3.75,
    },
    "us.anthropic.claude-sonnet-4-5-20250929-v1:0": {
        "input": 3.00, "output": 15.00,
        "cache_read": 0.30, "cache_write": 3.75,
    },
    "us.anthropic.claude-sonnet-4-20250514-v1:0": {
        "input": 3.00, "output": 15.00,
        "cache_read": 0.30, "cache_write": 3.75,
    },
    "us.anthropic.claude-3-7-sonnet-20250219-v1:0": {
        "input": 4.00, "output": 20.00,
        "cache_read": 0.40, "cache_write": 5.00,
    },
    # Opus 4.x
    "us.anthropic.claude-opus-4-5-20251101-v1:0": {
        "input": 15.00, "output": 75.00,
        "cache_read": 1.50, "cache_write": 18.75,
    },
    "us.anthropic.claude-opus-4-20250514-v1:0": {
        "input": 15.00, "output": 75.00,
        "cache_read": 1.50, "cache_write": 18.75,
    },
    "us.anthropic.claude-opus-4-1-20250805-v1:0": {
        "input": 15.00, "output": 75.00,
        "cache_read": 1.50, "cache_write": 18.75,
    },
    # Haiku
    "us.anthropic.claude-haiku-4-5-20251001-v1:0": {
        "input": 0.80, "output": 4.00,
        "cache_read": 0.08, "cache_write": 1.00,
    },
    "us.anthropic.claude-3-5-haiku-20241022-v1:0": {
        "input": 0.80, "output": 4.00,
        "cache_read": 0.08, "cache_write": 1.00,
    },
    "anthropic.claude-3-haiku-20240307-v1:0": {
        "input": 0.25, "output": 1.25,
        "cache_read": 0.025, "cache_write": 0.30,
    },
    # Amazon Nova
    "us.amazon.nova-pro-v1:0":   {"input": 0.80, "output": 3.20, "cache_read": 0.20, "cache_write": 1.00},
    "us.amazon.nova-lite-v1:0":  {"input": 0.06, "output": 0.24, "cache_read": 0.015, "cache_write": 0.075},
    "us.amazon.nova-micro-v1:0": {"input": 0.035, "output": 0.14, "cache_read": 0.00875, "cache_write": 0.04375},
    # Llama
    "us.meta.llama3-3-70b-instruct-v1:0": {"input": 0.72, "output": 0.72, "cache_read": 0.18, "cache_write": 0.90},
}


BACKEND_NAMES = list(MODEL_ALIASES.keys())


@dataclass
class Config:
    proxy_subdomains: list[str] = field(default_factory=list)
    current_proxy_index: int = 0
    backend: str = "exe.dev"
    model: str = ""
    openrouter_api_key: str = ""
    google_api_keys: list[str] = field(default_factory=list)
    google_api_key: str = ""
    # AWS Bedrock - IAM auth
    aws_access_key_id: str = ""
    aws_secret_access_key: str = ""
    aws_region: str = "us-west-2"
    aws_session_token: str = ""
    # AWS Bedrock - API key auth (for proxy services)
    bedrock_api_key: str = ""
    bedrock_endpoint_url: str = ""
    max_tokens: int = 0
    max_context_token_count: int = 0
    max_response_token_count: int = 0
    max_compaction_token_count: int = 0
    data_root: Path = field(default_factory=lambda: Path.cwd() / ".ryu")
    system_prompt_template: str = ""
    planner_prompt_template: str = ""
    task_expand_prompt_template: str = ""
    custom_prompt_meta_template: str = ""
    custom_prompt_tools_section_template: str = ""
    crashover_prompt_template: str = ""
    tools: list[dict[str, Any]] = field(default_factory=list)
    log_level: str = "WARNING"
    shell_timeout: int = 120
    api_read_timeout: float = 300.0
    api_connect_timeout: float = 30.0
    dangerous_commands: str = "warn"  # warn | block | allow
    # ── project identity ──────────────────────────────────────────────
    project_name: str = ""
    project_type: str = ""  # rust | python | node | web-fullstack | go | java | cpp
    # ── project commands (override preset defaults when set) ──────────
    build_command: str = ""
    run_command: str = ""
    test_command: str = ""

    def get_proxy_url(self) -> str:
        if not self.proxy_subdomains:
            raise ValueError("No proxy subdomains configured")
        subdomain = self.proxy_subdomains[self.current_proxy_index % len(self.proxy_subdomains)]
        return f"https://{subdomain}.exe.xyz:8080"

    def rotate_proxy(self) -> str:
        if not self.proxy_subdomains:
            raise ValueError("No proxy subdomains configured")
        self.current_proxy_index = (self.current_proxy_index + 1) % len(self.proxy_subdomains)
        return self.get_proxy_url()

    def get_context_dir(self) -> Path:
        return self.data_root / "context"

    def ensure_dirs(self) -> None:
        self.data_root.mkdir(parents=True, exist_ok=True)
        self.get_context_dir().mkdir(exist_ok=True)

    def get_effective_commands(self) -> dict[str, str]:
        """Return build/run/test commands, falling back to project_type preset."""
        preset = PROJECT_TYPE_PRESETS.get(self.project_type, {}) if self.project_type else {}
        return {
            "build": self.build_command or preset.get("build_command", ""),
            "run": self.run_command or preset.get("run_command", ""),
            "test": self.test_command or preset.get("test_command", ""),
        }

    @classmethod
    def load(cls, project_config_path: Path | None = None) -> "Config":
        cfg = cls()

        user_config = Path.home() / ".ryu" / "config.yml"
        if not user_config.exists():
            raise FileNotFoundError(
                f"Required config file not found: {user_config}\n"
                "Please create ~/.ryu/config.yml with your configuration."
            )

        user_data = yaml.safe_load(user_config.read_text()) or {}
        for k, v in user_data.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)

        project_config = project_config_path or (Path.cwd() / ".ryu" / "config.yml")
        if project_config.exists():
            project_data = yaml.safe_load(project_config.read_text()) or {}
            for k, v in project_data.items():
                if hasattr(cfg, k):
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

        # Configure structured logging
        level = getattr(logging, cfg.log_level.upper(), logging.WARNING)
        logging.basicConfig(
            level=level,
            format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%H:%M:%S",
        )
        log.setLevel(level)

        # Apply per-backend default model if none explicitly set
        if not cfg.model:
            cfg.model = _resolve_default_model(cfg.backend)

        return cfg
