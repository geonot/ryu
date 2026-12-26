"""Configuration, constants, and model alias tables."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class Subproject:
    """One facet of a multi-part / monorepo project (e.g. ``frontend``, ``backend``).

    Configured under ``subprojects:`` in ``.ryu/config.yml`` or auto-detected
    from subdirectory manifests::

        subprojects:
          frontend:
            path: frontend
            project_type: node
            test_command: npm run test:unit
          backend: backend  # shorthand: path only, type & commands auto-detected
    """

    name: str
    path: str = "."
    project_type: str = ""
    build_command: str = ""
    run_command: str = ""
    test_command: str = ""
    lint_command: str = ""
    lint_fix_command: str = ""
    auto_detected: bool = False

    @classmethod
    def from_dict(cls, name: str, data: dict[str, Any] | str | None) -> Subproject:
        if isinstance(data, str):
            return cls(name=name, path=data.strip() or name)
        d = data if isinstance(data, dict) else {}
        return cls(
            name=name,
            path=str(d.get("path") or name).strip(),
            project_type=str(d.get("project_type") or "").strip(),
            build_command=str(d.get("build_command") or "").strip(),
            run_command=str(d.get("run_command") or "").strip(),
            test_command=str(d.get("test_command") or "").strip(),
            lint_command=str(d.get("lint_command") or "").strip(),
            lint_fix_command=str(d.get("lint_fix_command") or "").strip(),
            auto_detected=False,
        )

    def effective_type(self, root: Path | None = None) -> str:
        if self.project_type:
            return self.project_type
        if root is not None:
            subdir = (root / self.path).resolve()
            if subdir.is_dir():
                return detect_project_type(subdir)
        return ""

    def get_effective_commands(self, root: Path | None = None) -> dict[str, str]:
        subdir = (root / self.path).resolve() if root is not None else None
        ptype = self.project_type or (detect_project_type(subdir) if subdir and subdir.is_dir() else "")
        if subdir is not None and subdir.is_dir() and ptype:
            defaults = detect_project_commands(subdir, ptype)
        else:
            preset = PROJECT_TYPE_PRESETS.get(ptype, {}) if ptype else {}
            defaults = {
                "build": preset.get("build_command", ""),
                "run": preset.get("run_command", ""),
                "test": preset.get("test_command", ""),
                "lint": preset.get("lint_command", ""),
                "lint_fix": preset.get("lint_fix_command", ""),
            }
        return {
            "build": self.build_command or defaults.get("build", ""),
            "run": self.run_command or defaults.get("run", ""),
            "test": self.test_command or defaults.get("test", ""),
            "lint": self.lint_command or defaults.get("lint", ""),
            "lint_fix": self.lint_fix_command or defaults.get("lint_fix", ""),
        }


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
    "dotnet": {
        "build_command": "dotnet build",
        "test_command": "dotnet test",
        "run_command": "dotnet run",
        "lint_command": "dotnet format --verify-no-changes",
        "lint_fix_command": "dotnet format",
    },
    "make": {
        "build_command": "make",
        "test_command": "make test",
        "run_command": "make run",
        "lint_command": "make lint",
        "lint_fix_command": "",
    },
}

_PROJECT_MARKERS: tuple[tuple[str, str], ...] = (
    ("Cargo.toml", "rust"),
    ("go.mod", "go"),
    ("pom.xml", "java"),
    ("build.gradle", "java"),
    ("build.gradle.kts", "java"),
    ("CMakeLists.txt", "cpp"),
    ("pyproject.toml", "python"),
    ("setup.py", "python"),
    ("setup.cfg", "python"),
    ("requirements.txt", "python"),
    ("package.json", "node"),
)

_FULLSTACK_NODE_DEPS: frozenset[str] = frozenset({"next", "nuxt", "@sveltejs/kit", "remix", "astro"})

_SUBPROJECT_SKIP_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".ryu",
        ".hg",
        ".svn",
        ".github",
        ".gitlab",
        ".vscode",
        ".idea",
        "node_modules",
        "target",
        "build",
        "dist",
        "out",
        "coverage",
        "__pycache__",
        ".venv",
        "venv",
        "env",
        ".tox",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        "site-packages",
        "vendor",
        ".next",
        "bin",
        "lib",
        "lib64",
        "include",
        "logs",
        "tmp",
        "temp",
        "tests",
        "test",
        "docs",
        "doc",
        "examples",
        "scripts",
        "bench",
        "fixtures",
        "testdata",
    }
)

_MONOREPO_CONTAINERS: frozenset[str] = frozenset(
    {"packages", "apps", "services", "crates", "libs", "modules", "workspaces"}
)

_MAKE_TARGET_RE = re.compile(r"^([A-Za-z0-9_.-]+)\s*:(?!=)")


def detect_project_type(root: Path) -> str:
    """Detect a ``PROJECT_TYPE_PRESETS`` key from manifest files in *root*."""
    if not root or not root.is_dir():
        return ""
    for marker, ptype in _PROJECT_MARKERS:
        if (root / marker).is_file():
            if ptype == "node":
                try:
                    pkg = json.loads((root / "package.json").read_text(errors="replace"))
                    if isinstance(pkg, dict):
                        deps = {
                            **(d if isinstance(d := pkg.get("dependencies"), dict) else {}),
                            **(dd if isinstance(dd := pkg.get("devDependencies"), dict) else {}),
                        }
                        if any(k in deps for k in _FULLSTACK_NODE_DEPS):
                            return "web-fullstack"
                except Exception:
                    pass
            return ptype
    try:
        for entry in root.iterdir():
            if entry.is_file() and entry.suffix.lower() in (".csproj", ".fsproj", ".sln"):
                return "dotnet"
    except OSError:
        pass
    for mk in ("Makefile", "makefile", "GNUmakefile"):
        if (root / mk).is_file():
            return "make"
    return ""


def detect_project_commands(root: Path, project_type: str = "") -> dict[str, str]:
    """Return effective default commands for *root*, refined by local manifests."""
    ptype = project_type or detect_project_type(root)
    preset = PROJECT_TYPE_PRESETS.get(ptype, {}) if ptype else {}
    cmds = {
        "build": preset.get("build_command", ""),
        "run": preset.get("run_command", ""),
        "test": preset.get("test_command", ""),
        "lint": preset.get("lint_command", ""),
        "lint_fix": preset.get("lint_fix_command", ""),
    }
    if not root or not root.is_dir():
        return cmds

    if ptype in ("node", "web-fullstack") and (root / "package.json").is_file():
        if (root / "pnpm-lock.yaml").is_file():
            pm, exec_pfx = "pnpm", "pnpm exec"
        elif (root / "yarn.lock").is_file():
            pm, exec_pfx = "yarn", "yarn"
        elif (root / "bun.lockb").is_file() or (root / "bun.lock").is_file():
            pm, exec_pfx = "bun", "bunx"
        else:
            pm, exec_pfx = "npm", "npx"
        try:
            pkg = json.loads((root / "package.json").read_text(errors="replace"))
        except Exception:
            pkg = {}
        scripts = pkg.get("scripts") if isinstance(pkg, dict) and isinstance(pkg.get("scripts"), dict) else {}
        if scripts:
            cmds["build"] = f"{pm} run build" if "build" in scripts else ""
            cmds["test"] = f"{pm} test" if "test" in scripts else ""
            if "dev" in scripts and (ptype == "web-fullstack" or "start" not in scripts):
                cmds["run"] = f"{pm} run dev"
            elif "start" in scripts:
                cmds["run"] = f"{pm} start"
            elif "dev" in scripts:
                cmds["run"] = f"{pm} run dev"
            else:
                cmds["run"] = ""
            if "lint" in scripts:
                cmds["lint"] = f"{pm} run lint"
            else:
                cmds["lint"] = f"{exec_pfx} eslint ."
            if "lint:fix" in scripts:
                cmds["lint_fix"] = f"{pm} run lint:fix"
            else:
                cmds["lint_fix"] = f"{exec_pfx} eslint . --fix"
        else:
            cmds["build"] = f"{pm} run build"
            cmds["test"] = f"{pm} test"
            cmds["run"] = f"{pm} run dev" if ptype == "web-fullstack" else f"{pm} start"
            cmds["lint"] = f"{exec_pfx} eslint ."
            cmds["lint_fix"] = f"{exec_pfx} eslint . --fix"

    elif ptype == "java":
        has_gradle = (root / "build.gradle").is_file() or (root / "build.gradle.kts").is_file()
        if has_gradle and not (root / "pom.xml").is_file():
            g = "./gradlew" if (root / "gradlew").is_file() else "gradle"
            cmds["build"] = f"{g} build"
            cmds["test"] = f"{g} test"
            cmds["run"] = f"{g} run"
            cmds["lint"] = f"{g} check"
            cmds["lint_fix"] = ""
        elif (root / "mvnw").is_file():
            for k in ("build", "test", "lint"):
                if cmds[k].startswith("mvn "):
                    cmds[k] = "./mvnw " + cmds[k][4:]

    elif ptype == "make":
        makefile = next((root / mk for mk in ("Makefile", "makefile", "GNUmakefile") if (root / mk).is_file()), None)
        if makefile is not None:
            targets: set[str] = set()
            try:
                for line in makefile.read_text(errors="replace").splitlines():
                    m = _MAKE_TARGET_RE.match(line)
                    if m and not m.group(1).startswith("."):
                        targets.add(m.group(1))
            except OSError:
                pass
            if targets:
                cmds["build"] = "make build" if "build" in targets else "make"
                cmds["test"] = "make test" if "test" in targets else ("make check" if "check" in targets else "")
                cmds["run"] = "make run" if "run" in targets else ""
                cmds["lint"] = "make lint" if "lint" in targets else ""
                cmds["lint_fix"] = (
                    "make lint-fix" if "lint-fix" in targets else ("make fmt" if "fmt" in targets else "")
                )

    return cmds


def detect_subprojects(root: Path) -> dict[str, Subproject]:
    """Auto-detect subprojects in direct subdirs and standard monorepo containers."""
    if not root or not root.is_dir():
        return {}
    candidates: list[tuple[str, str, str]] = []  # (leaf_name, rel_path, ptype)
    try:
        entries = sorted(root.iterdir(), key=lambda p: p.name)
    except OSError:
        return {}

    for entry in entries:
        name = entry.name
        if name.startswith(".") or name in _SUBPROJECT_SKIP_DIRS or name.endswith(".egg-info"):
            continue
        try:
            if not entry.is_dir():
                continue
        except OSError:
            continue
        ptype = detect_project_type(entry)
        if ptype:
            candidates.append((name, name, ptype))
            continue
        if name in _MONOREPO_CONTAINERS:
            try:
                children = sorted(entry.iterdir(), key=lambda p: p.name)
            except OSError:
                continue
            for child in children:
                cname = child.name
                if cname.startswith(".") or cname in _SUBPROJECT_SKIP_DIRS or cname.endswith(".egg-info"):
                    continue
                try:
                    if not child.is_dir():
                        continue
                except OSError:
                    continue
                cptype = detect_project_type(child)
                if cptype:
                    candidates.append((cname, f"{name}/{cname}", cptype))

    leaf_counts: dict[str, int] = {}
    for leaf, _, _ in candidates:
        leaf_counts[leaf] = leaf_counts.get(leaf, 0) + 1

    found: dict[str, Subproject] = {}
    for leaf, rel_path, ptype in candidates:
        key = leaf if leaf_counts[leaf] == 1 else rel_path
        found[key] = Subproject(name=key, path=rel_path, project_type=ptype, auto_detected=True)
    return found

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
BACKEND_NAMES = ["openai", "google", "openrouter", "venice", "anthropic", "codex"]

AUTH_MODES = ["api_key", "subscription"]


class ConfigFileError(ValueError):
    """A config file parsed as YAML but is not a mapping of settings."""


def _wrong_string_type(cfg: Any, key: str, value: Any, source: Path) -> bool:
    """True (and warn) when *key* is a string setting and *value* is not a string."""
    if value is None or isinstance(value, str) or not isinstance(getattr(cfg, key, None), str):
        return False
    log.warning("Config: %s=%r in %s is not a string; using default %r", key, value, source, getattr(cfg, key))
    return True


def _load_packages(raw: dict, source: Path) -> dict[str, Package]:
    out: dict[str, Package] = {}
    for name, data in raw.items():
        if data is None:
            data = {}
        if not isinstance(data, dict):
            log.warning("Config: package %r in %s is not a mapping (%r); ignoring it", name, source, data)
            continue
        if "max_tokens" in data:
            try:
                int(data["max_tokens"])
            except (TypeError, ValueError):
                log.warning("Config: package %r max_tokens=%r in %s is not an integer; ignoring it", name, data["max_tokens"], source)
                data = {k: v for k, v in data.items() if k != "max_tokens"}
        out[name] = Package.from_dict(name, data)
    return out


def _load_mapping(path: Path) -> dict:
    """Parse *path* as a YAML mapping. Empty file -> ``{}``; anything else that
    is not a mapping (a list, a scalar, even an empty list) raises
    :class:`ConfigFileError` naming the file, rather than being ignored."""
    text = path.read_text()
    data = yaml.safe_load(text)
    if data is None:
        return {}
    if not isinstance(data, dict):
        snippet = " ".join(text.split())
        if len(snippet) > 60:
            snippet = snippet[:57] + "..."
        raise ConfigFileError(
            f"{path}: expected a mapping of settings (key: value), got a YAML {type(data).__name__}: {snippet!r}. "
            "Fix or remove the file."
        )
    return data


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
    #: Run a code-reviewer subagent over the diff before finish/task_complete
    #: commit. A ``VERDICT: BLOCK`` stops the commit once and shows the critique.
    #: Calling again with the same diff commits anyway. Only diffs of at least
    #: ``verify_min_diff_lines`` changed lines are reviewed.
    verify_before_commit: bool = False
    verify_min_diff_lines: int = 80
    #: Model for the critic (profile alias or raw id). Empty means the leader's model.
    verify_model: str = ""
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
    tool_set: str = "coding"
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
    subprojects: dict[str, Subproject] = field(default_factory=dict)
    project_root: Path | None = None
    _subprojects_disabled: bool = False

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

        builtin_names = {n for t in self.tools if (n := t.get("name"))}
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

    def get_effective_commands(self, project_root: Path | None = None) -> dict[str, str]:
        """Return build/run/test/lint commands, falling back to preset/auto-detection."""
        root = project_root or self.project_root
        ptype = self.project_type
        if not ptype and "project_type" not in self.explicit and root is not None and root.is_dir():
            ptype = detect_project_type(root)
        if root is not None and root.is_dir() and ptype:
            defaults = detect_project_commands(root, ptype)
        else:
            preset = PROJECT_TYPE_PRESETS.get(ptype, {}) if ptype else {}
            defaults = {
                "build": preset.get("build_command", ""),
                "run": preset.get("run_command", ""),
                "test": preset.get("test_command", ""),
                "lint": preset.get("lint_command", ""),
                "lint_fix": preset.get("lint_fix_command", ""),
            }
        return {
            "build": self.build_command or defaults.get("build", ""),
            "run": self.run_command or defaults.get("run", ""),
            "test": self.test_command or defaults.get("test", ""),
            "lint": self.lint_command or defaults.get("lint", ""),
            "lint_fix": self.lint_fix_command or defaults.get("lint_fix", ""),
        }

    def get_subprojects(self, project_root: Path | None = None) -> dict[str, Subproject]:
        """Return configured subprojects merged with auto-detected ones (explicit wins)."""
        root = project_root or self.project_root
        merged: dict[str, Subproject] = dict(self.subprojects)
        if self._subprojects_disabled or (self.project_type or "").strip().lower() == "orchestrator":
            return merged
        if root is not None and root.is_dir():
            explicit_paths = {(root / s.path).resolve() for s in merged.values() if not s.auto_detected}
            for name, sub in detect_subprojects(root).items():
                sub_path = (root / sub.path).resolve()
                if name not in merged and sub_path not in explicit_paths:
                    merged[name] = sub
        return merged

    def resolve_commands(
        self,
        *,
        target: str = "",
        project_root: Path | None = None,
    ) -> tuple[dict[str, str], Path, str]:
        """Resolve ``(commands, work_dir, project_type)`` for root or a subproject target.

        Raises ``KeyError`` if *target* does not match any configured/detected subproject.
        """
        root = (project_root or self.project_root or Path.cwd()).resolve()
        target = (target or "").strip()
        if target:
            subs = self.get_subprojects(root)
            sub = subs.get(target)
            if sub is None:
                low = target.lower().rstrip("/")
                for name, cand in subs.items():
                    if name.lower() == low or cand.path.lower().rstrip("/") == low:
                        sub = cand
                        break
            if sub is None:
                raise KeyError(target)
            work_dir = (root / sub.path).resolve()
            return sub.get_effective_commands(root), work_dir, sub.effective_type(root)

        ptype = self.project_type
        if not ptype and "project_type" not in self.explicit and root.is_dir():
            ptype = detect_project_type(root)
        cmds = self.get_effective_commands(
            project_root=root if (project_root is not None or self.project_root is not None) else None
        )
        return cmds, root, ptype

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

        user_data = _load_mapping(user_config)
        for k, v in user_data.items():
            if k == "packages" and isinstance(v, dict):
                cfg.packages.update(_load_packages(v, user_config))
            elif k == "subprojects" and isinstance(v, dict):
                cfg.subprojects.update({name: Subproject.from_dict(name, data) for name, data in v.items()})
                cfg.explicit.add(k)
            elif hasattr(cfg, k) and not _wrong_string_type(cfg, k, v, user_config):
                setattr(cfg, k, v)
                cfg.explicit.add(k)

        project_config = project_config_path or (Path.cwd() / ".ryu" / "config.yml")
        project_explicit: set[str] = set()
        if project_config.exists():
            project_data = _load_mapping(project_config)
            for k, v in project_data.items():
                if k == "packages" and isinstance(v, dict):
                    cfg.packages.update(_load_packages(v, project_config))
                elif k == "subprojects":
                    cfg.explicit.add(k)
                    project_explicit.add(k)
                    if isinstance(v, dict) and v:
                        cfg.subprojects.update(
                            {name: Subproject.from_dict(name, data) for name, data in v.items()}
                        )
                    else:
                        cfg.subprojects = {}
                        cfg._subprojects_disabled = True
                elif hasattr(cfg, k) and not _wrong_string_type(cfg, k, v, project_config):
                    setattr(cfg, k, v)
                    cfg.explicit.add(k)
                    project_explicit.add(k)

        # Orchestrator projects default to the curated `orchestrator` toolset
        # unless the project config itself explicitly chose another tool_set.
        if project_config_path is None:
            project_root = Path.cwd().resolve()
        elif project_config.parent.name == ".ryu":
            project_root = project_config.parent.parent.resolve()
        else:
            project_root = project_config.parent.resolve()
        cfg.project_root = project_root

        is_orchestrator_project = (
            (cfg.project_type or "").strip().lower() == "orchestrator"
            or (project_root / ".ryu" / "orchestrator.json").is_file()
        )
        if is_orchestrator_project and "tool_set" not in project_explicit:
            cfg.tool_set = "orchestrator"
            cfg.explicit.add("tool_set")

        # Auto-detect project_type & subprojects from markers when unconfigured.
        # Explicit .ryu/config.yml values always win.
        if not is_orchestrator_project:
            if not cfg.project_type and "project_type" not in cfg.explicit:
                detected = detect_project_type(project_root)
                if detected:
                    cfg.project_type = detected
            if not cfg._subprojects_disabled:
                cfg.subprojects = cfg.get_subprojects(project_root)

        package_templates = Path(__file__).parent / "templates"
        system_template = package_templates / "system_prompt.txt"
        if system_template.exists():
            cfg.system_prompt_template = system_template.read_text()
        planner_template = package_templates / "planner_prompt.txt"
        if planner_template.exists():
            cfg.planner_prompt_template = planner_template.read_text()
        for tpl_name, attr_name in [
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
