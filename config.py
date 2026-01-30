"""Minimal configuration for Ryu agent."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import yaml


@dataclass
class Config:
    proxy_url: str = "https://pegasus-love.exe.xyz:8080"
    model: str = "claude-opus-4-5-20251101"
    max_tokens: int = 64000
    summary_threshold: int = 110000
    data_root: Path = field(default_factory=lambda: Path.cwd() / ".ryu")
    system_prompt_template: str = ""
    tools: list[dict[str, Any]] = field(default_factory=list)

    def get_context_dir(self) -> Path:
        return self.data_root / "context"

    def ensure_dirs(self) -> None:
        self.data_root.mkdir(parents=True, exist_ok=True)
        self.get_context_dir().mkdir(exist_ok=True)

    @classmethod
    def load(cls, config_path: Path | None = None) -> "Config":
        cfg = cls()
        if config_path:
            p = Path(config_path)
            if p.exists():
                data = yaml.safe_load(p.read_text()) or {}
                for k, v in data.items():
                    if hasattr(cfg, k):
                        setattr(cfg, k, v)
        # Load package template if present
        package_templates = Path(__file__).parent / "templates"
        system_template = package_templates / "system_prompt.jinja"
        if system_template.exists():
            cfg.system_prompt_template = system_template.read_text()

        # Load package tools if present (tools.json)
        package_tools = Path(__file__).parent / "tools.json"
        if package_tools.exists():
            import json

            try:
                cfg.tools = json.loads(package_tools.read_text())
            except Exception:
                cfg.tools = []

        return cfg
