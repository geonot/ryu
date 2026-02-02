
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, List

import httpx
import yaml


@dataclass
class Config:
    proxy_url: str = "https://pine-router.exe.xyz:8080"
    model: str = "claude-opus-4-5-20251101"
    max_tokens: int = 64000
    max_context_token_count: int = 200000
    max_response_token_count: int = 64000
    max_compaction_token_count: int = 16000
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
        package_templates = Path(__file__).parent / "templates"
        system_template = package_templates / "system_prompt.jinja"
        if system_template.exists():
            cfg.system_prompt_template = system_template.read_text()

        package_tools = Path(__file__).parent / "tools.json"
        if package_tools.exists():
            try:
                cfg.tools = json.loads(package_tools.read_text())
            except Exception:
                cfg.tools = []

        return cfg


class APIClient:
    def __init__(self, config: Config):
        self.config = config

    def send_message(self, messages: list[dict[str, Any]], system: str | None = None) -> dict[str, Any]:
        tools = getattr(self.config, "tools", [])
        api_tools = [{k: v for k, v in t.items() if k != "composed"} for t in tools]
        payload = {
            "model": self.config.model,
            "max_tokens": self.config.max_tokens,
            "tools": api_tools,
            "messages": messages,
        }
        if system:
            payload["system"] = system

        with httpx.Client(timeout=300.0) as client:
            resp = client.post(self.config.proxy_url, json=payload, headers={"Content-Type": "application/json"})
            if resp.status_code != 200:
                detail = resp.text[:500] if resp.text else "(empty)"
                raise Exception(f"API error {resp.status_code}: {detail}")
            return resp.json()

    def count_tokens_estimate(self, messages: list[dict[str, Any]]) -> int:
        text = json.dumps(messages)
        return len(text) // 3


class Ryu:
    def __init__(self, config_path: Path | None = None, allow_user_input: bool = True):
        self.config = Config.load(config_path)
        self.allow_user_input = allow_user_input
        if not allow_user_input:
            self.config.tools = [t for t in self.config.tools if t.get("name") != "get_user_input"]
        self.api = APIClient(self.config)
        self.messages: List[dict[str, Any]] = []
        self.config.ensure_dirs()

    def repl(self) -> None:
        print("Ryu agent. Type /exit to quit. Use /file and /shell commands.")
        while True:
            try:
                line = input(" >>  ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break

            if not line:
                continue

            if line.startswith("! "):
                cmd = line[len("! "):]
                res = self.shell_exec(cmd)
                print(res)
                continue

            # Otherwise send as normal user message
            self.send_user_message(line)

    def _format_tool_call(self, name: str, inp: dict) -> str:
        if name == "bash":
            cmd = inp.get("command", "")
            if len(cmd) > 80:
                cmd = cmd[:77] + "..."
            return f"bash: {cmd}"
        elif name == "str_replace_based_edit_tool":
            subcmd = inp.get("command", "")
            path = inp.get("path", "")
            if subcmd == "view":
                view_range = inp.get("view_range")
                if view_range:
                    return f"view {path} [{view_range[0]}:{view_range[1]}]"
                return f"view {path}"
            elif subcmd == "create":
                return f"create {path}"
            elif subcmd == "str_replace":
                return f"str_replace {path}"
            elif subcmd == "insert":
                line = inp.get("insert_line", 0)
                return f"insert {path}:{line}"
            elif subcmd == "undo_edit":
                return f"undo_edit {path}"
            return f"edit:{subcmd} {path}"
        elif name == "save":
            msg = inp.get("message", "")
            if len(msg) > 50:
                msg = msg[:47] + "..."
            return f"save: {msg}"
        elif name == "upgrade":
            msg = inp.get("message", "")
            if len(msg) > 50:
                msg = msg[:47] + "..."
            return f"upgrade: {msg}"
        elif name == "clear_context":
            return "clear_context"
        elif name == "get_user_input":
            prompt = inp.get("prompt", "")
            if len(prompt) > 50:
                prompt = prompt[:47] + "..."
            return f"get_user_input: {prompt}"
        elif name == "compact":
            summary = inp.get("summary", "")
            if len(summary) > 50:
                summary = summary[:47] + "..."
            return f"compact: {summary}"
        elif name == "sequence":
            steps = inp.get("steps", [])
            tool_names = [s.get("tool", "?") for s in steps]
            return f"sequence: {' -> '.join(tool_names)}"
        elif name == "finish":
            msg = inp.get("message", "")
            if len(msg) > 50:
                msg = msg[:47] + "..."
            return f"finish: {msg}"
        elif name == "update_metadata":
            key = inp.get("key", "")
            value = inp.get("value", "")
            if len(value) > 30:
                value = value[:27] + "..."
            return f"update_metadata: {key}={value}"
        elif name == "set_system":
            domain = inp.get("domain", "")
            if len(domain) > 30:
                domain = domain[:27] + "..."
            return f"set_system: {domain}"
        return f"{name}"

    def _truncate_output(self, text: str, max_len: int) -> str:
        text = text.replace("\n", " ").strip()
        if len(text) <= max_len:
            return text
        return text[:max_len - 3] + "..."

    # --------------------- Tool implementations ---------------------
    def file_read(self, path: str) -> str:
        # Local convenience: perform read and append a tool_use/tool_result pair
        p = Path(path).expanduser()
        try:
            if not p.exists():
                return f"Error: '{p}' does not exist"
            text = p.read_text()
            # Add tool_use (assistant) and tool_result (user) pairing to messages
            tool_use = {"type": "tool_use", "name": "str_replace_based_edit_tool", "id": f"file_{int(time.time())}", "input": {"command": "view", "path": str(p)}}
            self.messages.append({"role": "assistant", "content": [tool_use]})
            self.messages.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": tool_use["id"], "content": text}]})
            return text
        except Exception as e:
            return f"Error reading file: {e}"

    def file_write(self, path: str, content: str) -> str:
        p = Path(path).expanduser()
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            # Backup existing
            if p.exists():
                bak = p.with_suffix(p.suffix + ".bak")
                bak.write_text(p.read_text())
            p.write_text(content)
            tool_use = {"type": "tool_use", "name": "str_replace_based_edit_tool", "id": f"file_{int(time.time())}", "input": {"command": "create", "path": str(p), "file_text": content}}
            self.messages.append({"role": "assistant", "content": [tool_use]})
            self.messages.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": tool_use["id"], "content": "OK"}]})
            return f"Wrote {p}"
        except Exception as e:
            return f"Error writing file: {e}"

    def shell_exec(self, command: str) -> str:
        try:
            result = subprocess.run(command, shell=True, capture_output=True, text=True, timeout=120)
            out = (result.stdout or "") + (result.stderr or "")
            tool_use = {"type": "tool_use", "name": "bash", "id": f"bash_{int(time.time())}", "input": {"command": command}}
            self.messages.append({"role": "assistant", "content": [tool_use]})
            self.messages.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": tool_use["id"], "content": out}]})
            return out.strip() if out.strip() else "(no output)"
        except subprocess.TimeoutExpired:
            return "Error: Command timed out"
        except Exception as e:
            return f"Error running command: {e}"

    # Helper methods for executing tools invoked by the model (do not append tool_use/tool_result here)
    def _get_tool_def(self, name: str) -> dict[str, Any] | None:
        for t in self.config.tools:
            if t.get("name") == name:
                return t
        return None

    def _exec_composed_tool(self, tool_def: dict[str, Any], inp: dict[str, Any]) -> str:
        composed = tool_def.get("composed", {})
        comp_type = composed.get("type")

        if comp_type == "sequence":
            steps = composed.get("steps", [])
            results = []
            for i, step in enumerate(steps):
                tool_name = step.get("tool")
                input_map = step.get("input_map", {})
                tool_input = {k: inp.get(v) for k, v in input_map.items() if inp.get(v) is not None}
                if step.get("input"):
                    tool_input.update(step.get("input", {}))
                fake_tool_use = {"name": tool_name, "input": tool_input, "id": f"composed_{i}_{int(time.time())}"}
                result = self._exec_tool_do(fake_tool_use)
                if result == "__CLEAR_CONTEXT__":
                    results.append(f"{tool_name}: Context cleared")
                    return "__CLEAR_CONTEXT__"
                if result.startswith("__COMPACT__:"):
                    results.append(f"{tool_name}: Compaction triggered")
                    return result
                results.append(f"{tool_name}: {result}")
                if "Error" in result or "failed" in result.lower():
                    break
            return "\n".join(results)
        else:
            return f"Error: Unknown composed type '{comp_type}'"

    def _exec_tool_do(self, tool_use: dict[str, Any]) -> str:
        """Execute a tool_use dict coming from the model and return a string result."""
        name = tool_use.get("name")
        inp = tool_use.get("input", {}) or {}

        tool_def = self._get_tool_def(name)
        if tool_def and "composed" in tool_def:
            return self._exec_composed_tool(tool_def, inp)

        try:
            if name == "bash":
                cmd = inp.get("command", "")
                if not cmd:
                    return "Error: No command provided"
                result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=120)
                out = (result.stdout or "") + (result.stderr or "")
                if result.returncode != 0:
                    out += f"\n[Exit code: {result.returncode}]"
                return out.strip()

            elif name == "str_replace_based_edit_tool":
                cmd = inp.get("command", "")
                path = inp.get("path", "")
                if cmd == "view":
                    p = Path(path).expanduser()
                    if not p.exists():
                        return f"Error: '{p}' does not exist"
                    content = p.read_text()
                    view_range = inp.get("view_range")
                    if view_range and len(view_range) == 2:
                        lines = content.splitlines()
                        start = max(1, view_range[0]) - 1
                        end = min(len(lines), view_range[1])
                        return "\n".join(lines[start:end])
                    return content
                elif cmd == "create":
                    p = Path(path).expanduser()
                    p.parent.mkdir(parents=True, exist_ok=True)
                    text = inp.get("file_text", "")
                    if p.exists():
                        return f"Error: File '{p}' already exists"
                    p.write_text(text)
                    return f"File created: {p}"
                elif cmd == "str_replace":
                    p = Path(path).expanduser()
                    if not p.exists():
                        return f"Error: File '{p}' does not exist"
                    content = p.read_text()
                    old = inp.get("old_str", "")
                    new = inp.get("new_str", "")
                    count = content.count(old)
                    if count == 0:
                        return "Error: String not found in file"
                    if count > 1:
                        return f"Error: String appears {count} times. Must be unique."
                    # backup
                    if str(p) not in getattr(self, "_undo_history", {}):
                        self._undo_history = getattr(self, "_undo_history", {})
                        self._undo_history[str(p)] = []
                    self._undo_history[str(p)].append(content)
                    new_content = content.replace(old, new, 1)
                    p.write_text(new_content)
                    return f"Successfully replaced string in {p}"
                elif cmd == "insert":
                    p = Path(path).expanduser()
                    if not p.exists():
                        return f"Error: File '{p}' does not exist"
                    lines = p.read_text().splitlines()
                    idx = max(0, min(len(lines), int(inp.get("insert_line", 0))))
                    if str(p) not in getattr(self, "_undo_history", {}):
                        self._undo_history = getattr(self, "_undo_history", {})
                        self._undo_history[str(p)] = []
                    self._undo_history[str(p)].append("\n".join(lines))
                    lines.insert(idx, inp.get("new_str", ""))
                    p.write_text("\n".join(lines) + "\n")
                    return f"Successfully inserted text at line {idx} in {p}"
                elif cmd == "undo_edit":
                    p = Path(path).expanduser()
                    if str(p) not in getattr(self, "_undo_history", {}) or not self._undo_history[str(p)]:
                        return f"Error: No undo history for '{p}'"
                    prev = self._undo_history[str(p)].pop()
                    p.write_text(prev)
                    return f"Successfully undid last edit to {p}"
                else:
                    return f"Error: Unknown editor command '{cmd}'"

            elif name == "save":
                msg = inp.get("message", "")
                if not msg:
                    return "Error: No message provided"
                cwd = Path.cwd().resolve()
                version_file = cwd / "VERSION"
                try:
                    version = int(version_file.read_text().strip())
                except (FileNotFoundError, ValueError):
                    version = 0
                version += 1
                version_file.write_text(str(version) + "\n")
                commit_msg = f"[{version}] {msg}"
                result = subprocess.run(
                    ["git", "add", "--all"],
                    cwd=cwd,
                    capture_output=True,
                    text=True
                )
                if result.returncode != 0:
                    return f"git add failed: {result.stderr}"
                result = subprocess.run(
                    ["git", "commit", "-a", "-m", commit_msg],
                    cwd=cwd,
                    capture_output=True,
                    text=True
                )
                if result.returncode != 0:
                    return f"git commit failed: {result.stderr}"
                return f"Saved: {commit_msg}"

            elif name == "clear_context":
                self.messages = []
                return "__CLEAR_CONTEXT__"

            elif name == "get_user_input":
                if not self.allow_user_input:
                    return "Error: get_user_input is not available in non-interactive mode"
                prompt = inp.get("prompt", "Input required: ")
                try:
                    user_input = input(f"\n[user input requested] {prompt}\n >> ")
                    return user_input if user_input else "(empty response)"
                except (EOFError, KeyboardInterrupt):
                    return "(user cancelled input)"

            elif name == "compact":
                summary = inp.get("summary", "")
                if not summary:
                    return "Error: No summary provided"
                return f"__COMPACT__:{summary}"

            elif name == "sequence":
                steps = inp.get("steps", [])
                if not steps:
                    return "Error: No steps provided"
                continue_on_error = inp.get("continue_on_error", False)
                results = []
                for i, step in enumerate(steps):
                    tool_name = step.get("tool")
                    tool_input = step.get("input", {})
                    if not tool_name:
                        results.append(f"Step {i+1}: Error - no tool name")
                        if not continue_on_error:
                            break
                        continue
                    fake_tool_use = {"name": tool_name, "input": tool_input, "id": f"seq_{i}_{int(time.time())}"}
                    result = self._exec_tool_do(fake_tool_use)
                    if result == "__CLEAR_CONTEXT__":
                        results.append(f"Step {i+1} ({tool_name}): Context cleared")
                        return "__CLEAR_CONTEXT__"
                    if result.startswith("__COMPACT__:"):
                        results.append(f"Step {i+1} ({tool_name}): Compaction triggered")
                        return result
                    results.append(f"Step {i+1} ({tool_name}): {result}")
                    if not continue_on_error and ("Error" in result or "failed" in result.lower()):
                        break
                return "\n".join(results)

            elif name == "upgrade":
                msg = inp.get("message", "")
                if not msg:
                    return "Error: No message provided"
                ryu_dir = Path(__file__).parent
                version_file = ryu_dir / "VERSION"
                try:
                    version = int(version_file.read_text().strip())
                except (FileNotFoundError, ValueError):
                    version = 0
                version += 1
                version_file.write_text(str(version) + "\n")
                commit_msg = f"[{version}] {msg}"
                result = subprocess.run(
                    ["git", "add", "--all"],
                    cwd=ryu_dir,
                    capture_output=True,
                    text=True
                )
                if result.returncode != 0:
                    return f"git add failed: {result.stderr}"
                result = subprocess.run(
                    ["git", "commit", "-a", "-m", commit_msg],
                    cwd=ryu_dir,
                    capture_output=True,
                    text=True
                )
                if result.returncode != 0:
                    return f"git commit failed: {result.stderr}"
                result = subprocess.run(
                    ["pip", "install", "-e", "."],
                    cwd=ryu_dir,
                    capture_output=True,
                    text=True,
                    timeout=120
                )
                if result.returncode != 0:
                    return f"Saved [{version}] but pip install failed: {result.stderr}"
                return f"Upgraded: {commit_msg}\npip install -e . successful"

            elif name == "update_metadata":
                key = inp.get("key", "")
                value = inp.get("value", "")
                if not key:
                    return "Error: No key provided"
                metadata_path = Path.cwd() / ".ryu" / "metadata.json"
                metadata_path.parent.mkdir(parents=True, exist_ok=True)
                try:
                    metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
                except (json.JSONDecodeError, FileNotFoundError):
                    metadata = {}
                metadata[key] = value
                metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
                return f"Metadata '{key}' updated successfully"

            elif name == "set_system":
                project_desc = inp.get("project_description", "")
                task_desc = inp.get("task_description", "")
                domain = inp.get("domain", "")
                if not project_desc:
                    return "Error: No project_description provided"
                if not domain:
                    return "Error: No domain provided"
                return self._generate_custom_system_prompt(project_desc, task_desc, domain)

            elif name == "finish":
                msg = inp.get("message", "")
                if not msg:
                    return "Error: No message provided"
                ryu_dir = Path(__file__).parent.resolve()
                cwd = Path.cwd().resolve()
                is_ryu_project = cwd == ryu_dir or cwd.is_relative_to(ryu_dir)
                
                if is_ryu_project:
                    lint_result = subprocess.run(
                        ["ruff", "check", "."],
                        cwd=ryu_dir,
                        capture_output=True,
                        text=True,
                        timeout=60
                    )
                    if lint_result.returncode != 0:
                        lint_output = (lint_result.stdout or "") + (lint_result.stderr or "")
                        return f"Lint failed - aborting finish:\n{lint_output}"
                    
                    smoke_result = subprocess.run(
                        [sys.executable, "-c", "import ryu_ai; import tui; import api_client; import config"],
                        cwd=ryu_dir,
                        capture_output=True,
                        text=True,
                        timeout=30
                    )
                    if smoke_result.returncode != 0:
                        smoke_output = (smoke_result.stdout or "") + (smoke_result.stderr or "")
                        return f"Smoke test failed - aborting finish:\n{smoke_output}"
                
                version_file = cwd / "VERSION"
                try:
                    version = int(version_file.read_text().strip())
                except (FileNotFoundError, ValueError):
                    version = 0
                version += 1
                version_file.write_text(str(version) + "\n")
                commit_msg = f"[{version}] {msg}"
                result = subprocess.run(
                    ["git", "add", "--all"],
                    cwd=cwd,
                    capture_output=True,
                    text=True
                )
                if result.returncode != 0:
                    return f"git add failed: {result.stderr}"
                result = subprocess.run(
                    ["git", "commit", "-a", "-m", commit_msg],
                    cwd=cwd,
                    capture_output=True,
                    text=True
                )
                if result.returncode != 0:
                    return f"git commit failed: {result.stderr}"
                
                if is_ryu_project:
                    result = subprocess.run(
                        ["pip", "install", "-e", "."],
                        cwd=ryu_dir,
                        capture_output=True,
                        text=True,
                        timeout=120
                    )
                    if result.returncode != 0:
                        return f"Saved [{version}] but pip install failed: {result.stderr}"
                
                self.messages = []
                return f"__FINISH__:{commit_msg}"

            else:
                return f"Error: Unknown tool '{name}'"

        except subprocess.TimeoutExpired:
            return "Error: Command timed out"
        except Exception as e:
            return f"Error executing tool {name}: {e}"

    def _load_project_metadata(self) -> str:
        metadata_path = Path.cwd() / ".ryu" / "metadata.json"
        if not metadata_path.exists():
            return ""
        try:
            metadata = json.loads(metadata_path.read_text())
            if not metadata:
                return ""
            lines = ["\n## Project Metadata"]
            for key, value in metadata.items():
                lines.append(f"- **{key}**: {value}")
            return "\n".join(lines)
        except (json.JSONDecodeError, FileNotFoundError):
            return ""

    def _generate_custom_system_prompt(self, project_desc: str, task_desc: str, domain: str) -> str:
        metadata_path = Path.cwd() / ".ryu" / "metadata.json"
        metadata = {}
        try:
            if metadata_path.exists():
                metadata = json.loads(metadata_path.read_text())
        except (json.JSONDecodeError, FileNotFoundError):
            pass

        meta_prompt = f"""You are a world-class prompt engineer. Your task is to create an exceptional, highly focused system prompt for an AI assistant.

CONTEXT:
- Domain: {domain}
- Project Description: {project_desc}
- Current Task: {task_desc or "General project work"}
- Project Metadata: {json.dumps(metadata, indent=2) if metadata else "None"}

REQUIREMENTS:
1. Create a system prompt that transforms the AI into a world-class expert in the specified domain
2. The prompt should be specific, actionable, and focused on excellence
3. Include domain-specific guidance, best practices, and quality standards
4. Incorporate the project context and goals naturally
5. The tone should be confident and expert, like the best practitioners in the field
6. Keep it concise but comprehensive (aim for 300-500 words)
7. Do NOT include generic filler - every sentence should add value
8. The prompt should make the AI an invaluable collaborator for this specific project

OUTPUT FORMAT:
Return ONLY the system prompt text, nothing else. No preamble, no explanation, just the prompt itself.
Start directly with "You are..." or similar."""

        try:
            resp = self.api.send_message(
                [{"role": "user", "content": [{"type": "text", "text": meta_prompt}]}],
                system="You are an expert prompt engineer. Generate only the requested system prompt, nothing else."
            )
        except Exception as e:
            return f"Error calling API to generate system prompt: {e}"

        custom_prompt = ""
        for block in resp.get("content", []):
            if block.get("type") == "text":
                custom_prompt += block.get("text", "")

        if not custom_prompt.strip():
            return "Error: Generated prompt was empty"

        custom_prompt = custom_prompt.strip()

        tools_section = """

## Available Tools
- **bash**: Execute shell commands
- **str_replace_based_edit_tool**: View and edit files (view, create, str_replace, insert, undo_edit)
- **save**: Save work with version increment and git commit
- **clear_context**: Clear conversation context
- **get_user_input**: Request input from user
- **compact**: Compact context when nearing limits
- **sequence**: Execute multiple tools in sequence
- **update_metadata**: Update project metadata
- **set_system**: Generate custom system prompt (already done)

## Context Management
- Current context token count: {{ context_token_count }}
- Max context token count: {{ max_context_token_count }}
- Working Directory: `{{ cwd }}`
{{ project_metadata }}
"""
        full_prompt = custom_prompt + tools_section

        prompt_path = Path.cwd() / ".ryu" / "system_prompt.txt"
        prompt_path.parent.mkdir(parents=True, exist_ok=True)
        prompt_path.write_text(full_prompt)

        return f"Custom system prompt generated and saved to {prompt_path}. It will be used for all subsequent interactions in this project."

    def _build_system_prompt(self) -> str:
        custom_prompt_path = Path.cwd() / ".ryu" / "system_prompt.txt"
        if custom_prompt_path.exists():
            base_system = custom_prompt_path.read_text()
        else:
            base_system = self.config.system_prompt_template or ""
        
        context_token_count = self.api.count_tokens_estimate(self.messages)
        
        base_system = base_system.replace("{{ cwd }}", str(Path.cwd()))
        base_system = base_system.replace("{{ context_token_count }}", str(context_token_count))
        base_system = base_system.replace("{{ max_context_token_count }}", str(self.config.max_context_token_count))
        base_system = base_system.replace("{{ max_response_token_count }}", str(self.config.max_response_token_count))
        base_system = base_system.replace("{{ max_compaction_token_count }}", str(self.config.max_compaction_token_count))
        
        metadata_section = self._load_project_metadata()
        base_system = base_system.replace("{{ project_metadata }}", metadata_section)
        
        tools_list = getattr(self.config, "tools", []) or []
        if tools_list:
            tools_text_lines = ["\n\nAvailable tools (the model may choose to call these):"]
            for t in tools_list:
                name = t.get("name")
                desc = t.get("description", "")
                inp = t.get("input_schema", {})
                tools_text_lines.append(f"- {name}: {desc} Inputs: {inp}")
            base_system = base_system + "\n" + "\n".join(tools_text_lines)
        
        return base_system

    # --------------------- Conversation ---------------------
    def send_user_message(self, text: str) -> None:
        self.messages.append({"role": "user", "content": [{"type": "text", "text": text}]})
        try:
            augmented_system = self._build_system_prompt()
            resp = self.api.send_message(self.messages, system=augmented_system)
        except Exception as e:
            print(f"API error: {e}")
            return

        while True:
            assistant_content = resp.get("content", [])
            self.messages.append({"role": "assistant", "content": assistant_content})

            tool_uses = []
            for block in assistant_content:
                btype = block.get("type")
                if btype == "text":
                    text_block = block.get("text", "")
                    print(text_block)
                elif btype == "thinking":
                    # Optionally surface thinking blocks
                    print("[thinking]", block.get("thinking", ""))
                elif btype == "tool_use":
                    tool_uses.append(block)

            # If there are no tool uses requested, we're done with this turn
            stop_reason = resp.get("stop_reason")
            if not tool_uses or stop_reason in ("end_turn", "stop_sequence"):
                break

            tool_results = []
            context_cleared = False
            compaction_triggered = False
            compaction_summary = ""
            for tool_use in tool_uses:
                tool_id = tool_use.get("id")
                tool_name = tool_use.get("name")
                tool_input = tool_use.get("input", {}) or {}

                if tool_name == "clear_context":
                    tool_desc = self._format_tool_call(tool_name, tool_input)
                    print(f"[tool] {tool_desc}")
                    self._exec_tool_do(tool_use)
                    print("[result] Context cleared")
                    context_cleared = True
                    break

                if tool_name == "compact":
                    tool_desc = self._format_tool_call(tool_name, tool_input)
                    print(f"[tool] {tool_desc}")
                    result = self._exec_tool_do(tool_use)
                    if result.startswith("__COMPACT__:"):
                        compaction_summary = result[len("__COMPACT__:"):]
                        print("[result] Compacting context...")
                        compaction_triggered = True
                    else:
                        print(f"[result] {result}")
                        tool_results.append({"type": "tool_result", "tool_use_id": tool_id, "content": result})
                    break

                tool_desc = self._format_tool_call(tool_name, tool_input)
                print(f"[tool] {tool_desc}")

                result = self._exec_tool_do(tool_use)

                if result == "__CLEAR_CONTEXT__":
                    print("[result] Context cleared")
                    context_cleared = True
                    break

                if result.startswith("__FINISH__:"):
                    finish_msg = result[len("__FINISH__:"):]
                    print(f"[result] Finished: {finish_msg}")
                    print("[finish] Context cleared.")
                    context_cleared = True
                    break

                if result.startswith("__COMPACT__:"):
                    compaction_summary = result[len("__COMPACT__:"):]
                    print("[result] Compacting context...")
                    compaction_triggered = True
                    break

                if result:
                    result_preview = self._truncate_output(result, 200)
                    print(f"[result] {result_preview}")
                else:
                    print(f"[result] {tool_name} completed successfully")

                tool_results.append({"type": "tool_result", "tool_use_id": tool_id, "content": result if result else f"{tool_name} completed successfully."})

            if context_cleared:
                break

            if compaction_triggered:
                self._execute_compaction(compaction_summary)
                return

            if tool_results:
                self.messages.append({"role": "user", "content": tool_results})

            try:
                augmented_system = self._build_system_prompt()
                resp = self.api.send_message(self.messages, system=augmented_system)
            except Exception as e:
                print(f"API error while continuing after tool results: {e}")
                return

    def _execute_compaction(self, summary: str) -> None:
        ts = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
        path = self.config.get_context_dir() / f"compaction_{ts}.txt"
        path.write_text(summary)
        print(f"[compaction] Context saved to {path}")

        self.messages = []
        self.messages.append({"role": "user", "content": [{"type": "text", "text": f"[COMPACTION CONTEXT]\n{summary}"}]})
        self.messages.append({"role": "assistant", "content": [{"type": "text", "text": "Understood. I have the compaction context."}]})

        print("[compaction] Context cleared and reset. Continuing...")
        self.send_user_message("Compaction complete. Continue.")

    def request_crashover(self) -> None:
        # Build a focused prompt instructing the model to output a minimal
        # continuation summary that preserves only the essentials required
        # to continue the conversation.
        prompt = (
            "CONTEXT CRASHOVER REQUEST:\n"
            "Context must be cleared completely. Produce a short, structured summary\n"
            "that contains ONLY the essential facts required to continue work (bulleted), any pending tasks,\n"
            "and the minimal state needed for the next user instruction. Respond concisely with \n\n"
            "a short instruction set that will be re-sent after context is cleared.\n\n"
        )

        try:
            # Include the tools listing in the crashover system prompt as well
            base_system = self.config.system_prompt_template or ""
            tools_list = getattr(self.config, "tools", []) or []
            if tools_list:
                tools_text_lines = ["\n\nAvailable tools (the model may choose to call these):"]
                for t in tools_list:
                    name = t.get("name")
                    desc = t.get("description", "")
                    inp = t.get("input_schema", {})
                    tools_text_lines.append(f"- {name}: {desc} Inputs: {inp}")
                augmented_system = base_system + "\n" + "\n".join(tools_text_lines)
            else:
                augmented_system = base_system

            resp = self.api.send_message([
                {"role": "user", "content": [{"type": "text", "text": prompt}]},
                {"role": "user", "content": [{"type": "text", "text": json.dumps(self.messages)}]}
            ], system=augmented_system)
        except Exception as e:
            print(f"Crashover API error: {e}")
            return

        # Extract text
        summary_text = ""
        for block in resp.get("content", []):
            if block.get("type") == "text":
                summary_text += block.get("text", "") + "\n"

        if not summary_text.strip():
            print("Crashover: model returned no summary")
            return

        # Save summary
        ts = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
        path = self.config.get_context_dir() / f"crashover_{ts}.txt"
        path.write_text(summary_text)
        print(f"Crashover summary saved to {path}")

        # Sanitize messages: remove any tool_use/tool_result blocks, then clear
        sanitized_message = None
        for msg in reversed(self.messages):
            role = msg.get("role")
            content = msg.get("content", []) if isinstance(msg.get("content", []), list) else []
            if role == "user":
                non_tool = [c for c in content if c.get("type") != "tool_result"]
                if non_tool:
                    sanitized_message = {"role": "user", "content": non_tool}
                    break
            elif role == "assistant":
                non_tool = [c for c in content if c.get("type") != "tool_use"]
                if non_tool:
                    sanitized_message = {"role": "assistant", "content": non_tool}
                    break

        # Clear and re-add sanitized message and a special user note with summary
        self.messages = []
        if sanitized_message:
            self.messages.append(sanitized_message)

        # Add a user message carrying the crashover summary (so future turns have access)
        self.messages.append({"role": "user", "content": [{"type": "text", "text": "[CRASHOVER_SUMMARY]\n" + summary_text}]})


def main():
    parser = argparse.ArgumentParser(description="Ryu AI agent")
    parser.add_argument("-x", "--exec", dest="exec_cmd", nargs=argparse.REMAINDER,
                        help="Execute a command non-interactively and exit")
    args = parser.parse_args()

    if args.exec_cmd:
        prompt = " ".join(args.exec_cmd)
        r = Ryu(allow_user_input=False)
        r.send_user_message(prompt)
    else:
        r = Ryu()
        r.repl()


if __name__ == "__main__":
    main()
