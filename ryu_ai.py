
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
    proxy_subdomains: list[str] = field(default_factory=list)
    current_proxy_index: int = 0
    model: str = ""
    max_tokens: int = 0
    max_context_token_count: int = 0
    max_response_token_count: int = 0
    max_compaction_token_count: int = 0
    data_root: Path = field(default_factory=lambda: Path.cwd() / ".ryu")
    system_prompt_template: str = ""
    planner_prompt_template: str = ""
    tools: list[dict[str, Any]] = field(default_factory=list)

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
        system_template = package_templates / "system_prompt.jinja"
        if system_template.exists():
            cfg.system_prompt_template = system_template.read_text()
        planner_template = package_templates / "planner_prompt.jinja"
        if planner_template.exists():
            cfg.planner_prompt_template = planner_template.read_text()

        package_tools = Path(__file__).parent / "tools.json"
        if package_tools.exists():
            try:
                cfg.tools = json.loads(package_tools.read_text())
            except Exception:
                cfg.tools = []

        return cfg


class APIClient:
    MAX_429_RETRIES_PER_SUBDOMAIN = 1
    MAX_503_RETRIES = 3
    RETRY_503_SLEEP = 30
    MAX_CONNECT_RETRIES = 5
    CONNECT_RETRY_BACKOFF = [2, 3, 5, 8, 10]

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

        num_subdomains = len(self.config.proxy_subdomains)
        max_429_total = num_subdomains * self.MAX_429_RETRIES_PER_SUBDOMAIN
        retries_429 = 0
        retries_503 = 0
        retries_connect = 0

        timeout = httpx.Timeout(connect=15.0, read=120.0, write=15.0, pool=15.0)
        with httpx.Client(timeout=timeout) as client:
            while True:
                proxy_url = self.config.get_proxy_url()
                try:
                    resp = client.post(proxy_url, json=payload, headers={"Content-Type": "application/json"})
                except httpx.ConnectError as e:
                    retries_connect += 1
                    if retries_connect >= self.MAX_CONNECT_RETRIES:
                        raise Exception(
                            f"Connection failed after {retries_connect} retries to {proxy_url}: {e}\n"
                            "Check that the proxy host is reachable and DNS resolves correctly."
                        ) from e
                    sleep_time = self.CONNECT_RETRY_BACKOFF[min(retries_connect - 1, len(self.CONNECT_RETRY_BACKOFF) - 1)]
                    new_url = self.config.rotate_proxy()
                    print(f"[timeout] Connection error ({retries_connect}/{self.MAX_CONNECT_RETRIES}) rotating to {new_url}, retry in {sleep_time}s")
                    time.sleep(sleep_time)
                    continue
                except httpx.TimeoutException as e:
                    retries_connect += 1
                    timeout_type = type(e).__name__
                    if retries_connect >= self.MAX_CONNECT_RETRIES:
                        raise Exception(
                            f"{timeout_type} after {retries_connect} retries to {proxy_url}: {e}\n"
                            "The server may be overloaded or unreachable."
                        ) from e
                    sleep_time = self.CONNECT_RETRY_BACKOFF[min(retries_connect - 1, len(self.CONNECT_RETRY_BACKOFF) - 1)]
                    new_url = self.config.rotate_proxy()
                    print(f"[timeout] {timeout_type} ({retries_connect}/{self.MAX_CONNECT_RETRIES}) rotating to {new_url}, retry in {sleep_time}s")
                    time.sleep(sleep_time)
                    continue
                except httpx.NetworkError as e:
                    retries_connect += 1
                    if retries_connect >= self.MAX_CONNECT_RETRIES:
                        raise Exception(
                            f"Network error after {retries_connect} retries to {proxy_url}: {e}\n"
                            "Check your network connection."
                        ) from e
                    sleep_time = self.CONNECT_RETRY_BACKOFF[min(retries_connect - 1, len(self.CONNECT_RETRY_BACKOFF) - 1)]
                    new_url = self.config.rotate_proxy()
                    print(f"[timeout] Network error ({retries_connect}/{self.MAX_CONNECT_RETRIES}) rotating to {new_url}, retry in {sleep_time}s")
                    time.sleep(sleep_time)
                    continue

                # Reset connection retry counter on successful HTTP response
                retries_connect = 0

                if resp.status_code == 200:
                    return resp.json()
                
                if resp.status_code == 429:
                    retries_429 += 1
                    if retries_429 >= max_429_total:
                        detail = resp.text[:500] if resp.text else "(empty)"
                        raise Exception(f"API error 429 after {retries_429} retries across all subdomains: {detail}")
                    old_url = proxy_url
                    new_url = self.config.rotate_proxy()
                    print(f"[retry] 429 from {old_url}, rotating to {new_url}")
                    continue
                
                if resp.status_code == 503:
                    retries_503 += 1
                    if retries_503 >= self.MAX_503_RETRIES:
                        detail = resp.text[:500] if resp.text else "(empty)"
                        raise Exception(f"API error 503 after {retries_503} retries: {detail}")
                    print(f"[retry] 503 from {proxy_url}, sleeping {self.RETRY_503_SLEEP}s...")
                    time.sleep(self.RETRY_503_SLEEP)
                    continue
                
                detail = resp.text[:500] if resp.text else "(empty)"
                raise Exception(f"API error {resp.status_code}: {detail}")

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
        self.system_mode: str = self._detect_initial_mode()
        self.config.ensure_dirs()

    def _detect_initial_mode(self) -> str:
        mode_path = Path.cwd() / ".ryu" / "system_mode.txt"
        if mode_path.exists():
            content = mode_path.read_text().strip()
            if content.startswith("custom:"):
                return "custom"
        custom_prompt_path = Path.cwd() / ".ryu" / "system_prompt.txt"
        if custom_prompt_path.exists():
            return "custom"
        return "code"

    def get_system_mode(self) -> str:
        return self.system_mode

    def get_system_mode_display(self) -> str:
        mode_path = Path.cwd() / ".ryu" / "system_mode.txt"
        if self.system_mode == "custom" and mode_path.exists():
            content = mode_path.read_text().strip()
            if content.startswith("custom:"):
                domain = content[7:][:12]
                return f"custom:{domain}"
        return self.system_mode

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
        if name == "task_create":
            task_id = inp.get("task_id", "auto")
            title = inp.get("title", "")
            priority = inp.get("priority", "medium")
            if len(title) > 40:
                title = title[:37] + "..."
            pri_marker = f" [{priority}]" if priority != "medium" else ""
            return f"task_create: {task_id} - {title}{pri_marker}"
        elif name == "task_list":
            parent_id = inp.get("parent_id", "")
            show_all = inp.get("show_all", False)
            all_marker = " (all)" if show_all else ""
            return f"task_list: {parent_id if parent_id else '(top)'}{all_marker}"
        elif name == "task_get":
            return f"task_get: {inp.get('task_id', '')}"
        elif name == "task_update":
            return f"task_update: {inp.get('task_id', '')}"
        elif name == "task_delete":
            return f"task_delete: {inp.get('task_id', '')}"
        elif name == "task_complete":
            return f"task_complete: {inp.get('task_id', '')}"
        elif name == "task_next":
            return "task_next"
        elif name == "task_expand":
            return f"task_expand: {inp.get('task_id', '')}"
        elif name == "focus_task":
            task_id = inp.get("task_id", "")
            files = inp.get("include_files", [])
            if files:
                return f"focus_task: {task_id} +{len(files)} files"
            return f"focus_task: {task_id}"
        elif name == "multi_file_read":
            files = inp.get("files", [])
            paths = [f.get("path", "?") for f in files]
            if len(paths) <= 3:
                return f"multi_file_read: {', '.join(paths)}"
            return f"multi_file_read: {len(paths)} files"
        elif name == "multi_file_edit":
            edits = inp.get("edits", [])
            paths = list(dict.fromkeys(e.get("path", "?") for e in edits))
            if len(paths) <= 3:
                return f"multi_file_edit: {len(edits)} edits in {', '.join(paths)}"
            return f"multi_file_edit: {len(edits)} edits in {len(paths)} files"
        elif name == "bash":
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
                if result.startswith("__FOCUS__:"):
                    results.append(f"{tool_name}: Focus triggered")
                    return result
                if result.startswith("__FINISH__:"):
                    results.append(f"{tool_name}: Finish triggered")
                    return result
                results.append(f"{tool_name}: {result}")
                if "Error" in result or "failed" in result.lower():
                    break
            return "\n".join(results)
        else:
            return f"Error: Unknown composed type '{comp_type}'"

    def _get_tasks_dir(self) -> Path:
        tasks_dir = Path.cwd() / ".ryu" / "tasks"
        tasks_dir.mkdir(parents=True, exist_ok=True)
        return tasks_dir

    def _validate_task_id(self, task_id: str) -> bool:
        import re
        return bool(re.match(r'^\d+(-\d+)*$', task_id))

    def _parse_task_file(self, path: Path) -> dict[str, Any]:
        content = path.read_text()
        try:
            task = yaml.safe_load(content) or {}
        except yaml.YAMLError:
            task = {}
        task["id"] = path.stem
        task.setdefault("title", "Untitled")
        task.setdefault("status", "pending")
        task.setdefault("atomic", False)
        task.setdefault("priority", "medium")
        task.setdefault("blocked_by", [])
        task.setdefault("description", "")
        task.setdefault("result", "")
        task.setdefault("created_at", "")
        task.setdefault("updated_at", "")
        return task

    def _write_task_file(self, task_id: str, title: str, description: str, 
                         atomic: bool = False, status: str = "pending", result: str = "",
                         priority: str = "medium", blocked_by: list[str] | None = None,
                         created_at: str | None = None, updated_at: str | None = None) -> Path:
        tasks_dir = self._get_tasks_dir()
        path = tasks_dir / f"{task_id}.task"
        now = datetime.now().isoformat(timespec='seconds')
        task_data = {
            "title": title,
            "status": status,
            "atomic": atomic,
            "priority": priority,
            "blocked_by": blocked_by or [],
            "created_at": created_at or now,
            "updated_at": now,
            "result": result,
            "description": description,
        }
        path.write_text(yaml.dump(task_data, default_flow_style=False, sort_keys=False, allow_unicode=True))
        return path

    def _get_next_task_id(self, parent_id: str | None = None) -> str:
        tasks_dir = self._get_tasks_dir()
        if parent_id:
            prefix = f"{parent_id}-"
            existing = [f.stem for f in tasks_dir.glob(f"{prefix}*.task") if "-" not in f.stem[len(prefix):]]
            if not existing:
                return f"{parent_id}-1"
            nums = []
            for e in existing:
                try:
                    nums.append(int(e[len(prefix):]))
                except ValueError:
                    pass
            return f"{parent_id}-{max(nums) + 1 if nums else 1}"
        else:
            existing = [f.stem for f in tasks_dir.glob("*.task") if "-" not in f.stem]
            if not existing:
                return "1"
            nums = []
            for e in existing:
                try:
                    nums.append(int(e))
                except ValueError:
                    pass
            return str(max(nums) + 1 if nums else 1)

    def _get_child_tasks(self, parent_id: str) -> list[dict[str, Any]]:
        tasks_dir = self._get_tasks_dir()
        prefix = f"{parent_id}-"
        children = []
        for f in tasks_dir.glob(f"{prefix}*.task"):
            suffix = f.stem[len(prefix):]
            if "-" not in suffix:
                children.append(self._parse_task_file(f))
        return sorted(children, key=lambda t: int(t["id"].split("-")[-1]) if t["id"].split("-")[-1].isdigit() else 0)

    def _get_all_descendants(self, parent_id: str) -> list[dict[str, Any]]:
        descendants = []
        children = self._get_child_tasks(parent_id)
        for child in children:
            descendants.append(child)
            descendants.extend(self._get_all_descendants(child["id"]))
        return descendants

    def _update_parent_status(self, task_id: str) -> None:
        parts = task_id.split("-")
        if len(parts) <= 1:
            return
        parent_id = "-".join(parts[:-1])
        tasks_dir = self._get_tasks_dir()
        parent_path = tasks_dir / f"{parent_id}.task"
        if not parent_path.exists():
            return
        children = self._get_child_tasks(parent_id)
        if children and all(c.get("status") == "complete" for c in children):
            parent = self._parse_task_file(parent_path)
            self._write_task_file(
                parent_id, parent.get("title", ""), parent.get("description", ""),
                parent.get("atomic", False), "complete", "All subtasks complete",
                parent.get("priority", "medium"), parent.get("blocked_by", []),
                parent.get("created_at")
            )
            self._update_parent_status(parent_id)

    def _is_task_blocked(self, task: dict[str, Any]) -> tuple[bool, list[str]]:
        blocked_by = task.get("blocked_by", [])
        if not blocked_by:
            return False, []
        tasks_dir = self._get_tasks_dir()
        blocking = []
        for blocker_id in blocked_by:
            blocker_path = tasks_dir / f"{blocker_id}.task"
            if blocker_path.exists():
                blocker = self._parse_task_file(blocker_path)
                if blocker.get("status") != "complete":
                    blocking.append(blocker_id)
        return len(blocking) > 0, blocking

    def _find_next_atomic_task(self, parent_id: str | None = None) -> dict[str, Any] | None:
        tasks_dir = self._get_tasks_dir()
        if parent_id:
            children = self._get_child_tasks(parent_id)
        else:
            top_level = [f for f in tasks_dir.glob("*.task") if "-" not in f.stem]
            children = sorted([self._parse_task_file(f) for f in top_level], 
                             key=lambda t: int(t["id"]) if t["id"].isdigit() else 0)
        
        priority_order = {"high": 0, "medium": 1, "low": 2}
        children = sorted(children, key=lambda t: priority_order.get(t.get("priority", "medium"), 1))
        
        for child in children:
            if child.get("status") == "complete":
                continue
            is_blocked, _ = self._is_task_blocked(child)
            if is_blocked:
                continue
            if child.get("atomic"):
                return child
            subtask = self._find_next_atomic_task(child["id"])
            if subtask:
                return subtask
        return None

    def _exec_tool_do(self, tool_use: dict[str, Any]) -> str:
        """Execute a tool_use dict coming from the model and return a string result."""
        name = tool_use.get("name")
        inp = tool_use.get("input", {}) or {}

        tool_def = self._get_tool_def(name)
        if tool_def and "composed" in tool_def:
            return self._exec_composed_tool(tool_def, inp)

        try:
            if name == "task_create":
                task_id = inp.get("task_id", "auto")
                title = inp.get("title", "")
                description = inp.get("description", "")
                atomic = inp.get("atomic", False)
                priority = inp.get("priority", "medium")
                blocked_by = inp.get("blocked_by", [])
                if not title:
                    return "Error: No title provided"
                if not description:
                    return "Error: No description provided"
                if priority not in ("high", "medium", "low"):
                    return "Error: priority must be 'high', 'medium', or 'low'"
                if task_id == "auto":
                    task_id = self._get_next_task_id()
                elif "-" in task_id:
                    parts = task_id.split("-")
                    if parts[-1] == "auto":
                        parent_id = "-".join(parts[:-1])
                        if not self._validate_task_id(parent_id):
                            return f"Error: Invalid parent task ID format: {parent_id}"
                        task_id = self._get_next_task_id(parent_id)
                    elif not self._validate_task_id(task_id):
                        return f"Error: Invalid task ID format: {task_id}"
                elif task_id != "auto" and not self._validate_task_id(task_id):
                    return f"Error: Invalid task ID format: {task_id}"
                if blocked_by:
                    tasks_dir = self._get_tasks_dir()
                    for blocker_id in blocked_by:
                        if not self._validate_task_id(blocker_id):
                            return f"Error: Invalid blocker ID format: {blocker_id}"
                        if not (tasks_dir / f"{blocker_id}.task").exists():
                            return f"Error: Blocker task {blocker_id} does not exist"
                path = self._write_task_file(task_id, title, description, atomic, "pending", "", priority, blocked_by)
                return f"Task created: {task_id} - {title} [{priority}]\nPath: {path}"

            elif name == "task_list":
                parent_id = inp.get("parent_id")
                show_all = inp.get("show_all", False)
                tasks_dir = self._get_tasks_dir()
                if parent_id:
                    if not self._validate_task_id(parent_id):
                        return f"Error: Invalid task ID format: {parent_id}"
                    children = self._get_child_tasks(parent_id)
                    if not children:
                        return f"No subtasks found for {parent_id}"
                    lines = [f"Subtasks of {parent_id}:"]
                else:
                    top_level = [f for f in tasks_dir.glob("*.task") if "-" not in f.stem]
                    children = sorted([self._parse_task_file(f) for f in top_level],
                                     key=lambda t: int(t["id"]) if t["id"].isdigit() else 0)
                    if not children:
                        return "No tasks found"
                    lines = ["Tasks:"]
                priority_order = {"high": 0, "medium": 1, "low": 2}
                children = sorted(children, key=lambda t: priority_order.get(t.get("priority", "medium"), 1))
                for t in children:
                    if not show_all and t.get("status") == "complete":
                        continue
                    status_marker = "✓" if t.get("status") == "complete" else "○"
                    is_blocked, blockers = self._is_task_blocked(t)
                    if is_blocked:
                        status_marker = "⊘"
                    atomic_marker = " [atomic]" if t.get("atomic") else ""
                    priority_marker = f" [{t.get('priority', 'medium')}]" if t.get("priority") != "medium" else ""
                    subtask_count = len(self._get_child_tasks(t["id"]))
                    subtask_info = f" ({subtask_count} subtasks)" if subtask_count > 0 else ""
                    blocked_info = f" ⊘blocked:{','.join(blockers)}" if is_blocked else ""
                    lines.append(f"  {status_marker} {t['id']}: {t.get('title', 'Untitled')}{atomic_marker}{priority_marker}{subtask_info}{blocked_info}")
                if not show_all:
                    lines.append("\n  (use show_all=true to see completed tasks)")
                return "\n".join(lines)

            elif name == "task_get":
                task_id = inp.get("task_id", "")
                if not task_id:
                    return "Error: No task_id provided"
                if not self._validate_task_id(task_id):
                    return f"Error: Invalid task ID format: {task_id}"
                tasks_dir = self._get_tasks_dir()
                path = tasks_dir / f"{task_id}.task"
                if not path.exists():
                    return f"Error: Task {task_id} not found"
                task = self._parse_task_file(path)
                children = self._get_child_tasks(task_id)
                is_blocked, blockers = self._is_task_blocked(task)
                lines = [
                    f"Task: {task_id}",
                    f"Title: {task.get('title', 'Untitled')}",
                    f"Status: {task.get('status', 'pending')}" + (" (BLOCKED by: " + ", ".join(blockers) + ")" if is_blocked else ""),
                    f"Priority: {task.get('priority', 'medium')}",
                    f"Atomic: {task.get('atomic', False)}",
                    f"Created: {task.get('created_at', 'unknown')}",
                    f"Updated: {task.get('updated_at', 'unknown')}",
                ]
                if task.get("blocked_by"):
                    lines.append(f"Blocked by: {', '.join(task.get('blocked_by', []))}")
                if task.get("result"):
                    lines.append(f"Result: {task.get('result')}")
                lines.append(f"\nDescription:\n{task.get('description', '')}")
                if children:
                    lines.append(f"\nSubtasks ({len(children)}):")
                    for c in children:
                        status_marker = "✓" if c.get("status") == "complete" else "○"
                        lines.append(f"  {status_marker} {c['id']}: {c.get('title', 'Untitled')}")
                return "\n".join(lines)

            elif name == "task_update":
                task_id = inp.get("task_id", "")
                if not task_id:
                    return "Error: No task_id provided"
                if not self._validate_task_id(task_id):
                    return f"Error: Invalid task ID format: {task_id}"
                tasks_dir = self._get_tasks_dir()
                path = tasks_dir / f"{task_id}.task"
                if not path.exists():
                    return f"Error: Task {task_id} not found"
                task = self._parse_task_file(path)
                title = inp.get("title", task.get("title", ""))
                description = inp.get("description", task.get("description", ""))
                atomic = inp.get("atomic", task.get("atomic", False))
                priority = inp.get("priority", task.get("priority", "medium"))
                blocked_by = inp.get("blocked_by", task.get("blocked_by", []))
                if priority not in ("high", "medium", "low"):
                    return "Error: priority must be 'high', 'medium', or 'low'"
                if blocked_by:
                    for blocker_id in blocked_by:
                        if not self._validate_task_id(blocker_id):
                            return f"Error: Invalid blocker ID format: {blocker_id}"
                        if blocker_id == task_id:
                            return "Error: Task cannot block itself"
                        if not (tasks_dir / f"{blocker_id}.task").exists():
                            return f"Error: Blocker task {blocker_id} does not exist"
                self._write_task_file(
                    task_id, title, description, atomic,
                    task.get("status", "pending"), task.get("result", ""),
                    priority, blocked_by, task.get("created_at")
                )
                changes = []
                if inp.get("title") and inp.get("title") != task.get("title"):
                    changes.append("title")
                if inp.get("description") and inp.get("description") != task.get("description"):
                    changes.append("description")
                if "atomic" in inp and inp.get("atomic") != task.get("atomic"):
                    changes.append("atomic")
                if inp.get("priority") and inp.get("priority") != task.get("priority"):
                    changes.append("priority")
                if "blocked_by" in inp:
                    changes.append("blocked_by")
                return f"Task {task_id} updated: {', '.join(changes) if changes else 'no changes'}"

            elif name == "task_delete":
                task_id = inp.get("task_id", "")
                delete_children = inp.get("delete_children", False)
                if not task_id:
                    return "Error: No task_id provided"
                if not self._validate_task_id(task_id):
                    return f"Error: Invalid task ID format: {task_id}"
                tasks_dir = self._get_tasks_dir()
                path = tasks_dir / f"{task_id}.task"
                if not path.exists():
                    return f"Error: Task {task_id} not found"
                children = self._get_child_tasks(task_id)
                if children and not delete_children:
                    return f"Error: Task {task_id} has {len(children)} subtasks. Use delete_children=true to delete them too."
                deleted = [task_id]
                if delete_children:
                    descendants = self._get_all_descendants(task_id)
                    for d in descendants:
                        d_path = tasks_dir / f"{d['id']}.task"
                        if d_path.exists():
                            d_path.unlink()
                            deleted.append(d["id"])
                path.unlink()
                return f"Deleted {len(deleted)} task(s): {', '.join(deleted)}"

            elif name == "task_complete":
                task_id = inp.get("task_id", "")
                result = inp.get("result", "")
                if not task_id:
                    return "Error: No task_id provided"
                if not self._validate_task_id(task_id):
                    return f"Error: Invalid task ID format: {task_id}"
                tasks_dir = self._get_tasks_dir()
                path = tasks_dir / f"{task_id}.task"
                if not path.exists():
                    return f"Error: Task {task_id} not found"
                task = self._parse_task_file(path)
                children = self._get_child_tasks(task_id)
                if children and not all(c.get("status") == "complete" for c in children):
                    return f"Error: Task {task_id} has incomplete subtasks. Complete those first."
                is_blocked, blockers = self._is_task_blocked(task)
                if is_blocked:
                    return f"Error: Task {task_id} is blocked by: {', '.join(blockers)}"
                self._write_task_file(
                    task_id, task.get("title", ""), task.get("description", ""),
                    task.get("atomic", False), "complete", result,
                    task.get("priority", "medium"), task.get("blocked_by", []),
                    task.get("created_at")
                )
                self._update_parent_status(task_id)
                return f"Task {task_id} marked complete" + (f": {result}" if result else "")

            elif name == "task_next":
                task = self._find_next_atomic_task()
                if not task:
                    return "No pending atomic tasks found. Use task_list to see all tasks."
                lines = [
                    f"Next task: {task['id']}",
                    f"Title: {task.get('title', 'Untitled')}",
                    f"Priority: {task.get('priority', 'medium')}",
                    f"Atomic: {task.get('atomic', False)}",
                    f"\nDescription:\n{task.get('description', '')}"
                ]
                return "\n".join(lines)

            elif name == "task_expand":
                task_id = inp.get("task_id", "")
                if not task_id:
                    return "Error: No task_id provided"
                if not self._validate_task_id(task_id):
                    return f"Error: Invalid task ID format: {task_id}"
                tasks_dir = self._get_tasks_dir()
                path = tasks_dir / f"{task_id}.task"
                if not path.exists():
                    return f"Error: Task {task_id} not found"
                task = self._parse_task_file(path)
                if task.get("atomic"):
                    return f"Error: Task {task_id} is atomic. Set atomic=false first to expand it."
                children = self._get_child_tasks(task_id)
                if children:
                    return f"Error: Task {task_id} already has {len(children)} subtasks."
                return self._expand_task_with_ai(task)

            elif name == "focus_task":
                task_id = inp.get("task_id", "")
                include_files = inp.get("include_files", [])
                additional_context = inp.get("additional_context", "")
                if not task_id:
                    return "Error: No task_id provided"
                if not self._validate_task_id(task_id):
                    return f"Error: Invalid task ID format: {task_id}"
                tasks_dir = self._get_tasks_dir()
                path = tasks_dir / f"{task_id}.task"
                if not path.exists():
                    return f"Error: Task {task_id} not found"
                return self._focus_task(task_id, include_files, additional_context)

            elif name == "multi_file_read":
                files = inp.get("files", [])
                if not files:
                    return "Error: No files provided"
                results = []
                for entry in files:
                    fpath = entry.get("path", "")
                    view_range = entry.get("view_range")
                    p = Path(fpath).expanduser()
                    if not p.exists():
                        results.append(f"--- {fpath} ---\nError: '{p}' does not exist")
                        continue
                    try:
                        content = p.read_text()
                        if view_range and len(view_range) == 2:
                            lines = content.splitlines()
                            start = max(1, view_range[0]) - 1
                            end = min(len(lines), view_range[1])
                            content = "\n".join(lines[start:end])
                        results.append(f"--- {fpath} ---\n{content}")
                    except Exception as e:
                        results.append(f"--- {fpath} ---\nError reading: {e}")
                return "\n\n".join(results)

            elif name == "multi_file_edit":
                edits = inp.get("edits", [])
                if not edits:
                    return "Error: No edits provided"
                continue_on_error = inp.get("continue_on_error", False)
                results = []
                for i, edit in enumerate(edits):
                    fpath = edit.get("path", "")
                    old_str = edit.get("old_str", "")
                    new_str = edit.get("new_str", "")
                    p = Path(fpath).expanduser()
                    if not p.exists():
                        msg = f"Edit {i+1} ({fpath}): Error - file does not exist"
                        results.append(msg)
                        if not continue_on_error:
                            break
                        continue
                    try:
                        content = p.read_text()
                        count = content.count(old_str)
                        if count == 0:
                            msg = f"Edit {i+1} ({fpath}): Error - string not found"
                            results.append(msg)
                            if not continue_on_error:
                                break
                            continue
                        if count > 1:
                            msg = f"Edit {i+1} ({fpath}): Error - string appears {count} times, must be unique"
                            results.append(msg)
                            if not continue_on_error:
                                break
                            continue
                        if not hasattr(self, "_undo_history"):
                            self._undo_history = {}
                        if str(p) not in self._undo_history:
                            self._undo_history[str(p)] = []
                        self._undo_history[str(p)].append(content)
                        new_content = content.replace(old_str, new_str, 1)
                        p.write_text(new_content)
                        results.append(f"Edit {i+1} ({fpath}): OK")
                    except Exception as e:
                        msg = f"Edit {i+1} ({fpath}): Error - {e}"
                        results.append(msg)
                        if not continue_on_error:
                            break
                return "\n".join(results)

            elif name == "bash":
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
                    if result.startswith("__FOCUS__:"):
                        results.append(f"Step {i+1} ({tool_name}): Focus triggered")
                        return result
                    if result.startswith("__FINISH__:"):
                        results.append(f"Step {i+1} ({tool_name}): Finish triggered")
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
                        [sys.executable, "-c", "import ryu_ai; import tui"],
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

    def _expand_task_with_ai(self, task: dict[str, Any]) -> str:
        task_id = task["id"]
        title = task.get("title", "Untitled")
        description = task.get("description", "")
        
        expand_prompt = f"""You are a task decomposition expert. Break down the following task into 3-7 atomic subtasks.

TASK TO DECOMPOSE:
- ID: {task_id}
- Title: {title}
- Description:
{description}

REQUIREMENTS:
1. Each subtask should be atomic (completable in one focused work session)
2. Subtasks should be in logical order (dependencies flow naturally)
3. Each subtask needs a clear, actionable title (max 80 chars)
4. Each subtask needs a description explaining what to do and what "done" looks like
5. If a subtask depends on another, note it in the description

OUTPUT FORMAT (YAML):
Return ONLY valid YAML, nothing else. Format:
```yaml
subtasks:
  - title: "First subtask title"
    description: "What to do and definition of done"
    atomic: true
  - title: "Second subtask title"  
    description: "What to do and definition of done"
    atomic: true
```"""

        try:
            resp = self.api.send_message(
                [{"role": "user", "content": [{"type": "text", "text": expand_prompt}]}],
                system="You are a task decomposition expert. Output only valid YAML as requested."
            )
        except Exception as e:
            return f"Error calling API for task expansion: {e}"

        response_text = ""
        for block in resp.get("content", []):
            if block.get("type") == "text":
                response_text += block.get("text", "")

        yaml_match = response_text
        if "```yaml" in response_text:
            yaml_match = response_text.split("```yaml")[1].split("```")[0]
        elif "```" in response_text:
            yaml_match = response_text.split("```")[1].split("```")[0]

        try:
            parsed = yaml.safe_load(yaml_match)
            subtasks = parsed.get("subtasks", [])
        except yaml.YAMLError as e:
            return f"Error parsing AI response as YAML: {e}\n\nRaw response:\n{response_text}"

        if not subtasks:
            return "Error: AI generated no subtasks"

        created = []
        for i, st in enumerate(subtasks, 1):
            st_title = st.get("title", f"Subtask {i}")
            st_desc = st.get("description", "")
            st_atomic = st.get("atomic", True)
            st_id = f"{task_id}-{i}"
            self._write_task_file(st_id, st_title, st_desc, st_atomic)
            created.append(f"  {st_id}: {st_title}")

        return f"Task {task_id} expanded into {len(created)} subtasks:\n" + "\n".join(created)

    def _focus_task(self, task_id: str, include_files: list[str] | None = None, additional_context: str = "") -> str:
        tasks_dir = self._get_tasks_dir()
        path = tasks_dir / f"{task_id}.task"
        task = self._parse_task_file(path)

        sections = []

        sections.append(f"## Focused Task: {task_id}")
        sections.append(f"**Title:** {task.get('title', 'Untitled')}")
        sections.append(f"**Priority:** {task.get('priority', 'medium')}")
        sections.append(f"**Status:** {task.get('status', 'pending')}")
        if task.get("blocked_by"):
            sections.append(f"**Blocked by:** {', '.join(task.get('blocked_by', []))}")
        sections.append(f"\n**Description:**\n{task.get('description', '')}")

        parent_parts = task_id.split("-")
        if len(parent_parts) > 1:
            parent_id = "-".join(parent_parts[:-1])
            parent_path = tasks_dir / f"{parent_id}.task"
            if parent_path.exists():
                parent = self._parse_task_file(parent_path)
                sections.append(f"\n## Parent Task: {parent_id}")
                sections.append(f"**Title:** {parent.get('title', 'Untitled')}")
                sections.append(f"**Description:**\n{parent.get('description', '')}")

        children = self._get_child_tasks(task_id)
        if children:
            sections.append(f"\n## Subtasks of {task_id}:")
            for c in children:
                status = "✓" if c.get("status") == "complete" else "○"
                sections.append(f"  {status} {c['id']}: {c.get('title', 'Untitled')}")

        siblings = []
        if len(parent_parts) > 1:
            parent_id = "-".join(parent_parts[:-1])
            siblings = self._get_child_tasks(parent_id)
        else:
            top_level = [f for f in tasks_dir.glob("*.task") if "-" not in f.stem]
            siblings = sorted([self._parse_task_file(f) for f in top_level],
                            key=lambda t: int(t["id"]) if t["id"].isdigit() else 0)
        if siblings:
            other = [s for s in siblings if s["id"] != task_id]
            if other:
                sections.append("\n## Sibling Tasks:")
                for s in other:
                    status = "✓" if s.get("status") == "complete" else "○"
                    sections.append(f"  {status} {s['id']}: {s.get('title', 'Untitled')}")

        metadata = self._load_project_metadata()
        if metadata:
            sections.append(metadata)

        if include_files:
            sections.append("\n## Included Files:")
            for fpath in include_files:
                p = Path(fpath).expanduser()
                if not p.exists():
                    sections.append(f"\n### {fpath}\nError: file does not exist")
                    continue
                try:
                    content = p.read_text()
                    if len(content) > 50000:
                        content = content[:50000] + f"\n... (truncated, {len(content)} total chars)"
                    sections.append(f"\n### {fpath}\n```\n{content}\n```")
                except Exception as e:
                    sections.append(f"\n### {fpath}\nError reading: {e}")

        if additional_context:
            sections.append(f"\n## Additional Context:\n{additional_context}")

        summary = "\n".join(sections)

        self.messages = []
        self.messages.append({"role": "user", "content": [{"type": "text", "text": f"[TASK FOCUS CONTEXT]\n{summary}"}]})
        self.messages.append({"role": "assistant", "content": [{"type": "text", "text": f"Context reset. I'm now focused on task {task_id}: {task.get('title', 'Untitled')}. I have the task description, project metadata, and any included files loaded. Ready to proceed."}]})

        return f"__FOCUS__:{task_id}"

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

        mode_path = Path.cwd() / ".ryu" / "system_mode.txt"
        mode_path.write_text(f"custom:{domain}")

        self.system_mode = "custom"

        return f"Custom system prompt generated and saved to {prompt_path}. It will be used for all subsequent interactions in this project."

    def _build_system_prompt(self) -> str:
        custom_prompt_path = Path.cwd() / ".ryu" / "system_prompt.txt"
        
        is_first_message = len(self.messages) <= 1
        
        if custom_prompt_path.exists():
            base_system = custom_prompt_path.read_text()
            self.system_mode = "custom"
        elif is_first_message and self.config.planner_prompt_template:
            base_system = self.config.planner_prompt_template
            self.system_mode = "plan"
        else:
            base_system = self.config.system_prompt_template or ""
            self.system_mode = "code"
        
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
            if not tool_uses:
                break
            if stop_reason in ("end_turn", "stop_sequence"):
                self.messages[-1] = {"role": "assistant", "content": [b for b in assistant_content if b.get("type") != "tool_use"]}
                if not self.messages[-1]["content"]:
                    self.messages[-1] = {"role": "assistant", "content": [{"type": "text", "text": ""}]}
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

                if result.startswith("__FOCUS__:"):
                    focus_task_id = result[len("__FOCUS__:"):]
                    print(f"[result] Context reset, focused on task {focus_task_id}")
                    self.send_user_message(f"Context focused on task {focus_task_id}. Continue working on this task.")
                    return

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

            result_ids = {r["tool_use_id"] for r in tool_results}
            for tu in tool_uses:
                if tu["id"] not in result_ids:
                    tool_results.append({"type": "tool_result", "tool_use_id": tu["id"], "content": "Skipped."})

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
