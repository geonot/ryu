"""Ryu AI agent — slim orchestrator that delegates to extracted modules."""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any, List

import yaml

from .backends import Backend, GoogleBackend, OpenRouterBackend, create_backend
from .config import BACKEND_NAMES, MODEL_ALIASES, PROJECT_TYPE_PRESETS, Config
from .context import ContextManager
from .tools import ToolExecutor

log = logging.getLogger("ryu")


class Ryu:
    def __init__(self, config_path: Path | None = None, allow_user_input: bool = True):
        self.config = Config.load(config_path)
        self.allow_user_input = allow_user_input
        if not allow_user_input:
            self.config.tools = [t for t in self.config.tools if t.get("name") != "get_user_input"]
        self.api: Backend = create_backend(self.config)
        self.messages: List[dict[str, Any]] = []
        self._undo_history: dict[str, list[str]] = {}
        self.system_mode: str = "code"
        self.context_mgr = ContextManager(self.config, self.api)
        self.tool_executor = ToolExecutor(self)
        self.config.ensure_dirs()
        # Cash the initial mode by building the system prompt once
        self._build_system_prompt()
        # ── cost tracking ─────────────────────────────────────────────
        self.session_cost: float = 0.0
        self.session_tokens: dict[str, int] = {
            "input": 0, "output": 0, "cache_read": 0, "cache_write": 0, "total": 0
        }
        self.session_turns: int = 0

    # ── system mode ────────────────────────────────────────────────────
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

    # ── slash command handling ─────────────────────────────────────────
    def handle_slash_command(self, text: str) -> str | None:
        """Process a /command.  Returns a status string, or None if not a command."""
        parts = text.strip().split(None, 1)
        cmd = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""

        if cmd == "/model":
            return self._cmd_model(arg)
        elif cmd == "/models":
            return self._cmd_models(arg)
        elif cmd == "/backend":
            return self._cmd_backend(arg)
        elif cmd == "/backends":
            return self._cmd_backends()
        elif cmd == "/status":
            return self._cmd_status()
        elif cmd == "/context":
            return self.context_mgr.get_context_report(self.messages)
        elif cmd == "/project":
            return self._cmd_project()
        elif cmd == "/cost":
            return self._cmd_cost(arg)
        elif cmd == "/help":
            return self._cmd_help()
        return None  # not a known command

    def _cmd_model(self, arg: str) -> str:
        if not arg:
            return f"Current model: {self.config.model} (backend: {self.api.backend_name})"
        backend_key = self.api.backend_name
        aliases = MODEL_ALIASES.get(backend_key, {})
        if arg in aliases:
            resolved = aliases[arg]
            self.config.model = resolved
            return f"Model set to {resolved} (alias '{arg}', backend: {backend_key})"
        # treat as a raw model identifier
        self.config.model = arg
        return f"Model set to {arg} (raw, backend: {backend_key})"

    def _cmd_models(self, arg: str = "") -> str:
        backend_key = self.api.backend_name

        # For openrouter: rich sub-commands
        if backend_key == "openrouter" and isinstance(self.api, OpenRouterBackend):
            reg = self.api.registry
            parts = arg.split(None, 1) if arg else []
            subcmd = parts[0].lower() if parts else ""
            subarg = parts[1].strip() if len(parts) > 1 else ""

            if subcmd == "refresh":
                return reg.refresh()

            if subcmd == "free":
                free = reg.free_models()
                if not free:
                    return "No free models found."
                lines = [f"Free models ({len(free)}):"]
                for m in free[:30]:
                    lines.append("  " + reg.format_model_line(m.id, m.id == self.config.model))
                if len(free) > 30:
                    lines.append(f"  ... and {len(free) - 30} more")
                return "\n".join(lines)

            if subcmd in ("cheap", "price", "cheapest"):
                cheap = reg.by_price(30)
                if not cheap:
                    return "No paid models found."
                lines = ["Cheapest models (by input price, $/M tokens):"]
                for m in cheap:
                    lines.append("  " + reg.format_model_line(m.id, m.id == self.config.model))
                return "\n".join(lines)

            if subcmd == "top":
                cat = subarg or "context"
                valid_cats = ["context", "output", "tools", "cheap", "new"]
                if cat not in valid_cats:
                    return f"Unknown category '{cat}'. Options: {', '.join(valid_cats)}"
                results = reg.top_by(cat, 15)
                if not results:
                    return f"No models found for category '{cat}'."
                lines = [f"Top models by '{cat}':"]
                for m in results:
                    lines.append("  " + reg.format_model_line(m.id, m.id == self.config.model))
                return "\n".join(lines)

            if subcmd and subcmd not in ("refresh", "free", "cheap", "cheapest", "price", "top"):
                # Treat as a search query
                results = reg.search(arg)
                if not results:
                    return f"No models matching '{arg}'."
                lines = [f"Models matching '{arg}' ({len(results)}):"]
                for m in results[:25]:
                    lines.append("  " + reg.format_model_line(m.id, m.id == self.config.model))
                if len(results) > 25:
                    lines.append(f"  ... and {len(results) - 25} more")
                return "\n".join(lines)

            # Default: show aliases with metadata
            aliases = MODEL_ALIASES.get(backend_key, {})
            if not aliases:
                return f"No model aliases defined for backend '{backend_key}'."
            lines = [f"Models for '{backend_key}' ({len(reg.models)} available):"]
            for short, full in aliases.items():
                is_active = full == self.config.model
                detail = reg.format_model_line(full, is_active)
                lines.append(f"  {short:12s} → {detail}")
            lines.append("")
            lines.append("  /models <query>    search all models")
            lines.append("  /models free       list free models")
            lines.append("  /models cheap      sort by price (cheapest first)")
            lines.append("  /models top [cat]  top by: context|output|tools|cheap|new")
            lines.append("  /models refresh    refresh model list from API")
            return "\n".join(lines)

        # Non-openrouter backends – simple alias list
        aliases = MODEL_ALIASES.get(backend_key, {})
        if not aliases:
            return f"No model aliases defined for backend '{backend_key}'."
        lines = [f"Available models for '{backend_key}':"]
        for short, full in aliases.items():
            marker = " ← active" if full == self.config.model else ""
            lines.append(f"  {short:12s} → {full}{marker}")
        return "\n".join(lines)

    def _cmd_backend(self, arg: str) -> str:
        if not arg:
            return f"Current backend: {self.api.backend_name}"
        old_backend = self.api.backend_name
        old_model = self.config.model
        old_aliases = MODEL_ALIASES.get(old_backend, {})
        current_alias = None
        for alias, full in old_aliases.items():
            if full == old_model:
                current_alias = alias
                break
        self.config.backend = arg
        try:
            self.api = create_backend(self.config)
            self.context_mgr = ContextManager(self.config, self.api)
        except (ValueError, ImportError) as e:
            self.config.backend = old_backend
            self.api = create_backend(self.config)
            self.context_mgr = ContextManager(self.config, self.api)
            return f"Failed to switch backend: {e}"
        if current_alias:
            new_aliases = MODEL_ALIASES.get(self.api.backend_name, {})
            if current_alias in new_aliases:
                self.config.model = new_aliases[current_alias]
        return (
            f"Backend switched to {self.api.backend_name}\n"
            f"Model: {self.config.model}"
        )

    def _cmd_backends(self) -> str:
        lines = ["Available backends:"]
        for name in BACKEND_NAMES:
            marker = " ← active" if name == self.api.backend_name else ""
            lines.append(f"  {name}{marker}")
        return "\n".join(lines)

    def _cmd_project(self) -> str:
        cfg = self.config
        cmds = cfg.get_effective_commands()
        lines = ["Project config (.ryu/config.yml):"]
        lines.append(f"  name:  {cfg.project_name or '(not set)'}")
        lines.append(f"  type:  {cfg.project_type or '(not set)'}")
        lines.append("")
        lines.append("Commands (effective):")
        for cmd_name in ("build", "run", "test"):
            val = cmds.get(cmd_name, "")
            source = ""
            explicit = getattr(cfg, f"{cmd_name}_command", "")
            if explicit:
                source = " [config]"
            elif cfg.project_type and val:
                source = f" [preset:{cfg.project_type}]"
            lines.append(f"  {cmd_name:<6} {val or '(not set)'}{source}")
        lines.append("")
        lines.append("Available project types:")
        from .config import PROJECT_TYPE_PRESETS
        for pt, preset in PROJECT_TYPE_PRESETS.items():
            lines.append(f"  {pt}")
        lines.append("")
        lines.append("Set in .ryu/config.yml:  project_type, project_name,")
        lines.append("  build_command, run_command, test_command")
        return "\n".join(lines)

    def _cmd_status(self) -> str:
        ctx = self.api.count_tokens_estimate(self.messages)
        avail = self.config.max_context_token_count - self.config.max_response_token_count
        pct = (ctx / avail * 100) if avail > 0 else 0
        self.context_mgr.index_turns(self.messages)
        n_turns = len(self.context_mgr.turns)
        n_evicted = sum(1 for t in self.context_mgr.turns if t.evicted)
        return (
            f"backend: {self.api.backend_name}\n"
            f"model:   {self.config.model}\n"
            f"context: {ctx:,} / {avail:,} tokens ({pct:.1f}%)\n"
            f"turns:   {n_turns} ({n_evicted} evicted)\n"
            f"mode:    {self.get_system_mode_display()}"
        )

    def _record_cost(self, resp: dict[str, Any]) -> None:
        """Accumulate cost from an API response into session totals."""
        cost = resp.get("cost")
        if not cost:
            return
        self.session_cost += cost.get("total_cost", 0)
        self.session_tokens["input"] += cost.get("input_tokens", 0)
        self.session_tokens["output"] += cost.get("output_tokens", 0)
        self.session_tokens["cache_read"] += cost.get("cache_read", 0)
        self.session_tokens["cache_write"] += cost.get("cache_write", 0)
        self.session_tokens["total"] += cost.get("total_tokens", 0)
        self.session_turns += 1

    def _cmd_cost(self, arg: str) -> str:
        """Show cost accounting for the current session."""
        arg_lower = arg.lower().strip()
        if arg_lower in ("reset", "clear"):
            self.session_cost = 0.0
            self.session_tokens = {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0, "total": 0}
            self.session_turns = 0
            return "Session cost reset to $0.00"

        lines = []
        lines.append(f"Session cost: ${self.session_cost:.6f}  ({self.session_turns} turns)")
        lines.append(f"  Input:  {self.session_tokens['input']:>10,} tokens")
        lines.append(f"  Output: {self.session_tokens['output']:>10,} tokens")
        lines.append(f"  Cache:  {self.session_tokens['cache_read']:>10,} read / {self.session_tokens['cache_write']:>10,} write")
        lines.append(f"  Total:  {self.session_tokens['total']:>10,} tokens")

        # Show current model pricing if Bedrock
        if self.api.backend_name == "bedrock":
            from .config import BEDROCK_PRICING
            model_id = self.config.model
            pricing = BEDROCK_PRICING.get(model_id, {})
            if pricing:
                short = model_id.split(":", 0)[-1].rsplit("/", 1)[-1]
                lines.append(f"")
                lines.append(f"Current model: {short}")
                lines.append(f"  Input:  ${pricing.get('input', 0):>7.2f}/1M tokens")
                lines.append(f"  Output: ${pricing.get('output', 0):>7.2f}/1M tokens")
                if pricing.get('cache_read', 0):
                    lines.append(f"  Cache R:${pricing['cache_read']:>7.2f}/1M  W:${pricing['cache_write']:>7.2f}/1M")

        if arg_lower in ("verbose", "detail"):
            lines.append(f"")
            lines.append(f"  /cost reset   → reset session totals")
            lines.append(f"  /cost detail  → show per-model pricing (current)")
            lines.append(f"  /cost         → summary (default)")

        return "\n".join(lines)

    @staticmethod
    def _cmd_help() -> str:
        return (
            "Slash commands:\n"
            "  /model [name]        Show or set the model (alias or raw name)\n"
            "  /models              List model aliases for the current backend\n"
            "  /models <query>      Search models by name\n"
            "  /models free         List free models\n"
            "  /models cheap        Sort by price (cheapest first)\n"
            "  /models top [cat]    Top by: context|output|tools|cheap|new\n"
            "  /models refresh      Refresh model list from API\n"
            "  /backend [name]      Show or switch the API backend\n"
            "  /backends            List available backends\n"
            "  /project             Show project type, name, and command config\n"
            "  /context             Show context turn breakdown with priorities\n"
            "  /status              Show current config summary\n"
            "  /cost [reset|detail] Show session cost accounting\n"
            "  /help                Show this help"
        )

    # ── REPL ──────────────────────────────────────────────────────────
    def repl(self) -> None:
        while True:
            try:
                line = input(" >>  ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break

            if not line:
                continue

            if line.startswith("/"):
                result = self.handle_slash_command(line)
                if result is not None:
                    print(result)
                    continue

            if line.startswith("! "):
                cmd = line[len("! "):]
                try:
                    result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=120)
                    out = (result.stdout or "") + (result.stderr or "")
                    print(out.strip() if out.strip() else "(no output)")
                except subprocess.TimeoutExpired:
                    print("Error: Command timed out")
                except Exception as e:
                    print(f"Error running command: {e}")
                continue

            self.send_user_message(line)

    # ── project metadata / AI helpers ─────────────────────────────────
    def _load_project_metadata(self) -> str:
        metadata_path = Path.cwd() / ".ryu" / "metadata.json"
        if not metadata_path.exists():
            return ""
        try:
            metadata = json.loads(metadata_path.read_text())
            if not metadata:
                return ""
            # Compact single-line format to save context tokens
            pairs = ", ".join(f"{k}: {v}" for k, v in metadata.items())
            return f"\n## Project Metadata\n{pairs}"
        except (json.JSONDecodeError, FileNotFoundError):
            return ""

    def _expand_task_with_ai(self, task: dict[str, Any]) -> str:
        task_id = task["id"]
        title = task.get("title", "Untitled")
        description = task.get("description", "")

        expand_prompt = (self.config.task_expand_prompt_template
            .replace("{{ task_id }}", str(task_id))
            .replace("{{ title }}", title)
            .replace("{{ description }}", description))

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

        tm = self.tool_executor.task_mgr
        created = []
        for i, st in enumerate(subtasks, 1):
            st_title = st.get("title", f"Subtask {i}")
            st_desc = st.get("description", "")
            st_atomic = st.get("atomic", True)
            st_id = f"{task_id}-{i}"
            tm.write_task_file(st_id, st_title, st_desc, st_atomic)
            created.append(f"  {st_id}: {st_title}")

        return f"Task {task_id} expanded into {len(created)} subtasks:\n" + "\n".join(created)

    def _generate_custom_system_prompt(self, project_desc: str, task_desc: str, domain: str) -> str:
        metadata_path = Path.cwd() / ".ryu" / "metadata.json"
        metadata = {}
        try:
            if metadata_path.exists():
                metadata = json.loads(metadata_path.read_text())
        except (json.JSONDecodeError, FileNotFoundError):
            pass

        meta_prompt = (self.config.custom_prompt_meta_template
            .replace("{{ domain }}", domain)
            .replace("{{ project_desc }}", project_desc)
            .replace("{{ task_desc }}", task_desc or "General project work")
            .replace("{{ metadata_json }}", json.dumps(metadata, indent=2) if metadata else "None"))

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

        tools_section = self.config.custom_prompt_tools_section_template
        full_prompt = custom_prompt + tools_section

        prompt_path = Path.cwd() / ".ryu" / "system_prompt.txt"
        prompt_path.parent.mkdir(parents=True, exist_ok=True)
        prompt_path.write_text(full_prompt)

        mode_path = Path.cwd() / ".ryu" / "system_mode.txt"
        mode_path.write_text(f"custom:{domain}")

        self.system_mode = "custom"

        return f"Custom system prompt generated and saved to {prompt_path}. It will be used for all subsequent interactions in this project."

    def _build_focus_message(self, task: dict[str, Any], include_files: list[str], additional_context: str) -> str:
        task_id = task.get("id", "")
        title = task.get("title", "Untitled")
        description = task.get("description", "")
        priority = task.get("priority", "medium")
        atomic = task.get("atomic", False)
        blocked_by = task.get("blocked_by", [])

        metadata = self._load_project_metadata()

        lines = [
            f"[FOCUS TASK] Task {task_id}: {title}",
            f"\nPriority: {priority}",
            f"Atomic: {atomic}",
        ]
        if blocked_by:
            lines.append(f"Blocked by: {', '.join(blocked_by)}")
        lines.append(f"\nDescription:\n{description}")

        if metadata:
            lines.append(f"\n{metadata}")

        file_contents: list[str] = []
        for fp in include_files:
            p = Path(fp).expanduser()
            if p.exists():
                try:
                    content = p.read_text()
                    file_contents.append(f"--- {p} ---\n{content}")
                except Exception as e:
                    file_contents.append(f"--- {p} ---\nError reading file: {e}")
            else:
                file_contents.append(f"--- {p} ---\nFile not found")

        if file_contents:
            lines.append("\n## Included Files")
            lines.append("\n\n".join(file_contents))

        if additional_context:
            lines.append(f"\n## Additional Context\n{additional_context}")

        return "\n".join(lines)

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

        base_system = base_system.replace("{{ current_datetime }}", datetime.now().strftime("%Y-%m-%d %H:%M:%S %Z").strip())
        base_system = base_system.replace("{{ cwd }}", str(Path.cwd()))
        base_system = base_system.replace("{{ context_token_count }}", str(context_token_count))
        base_system = base_system.replace("{{ max_context_token_count }}", str(self.config.max_context_token_count))
        base_system = base_system.replace("{{ max_response_token_count }}", str(self.config.max_response_token_count))
        base_system = base_system.replace("{{ max_compaction_token_count }}", str(self.config.max_compaction_token_count))

        metadata_section = self._load_project_metadata()
        base_system = base_system.replace("{{ project_metadata }}", metadata_section)
        base_system = base_system.replace("{{ project_commands }}", self._build_project_commands_section())

        return base_system

    def _build_project_commands_section(self) -> str:
        """Build a compact project identity + commands section for the system prompt."""
        cmds = self.config.get_effective_commands()
        has_identity = self.config.project_type or self.config.project_name
        has_commands = any(cmds.values())

        if not has_identity and not has_commands:
            return ""

        lines: list[str] = ["\n## Project"]
        if self.config.project_name:
            lines.append(f"- **name**: {self.config.project_name}")
        if self.config.project_type:
            lines.append(f"- **type**: {self.config.project_type}")
            preset_keys = list(PROJECT_TYPE_PRESETS.get(self.config.project_type, {}).keys())
            if preset_keys:
                lines.append(f"  (preset: {', '.join(preset_keys)})")

        if has_commands:
            lines.append("\n## Project Commands")
            for cmd_name in ("build", "run", "test"):
                cmd_val = cmds.get(cmd_name, "")
                if cmd_val:
                    lines.append(f"- **{cmd_name}**: `{cmd_val}`  → use `{cmd_name}` tool")
                else:
                    lines.append(f"- **{cmd_name}**: *(not configured)*")

        return "\n".join(lines)

    # ── conversation loop ─────────────────────────────────────────────
    def send_user_message(self, text: str) -> None:
        self.messages.append({"role": "user", "content": [{"type": "text", "text": text}]})
        self.messages, freed = self.context_mgr.auto_evict(self.messages)
        if freed:
            print(f"[context] Auto-evicted turns, freed ~{freed:,} tokens")
        try:
            augmented_system = self._build_system_prompt()
            resp = self.api.send_message(self.messages, system=augmented_system)
            self._record_cost(resp)
        except Exception as e:
            log.error("API error: %s", e)
            print(f"API error: {e}")
            return

        te = self.tool_executor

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
                    log.debug("Thinking: %s", block.get("thinking", ""))
                    print("[thinking]", block.get("thinking", ""))
                elif btype == "tool_use":
                    tool_uses.append(block)

            stop_reason = resp.get("stop_reason")
            if not tool_uses or stop_reason in ("end_turn", "stop_sequence"):
                # Show cost for this turn if available
                cost = resp.get("cost")
                if cost:
                    tc = cost.get("total_cost", 0)
                    if tc > 0:
                        print(f"
[💰 cost: ${tc:.6f}]")
                break

            tool_results = []
            context_cleared = False
            compaction_triggered = False
            compaction_summary = ""
            focus_triggered = False
            focus_message = ""
            for tool_use in tool_uses:
                tool_id = tool_use.get("id")
                tool_name = tool_use.get("name")
                tool_input = tool_use.get("input", {}) or {}

                if tool_name == "clear_context":
                    tool_desc = te.format_tool_call(tool_name, tool_input)
                    log.info("Tool: %s", tool_desc)
                    print(f"[tool] {tool_desc}")
                    tool_results.append({"type": "tool_result", "tool_use_id": tool_id, "content": "Context cleared."})
                    te.ctx.messages = []
                    log.info("Context cleared")
                    print("[result] Context cleared")
                    context_cleared = True
                    break

                if tool_name == "compact":
                    tool_desc = te.format_tool_call(tool_name, tool_input)
                    log.info("Tool: %s", tool_desc)
                    print(f"[tool] {tool_desc}")
                    result = te.exec_tool(tool_use)
                    if result.startswith("__COMPACT__:"):
                        compaction_summary = result[len("__COMPACT__:"):]
                        log.info("Compacting context")
                        print("[result] Compacting context...")
                        compaction_triggered = True
                    else:
                        log.info("Compact result: %s", result)
                        print(f"[result] {result}")
                        tool_results.append({"type": "tool_result", "tool_use_id": tool_id, "content": result})
                    break

                tool_desc = te.format_tool_call(tool_name, tool_input)
                log.info("Tool: %s", tool_desc)
                print(f"[tool] {tool_desc}")

                result = te.exec_tool(tool_use)

                if result == "__CLEAR_CONTEXT__":
                    log.info("Context cleared")
                    print("[result] Context cleared")
                    context_cleared = True
                    break

                if result.startswith("__FINISH__:"):
                    finish_msg = result[len("__FINISH__:"):]
                    log.info("Finished: %s", finish_msg)
                    print(f"[result] Finished: {finish_msg}")
                    print("[finish] Context cleared.")
                    context_cleared = True
                    break

                if result.startswith("__COMPACT__:"):
                    compaction_summary = result[len("__COMPACT__:"):]
                    log.info("Compacting context")
                    print("[result] Compacting context...")
                    compaction_triggered = True
                    break

                if result.startswith("__FOCUS_TASK__:"):
                    focus_message = result[len("__FOCUS_TASK__:"):]
                    log.info("Focus task triggered")
                    print("[result] Context cleared and focused on task")
                    focus_triggered = True
                    break

                if result:
                    result_preview = te.truncate_output(result, 200)
                    log.info("Result: %s", result_preview)
                    print(f"[result] {result_preview}")
                else:
                    log.info("Result: %s completed", tool_name)
                    print(f"[result] {tool_name} completed successfully")

                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": tool_id,
                    "content": result if result else f"{tool_name} completed successfully.",
                })

            if context_cleared:
                break

            if compaction_triggered:
                self._execute_compaction(compaction_summary)
                return

            if focus_triggered:
                self.messages = []
                self.messages.append({"role": "user", "content": [{"type": "text", "text": focus_message}]})
                try:
                    augmented_system = self._build_system_prompt()
                    resp = self.api.send_message(self.messages, system=augmented_system)
                    self._record_cost(resp)
                except Exception as e:
                    log.error("API error after focus_task: %s", e)
                    print(f"API error after focus_task: {e}")
                    return
                continue

            if tool_results:
                self.messages.append({"role": "user", "content": tool_results})

            self.messages, freed = self.context_mgr.auto_evict(self.messages)
            if freed:
                print(f"[context] Auto-evicted turns, freed ~{freed:,} tokens")
            try:
                augmented_system = self._build_system_prompt()
                resp = self.api.send_message(self.messages, system=augmented_system)
                self._record_cost(resp)
            except Exception as e:
                log.error("API error after tool results: %s", e)
                print(f"API error while continuing after tool results: {e}")
                return

    # ── compaction / crashover ────────────────────────────────────────
    def _execute_compaction(self, summary: str) -> None:
        ts = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
        path = self.config.get_context_dir() / f"compaction_{ts}.txt"
        path.write_text(summary)
        log.info("Compaction context saved to %s", path)

        self.messages = []
        self.messages.append({"role": "user", "content": [{"type": "text", "text": f"[COMPACTION CONTEXT]\n{summary}"}]})
        self.messages.append({"role": "assistant", "content": [{"type": "text", "text": "Understood. I have the compaction context."}]})

        log.info("Context cleared and reset, continuing")
        self.send_user_message("Compaction complete. Continue.")

    def _build_crashover_context(self) -> str:
        """Build a focused context for crashover."""
        MAX_CHARS = 200_000
        parts: list[str] = []

        for msg in reversed(self.messages):
            if msg.get("role") == "assistant":
                for block in (msg.get("content") or []):
                    if block.get("type") == "text" and block.get("text", "").strip():
                        parts.append(f"[Last assistant response]\n{block['text']}")
                        break
                if parts:
                    break

        user_texts: list[str] = []
        for msg in reversed(self.messages):
            if msg.get("role") == "user":
                for block in (msg.get("content") or []):
                    if block.get("type") == "text" and block.get("text", "").strip():
                        user_texts.append(block["text"])
                        break
            if len(user_texts) >= 5:
                break
        user_texts.reverse()
        if user_texts:
            parts.append("[Recent user messages]\n" + "\n---\n".join(user_texts))

        tool_names: list[str] = []
        for msg in self.messages:
            if msg.get("role") == "assistant":
                for block in (msg.get("content") or []):
                    if block.get("type") == "tool_use":
                        tool_names.append(block.get("name", "?"))
        if tool_names:
            parts.append(f"[Tools executed ({len(tool_names)} total)]\n" + ", ".join(tool_names))

        result = "\n\n".join(parts)
        if len(result) > MAX_CHARS:
            result = result[:MAX_CHARS] + "\n...(truncated)"
        return result

    def request_crashover(self) -> None:
        prompt = self.config.crashover_prompt_template

        try:
            base_system = self.config.system_prompt_template or ""
            crashover_context = self._build_crashover_context()

            resp = self.api.send_message([
                {"role": "user", "content": [{"type": "text", "text": prompt}]},
                {"role": "assistant", "content": [{"type": "text", "text": "I'll analyze the context and produce a summary."}]},
                {"role": "user", "content": [{"type": "text", "text": crashover_context}]}
            ], system=base_system)
        except Exception as e:
            log.error("Crashover API error: %s", e)
            return

        summary_text = ""
        for block in resp.get("content", []):
            if block.get("type") == "text":
                summary_text += block.get("text", "") + "\n"

        if not summary_text.strip():
            log.warning("Crashover: model returned no summary")
            return

        ts = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
        path = self.config.get_context_dir() / f"crashover_{ts}.txt"
        path.write_text(summary_text)
        log.info("Crashover summary saved to %s", path)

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

        self.messages = []
        if sanitized_message:
            self.messages.append(sanitized_message)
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
