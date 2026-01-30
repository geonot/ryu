
from __future__ import annotations

import json
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any, List

from config import Config
from api_client import APIClient


class Ryu:
    def __init__(self, config_path: Path | None = None):
        self.config = Config.load(config_path)
        self.api = APIClient(self.config)
        self.messages: List[dict[str, Any]] = []
        # Ensure dirs exist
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

    # --------------------- Tool implementations ---------------------
    def file_read(self, path: str) -> str:
        p = Path(path).expanduser()
        try:
            if not p.exists():
                return f"Error: '{p}' does not exist"
            text = p.read_text()
            # Add tool_use (assistant) and tool_result (user) pairing to messages
            tool_use = {"type": "tool_use", "name": "file_read", "id": f"file_{int(time.time())}", "input": {"path": str(p)}}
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
            tool_use = {"type": "tool_use", "name": "file_write", "id": f"file_{int(time.time())}", "input": {"path": str(p)}}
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

    # --------------------- Conversation ---------------------
    def send_user_message(self, text: str) -> None:
        self.messages.append({"role": "user", "content": [{"type": "text", "text": text}]})
        # Send to API
        try:
            resp = self.api.send_message(self.messages, system=self.config.system_prompt_template or None)
        except Exception as e:
            print(f"API error: {e}")
            return

        # Append assistant response and print text blocks
        assistant_content = resp.get("content", [])
        self.messages.append({"role": "assistant", "content": assistant_content})

        for block in assistant_content:
            if block.get("type") == "text":
                print(block.get("text", ""))

        # Check context size and trigger crashover if needed
        current_tokens = self.api.count_tokens_estimate(self.messages)
        if current_tokens >= self.config.summary_threshold:
            print("Context near limit — requesting crashover summary...")
            self.request_crashover()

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
            resp = self.api.send_message([
                {"role": "user", "content": [{"type": "text", "text": prompt}]},
                {"role": "user", "content": [{"type": "text", "text": json.dumps(self.messages)}]}
            ], system=self.config.system_prompt_template or None)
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
    r = Ryu()
    r.repl()


if __name__ == "__main__":
    main()
