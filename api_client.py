
import json
from typing import Any
import httpx

from config import Config


class APIClient:
    def __init__(self, config: Config):
        self.config = config

    def send_message(self, messages: list[dict[str, Any]], system: str | None = None) -> dict[str, Any]:
        payload = {
            "model": self.config.model,
            "max_tokens": self.config.max_tokens,
            "tools": getattr(self.config, "tools", []),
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
