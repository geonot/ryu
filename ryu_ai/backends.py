"""Backend ABC and concrete implementations (exe.dev, OpenRouter)."""

from __future__ import annotations

import json
import logging
import os
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import httpx

from .config import Config, MODEL_ALIASES, _MODEL_BEDROCK_ALIASES, BEDROCK_PRICING
from .models import get_openrouter_registry

log = logging.getLogger("ryu")


class Backend(ABC):
    """Abstract backend that speaks Anthropic message format internally."""

    @abstractmethod
    def send_message(self, messages: list[dict[str, Any]], system: str | None = None) -> dict[str, Any]:
        ...

    def count_tokens_estimate(self, messages: list[dict[str, Any]]) -> int:
        text = json.dumps(messages)
        return int(len(text) / 4 * 1.1)

    @property
    @abstractmethod
    def backend_name(self) -> str: ...


class ExeDevBackend(Backend):
    MAX_429_RETRIES_PER_SUBDOMAIN = 1
    MAX_402_RETRIES_PER_SUBDOMAIN = 1
    MAX_503_RETRIES = 3
    RETRY_503_SLEEP = 30
    MAX_CONNECT_RETRIES = 3
    CONNECT_RETRY_BACKOFF = [2, 5, 10]

    def __init__(self, config: Config):
        self.config = config

    @property
    def backend_name(self) -> str:
        return "exe.dev"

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
        max_402_total = num_subdomains * self.MAX_402_RETRIES_PER_SUBDOMAIN
        retries_429 = 0
        retries_402 = 0
        retries_503 = 0
        retries_connect = 0

        timeout = httpx.Timeout(connect=self.config.api_connect_timeout, read=self.config.api_read_timeout, write=30.0, pool=30.0)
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
                    log.warning("Connection error to %s (%s), rotating to %s, sleeping %ds", proxy_url, e, new_url, sleep_time)
                    time.sleep(sleep_time)
                    continue
                except httpx.TimeoutException as e:
                    retries_connect += 1
                    if retries_connect >= self.MAX_CONNECT_RETRIES:
                        timeout_type = type(e).__name__
                        raise Exception(
                            f"{timeout_type} after {retries_connect} retries to {proxy_url}: {e}\n"
                            "The server may be overloaded or unreachable."
                        ) from e
                    sleep_time = self.CONNECT_RETRY_BACKOFF[min(retries_connect - 1, len(self.CONNECT_RETRY_BACKOFF) - 1)]
                    new_url = self.config.rotate_proxy()
                    log.warning("Timeout to %s (%s), rotating to %s, sleeping %ds", proxy_url, type(e).__name__, new_url, sleep_time)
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
                    log.warning("Network error to %s (%s), rotating to %s, sleeping %ds", proxy_url, e, new_url, sleep_time)
                    time.sleep(sleep_time)
                    continue

                retries_connect = 0

                if resp.status_code == 200:
                    retries_429 = 0
                    retries_402 = 0
                    return resp.json()

                if resp.status_code == 429:
                    retries_429 += 1
                    if retries_429 >= max_429_total:
                        detail = resp.text[:500] if resp.text else "(empty)"
                        raise Exception(f"API error 429 after {retries_429} retries across all subdomains: {detail}")
                    old_url = proxy_url
                    new_url = self.config.rotate_proxy()
                    log.warning("429 from %s, rotating to %s", old_url, new_url)
                    continue

                if resp.status_code == 402:
                    retries_402 += 1
                    if retries_402 >= max_402_total:
                        detail = resp.text[:500] if resp.text else "(empty)"
                        raise Exception(f"API error 402 after {retries_402} retries across all subdomains: {detail}")
                    old_url = proxy_url
                    new_url = self.config.rotate_proxy()
                    log.warning("402 from %s, rotating to %s", old_url, new_url)
                    continue

                if resp.status_code == 503:
                    retries_503 += 1
                    if retries_503 >= self.MAX_503_RETRIES:
                        detail = resp.text[:500] if resp.text else "(empty)"
                        raise Exception(f"API error 503 after {retries_503} retries: {detail}")
                    log.warning("503 from %s, sleeping %ds", proxy_url, self.RETRY_503_SLEEP)
                    time.sleep(self.RETRY_503_SLEEP)
                    continue

                detail = resp.text[:500] if resp.text else "(empty)"
                raise Exception(f"API error {resp.status_code}: {detail}")


class OpenRouterBackend(Backend):
    """Talks to OpenRouter via the OpenAI Python SDK, converting between
    Anthropic message format (used internally by Ryu) and OpenAI chat format."""

    def __init__(self, config: Config):
        self.config = config
        try:
            import openai as _openai
        except ImportError:
            raise ImportError(
                "The 'openai' package is required for the OpenRouter backend.\n"
                "Install it with: pip install openai"
            )
        api_key = config.openrouter_api_key or os.environ.get("OPENROUTER_API_KEY", "")
        if not api_key:
            raise ValueError(
                "OpenRouter API key not configured.\n"
                "Set 'openrouter_api_key' in ~/.ryu/config.yml or export OPENROUTER_API_KEY."
            )
        self.client = _openai.OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key,
            timeout=config.api_read_timeout,
        )
        self.registry = get_openrouter_registry()
        self.registry.load()
        if self.registry.aliases:
            MODEL_ALIASES["openrouter"] = dict(self.registry.aliases)

    @property
    def backend_name(self) -> str:
        return "openrouter"

    def send_message(self, messages: list[dict[str, Any]], system: str | None = None) -> dict[str, Any]:
        oai_messages = self._to_openai_messages(messages, system)
        tools_cfg = getattr(self.config, "tools", []) or []
        oai_tools = self._to_openai_tools(tools_cfg)
        kwargs: dict[str, Any] = {
            "model": self.config.model,
            "messages": oai_messages,
            "max_tokens": self.config.max_tokens,
        }
        if oai_tools:
            kwargs["tools"] = oai_tools
        resp = self.client.chat.completions.create(**kwargs)
        return self._to_anthropic_response(resp)

    @staticmethod
    def _to_openai_messages(messages: list[dict[str, Any]], system: str | None) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        if system:
            out.append({"role": "system", "content": system})
        for msg in messages:
            role = msg.get("role")
            content = msg.get("content", [])
            if role == "user":
                if isinstance(content, str):
                    out.append({"role": "user", "content": content})
                    continue
                text_parts: list[str] = []
                for block in content:
                    btype = block.get("type")
                    if btype == "text":
                        text_parts.append(block.get("text", ""))
                    elif btype == "tool_result":
                        out.append({
                            "role": "tool",
                            "tool_call_id": block.get("tool_use_id", ""),
                            "content": block.get("content", ""),
                        })
                if text_parts:
                    out.append({"role": "user", "content": "\n".join(text_parts)})
            elif role == "assistant":
                if isinstance(content, str):
                    out.append({"role": "assistant", "content": content})
                    continue
                text_parts_a: list[str] = []
                tool_calls: list[dict[str, Any]] = []
                for block in content:
                    btype = block.get("type")
                    if btype == "text":
                        text_parts_a.append(block.get("text", ""))
                    elif btype == "tool_use":
                        tool_calls.append({
                            "id": block.get("id", ""),
                            "type": "function",
                            "function": {
                                "name": block.get("name", ""),
                                "arguments": json.dumps(block.get("input", {})),
                            },
                        })
                oai_msg: dict[str, Any] = {
                    "role": "assistant",
                    "content": "\n".join(text_parts_a) if text_parts_a else None,
                }
                if tool_calls:
                    oai_msg["tool_calls"] = tool_calls
                out.append(oai_msg)
        return out

    @staticmethod
    def _to_openai_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for t in tools:
            out.append({
                "type": "function",
                "function": {
                    "name": t.get("name", ""),
                    "description": t.get("description", ""),
                    "parameters": t.get("input_schema", {}),
                },
            })
        return out

    @staticmethod
    def _to_anthropic_response(resp: Any) -> dict[str, Any]:
        choice = resp.choices[0]
        message = choice.message
        content: list[dict[str, Any]] = []
        if message.content:
            content.append({"type": "text", "text": message.content})
        if message.tool_calls:
            for tc in message.tool_calls:
                try:
                    args = tc.function.arguments
                    input_data = json.loads(args) if args else {}
                except (json.JSONDecodeError, AttributeError, TypeError):
                    input_data = {}
                content.append({
                    "type": "tool_use",
                    "id": tc.id,
                    "name": tc.function.name,
                    "input": input_data,
                })
        _STOP_MAP = {"stop": "end_turn", "tool_calls": "tool_use", "length": "max_tokens"}
        stop_reason = _STOP_MAP.get(choice.finish_reason, "end_turn")
        return {
            "content": content if content else [{"type": "text", "text": ""}],
            "stop_reason": stop_reason,
        }


class GoogleBackend(Backend):
    """Talks to Google Gemini API via the OpenAI SDK compatibility layer.

    Google provides an OpenAI-compatible endpoint at https://generativelanguage.googleapis.com/v1beta/
    which accepts OpenAI-style requests for Gemini models.

    Handles 429 rate limit errors by rotating through available API keys."""

    MAX_429_RETRIES_PER_KEY = 3
    RETRY_429_SLEEP = 5

    def __init__(self, config: Config):
        self.config = config
        self._api_keys: list[str] = []
        self._current_key_index: int = 0
        self._load_api_keys()
        if not self._api_keys:
            raise ValueError(
                "Google API key(s) not configured.\n"
                "Set 'google_api_key' or 'google_api_keys' in ~/.ryu/config.yml, or export GOOGLE_API_KEY.\n"
                "For key rotation, configure 'google_api_keys' as a list."
            )
        self._init_client()

    def _load_api_keys(self) -> None:
        keys = list(self.config.google_api_keys or [])
        single_key = self.config.google_api_key or os.environ.get("GOOGLE_API_KEY", "")
        if single_key and single_key not in keys:
            keys.append(single_key)
        gemini_keys_file = Path.home() / ".gemini" / "valid.keys"
        if gemini_keys_file.exists():
            try:
                content = gemini_keys_file.read_text().strip()
                for line in content.splitlines():
                    line = line.strip()
                    if line and line not in keys:
                        keys.append(line)
            except Exception as e:
                log.warning("Failed to load keys from %s: %s", gemini_keys_file, e)
        self._api_keys = [k for k in keys if k]

    def _init_client(self) -> None:
        try:
            import openai as _openai
        except ImportError:
            raise ImportError(
                "The 'openai' package is required for the Google backend.\n"
                "Install it with: pip install openai"
            )
        api_key = self._api_keys[self._current_key_index]
        self.client = _openai.OpenAI(
            api_key=api_key,
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            timeout=self.config.api_read_timeout,
        )

    def _rotate_key(self) -> str:
        if len(self._api_keys) <= 1:
            raise Exception(
                "429 rate limit hit but only one API key available.\n"
                "Add more keys to google_api_keys list in ~/.ryu/config.yml, or add keys to ~/.gemini/valid.keys"
            )
        self._current_key_index = (self._current_key_index + 1) % len(self._api_keys)
        self._init_client()
        return f"key ending in ...{self._api_keys[self._current_key_index][-4:]}"

    @property
    def backend_name(self) -> str:
        return "google"

    def send_message(self, messages: list[dict[str, Any]], system: str | None = None) -> dict[str, Any]:
        retries_429 = 0
        max_429_total = len(self._api_keys) * self.MAX_429_RETRIES_PER_KEY

        while True:
            try:
                return self._send_message_impl(messages, system)
            except Exception as e:
                error_str = str(e).lower()
                is_429 = (
                    getattr(e, 'status_code', None) == 429 or
                    "429" in error_str or
                    "rate limit" in error_str or
                    "resource exhausted" in error_str
                )
                if not is_429:
                    raise

                retries_429 += 1
                if retries_429 >= max_429_total:
                    raise Exception(
                        f"Google API 429 rate limit after {retries_429} retries across {len(self._api_keys)} keys: {e}"
                    ) from e

                old_key_suffix = self._api_keys[self._current_key_index][-4:]
                try:
                    new_key = self._rotate_key()
                    log.warning(
                        "Google API 429 (key ...%s), rotating to %s, retry %d/%d",
                        old_key_suffix, new_key, retries_429, max_429_total
                    )
                except Exception as rotation_error:
                    raise Exception(
                        f"Google API 429 rate limit: {e}. Failed to rotate key: {rotation_error}"
                    ) from e

                time.sleep(self.RETRY_429_SLEEP)

    def _send_message_impl(self, messages: list[dict[str, Any]], system: str | None = None) -> dict[str, Any]:
        gemini_messages = self._to_gemini_messages(messages, system)
        tools_cfg = getattr(self.config, "tools", []) or []
        gemini_tools = self._to_gemini_tools(tools_cfg)
        kwargs: dict[str, Any] = {
            "model": self.config.model,
            "messages": gemini_messages,
            "max_tokens": self.config.max_tokens,
        }
        if gemini_tools:
            kwargs["tools"] = gemini_tools
        resp = self.client.chat.completions.create(**kwargs)
        return self._to_anthropic_response(resp)

    @staticmethod
    def _to_gemini_messages(messages: list[dict[str, Any]], system: str | None) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        if system:
            out.append({"role": "system", "content": system})
        for msg in messages:
            role = msg.get("role")
            content = msg.get("content", [])
            if role == "user":
                if isinstance(content, str):
                    out.append({"role": "user", "content": content})
                    continue
                text_parts: list[str] = []
                for block in content:
                    btype = block.get("type")
                    if btype == "text":
                        text_parts.append(block.get("text", ""))
                    elif btype == "tool_result":
                        out.append({
                            "role": "tool",
                            "tool_call_id": block.get("tool_use_id", ""),
                            "content": block.get("content", ""),
                        })
                if text_parts:
                    out.append({"role": "user", "content": "\n".join(text_parts)})
            elif role == "assistant":
                if isinstance(content, str):
                    out.append({"role": "assistant", "content": content})
                    continue
                text_parts_a: list[str] = []
                tool_calls: list[dict[str, Any]] = []
                for block in content:
                    btype = block.get("type")
                    if btype == "text":
                        text_parts_a.append(block.get("text", ""))
                    elif btype == "tool_use":
                        tool_calls.append({
                            "id": block.get("id", ""),
                            "type": "function",
                            "function": {
                                "name": block.get("name", ""),
                                "arguments": json.dumps(block.get("input", {})),
                            },
                        })
                oai_msg: dict[str, Any] = {
                    "role": "assistant",
                    "content": "\n".join(text_parts_a) if text_parts_a else None,
                }
                if tool_calls:
                    oai_msg["tool_calls"] = tool_calls
                out.append(oai_msg)
        return out

    @staticmethod
    def _to_gemini_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for t in tools:
            out.append({
                "type": "function",
                "function": {
                    "name": t.get("name", ""),
                    "description": t.get("description", ""),
                    "parameters": t.get("input_schema", {}),
                },
            })
        return out

    @staticmethod
    def _to_anthropic_response(resp: Any) -> dict[str, Any]:
        choice = resp.choices[0]
        message = choice.message
        content: list[dict[str, Any]] = []
        if message.content:
            content.append({"type": "text", "text": message.content})
        if message.tool_calls:
            for tc in message.tool_calls:
                try:
                    args = tc.function.arguments
                    input_data = json.loads(args) if args else {}
                except (json.JSONDecodeError, AttributeError, TypeError):
                    input_data = {}
                content.append({
                    "type": "tool_use",
                    "id": tc.id,
                    "name": tc.function.name,
                    "input": input_data,
                })
        _STOP_MAP = {"stop": "end_turn", "tool_calls": "tool_use", "length": "max_tokens"}
        stop_reason = _STOP_MAP.get(choice.finish_reason, "end_turn")
        return {
            "content": content if content else [{"type": "text", "text": ""}],
            "stop_reason": stop_reason,
        }




class BedrockBackend(Backend):
    """Talks to AWS Bedrock via the boto3 SDK using the Converse API.
    
    The Converse API uses the same message format as Anthropic's API,
    which makes conversion straightforward. Supports function calling (tools).
    """
    
    MAX_429_RETRIES = 5
    RETRY_429_SLEEP = 5
    MAX_CONNECTION_RETRIES = 3
    RETRY_BACKOFF = [2, 5, 10]

    def __init__(self, config: Config):
        self.config = config
        try:
            import boto3
            import botocore
        except ImportError:
            raise ImportError(
                "The 'boto3' package is required for the Bedrock backend.\n"
                "Install it with: pip install boto3"
            )
        
        self._botocore = botocore
        
        # Determine auth mode from environment/config
        bearer_token = (config.bedrock_api_key or 
                        os.environ.get("BEDROCK_API_KEY", "") or
                        os.environ.get("AWS_BEARER_TOKEN_BEDROCK", ""))
        
        if bearer_token:
            # Bearer token auth - set the env var that botocore 1.34+ recognizes
            os.environ["AWS_BEARER_TOKEN_BEDROCK"] = bearer_token
            # Also set a dummy access/secret key to satisfy botocore's credential chain
            os.environ["AWS_ACCESS_KEY_ID"] = os.environ.get("AWS_ACCESS_KEY_ID", bearer_token)
            os.environ["AWS_SECRET_ACCESS_KEY"] = os.environ.get("AWS_SECRET_ACCESS_KEY", bearer_token)
        
        session_kwargs = {}
        access_key = config.aws_access_key_id or os.environ.get("AWS_ACCESS_KEY_ID", "")
        secret_key = config.aws_secret_access_key or os.environ.get("AWS_SECRET_ACCESS_KEY", "")
        session_token = config.aws_session_token or os.environ.get("AWS_SESSION_TOKEN", "")
        region = config.aws_region or os.environ.get("AWS_DEFAULT_REGION", os.environ.get("AWS_REGION", "us-east-1"))
        
        endpoint_url = (config.bedrock_endpoint_url or 
                        os.environ.get("BEDROCK_ENDPOINT_URL", "") or
                        os.environ.get("AWS_BEDROCK_ENDPOINT", ""))
        
        if endpoint_url:
            session_kwargs["endpoint_url"] = endpoint_url
        if access_key and secret_key:
            session_kwargs["aws_access_key_id"] = access_key
            session_kwargs["aws_secret_access_key"] = secret_key
        if session_token:
            session_kwargs["aws_session_token"] = session_token
        if region:
            session_kwargs["region_name"] = region
        
        # Resolve model alias if needed
        model = config.model
        bedrock_aliases = MODEL_ALIASES.get("bedrock", {})
        if model in bedrock_aliases:
            model = bedrock_aliases[model]
        
        # Store resolved model for use in send_message
        self._model_id = model
        
        self._session = boto3.Session(**session_kwargs)
    @property
    def backend_name(self) -> str:
        return "bedrock"

    def _get_client(self):
        return self._session.client("bedrock-runtime")

    def send_message(self, messages: list[dict[str, Any]], system: str | None = None) -> dict[str, Any]:
        retries_429 = 0
        retries_conn = 0
        
        while True:
            try:
                return self._send_message_impl(messages, system)
            except self._botocore.exceptions.ClientError as e:
                error_code = e.response["Error"]["Code"]
                error_msg = str(e)
                
                if error_code == "ThrottlingException" or "429" in error_msg:
                    retries_429 += 1
                    if retries_429 >= self.MAX_429_RETRIES:
                        raise Exception(f"Bedrock throttling after {retries_429} retries: {error_msg}") from e
                    log.warning("Bedrock 429 throttled, retry %d/%d, sleeping %ds", retries_429, self.MAX_429_RETRIES, self.RETRY_429_SLEEP)
                    time.sleep(self.RETRY_429_SLEEP)
                else:
                    raise
            except self._botocore.exceptions.ConnectionError as e:
                retries_conn += 1
                if retries_conn >= self.MAX_CONNECTION_RETRIES:
                    raise Exception(f"Bedrock connection failed after {retries_conn} retries: {e}") from e
                sleep_time = self.RETRY_BACKOFF[min(retries_conn - 1, len(self.RETRY_BACKOFF) - 1)]
                log.warning("Bedrock connection error, retry %d/%d, sleeping %ds", retries_conn, self.MAX_CONNECTION_RETRIES, sleep_time)
                time.sleep(sleep_time)

    def _send_message_impl(self, messages: list[dict[str, Any]], system: str | None) -> dict[str, Any]:
        client = self._get_client()
        bedrock_messages = self._to_bedrock_messages(messages)
        tools_cfg = getattr(self.config, "tools", []) or []
        bedrock_tools = self._to_bedrock_tools(tools_cfg)
        
        kwargs: dict[str, Any] = {
            "modelId": self._model_id,
            "messages": bedrock_messages,
            "inferenceConfig": {
                "maxTokens": self.config.max_tokens,
            },
        }
        if system:
            kwargs["system"] = [{"text": system}]
        if bedrock_tools:
            kwargs["toolConfig"] = {"tools": bedrock_tools}
        
        response = client.converse(**kwargs)
        return self._to_anthropic_response(response)

    def _to_bedrock_messages(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Convert Anthropic-format messages to Bedrock Converse format.
        
        Bedrock Converse uses essentially the same format as Anthropic's API,
        which makes conversion straightforward.
        """
        out: list[dict[str, Any]] = []
        for msg in messages:
            role = msg.get("role")
            content = msg.get("content", [])
            
            if role == "user":
                if isinstance(content, str):
                    out.append({"role": "user", "content": [{"text": content}]})
                else:
                    bedrock_content = []
                    for block in content:
                        btype = block.get("type")
                        if btype == "text":
                            bedrock_content.append({"text": block.get("text", "")})
                        elif btype == "tool_result":
                            bedrock_content.append({
                                "toolResult": {
                                    "toolUseId": block.get("tool_use_id", ""),
                                    "content": [{"text": block.get("content", "")}],
                                }
                            })
                    if bedrock_content:
                        out.append({"role": "user", "content": bedrock_content})
            
            elif role == "assistant":
                if isinstance(content, str):
                    out.append({"role": "assistant", "content": [{"text": content}]})
                else:
                    bedrock_content = []
                    for block in content:
                        btype = block.get("type")
                        if btype == "text":
                            text = block.get("text", "")
                            if text:
                                bedrock_content.append({"text": text})
                        elif btype == "tool_use":
                            bedrock_content.append({
                                "toolUse": {
                                    "toolUseId": block.get("id", ""),
                                    "name": block.get("name", ""),
                                    "input": block.get("input", {}),
                                }
                            })
                    if bedrock_content:
                        out.append({"role": "assistant", "content": bedrock_content})
        return out

    def _to_bedrock_tools(self, tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Convert tool definitions to Bedrock Converse toolConfig format."""
        bedrock_tools = []
        for t in tools:
            bedrock_tools.append({
                "toolSpec": {
                    "name": t.get("name", ""),
                    "description": t.get("description", ""),
                    "inputSchema": {
                        "json": t.get("input_schema", {}),
                    },
                }
            })
        return bedrock_tools

    def _to_anthropic_response(self, response: dict[str, Any]) -> dict[str, Any]:
        """Convert Bedrock Converse response to Anthropic-format response with cost info."""
        content: list[dict[str, Any]] = []
        output = response.get("output", {})
        message = output.get("message", {})
        response_content = message.get("content", [])
        
        for block in response_content:
            if "text" in block:
                content.append({"type": "text", "text": block["text"]})
            elif "toolUse" in block:
                tool_use = block["toolUse"]
                content.append({
                    "type": "tool_use",
                    "id": tool_use.get("toolUseId", ""),
                    "name": tool_use.get("name", ""),
                    "input": tool_use.get("input", {}),
                })
        
        stop_reason_map = {
            "end_turn": "end_turn",
            "tool_use": "tool_use",
            "max_tokens": "max_tokens",
            "stop_sequence": "end_turn",
        }
        stop_reason = stop_reason_map.get(response.get("stopReason", "end_turn"), "end_turn")
        
        result: dict[str, Any] = {
            "content": content if content else [{"type": "text", "text": ""}],
            "stop_reason": stop_reason,
        }

        # ── Cost accounting ──
        usage = response.get("usage", {})
        pricing = BEDROCK_PRICING.get(self._model_id, {})
        if usage and pricing:
            input_tokens = usage.get("inputTokens", 0)
            output_tokens = usage.get("outputTokens", 0)
            cache_read = usage.get("cacheReadInputTokens", 0)
            cache_write = usage.get("cacheWriteInputTokens", 0)

            # Rates are $/1M tokens
            input_rate = pricing.get("input", 0) / 1_000_000
            output_rate = pricing.get("output", 0) / 1_000_000
            cache_read_rate = pricing.get("cache_read", 0) / 1_000_000
            cache_write_rate = pricing.get("cache_write", 0) / 1_000_000

            input_cost = input_tokens * input_rate
            output_cost = output_tokens * output_rate
            cache_read_cost = cache_read * cache_read_rate
            cache_write_cost = cache_write * cache_write_rate
            total_cost = input_cost + output_cost + cache_read_cost + cache_write_cost

            result["cost"] = {
                "model": self._model_id,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "cache_read": cache_read,
                "cache_write": cache_write,
                "total_tokens": usage.get("totalTokens", 0),
                "input_cost": round(input_cost, 6),
                "output_cost": round(output_cost, 6),
                "cache_read_cost": round(cache_read_cost, 6),
                "cache_write_cost": round(cache_write_cost, 6),
                "total_cost": round(total_cost, 6),
                "input_rate_per_m": pricing.get("input", 0),
                "output_rate_per_m": pricing.get("output", 0),
            }

        # Store latency if available
        metrics = response.get("metrics", {})
        if metrics.get("latencyMs") is not None:
            result["latency_ms"] = metrics["latencyMs"]

        return result


def create_backend(config: Config) -> Backend:
    name = config.backend.lower().strip()
    if name in ("exe.dev", "exe", "exedev"):
        return ExeDevBackend(config)
    elif name in ("openrouter", "or"):
        return OpenRouterBackend(config)
    elif name in ("google", "gemini"):
        return GoogleBackend(config)
    elif name in ("bedrock", "aws"):
        return BedrockBackend(config)
    else:
        from .config import BACKEND_NAMES
        raise ValueError(f"Unknown backend '{config.backend}'. Available: {', '.join(BACKEND_NAMES)}")
