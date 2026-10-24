"""ryu-ai package — minimal Quinn-derived AI agent."""

from .backends import (
    AnthropicAWSBackend,
    AnthropicBackend,
    Backend,
    ClaudeCodeBackend,
    CompatBackend,
    GoogleBackend,
    OpenAIBackend,
    OpenRouterBackend,
    create_backend,
)
from .client import ChatResponse, RyuClient, Settings
from .config import BACKEND_NAMES, MODEL_ALIASES, Config
from .context import ContextManager, ConversationTurn, EffortBlock
from .core import Ryu, main
from .file_overview import dir_overview, file_structure_overview
from .ir import SystemPrompt
from .models import OpenRouterModel, OpenRouterModelRegistry, get_openrouter_registry
from .profiles import PROFILES, Profile, get_profile
from .tasks import TaskManager
from .tools import ToolExecutor

__all__ = [
    "AnthropicAWSBackend",
    "AnthropicBackend",
    "Backend",
    "ClaudeCodeBackend",
    "CompatBackend",
    "GoogleBackend",
    "OpenAIBackend",
    "OpenRouterBackend",
    "create_backend",
    "ChatResponse",
    "RyuClient",
    "Settings",
    "BACKEND_NAMES",
    "Config",
    "MODEL_ALIASES",
    "ContextManager",
    "ConversationTurn",
    "EffortBlock",
    "SystemPrompt",
    "Profile",
    "PROFILES",
    "get_profile",
    "Ryu",
    "main",
    "file_structure_overview",
    "dir_overview",
    "OpenRouterModel",
    "OpenRouterModelRegistry",
    "get_openrouter_registry",
    "TaskManager",
    "ToolExecutor",
]
