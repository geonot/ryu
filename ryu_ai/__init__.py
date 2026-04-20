"""ryu-ai package — minimal Quinn-derived AI agent."""

from .backends import (
    Backend,
    BedrockBackend,
    ExeDevBackend,
    GoogleBackend,
    OpenRouterBackend,
    create_backend,
)
from .config import BACKEND_NAMES, MODEL_ALIASES, Config
from .context import ContextManager, ConversationTurn
from .core import Ryu, main
from .file_overview import dir_overview, file_structure_overview
from .models import OpenRouterModel, OpenRouterModelRegistry, get_openrouter_registry
from .tasks import TaskManager
from .tools import ToolExecutor

__all__ = [
    "Backend", "BedrockBackend", "ExeDevBackend", "GoogleBackend", "OpenRouterBackend", "create_backend",
    "BACKEND_NAMES", "Config", "MODEL_ALIASES",
    "ContextManager", "ConversationTurn",
    "Ryu", "main",
    "file_structure_overview", "dir_overview",
    "OpenRouterModel", "OpenRouterModelRegistry", "get_openrouter_registry",
    "TaskManager",
    "ToolExecutor",
]
