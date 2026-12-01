"""External tool plugin API (task 3).

Lets users add tools without editing ``tools.json`` or ``tools.py``.

A plugin is any importable module exposing two module-level callables::

    # my_tools/web_search.py
    def tool_definition() -> dict:
        return {
            "name": "web_search",
            "description": "Search the web and return the top results.",
            "input_schema": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        }

    def handle(inp: dict) -> str:
        return do_search(inp["query"])

Register it in ``~/.ryu/config.yml`` (or a project ``.ryu/config.yml``)::

    plugins:
      - my_tools.web_search

Design notes
------------
* **Plugins never shadow built-ins.** A plugin whose ``name`` collides with a
  core tool is rejected. Silently overriding ``bash`` or ``save`` would be a
  code-execution footgun, and the failure would be invisible in a transcript.
* **A broken plugin degrades, it does not crash the agent.** Import errors,
  malformed schemas and handler exceptions are collected as diagnostics and
  surfaced through ``validate_tool_registry``; the agent still starts.
* **Handlers are wrapped**, so a plugin raising an exception yields a normal
  ``Error: ...`` tool result the model can read and react to, exactly like a
  built-in tool failure.
"""

from __future__ import annotations

import importlib
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol, runtime_checkable

log = logging.getLogger("ryu")

_REQUIRED_KEYS = ("name", "description", "input_schema")


@runtime_checkable
class ToolPlugin(Protocol):
    """Structural type a plugin module must satisfy."""

    def tool_definition(self) -> dict[str, Any]:
        """Return a single tools.json-style schema entry."""
        ...

    def handle(self, inp: dict[str, Any]) -> str:
        """Execute the tool and return its result as a string."""
        ...


@dataclass
class LoadedPlugin:
    """A successfully loaded plugin: its schema entry plus its handler."""

    module: str
    name: str
    definition: dict[str, Any]
    handler: Callable[[dict[str, Any]], str]


@dataclass
class PluginLoadResult:
    """Outcome of loading every configured plugin module."""

    plugins: list[LoadedPlugin] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def definitions(self) -> list[dict[str, Any]]:
        return [p.definition for p in self.plugins]

    @property
    def handlers(self) -> dict[str, Callable[[dict[str, Any]], str]]:
        return {p.name: p.handler for p in self.plugins}


def _wrap_handler(name: str, fn: Callable[..., Any]) -> Callable[[dict[str, Any]], str]:
    """Normalize a plugin handler to ``handler(inp) -> str``.

    Mirrors how built-in handlers behave on failure: return an ``Error:``
    string rather than propagating, so one bad plugin cannot abort the
    agent's tool loop. ``SystemExit`` is contained too; ``KeyboardInterrupt``
    is not, because at run time it is the user's Ctrl-C.
    """

    def handler(inp: dict[str, Any]) -> str:
        try:
            result = fn(inp)
        except (Exception, SystemExit) as e:
            log.warning("plugin tool %r raised: %s", name, e)
            return f"Error: plugin tool '{name}' raised {type(e).__name__}: {e}"
        if result is None:
            return ""
        return result if isinstance(result, str) else str(result)

    return handler


_TOOL_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")


def _validate_definition(module_path: str, defn: Any, reserved: set[str]) -> tuple[dict | None, str | None]:
    """Check one plugin's tool definition. Returns ``(definition, error)``."""
    if not isinstance(defn, dict):
        return None, f"plugin '{module_path}': tool_definition() must return a dict, got {type(defn).__name__}"

    missing = [k for k in _REQUIRED_KEYS if k not in defn]
    if missing:
        return None, f"plugin '{module_path}': tool_definition() missing key(s): {', '.join(missing)}"

    name = defn.get("name")
    if not isinstance(name, str) or not name.strip():
        return None, f"plugin '{module_path}': tool definition has an empty or non-string 'name'"

    if not _TOOL_NAME.fullmatch(name):
        return None, (
            f"plugin '{module_path}': tool name {name!r} is invalid; "
            "provider APIs require ^[A-Za-z0-9_-]{1,64}$"
        )

    if name in reserved:
        return None, (
            f"plugin '{module_path}': tool name '{name}' collides with a built-in tool. "
            "Plugins may not override core tools -- rename the plugin tool."
        )

    if not isinstance(defn.get("input_schema"), dict):
        return None, f"plugin '{module_path}': 'input_schema' must be a dict"

    return defn, None


def load_plugins(module_paths: list[str], reserved_names: set[str] | None = None) -> PluginLoadResult:
    """Import each module path and collect its tool definition + handler.

    Args:
        module_paths: Importable dotted module paths from ``config.plugins``.
        reserved_names: Tool names already claimed by built-ins. Plugins
            colliding with these are rejected.

    Never raises: every failure becomes an entry in ``result.errors``,
    including ``SystemExit`` and ``KeyboardInterrupt`` raised by plugin code
    during import or ``tool_definition()`` (that is the plugin, not the user).
    """
    result = PluginLoadResult()
    reserved = set(reserved_names or ())
    seen: dict[str, str] = {}

    for raw in module_paths or []:
        module_path = str(raw).strip()
        if not module_path:
            continue

        try:
            mod = importlib.import_module(module_path)
        except (Exception, SystemExit, KeyboardInterrupt) as e:
            result.errors.append(f"plugin '{module_path}': import failed: {type(e).__name__}: {e}")
            continue

        tool_def_fn = getattr(mod, "tool_definition", None)
        handle_fn = getattr(mod, "handle", None)
        if not callable(tool_def_fn) or not callable(handle_fn):
            result.errors.append(
                f"plugin '{module_path}': must define module-level callables tool_definition() and handle(inp)"
            )
            continue

        try:
            raw_def = tool_def_fn()
        except (Exception, SystemExit, KeyboardInterrupt) as e:
            result.errors.append(f"plugin '{module_path}': tool_definition() raised {type(e).__name__}: {e}")
            continue

        defn, err = _validate_definition(module_path, raw_def, reserved)
        if err:
            result.errors.append(err)
            continue
        assert defn is not None

        name = defn["name"]
        if name in seen:
            result.errors.append(
                f"plugin '{module_path}': tool name '{name}' already registered by plugin '{seen[name]}'"
            )
            continue
        seen[name] = module_path

        result.plugins.append(
            LoadedPlugin(
                module=module_path,
                name=name,
                definition=defn,
                handler=_wrap_handler(name, handle_fn),
            )
        )
        log.debug("loaded plugin tool %r from %s", name, module_path)

    return result
