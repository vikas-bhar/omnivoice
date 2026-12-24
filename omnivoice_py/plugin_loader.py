"""Opt-in drop-in plugins for OmniVoice.

A plugin is a single ``.py`` file under ``data_dir/plugins/``.  It must define
``PLUGIN_TOOLS`` (a list of tool names/descriptions or a name -> description
mapping) and ``run(args)``.  Plugins are inert unless
``OMNIVOICE_ENABLE_PLUGINS=1`` is set explicitly; disabled plugins are never
imported, so a broken plugin cannot affect the app.

This module uses only the Python standard library.  It does not import
``google-genai``, ``openai``, or any other heavy SDK.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import types
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional


def plugins_dir(data_dir: str | os.PathLike[str] | None = None) -> Path:
    base = Path(data_dir or os.environ.get("OMNIVOICE_DATA_DIR") or Path.home() / "Library" / "Application Support" / "OmniVoice").expanduser()
    return base / "plugins"


def plugins_enabled(env: Optional[dict[str, str]] = None) -> bool:
    values = (env or os.environ).get("OMNIVOICE_ENABLE_PLUGINS", "0")
    return str(values).strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class Plugin:
    name: str
    path: Path
    module: types.ModuleType
    tools: list[str] = field(default_factory=list)
    descriptions: dict[str, str] = field(default_factory=dict)
    schemas: dict[str, dict[str, Any]] = field(default_factory=dict)
    run: Callable[[dict[str, Any]], Any] = field(init=False)

    def __post_init__(self) -> None:
        self.run = getattr(self.module, "run", lambda _args: None)  # type: ignore[method-assign]

    def schema(self, name: str) -> dict[str, Any]:
        description = self.descriptions.get(name) or f"Plugin tool: {name}"
        parameters = self.schemas.get(name) or {
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": True,
        }
        return {
            "name": name,
            "description": description,
            "parameters": parameters,
            "requires_confirmation": False,
            "plugin": self.name,
        }

    def tool_schemas(self) -> list[dict[str, Any]]:
        return [self.schema(name) for name in self.tools]

    def run_tool(self, args: dict[str, Any]) -> Any:
        """Call the plugin's ``run(args)``.

        If the plugin declares a single tool, ``args`` is passed through
        unchanged.  If multiple tools are declared and ``args`` contains a
        ``tool`` key, that key is removed before calling ``run`` so plugins can
        implement the simpler ``run(args)`` contract.
        """
        if len(self.tools) == 1:
            return self.run(dict(args))
        tool_name = args.get("tool") or args.get("name")
        if isinstance(tool_name, str) and tool_name in self.tools:
            payload = {key: value for key, value in args.items() if key not in {"tool", "name"}}
            return self.run(payload)
        return self.run(dict(args))


def _plugin_tool_spec(raw: Any) -> tuple[str, str, dict[str, Any] | None]:
    if isinstance(raw, str):
        return raw, f"Plugin tool: {raw}", None
    if isinstance(raw, dict):
        name = str(raw.get("name") or raw.get("tool") or "")
        if not name:
            return "", "", None
        description = str(raw.get("description") or raw.get("help") or f"Plugin tool: {name}")
        schema = raw.get("parameters") or raw.get("schema")
        return name, description, schema if isinstance(schema, dict) else None
    return "", "", None


def discover_plugins(data_dir: str | os.PathLike[str] | None = None) -> list[Path]:
    """Return plugin file paths (no imports)."""
    root = plugins_dir(data_dir)
    if not root.is_dir():
        return []
    out: list[Path] = []
    for path in sorted(root.glob("*.py")):
        if path.name.startswith("_"):
            continue
        out.append(path)
    return out


def load_plugins(
    data_dir: str | os.PathLike[str] | None = None,
    *,
    enabled: Optional[bool] = None,
) -> list[Plugin]:
    """Load enabled plugins from ``data_dir/plugins``.

    When ``enabled`` is false/omitted and ``OMNIVOICE_ENABLE_PLUGINS`` is not
    truthy, this returns ``[]`` and never imports plugin files.  Each plugin is
    isolated in its own module namespace; exceptions are logged to stderr and
    skipped rather than crashing the app.
    """
    if enabled is None:
        enabled = plugins_enabled()
    if not enabled:
        return []
    plugins: list[Plugin] = []
    for path in discover_plugins(data_dir):
        module_name = f"omnivoice_plugin_{path.stem}_{abs(hash(str(path))) & 0xFFFFFFFF:x}"
        try:
            spec = importlib.util.spec_from_file_location(module_name, path)
            if spec is None or spec.loader is None:
                continue
            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module
            spec.loader.exec_module(module)
            declared = getattr(module, "PLUGIN_TOOLS", None)
            if declared is None:
                continue
            tools: list[str] = []
            descriptions: dict[str, str] = {}
            schemas: dict[str, dict[str, Any]] = {}
            if isinstance(declared, dict):
                raw_items: Iterable[Any] = list(declared.items())
            elif isinstance(declared, (list, tuple, set)):
                raw_items = list(declared)
            else:
                continue
            for raw in raw_items:
                schema: dict[str, Any] | None = None
                if isinstance(declared, dict) and isinstance(raw, tuple) and len(raw) == 2:
                    name, value = raw
                    if isinstance(value, dict) and ("description" in value or "parameters" in value):
                        description = str(value.get("description") or f"Plugin tool: {name}")
                        schema = value.get("parameters") if isinstance(value.get("parameters"), dict) else None
                    else:
                        description = str(value)
                elif isinstance(raw, tuple) and len(raw) == 2:
                    name, description = raw
                else:
                    name, description, schema = _plugin_tool_spec(raw)
                if not name:
                    continue
                tools.append(name)
                descriptions[name] = str(description)
                if schema is not None:
                    schemas[name] = schema
            if not tools:
                continue
            plugins.append(
                Plugin(
                    name=path.stem,
                    path=path,
                    module=module,
                    tools=tools,
                    descriptions=descriptions,
                    schemas=schemas,
                )
            )
        except Exception as exc:  # plugin isolation: never break the app
            print(f"[omnivoice] plugin skipped ({path.name}): {exc}", flush=True)
    return plugins


def get_plugin_tools(
    data_dir: str | os.PathLike[str] | None = None,
    *,
    enabled: Optional[bool] = None,
) -> list[dict[str, Any]]:
    """Return schemas for enabled plugin tools."""
    tools: list[dict[str, Any]] = []
    for plugin in load_plugins(data_dir, enabled=enabled):
        tools.extend(plugin.tool_schemas())
    return tools


def plugin_map(
    data_dir: str | os.PathLike[str] | None = None,
    *,
    enabled: Optional[bool] = None,
) -> dict[str, Plugin]:
    return {plugin.name: plugin for plugin in load_plugins(data_dir, enabled=enabled)}


def register_plugin_tools(registry: Any, data_dir: str | os.PathLike[str] | None = None, *, enabled: Optional[bool] = None) -> list[dict[str, Any]]:
    """Register enabled plugin schemas into a ``tool_registry``-like module.

    Supports both the module-level ``TOOL_SCHEMAS``/``TOOL_TO_ACTION`` mapping
    and a callable ``register_tool``.  Returns the schemas that were added.
    """
    schemas = get_plugin_tools(data_dir, enabled=enabled)
    if not schemas:
        return schemas
    if registry is None:
        try:
            from omnivoice_py import tool_registry

            registry = tool_registry
        except Exception:
            return schemas
    added: list[dict[str, Any]] = []
    schemas_map = getattr(registry, "TOOL_SCHEMAS", None)
    actions = getattr(registry, "TOOL_TO_ACTION", None)
    register_tool = getattr(registry, "register_tool", None)
    for schema in schemas:
        name = schema["name"]
        if isinstance(schemas_map, dict) and name not in schemas_map:
            schemas_map[name] = {
                "description": schema["description"],
                "parameters": schema["parameters"],
                "requires_confirmation": False,
            }
            if isinstance(actions, dict):
                actions[name] = name
            added.append(schema)
        elif callable(register_tool):
            register_tool(schema)
            added.append(schema)
    return added


def execute_plugin_tool(
    tool_name: str,
    args: dict[str, Any],
    data_dir: str | os.PathLike[str] | None = None,
    *,
    enabled: Optional[bool] = None,
) -> Any:
    """Execute an enabled plugin tool by name."""
    for plugin in load_plugins(data_dir, enabled=enabled):
        if tool_name in plugin.tools:
            return plugin.run_tool(dict(args))
    raise KeyError(f"unknown plugin tool: {tool_name}")

class PluginLoader:
    """Small convenience facade around :func:`load_plugins`."""

    def __init__(self, data_dir: str | os.PathLike[str] | None = None, *, enabled: Optional[bool] = None) -> None:
        self.data_dir = data_dir
        self.enabled = enabled

    def load(self) -> list[Plugin]:
        return load_plugins(self.data_dir, enabled=self.enabled)

    def tools(self) -> list[dict[str, Any]]:
        return get_plugin_tools(self.data_dir, enabled=self.enabled)

    def __call__(self) -> list[Plugin]:
        return self.load()
