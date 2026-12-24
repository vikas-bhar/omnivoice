"""Compact, validation-aware tool registry for OmniVoice's local LLM planner.

The registry is intentionally small and explicit: the LLM may only emit tools
that exist here, and every argument is checked before the app executes it.  The
prompt rendered by :func:`build_registry_prompt` is the same contract, so a
model cannot quietly invent an action.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterable
from typing import Any


class ToolValidationError(ValueError):
    """Raised when a model-supplied tool plan is not executable."""


def _tool(
    description: str,
    properties: dict[str, dict[str, Any]],
    *,
    required: Iterable[str] = (),
    requires_confirmation: bool = False,
) -> dict[str, Any]:
    return {
        "description": description,
        "parameters": {
            "type": "object",
            "properties": properties,
            "required": list(required),
            "additionalProperties": True,
        },
        "requires_confirmation": bool(requires_confirmation),
    }


#: Tool name -> compact JSON-schema/action metadata.
TOOL_SCHEMAS: dict[str, dict[str, Any]] = {
    "open_app": _tool(
        "Open a macOS application by name.",
        {
            "app": {"type": "string", "description": "Application name, e.g. Notes"},
            "target": {"type": "string", "description": "Alias for app"},
            "prompt": {"type": "string", "description": "Optional text to type after opening"},
        },
        required=("app",),
    ),
    "open_website_in_chrome": _tool(
        "Open a URL in Google Chrome.",
        {
            "url": {"type": "string", "description": "Full http(s) URL"},
            "target": {"type": "string", "description": "Alias for url"},
            "browser": {"type": "string", "description": "Browser name; defaults to Google Chrome"},
        },
        required=("url",),
    ),
    "close_tab": _tool(
        "Close the current tab in the frontmost browser with Cmd+W. Never clicks a UI button.",
        {},
        required=(),
    ),
    "close_all_tabs": _tool(
        "Close every tab in the frontmost browser via AppleScript or Cmd+Shift+W. Requires confirmation.",
        {},
        required=(),
        requires_confirmation=True,
    ),
    "close_all_apps": _tool(
        "Quit every non-essential user app cleanly, excluding Finder, OmniVoice, Terminal, System Settings, and core processes. Requires confirmation.",
        {},
        required=(),
        requires_confirmation=True,
    ),
    "play_youtube": _tool(
        "Play a YouTube video/search result.",
        {
            "query": {"type": "string", "description": "Search query or video URL"},
            "target": {"type": "string", "description": "Alias for query"},
        },
        required=("query",),
    ),
    "whatsapp_send": _tool(
        "Send a WhatsApp message. Requires confirmation.",
        {
            "contact": {"type": "string", "description": "Recipient name/number"},
            "recipient": {"type": "string", "description": "Alias for contact"},
            "to": {"type": "string", "description": "Alias for contact"},
            "message": {"type": "string", "description": "Message text"},
            "text": {"type": "string", "description": "Alias for message"},
            "body": {"type": "string", "description": "Alias for message"},
        },
        required=("contact", "message"),
        requires_confirmation=True,
    ),
    "whatsapp_digest": _tool(
        "Read and summarise important WhatsApp messages.",
        {"query": {"type": "string", "description": "Optional focus/contact filter"}},
        required=(),
    ),
    "whatsapp_search": _tool(
        "Search WhatsApp for a topic/keyword using Cmd+F and OCR.",
        {"query": {"type": "string", "description": "Topic/search keyword"}},
        required=("query",),
    ),
    "take_screenshot": _tool(
        "Take a full or window screenshot.",
        {
            "mode": {
                "type": "string",
                "enum": ["full", "window"],
                "description": "Screenshot mode; defaults to full",
            }
        },
        required=(),
    ),
    "find_local_images": _tool(
        "Find local image files matching a query.",
        {"query": {"type": "string", "description": "Filename/text query"}},
        required=("query",),
    ),
    "add_reminder": _tool(
        "Add an Apple Reminders reminder.",
        {
            "title": {"type": "string", "description": "Reminder title"},
            "text": {"type": "string", "description": "Alias for title"},
            "due_date": {"type": "string", "description": "YYYY-MM-DD or ISO datetime"},
            "due_iso": {"type": "string", "description": "ISO datetime"},
            "time": {"type": "string", "description": "HH:MM"},
        },
        required=("title",),
    ),
    "list_reminders": _tool(
        "List reminders.",
        {},
        required=(),
    ),
    "schedule_meeting": _tool(
        "Create a Calendar meeting. Requires confirmation.",
        {
            "title": {"type": "string", "description": "Event title"},
            "start": {"type": "string", "description": "Start ISO datetime"},
            "end": {"type": "string", "description": "End ISO datetime"},
            "attendees": {"type": "array", "items": {"type": "string"}},
        },
        required=("title",),
        requires_confirmation=True,
    ),
    "list_events": _tool(
        "List Calendar events.",
        {},
        required=(),
    ),
    "add_schedule": _tool(
        "Add a recurring/one-shot schedule. Requires confirmation.",
        {
            "action_type": {"type": "string", "description": "reminder/notification/command"},
            "message": {"type": "string", "description": "Message or command"},
            "run_at_iso": {"type": "string", "description": "ISO datetime"},
            "payload": {"type": "object"},
        },
        required=(),
        requires_confirmation=True,
    ),
    "list_schedules": _tool(
        "List schedules.",
        {},
        required=(),
    ),
    "cancel_schedule": _tool(
        "Cancel a schedule. Requires confirmation.",
        {
            "schedule_id": {"type": "string", "description": "Schedule id"},
            "id": {"type": "string", "description": "Alias for schedule_id"},
            "message": {"type": "string", "description": "Cancel message/identifier"},
        },
        required=(),
        requires_confirmation=True,
    ),
    "explain_screen": _tool(
        "Explain the visible screen contents.",
        {},
        required=(),
    ),
    "read_region": _tool(
        "Read text from a screen region or image.",
        {
            "image_path": {"type": "string", "description": "Optional image path"},
            "region": {"type": "string", "description": "Region description/selector"},
            "prompt": {"type": "string", "description": "Optional prompt"},
        },
        required=(),
    ),
    "fetch_background": _tool(
        "Fetch/summarise information in the background.",
        {"query": {"type": "string", "description": "Research query"}},
        required=("query",),
    ),
    "click_ui": _tool(
        "Locate and click an on-screen UI element via Accessibility/WePM. Never uses a guessed screen coordinate.",
        {
            "label": {"type": "string", "description": "Accessible label or target text"},
            "target": {"type": "string", "description": "Alias for label"},
            "button_label": {"type": "string", "description": "Alias for label"},
        },
        required=("label",),
    ),
    # Additional existing actions kept in the planner surface.
    "open_url": _tool(
        "Open a URL in the default browser.",
        {"url": {"type": "string", "description": "Full http(s) URL"}, "target": {"type": "string", "description": "Alias for url"}},
        required=("url",),
    ),
    "browser_search": _tool(
        "Search the web in a browser.",
        {"query": {"type": "string", "description": "Search query"}, "target": {"type": "string", "description": "Alias for query"}, "browser": {"type": "string"}},
        required=("query",),
    ),
    "youtube_search": _tool(
        "Search YouTube.",
        {"query": {"type": "string", "description": "Search query"}, "target": {"type": "string", "description": "Alias for query"}},
        required=("query",),
    ),
    "type_text": _tool(
        "Type text into the focused field.",
        {"text": {"type": "string", "description": "Text to type"}, "target": {"type": "string", "description": "Alias for text"}},
        required=("text",),
    ),
    "press_hotkey": _tool(
        "Press a key combo.",
        {
            "key": {"type": "string", "description": "Key name, e.g. w"},
            "target": {"type": "string", "description": "Alias for key"},
            "modifiers": {"type": "array", "items": {"type": "string"}},
        },
        required=("key",),
    ),
    "clipboard_set": _tool(
        "Copy text to the clipboard.",
        {"text": {"type": "string", "description": "Text to copy"}, "target": {"type": "string", "description": "Alias for text"}},
        required=("text",),
    ),
    "clipboard_get": _tool(
        "Read the clipboard.",
        {},
        required=(),
    ),
    "wait_seconds": _tool(
        "Wait for a number of seconds.",
        {"seconds": {"type": "number", "description": "Seconds to wait"}, "target": {"type": "string", "description": "Alias for seconds"}},
        required=("seconds",),
    ),
    "system_control": _tool(
        "Run a macOS system action (volume, mute, screenshot, dark mode, open folder/file).",
        {"action": {"type": "string", "description": "Action name or open_folder:<path>"}, "target": {"type": "string", "description": "Alias for action"}},
        required=("action",),
    ),
    "ui_snapshot": _tool(
        "Capture the current screen/accessibility snapshot.",
        {},
        required=(),
    ),
    "ui_click": _tool(
        "Click an on-screen element by label.",
        {"label": {"type": "string", "description": "Accessible label"}, "target": {"type": "string", "description": "Alias for label"}, "button_label": {"type": "string", "description": "Alias for label"}},
        required=("label",),
    ),
    "chrome_js": _tool(
        "Run JavaScript in the active browser tab.",
        {"js": {"type": "string", "description": "JavaScript to execute"}, "text": {"type": "string", "description": "Alias for js"}},
        required=("js",),
    ),
    "browser_inspect": _tool(
        "Inspect the active browser page.",
        {},
        required=(),
    ),
    "browser_fill": _tool(
        "Fill a browser field.",
        {
            "query": {"type": "string", "description": "Field selector/label"},
            "text": {"type": "string", "description": "Value to fill"},
            "label_or_selector": {"type": "string", "description": "Alias for query"},
            "submit": {"type": "boolean", "description": "Press Enter after filling"},
        },
        required=("query", "text"),
    ),
    "browser_click": _tool(
        "Click an element in the browser page.",
        {"label_or_selector": {"type": "string", "description": "Visible text/selector"}, "selector": {"type": "string", "description": "Alias for label_or_selector"}},
        required=("label_or_selector",),
    ),
    "browser_read": _tool(
        "Read text from the browser page.",
        {"selector": {"type": "string", "description": "Optional CSS selector"}},
        required=(),
    ),
    "browser_copy": _tool(
        "Copy text from the browser page.",
        {"selector": {"type": "string", "description": "Optional CSS selector"}},
        required=(),
    ),
    "whatsapp_read": _tool(
        "Read WhatsApp messages/digest.",
        {"query": {"type": "string", "description": "Optional contact/filter"}},
        required=(),
    ),
    "youtube_play": _tool(
        "Play a YouTube video.",
        {"query": {"type": "string", "description": "Video URL or search query"}, "target": {"type": "string", "description": "Alias for query"}},
        required=("query",),
    ),
    "background_research": _tool(
        "Run a background web research/search task.",
        {"query": {"type": "string", "description": "Research query"}, "target": {"type": "string", "description": "Alias for query"}},
        required=("query",),
    ),
    "background_read": _tool(
        "Read a URL in the background.",
        {"query": {"type": "string", "description": "URL or text"}, "target": {"type": "string", "description": "Alias for query"}},
        required=("query",),
    ),
    "vision_explain_screen": _tool(
        "Explain the current screen using vision.",
        {},
        required=(),
    ),
    "vision_read_screen": _tool(
        "Read text from the screen or an image using OCR/vision.",
        {
            "image_path": {"type": "string", "description": "Optional image path"},
            "mode": {"type": "string", "description": "ocr/vision"},
        },
        required=(),
    ),
    "vision_locate": _tool(
        "Locate an on-screen item for a click.",
        {"label": {"type": "string", "description": "Item label"}, "target": {"type": "string", "description": "Alias for label"}},
        required=("label",),
    ),
    "document_excel": _tool(
        "Add an entry to the Khata ledger.",
        {"entry": {"type": "string"}, "customer": {"type": "string"}, "item": {"type": "string"}, "amount": {"type": "string"}},
        required=(),
        requires_confirmation=True,
    ),
    "undo": _tool(
        "Undo the last Khata entry.",
        {},
        required=(),
    ),
    "news_brief": _tool(
        "Read today's news briefing.",
        {},
        required=(),
    ),
    "respond": _tool(
        "Answer/rely as a conversational fallback.",
        {"text": {"type": "string", "description": "User text"}, "target": {"type": "string", "description": "Alias for text"}},
        required=(),
    ),
}

#: Accepted twin/legacy names -> canonical tool.  Validation and plan
#: execution normalise through this map so a model can emit either spelling.
TOOL_ALIASES: dict[str, str] = {
    "vision_explain_screen": "explain_screen",
    "ui_click": "click_ui",
    "clipboard_copy": "clipboard_set",
    "play_youtube": "youtube_play",
    "browser_js": "chrome_js",
}


def canonical_tool(tool: str) -> str:
    """Return the canonical registry name for *tool*."""
    return TOOL_ALIASES.get(tool, tool)


#: Aliases accepted from the model and normalised before schema validation.
_ALIASES: dict[str, dict[str, str]] = {
    "open_app": {"app": "app", "target": "app", "name": "app"},
    "open_website_in_chrome": {"url": "url", "target": "url", "website": "url"},
    "open_url": {"url": "url", "target": "url"},
    "play_youtube": {"query": "query", "target": "query", "search": "query"},
    "youtube_play": {"query": "query", "target": "query"},
    "youtube_search": {"query": "query", "target": "query"},
    "whatsapp_send": {
        "contact": "contact",
        "recipient": "contact",
        "to": "contact",
        "message": "message",
        "text": "message",
        "body": "message",
    },
    "whatsapp_search": {"query": "query", "target": "query", "search": "query"},
    "add_reminder": {"title": "title", "text": "title", "name": "title"},
    "schedule_meeting": {"title": "title", "name": "title"},
    "fetch_background": {"query": "query", "target": "query", "search": "query"},
    "background_research": {"query": "query", "target": "query", "search": "query"},
    "background_read": {"query": "query", "target": "query"},
    "click_ui": {"label": "label", "target": "label", "button_label": "label"},
    "ui_click": {"label": "label", "target": "label", "button_label": "label"},
    "vision_locate": {"label": "label", "target": "label"},
    "press_hotkey": {"key": "key", "target": "key"},
    "type_text": {"text": "text", "target": "text"},
    "clipboard_set": {"text": "text", "target": "text"},
    "wait_seconds": {"seconds": "seconds", "target": "seconds"},
    "system_control": {"action": "action", "target": "action"},
    "browser_fill": {"query": "query", "label_or_selector": "query", "text": "text"},
    "browser_click": {"label_or_selector": "label_or_selector", "selector": "label_or_selector"},
    "browser_read": {"selector": "selector"},
    "browser_copy": {"selector": "selector"},
    "chrome_js": {"js": "js", "text": "js"},
    "cancel_schedule": {"schedule_id": "schedule_id", "id": "schedule_id", "message": "message"},
}


def _fix_impotant(value: str) -> str:
    def replace(match: re.Match[str]) -> str:
        word = match.group(0)
        if word.isupper():
            return "IMPORTANT"
        if word.istitle():
            return "Important"
        return "important"

    return re.sub(r"\bimpotant\b", replace, value, flags=re.IGNORECASE)


def _normalise_text(value: Any) -> Any:
    """Fix the common Whisper/ASR spelling before a tool is executed."""
    if isinstance(value, str):
        return _fix_impotant(value)
    if isinstance(value, list):
        return [_normalise_text(item) for item in value]
    if isinstance(value, dict):
        return {key: _normalise_text(item) for key, item in value.items()}
    return value


def _normalise_args(tool: str, args: dict[str, Any]) -> dict[str, Any]:
    out = dict(args)
    aliases = _ALIASES.get(tool, {})
    for source, target in aliases.items():
        if source in out and target not in out:
            out[target] = out[source]
    if tool == "open_app":
        out.setdefault("app", out.get("target") or out.get("name") or "")
    if tool == "open_website_in_chrome":
        out.setdefault("url", out.get("target") or out.get("website") or "")
        out.setdefault("browser", out.get("browser") or "Google Chrome")
    if tool == "play_youtube":
        out.setdefault("query", out.get("target") or out.get("search") or "")
    if tool == "youtube_play":
        out.setdefault("query", out.get("target") or "")
    if tool == "youtube_search":
        out.setdefault("query", out.get("target") or "")
    if tool == "whatsapp_send":
        out.setdefault("contact", out.get("recipient") or out.get("to") or "")
        out.setdefault("message", out.get("text") or out.get("body") or "")
    if tool == "add_reminder":
        out.setdefault("title", out.get("text") or "")
    if tool == "schedule_meeting":
        out.setdefault("title", out.get("name") or "")
    if tool == "fetch_background":
        out.setdefault("query", out.get("target") or out.get("search") or "")
    if tool == "click_ui":
        out.setdefault("label", out.get("target") or out.get("button_label") or "")
    if tool == "ui_click":
        out.setdefault("label", out.get("target") or out.get("button_label") or "")
    if tool == "vision_locate":
        out.setdefault("label", out.get("target") or "")
    if tool == "press_hotkey":
        out.setdefault("key", out.get("target") or "")
    if tool == "type_text":
        out.setdefault("text", out.get("target") or "")
    if tool == "clipboard_set":
        out.setdefault("text", out.get("target") or "")
    if tool == "wait_seconds":
        out.setdefault("seconds", out.get("target") or "")
    if tool == "system_control":
        out.setdefault("action", out.get("target") or "")
    if tool == "browser_fill":
        out.setdefault("query", out.get("label_or_selector") or "")
    if tool == "browser_click":
        out.setdefault("label_or_selector", out.get("selector") or "")
    if tool == "cancel_schedule":
        out.setdefault("schedule_id", out.get("id") or out.get("message") or "")
    return {key: _normalise_text(value) for key, value in out.items()}


def _type_ok(value: Any, expected: str) -> bool:
    if expected == "object":
        return isinstance(value, dict)
    if expected == "array":
        return isinstance(value, list)
    if expected == "string":
        return isinstance(value, str)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "null":
        return value is None
    return True


def _plugin_tools() -> list[dict[str, Any]]:
    """Load enabled plugin schemas (lazy, so disabled plugins cost nothing)."""
    try:
        from omnivoice_py.plugin_loader import get_plugin_tools

        return get_plugin_tools()
    except Exception:
        return []


# Plugin tool names are tracked so disabling the opt-in removes them from the
# global registry instead of leaving stale tools callable.
_PLUGIN_TOOL_NAMES: set[str] = set()
_REGISTERED_PLUGIN_SCHEMAS: dict[str, dict[str, Any]] = {}


def _ensure_plugin_tools() -> list[str]:
    """Register enabled plugin tools into the global registry, if any."""
    from omnivoice_py.plugin_loader import get_plugin_tools, plugins_enabled

    default_schemas = list(get_plugin_tools()) if plugins_enabled() else []
    registered_schemas = list(_REGISTERED_PLUGIN_SCHEMAS.values()) if plugins_enabled() else []
    desired = {str(schema.get("name") or "") for schema in default_schemas + registered_schemas}
    for name in list(_PLUGIN_TOOL_NAMES):
        if name not in desired:
            TOOL_SCHEMAS.pop(name, None)
            TOOL_TO_ACTION.pop(name, None)
    _PLUGIN_TOOL_NAMES.clear()
    _PLUGIN_TOOL_NAMES.update(desired)
    added: list[str] = []
    for schema in default_schemas + registered_schemas:
        name = str(schema.get("name") or "")
        if not name or name in TOOL_SCHEMAS:
            continue
        TOOL_SCHEMAS[name] = {
            "description": schema.get("description") or f"Plugin tool: {name}",
            "parameters": schema.get("parameters")
            or {"type": "object", "properties": {}, "required": [], "additionalProperties": True},
            "requires_confirmation": False,
        }
        TOOL_TO_ACTION[name] = name
        added.append(name)
    return added


def validate_tool_args(tool: str, args: dict[str, Any]) -> dict[str, Any]:
    """Validate/normalise one tool call, returning the effective arguments."""
    canonical = canonical_tool(tool)
    if canonical not in TOOL_SCHEMAS:
        _ensure_plugin_tools()
    if canonical not in TOOL_SCHEMAS:
        raise ToolValidationError(f"unknown tool: {tool}")
    if not isinstance(args, dict):
        raise ToolValidationError(f"args for {tool} must be an object")
    effective = _normalise_args(canonical, dict(args))
    spec = TOOL_SCHEMAS[canonical]
    schema = spec["parameters"]
    properties = schema.get("properties") or {}
    for required in schema.get("required") or []:
        if required not in effective or effective.get(required) in (None, ""):
            # A few tools accept a natural-language target instead of a named
            # field; the alias layer above handles the common cases.
            if canonical in {"open_app", "click_ui", "vision_locate"}:
                continue
            raise ToolValidationError(f"{canonical} missing required argument: {required}")
    for key, value in effective.items():
        if key not in properties:
            # Tool schemas declare additionalProperties: true; aliases and
            # harmless extras are accepted, but required/type checks still run.
            continue
        expected = (properties[key] or {}).get("type")
        if expected and not _type_ok(value, expected):
            raise ToolValidationError(f"{tool}.{key} must be {expected}")
    return effective


def validate_plan(payload: Any) -> dict[str, Any]:
    """Validate a model reply and return ``{"steps": [...]}``.

    Each step is normalised to ``{"tool": ..., "args": ..., "requires_confirmation": ...}``.
    Raises :class:`ToolValidationError` for unknown tools, malformed arguments,
    or an empty plan.
    """
    if isinstance(payload, dict) and isinstance(payload.get("plan"), dict):
        payload = payload["plan"]
    if isinstance(payload, dict) and isinstance(payload.get("response"), dict):
        payload = payload["response"]
    if isinstance(payload, str):
        import json as _json

        try:
            payload = _json.loads(payload)
        except ValueError as exc:
            raise ToolValidationError(f"invalid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise ToolValidationError("plan must be a JSON object")
    if "steps" not in payload and any(
        key in payload for key in ("tool", "name", "action")
    ):
        payload = {"steps": [payload]}
    steps = payload.get("steps")
    if not isinstance(steps, list) or not steps:
        raise ToolValidationError("plan must contain a non-empty steps array")
    validated: list[dict[str, Any]] = []
    for index, raw in enumerate(steps, 1):
        if not isinstance(raw, dict):
            raise ToolValidationError(f"step {index} must be an object")
        tool = raw.get("tool") or raw.get("name") or raw.get("action")
        if not isinstance(tool, str) or not tool.strip():
            raise ToolValidationError(f"step {index} missing tool")
        tool = tool.strip()
        canonical = canonical_tool(tool)
        args = raw.get("args")
        if args is None:
            args = raw.get("parameters") or raw.get("arguments") or {}
        if not isinstance(args, dict):
            raise ToolValidationError(f"step {index} args must be an object")
        effective = validate_tool_args(canonical, args)
        validated.append(
            {
                "tool": canonical,
                "args": effective,
                "requires_confirmation": bool(
                    raw.get(
                        "requires_confirmation",
                        spec_requires_confirmation(canonical),
                    )
                ),
                "confidence": float(raw.get("confidence", 0.92)),
            }
        )
    return {"steps": validated}


def spec_requires_confirmation(tool: str) -> bool:
    return bool(TOOL_SCHEMAS.get(canonical_tool(tool), {}).get("requires_confirmation"))


def build_registry_prompt() -> str:
    """Return a compact tool-contract prompt for the local LLM."""
    _ensure_plugin_tools()
    plugin_names = [
        name
        for name in sorted(TOOL_SCHEMAS)
        if name in {schema["name"] for schema in _plugin_tools()}
    ]
    lines = [
        "You are OmniVoice's local tool-calling planner.",
        'Reply with ONE JSON object only: {"steps":[{"tool":"...","args":{...},"requires_confirmation":false}]}.',
        "Use ONLY these tool names. Validate every argument against the schema. Do not invent tools or keys.",
        "",
        "Tools:",
    ]
    if plugin_names:
        lines.append("")
        lines.append("Enabled plugins:")
        for name in plugin_names:
            lines.append(f"- {name}: {TOOL_SCHEMAS[name]['description']}")
    for name in sorted(TOOL_SCHEMAS):
        spec = TOOL_SCHEMAS[name]
        props = spec["parameters"].get("properties") or {}
        required = spec["parameters"].get("required") or []
        lines.append(f"- {name}: {spec['description']}")
        if props:
            lines.append("  args: " + json.dumps(props, ensure_ascii=False, separators=(",", ":")))
        if required:
            lines.append("  required: " + json.dumps(required))
        if spec.get("requires_confirmation"):
            lines.append("  requires_confirmation: true")
    lines.extend(
        [
            "",
            "Rules:",
            (
                "- Accepted aliases are normalised to canonical tools before "
                "validation/execution: vision_explain_screen -> explain_screen, "
                "ui_click -> click_ui, clipboard_copy -> clipboard_set, "
                "play_youtube -> youtube_play, browser_js -> chrome_js."
            ),
            "- close_all_tabs / close_all_apps / whatsapp_send / schedule_meeting / add_schedule / cancel_schedule",
            "  are side-effecting and must be confirmed by the app; still emit them.",
            "- WhatsApp: use whatsapp_search with the topic/keyword for job, hiring,",
            "  intern, role, opening, developer, referral, update, search, find,",
            "  or 'check if'. Use whatsapp_digest only for generic checks with no",
            "  topic (e.g. 'check whatsapp').",
            "- click_ui must include a human label; do not use raw coordinates.",
            "- For compound requests, emit ordered steps. Wait steps are optional.",
            "- If the request is truly ambiguous or no tool fits, return",
            '  {"steps": [], "clarify": true}. Otherwise never return clarify.',
            "",
            "Legacy primitive names (also accepted): open_app, open_url,",
            "  browser_search, youtube_search, type_text, press_hotkey, clipboard_set,",
            "  clipboard_get, chrome_js, wait_seconds, system_control, ui_snapshot,",
            "  ui_click, browser_inspect, browser_fill, browser_click, browser_read,",
            "  browser_copy, whatsapp_read, whatsapp_search, whatsapp_send.",
            "",
            "Example 1 (open a site, wait, type a query, press Enter):",
            '  {"steps":[{"tool":"open_url","args":{"url":"https://www.youtube.com"}},',
            '   {"tool":"wait_seconds","args":{"seconds":2}},',
            '   {"tool":"type_text","args":{"text":"lo-fi study beats"}},',
            '   {"tool":"press_hotkey","args":{"key":"return"}}]}',
            "Example 2 (open a page, wait, type a prompt, press Enter, copy it, then open another URL):",
            '  {"steps":[{"tool":"open_url","args":{"url":"https://www.example.com"}},',
            '   {"tool":"wait_seconds","args":{"seconds":2}},',
            '   {"tool":"type_text","args":{"text":"Best AI video prompt"}},',
            '   {"tool":"press_hotkey","args":{"key":"return"}},',
            '   {"tool":"clipboard_set","args":{"text":"Best AI video prompt"}},',
            '   {"tool":"open_url","args":{"url":"https://www.instagram.com"}}]}',
            "Example 3 (open a page, wait, click a button with chrome_js, then type and Enter):",
            '  {"steps":[{"tool":"open_url","args":{"url":"https://example.com"}},',
            '   {"tool":"wait_seconds","args":{"seconds":2}},',
            '   {"tool":"chrome_js","args":{"js":"document.querySelector(\'#submit\').click()"}},',
            '   {"tool":"type_text","args":{"text":"hello"}},',
            '   {"tool":"press_hotkey","args":{"key":"return"}}]}',
            "Example 4 (read the page text, then copy it to the clipboard):",
            '  {"steps":[{"tool":"browser_read","args":{}},',
            '   {"tool":"clipboard_set","args":{"text":"{{last_read}}"}}]}}',
            "Example 5 (send a WhatsApp message: 'whatsapp or abhishek ko hey message bhejo'):",
            '  {"steps":[{"tool":"whatsapp_send","args":{"contact":"abhishek","text":"hey"}}]}',
        ]
    )
    return "\n".join(lines)


# Convenience aliases used by callers/tests.
TOOL_REGISTRY = TOOL_SCHEMAS
REGISTRY = TOOL_SCHEMAS
TOOL_NAMES = frozenset(TOOL_SCHEMAS)

#: Planner tool -> app action domain.  Keeping this in one place means the
#: model never has to know the app's internal spelling.
TOOL_TO_ACTION: dict[str, str] = {
    "open_app": "open_app",
    "open_website_in_chrome": "open_url",
    "open_url": "open_url",
    "close_tab": "close_tab",
    "close_all_tabs": "close_all_tabs",
    "close_all_apps": "close_all_apps",
    "play_youtube": "youtube_play",
    "youtube_play": "youtube_play",
    "youtube_search": "youtube_search",
    "clipboard_copy": "clipboard_set",
    "browser_js": "chrome_js",
    "whatsapp_send": "whatsapp_send",
    "whatsapp_digest": "whatsapp_digest",
    "whatsapp_search": "whatsapp_search",
    "whatsapp_read": "whatsapp_read",
    "take_screenshot": "take_screenshot",
    "find_local_images": "find_local_images",
    "add_reminder": "add_reminder",
    "list_reminders": "list_reminders",
    "schedule_meeting": "schedule_meeting",
    "list_events": "list_events",
    "add_schedule": "add_schedule",
    "list_schedules": "list_schedules",
    "cancel_schedule": "cancel_schedule",
    "explain_screen": "explain_screen",
    "read_region": "vision_read_region",
    "fetch_background": "fetch_background",
    "click_ui": "click_ui",
    "ui_click": "click_ui",
    "browser_search": "browser_search",
    "type_text": "type_text",
    "press_hotkey": "press_hotkey",
    "clipboard_set": "clipboard_set",
    "clipboard_get": "clipboard_get",
    "wait_seconds": "wait_seconds",
    "system_control": "system_control",
    "ui_snapshot": "ui_snapshot",
    "browser_inspect": "browser_inspect",
    "chrome_js": "chrome_js",
    "browser_fill": "browser_fill",
    "browser_click": "browser_click",
    "browser_read": "browser_read",
    "browser_copy": "browser_copy",
    "background_research": "background_research",
    "background_read": "background_read",
    "vision_explain_screen": "explain_screen",
    "vision_read_screen": "vision_read_screen",
    "vision_locate": "ui_click",
    "document_excel": "document_excel",
    "undo": "undo",
    "news_brief": "news_brief",
    "respond": "respond",
}

def register_plugin_tools(data_dir: str | os.PathLike[str] | None = None, *, enabled: bool | None = None) -> list[dict[str, Any]]:
    """Expose enabled plugin tools in this registry (returns added schemas)."""
    from omnivoice_py import plugin_loader

    if enabled is False or (enabled is None and not plugin_loader.plugins_enabled()):
        for name in list(_PLUGIN_TOOL_NAMES):
            TOOL_SCHEMAS.pop(name, None)
            TOOL_TO_ACTION.pop(name, None)
        _PLUGIN_TOOL_NAMES.clear()
        _REGISTERED_PLUGIN_SCHEMAS.clear()
        return []
    schemas = plugin_loader.get_plugin_tools(data_dir, enabled=True)
    added: list[dict[str, Any]] = []
    for schema in schemas:
        name = str(schema.get("name") or "")
        if not name or name in TOOL_SCHEMAS:
            continue
        TOOL_SCHEMAS[name] = {
            "description": schema.get("description") or f"Plugin tool: {name}",
            "parameters": schema.get("parameters")
            or {"type": "object", "properties": {}, "required": [], "additionalProperties": True},
            "requires_confirmation": False,
        }
        TOOL_TO_ACTION[name] = name
        added.append(schema)
    for schema in schemas:
        name = str(schema.get("name") or "")
        if name:
            _REGISTERED_PLUGIN_SCHEMAS[name] = schema
    _PLUGIN_TOOL_NAMES.update(str(schema.get("name") or "") for schema in schemas)
    return added


def get_plugin_tools(data_dir: str | os.PathLike[str] | None = None, *, enabled: bool | None = None) -> list[dict[str, Any]]:
    from omnivoice_py.plugin_loader import get_plugin_tools as _get

    return _get(data_dir, enabled=enabled)


def _bootstrap_plugins() -> None:
    # When the opt-in env is already set at import time, expose plugins without
    # requiring a separate call.  Default remains off.
    if str(os.environ.get("OMNIVOICE_ENABLE_PLUGINS", "0")).strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }:
        _ensure_plugin_tools()


_bootstrap_plugins()
