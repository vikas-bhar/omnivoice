"""Minimal MCP/stdio bridge for coding agents.

Run with::

    python3 -m omnivoice_py.mcp_server

The server speaks the small JSON-RPC subset used by Claude Code/Codex/Cursor:
``initialize``, ``tools/list``, ``tools/call`` and ``ping``.  It is intentionally
dependency-free: one JSON object per line on stdin/stdout, logs on stderr.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from typing import Any, Optional

_TOOLS: list[dict[str, Any]] = [
    {
        "name": "omnivoice_observe",
        "description": "Return the frontmost app/window and visible UI elements.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "app_name": {"type": "string", "description": "Optional app name filter."}
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "omnivoice_run_task",
        "description": "Run a spoken/written OmniVoice task in dry_run, guide, background or drive mode.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "mode": {
                    "type": "string",
                    "enum": ["dry_run", "guide", "background", "drive"],
                    "default": "background",
                },
            },
            "required": ["text"],
            "additionalProperties": False,
        },
    },
    {
        "name": "omnivoice_act",
        "description": "Execute one structured action such as click_ui, type_text, close_all_tabs or whatsapp_send.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "description": "Action/tool name or a command string."},
                "params": {"type": "object", "description": "Action parameters."},
                "mode": {
                    "type": "string",
                    "enum": ["dry_run", "guide", "background", "drive"],
                    "default": "background",
                },
            },
            "required": ["action"],
            "additionalProperties": False,
        },
    },
    {
        "name": "omnivoice_stop",
        "description": "Abort the running automation, clear pending confirmations and release held keys.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
]

_DEFAULT_APP: Optional[Any] = None


def _app() -> Any:
    global _DEFAULT_APP
    if _DEFAULT_APP is None:
        from omnivoice_py.app import OmniVoiceApp

        _DEFAULT_APP = OmniVoiceApp(
            data_dir=None,
            remote=None,
            brain=None,
            speaker=None,
            use_kokoro=False,
            allow_python_speech=False,
        )
    return _DEFAULT_APP


def omnivoice_observe(app: Optional[Any] = None, app_name: Optional[str] = None) -> dict[str, Any]:
    app = app or _app()
    snapshot = app.remote.get_ui_snapshot()
    if hasattr(snapshot, "error") and snapshot.error:
        return {"ok": False, "error": str(snapshot.error)}
    data = {
        "ok": True,
        "app": getattr(snapshot, "app_name", ""),
        "window": getattr(snapshot, "window_title", ""),
        "buttons": list(getattr(snapshot, "buttons", []) or []),
        "texts": list(getattr(snapshot, "texts", []) or []),
    }
    if app_name and str(data["app"]).casefold() != str(app_name).casefold():
        data["warning"] = f"Frontmost app is {data['app']!r}, not {app_name!r}"
    return data


def omnivoice_run_task(
    text: str,
    mode: str = "background",
    app: Optional[Any] = None,
) -> dict[str, Any]:
    app = app or _app()
    app.set_execution_mode(mode)
    result = app.handle_turn(text)
    return {
        "ok": bool(result.get("ok")),
        "executed": bool(result.get("executed")),
        "pending": bool(result.get("pending")),
        "summary": result.get("summary") or result.get("message") or "",
        "data": result.get("data") or {},
    }


def omnivoice_act(
    action: str,
    params: Optional[dict[str, Any]] = None,
    mode: str = "background",
    app: Optional[Any] = None,
) -> dict[str, Any]:
    app = app or _app()
    app.set_execution_mode(mode)
    params = dict(params or {})
    from omnivoice_py.tool_registry import TOOL_TO_ACTION

    if action in TOOL_TO_ACTION:
        intent = {
            "action_domain": TOOL_TO_ACTION[action],
            "target": str(
                params.get("label")
                or params.get("target")
                or params.get("contact")
                or params.get("app")
                or ""
            ),
            "parameters": params,
        }
        result = app._execute(intent)
    else:
        # A natural-language fallback keeps coding agents productive without
        # forcing them to learn every action name.
        result = app.handle_turn(str(action))
    return {
        "ok": bool(result.get("ok")),
        "executed": bool(result.get("executed")),
        "pending": bool(result.get("pending")),
        "summary": result.get("summary") or result.get("message") or "",
        "data": result.get("data") or {},
    }


def omnivoice_stop(app: Optional[Any] = None) -> dict[str, Any]:
    app = app or _app()
    app.abort_automation()
    cancel = getattr(app, "cancel", None)
    if callable(cancel):
        cancel()
    release = getattr(app, "clear_held_keys", None)
    if callable(release):
        release()
    return {"ok": True, "message": "Automation stopped; pending confirmations cleared."}


_HANDLERS: dict[str, Callable[..., dict[str, Any]]] = {
    "omnivoice_observe": omnivoice_observe,
    "omnivoice_run_task": omnivoice_run_task,
    "omnivoice_act": omnivoice_act,
    "omnivoice_stop": omnivoice_stop,
}


def _result_content(value: Any) -> dict[str, Any]:
    return {
        "content": [
            {
                "type": "text",
                "text": json.dumps(value, ensure_ascii=False, default=str),
            }
        ]
    }


def dispatch_request(
    request: dict[str, Any],
    app: Optional[Any] = None,
) -> Optional[dict[str, Any]]:
    """Handle one JSON-RPC request and return a response (or None for notifications)."""
    method = request.get("method")
    request_id = request.get("id")
    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "omnivoice", "version": "1.0.0"},
            },
        }
    if method == "notifications/initialized" or method == "notifications/cancelled":
        return None
    if method == "ping":
        return {"jsonrpc": "2.0", "id": request_id, "result": {}}
    if method == "tools/list":
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "result": {"tools": _TOOLS},
        }
    if method == "tools/call":
        params = request.get("params") or {}
        name = str(params.get("name") or "")
        arguments = params.get("arguments") or {}
        handler = _HANDLERS.get(name)
        if handler is None:
            return {
                "jsonrpc": "2.0",
                "id": request_id,
                "error": {"code": -32601, "message": f"Unknown tool: {name}"},
            }
        try:
            value = handler(app=app, **arguments)
        except TypeError:
            # Some callers pass tool arguments positionally/without app; retry
            # without app only when the handler accepts it.
            try:
                value = handler(**arguments)
            except Exception as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "error": {"code": -32602, "message": str(exc)},
                }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": request_id,
                "error": {"code": -32603, "message": str(exc)},
            }
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "result": _result_content(value),
        }
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def main() -> int:
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
        except ValueError as exc:
            _write(
                {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Invalid JSON: {exc}"},
                }
            )
            continue
        if not isinstance(request, dict):
            continue
        response = dispatch_request(request, _app())
        if response is not None:
            _write(response)
    return 0


def _write(value: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(value, ensure_ascii=False, default=str) + "\n")
    sys.stdout.flush()


if __name__ == "__main__":
    raise SystemExit(main())