"""Unit tests for the MCP tool handlers and JSON-RPC dispatch."""

from __future__ import annotations

import json
from types import SimpleNamespace

from omnivoice_py.mcp_server import dispatch_request


class _FakeMCPApp:
    def __init__(self) -> None:
        self.execution_mode = "background"
        self.calls: list[str] = []
        self.remote = SimpleNamespace(
            get_ui_snapshot=lambda: SimpleNamespace(
                app_name="Notes",
                window_title="Untitled",
                buttons=[],
                texts=[],
                error="",
            )
        )

    def set_execution_mode(self, mode: str) -> str:
        self.execution_mode = mode
        return mode

    def handle_turn(self, text: str, *args, **kwargs) -> dict:
        self.calls.append(f"run:{text}")
        return {
            "ok": True,
            "executed": True,
            "pending": False,
            "summary": f"ran {text}",
            "data": {"mode": self.execution_mode},
        }

    def _execute(self, intent: dict) -> dict:
        self.calls.append(f"act:{intent.get('action_domain')}")
        return {
            "ok": True,
            "executed": True,
            "pending": False,
            "summary": f"executed {intent.get('action_domain')}",
            "data": {},
        }

    def abort_automation(self) -> None:
        self.calls.append("abort")

    def cancel(self) -> None:
        self.calls.append("cancel")

    def clear_held_keys(self) -> None:
        self.calls.append("keys")


def _call(request: dict, app: _FakeMCPApp) -> dict:
    response = dispatch_request(request, app)
    assert response is not None
    return response


def test_tools_list_exposes_four_tools() -> None:
    response = _call({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}, _FakeMCPApp())
    names = {tool["name"] for tool in response["result"]["tools"]}
    assert names == {
        "omnivoice_observe",
        "omnivoice_run_task",
        "omnivoice_act",
        "omnivoice_stop",
    }


def test_observe_handler_uses_frontmost_snapshot() -> None:
    app = _FakeMCPApp()
    response = _call(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "omnivoice_observe", "arguments": {}},
        },
        app,
    )
    content = json.loads(response["result"]["content"][0]["text"])
    assert content["ok"] is True
    assert content["app"] == "Notes"


def test_run_task_sets_mode_and_delegates() -> None:
    app = _FakeMCPApp()
    response = _call(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "omnivoice_run_task",
                "arguments": {"text": "click Save", "mode": "dry_run"},
            },
        },
        app,
    )
    content = json.loads(response["result"]["content"][0]["text"])
    assert content["ok"] is True
    assert app.execution_mode == "dry_run"
    assert app.calls == ["run:click Save"]


def test_act_handler_executes_structured_action() -> None:
    app = _FakeMCPApp()
    response = _call(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "omnivoice_act",
                "arguments": {
                    "action": "click_ui",
                    "params": {"label": "Save"},
                    "mode": "drive",
                },
            },
        },
        app,
    )
    content = json.loads(response["result"]["content"][0]["text"])
    assert content["ok"] is True
    assert app.execution_mode == "drive"
    assert "act:click_ui" in app.calls


def test_stop_handler_aborts_and_clears() -> None:
    app = _FakeMCPApp()
    response = _call(
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {"name": "omnivoice_stop", "arguments": {}},
        },
        app,
    )
    content = json.loads(response["result"]["content"][0]["text"])
    assert content["ok"] is True
    assert app.calls == ["abort", "cancel", "keys"]


def test_module_entry_serves_initialize_and_tools_list() -> None:
    import subprocess
    import sys

    requests = (
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
        + "\n"
        + json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        + "\n"
    )
    completed = subprocess.run(
        [sys.executable, "-m", "omnivoice_py.mcp_server"],
        input=requests,
        text=True,
        capture_output=True,
        timeout=20,
    )
    assert completed.returncode == 0
    lines = [json.loads(line) for line in completed.stdout.splitlines() if line.strip()]
    assert lines[0]["result"]["serverInfo"]["name"] == "omnivoice"
    assert len(lines[1]["result"]["tools"]) == 4


def test_unknown_tool_returns_json_rpc_error() -> None:
    response = _call(
        {
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {"name": "nope", "arguments": {}},
        },
        _FakeMCPApp(),
    )
    assert response["error"]["code"] == -32601