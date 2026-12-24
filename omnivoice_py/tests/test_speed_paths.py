"""Speed-1 fast path and Speed-3 observe-and-pass chaining (pytest).

All browser/OS interaction is mocked: fake remotes return canned Chrome
JavaScript results, and the LLM front-end is a local ``http.server`` that
counts requests. Nothing touches a real browser, desktop, or llama-server.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from omnivoice_py.app import OmniVoiceApp
from omnivoice_py.brain_bridge import BrainBridge
from omnivoice_py.remote.base import UiButton, UiSnapshot
from omnivoice_py.remote.browser_dom import (
    browser_click,
    browser_copy,
    browser_fill,
    browser_inspect,
    browser_read,
)


class _LLMHandler(BaseHTTPRequestHandler):
    plan: dict[str, Any] | None = None
    requests = 0

    def do_POST(self) -> None:
        type(self).requests += 1
        length = int(self.headers.get("Content-Length", 0))
        self.rfile.read(length)
        payload = {
            "choices": [
                {"message": {"content": json.dumps(type(self).plan)}}
            ]
        }
        body = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args: Any) -> None:
        return


@pytest.fixture
def llm_server():
    _LLMHandler.plan = {
        "intent": "multi_step",
        "steps": [
            {"action": "open_url", "target": "https://example.com", "text": ""},
            {"action": "browser_read", "target": "", "text": ""},
            {"action": "clipboard_set", "target": "", "text": "{{last_read}}"},
        ],
    }
    _LLMHandler.requests = 0
    server = ThreadingHTTPServer(("127.0.0.1", 0), _LLMHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", _LLMHandler
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


class FakeChromeRemote:
    """Duck-typed remote with the Chrome JS bridge and clipboard used by app.py."""

    def __init__(self) -> None:
        self.clipboard: list[str] = []
        self.typed: list[str] = []
        self.read_text = "Page text here"
        self.click_ok = True
        self.js_calls: list[str] = []

    def get_ui_snapshot(self) -> UiSnapshot:
        return UiSnapshot(
            "FakeApp", "Window", [UiButton("save", "Save")], ["hello"]
        )

    def chrome_js(self, js: str) -> tuple[bool, str]:
        self.js_calls.append(js)
        if "document.title" in js and "elements" in js:
            return True, json.dumps(
                {
                    "title": "Example",
                    "url": "https://example.com",
                    "elements": [
                        {
                            "index": 0,
                            "tag": "button",
                            "text": "Submit",
                            "aria_label": "",
                            "selector": "#submit",
                        }
                    ],
                }
            )
        if "dispatchEvent(new Event('input'" in js:
            return True, json.dumps(
                {
                    "ok": True,
                    "tag": "input",
                    "matched": "#q",
                    "value_length": 5,
                    "submitted": "requestSubmit" in js,
                }
            )
        if "el.click()" in js:
            return True, json.dumps(
                {
                    "ok": self.click_ok,
                    "error": "" if self.click_ok else "no matching element",
                    "text": "Submit",
                    "selector": "#submit",
                }
            )
        if "innerText" in js:
            return True, json.dumps(
                {
                    "ok": True,
                    "text": self.read_text,
                    "title": "Example",
                    "url": "https://example.com",
                    "length": len(self.read_text),
                }
            )
        return True, json.dumps({"ok": False, "error": "unknown js"})

    def clipboard_set(self, text: str) -> tuple[bool, str]:
        self.clipboard.append(text)
        return True, "copied"

    def type_text(self, text: str) -> tuple[bool, str]:
        self.typed.append(text)
        return True, f"typed {len(text)}"

    def click_element(self, label: str) -> tuple[bool, str]:
        return True, f"clicked {label}"

    def safe_click(self, label: str) -> tuple[bool, str]:
        return True, f"clicked {label}"

    def open_app(self, name: str) -> tuple[bool, str]:
        return True, f"opened {name}"


class FakeBrain:
    def __init__(self, intent: dict[str, Any]) -> None:
        self.intent = intent
        self.last_backend = "fake"

    def parse_command(
        self,
        text: str,
        visible_buttons: list[str] | None = None,
        area_name: str = "Jammu",
    ) -> dict[str, Any]:
        return self.intent


class _Speaker:
    def speak(self, text: str) -> None:
        return


def _make_app(
    steps: list[dict[str, Any]],
    remote: FakeChromeRemote | None = None,
    tmp_path=None,
) -> tuple[OmniVoiceApp, FakeChromeRemote]:
    remote = remote or FakeChromeRemote()
    intent = {
        "action_domain": "multi_step",
        "target": "",
        "parameters": {},
        "steps": steps,
        "confidence": 0.9,
        "requires_confirmation": False,
        "summary": "test plan",
    }
    app = OmniVoiceApp(
        data_dir=tmp_path,
        remote=remote,
        brain=FakeBrain(intent),
        speaker=_Speaker(),
    )
    return app, remote


def _read_step() -> dict[str, Any]:
    return {"action_domain": "browser_read", "target": "", "parameters": {}}


def test_fast_path_never_calls_llm(llm_server, tmp_path):
    url, handler = llm_server
    bridge = BrainBridge(tmp_path, use_rust=False, llm_url=url)
    cases = [
        ("volume up", "system_control", "volume_up"),
        ("volume down", "system_control", "volume_down"),
        ("mute", "system_control", "mute"),
        ("screenshot", "system_control", "screenshot"),
        ("dark mode", "system_control", "dark_mode_toggle"),
        ("clipboard", "clipboard_get", None),
        ("open Notes", "open_app", "Notes"),
        ("open Google Chrome", "open_app", "Google Chrome"),
    ]
    for text, domain, parameter in cases:
        intent = bridge.parse_command(text)
        assert bridge.last_backend == "fast"
        assert intent["action_domain"] == domain
        if parameter is not None:
            values = intent["parameters"]
            assert values.get("action") == parameter or values.get("app") == parameter
    assert handler.requests == 0


def test_llm_called_for_non_fast_command(llm_server, tmp_path):
    url, handler = llm_server
    bridge = BrainBridge(tmp_path, use_rust=False, llm_url=url)
    intent = bridge.parse_command("open example.com and read the page and copy it")
    assert bridge.last_backend == "llm"
    assert handler.requests == 1
    assert intent.get("steps")
    assert intent["steps"][-1]["parameters"]["text"] == "{{last_read}}"


def test_last_read_feeds_clipboard_set(tmp_path):
    steps = [
        _read_step(),
        {
            "action_domain": "clipboard_set",
            "target": "",
            "parameters": {"text": "{{last_read}}"},
        },
    ]
    app, remote = _make_app(steps, tmp_path=tmp_path)
    result = app.handle_turn("read and copy")
    assert result["ok"] is True
    assert remote.clipboard == ["Page text here"]
    assert app.last_read == "Page text here"


def test_last_read_feeds_type_text(tmp_path):
    steps = [
        _read_step(),
        {
            "action_domain": "type_text",
            "target": "",
            "parameters": {"text": "{{last_read}}"},
        },
    ]
    app, remote = _make_app(steps, tmp_path=tmp_path)
    result = app.handle_turn("read and type")
    assert result["ok"] is True
    assert remote.typed == ["Page text here"]


def test_last_read_feeds_browser_fill(tmp_path):
    steps = [
        _read_step(),
        {
            "action_domain": "browser_fill",
            "target": "",
            "parameters": {"query": "q", "text": "{{last_read}}"},
        },
    ]
    app, remote = _make_app(steps, tmp_path=tmp_path)
    result = app.handle_turn("read and fill")
    assert result["ok"] is True
    assert any(
        "Page text here" in js
        for js in remote.js_calls
        if "dispatchEvent(new Event('input'" in js
    )


def test_failed_click_diagnoses_with_visible_elements(tmp_path):
    remote = FakeChromeRemote()
    remote.click_ok = False
    steps = [
        {
            "action_domain": "browser_click",
            "target": "Submit",
            "parameters": {"label_or_selector": "Submit"},
        }
    ]
    app, _remote2 = _make_app(steps, remote=remote, tmp_path=tmp_path)
    result = app.handle_turn("click submit")
    assert result["ok"] is False
    assert "Submit" in result["message"]
    diagnosis = result["data"]["diagnosis"]
    assert diagnosis["observed"]["elements"]
    assert diagnosis["summary"]
    # The inspection ran through the Chrome JS bridge.
    assert any("document.title" in js for js in remote.js_calls)


def test_browser_inspect_parses_elements():
    remote = FakeChromeRemote()
    result = browser_inspect(remote=remote)
    assert result["ok"] is True
    assert result["data"]["title"] == "Example"
    assert result["data"]["elements"][0]["text"] == "Submit"
    assert any("document.title" in js for js in remote.js_calls)


def test_browser_fill_dispatches_events_and_submits():
    remote = FakeChromeRemote()
    result = browser_fill("q", "hello", submit=True, remote=remote)
    assert result["ok"] is True
    assert result["data"]["submitted"] is True
    js = next(
        js for js in remote.js_calls if "dispatchEvent(new Event('input'" in js
    )
    assert "hello" in js
    assert "requestSubmit" in js


def test_browser_click_by_text():
    remote = FakeChromeRemote()
    result = browser_click("Submit", remote=remote)
    assert result["ok"] is True
    assert result["data"]["text"] == "Submit"
    js = next(js for js in remote.js_calls if "el.click()" in js)
    assert "Submit" in js


def test_browser_read_returns_text():
    remote = FakeChromeRemote()
    result = browser_read(remote=remote)
    assert result["ok"] is True
    assert result["message"] == "Page text here"
    assert result["data"]["text"] == "Page text here"


def test_browser_copy_uses_clipboard():
    remote = FakeChromeRemote()
    result = browser_copy(remote=remote)
    assert result["ok"] is True
    assert remote.clipboard == ["Page text here"]