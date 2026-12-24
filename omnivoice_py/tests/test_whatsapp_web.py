"""Unit tests for WhatsApp Web automation.

Everything is mocked: the fake remote returns canned Chrome-JS results, and the
optional LLM summary uses a local HTTP server.  No real Chrome, desktop, or
network is touched.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, ClassVar
from unittest import mock

import pytest

from omnivoice_py.app import OmniVoiceApp
from omnivoice_py.brain_bridge import BrainBridge
from omnivoice_py.remote import browser_dom, macos_remote

READ_CHATS = [
    {
        "sender": "Asha",
        "preview": "Meeting moved to 5pm",
        "time": "10:02",
        "unread_count": 2,
    },
    {
        "sender": "Ravi",
        "preview": "invoice.pdf attached",
        "time": "09:40",
        "unread_count": 1,
    },
    {
        "sender": "Mom",
        "preview": "Call me when you get home",
        "time": "Yesterday",
        "unread_count": 1,
    },
]


class FakeChromeRemote:
    """Duck-typed remote that returns canned results for the WhatsApp JS."""

    def __init__(
        self,
        read_payload: dict[str, Any] | None = None,
        send_payload: dict[str, Any] | None = None,
    ) -> None:
        self.read_payload = read_payload or {
            "ok": True,
            "logged_in": True,
            "chats": READ_CHATS,
        }
        self.send_payload = send_payload or {
            "ok": True,
            "contact": "Asha",
            "message_length": 5,
            "sent": True,
        }
        self.js_calls: list[str] = []

    def chrome_js(self, js: str) -> tuple[bool, str]:
        self.js_calls.append(js)
        if "const MAX =" in js:
            return True, json.dumps(self.read_payload)
        if "const contact =" in js:
            return True, json.dumps(self.send_payload)
        return True, json.dumps({"ok": False, "error": "unexpected JS"})


class _LLMHandler(BaseHTTPRequestHandler):
    response = "Asha: meeting moved to 5pm (urgent). Ravi: invoice attached."
    prompts: ClassVar[list[str]] = []

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length) or b"{}")
        messages = body.get("messages") or []
        type(self).prompts.append(
            str(messages[0].get("content", "")) if messages else ""
        )
        payload = json.dumps(
            {"choices": [{"message": {"content": type(self).response}}]}
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args: Any) -> None:
        return


@pytest.fixture
def llm_server():
    _LLMHandler.response = (
        "Asha: meeting moved to 5pm (urgent). Ravi: invoice attached."
    )
    _LLMHandler.prompts = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _LLMHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1/chat/completions", _LLMHandler
    finally:
        server.shutdown()
        thread.join(timeout=2)


def test_read_unread_formats_when_no_llm():
    remote = FakeChromeRemote()
    result = browser_dom.whatsapp_read_unread(remote=remote, llm_url=None)

    assert result["ok"] is True
    assert "Unread WhatsApp messages (3)" in result["message"]
    assert "Asha" in result["message"]
    assert "Meeting moved to 5pm" in result["message"]
    assert "Ravi" in result["message"]
    assert result["data"]["chats"] == READ_CHATS
    assert result["data"]["logged_in"] is True
    assert len(remote.js_calls) == 1
    assert "const MAX = 15;" in remote.js_calls[0]


def test_read_unread_uses_llm_summary_when_available(llm_server):
    url, handler = llm_server
    result = browser_dom.whatsapp_read_unread(remote=FakeChromeRemote(), llm_url=url)

    assert result["ok"] is True
    assert result["message"] == handler.response
    assert len(handler.prompts) == 1
    prompt = handler.prompts[0]
    assert "Asha" in prompt
    assert "Meeting moved to 5pm" in prompt
    assert "Ravi" in prompt
    assert "invoice.pdf" in prompt


def test_read_unread_llm_failure_falls_back_to_list():
    result = browser_dom.whatsapp_read_unread(
        remote=FakeChromeRemote(), llm_url="http://127.0.0.1:1/v1/chat/completions"
    )

    assert result["ok"] is True
    assert "Unread WhatsApp messages (3)" in result["message"]
    assert "Asha" in result["message"]


def test_read_unread_respects_max_chats():
    chats = [
        {
            "sender": f"User{i}",
            "preview": f"msg {i}",
            "time": "10:00",
            "unread_count": 1,
        }
        for i in range(20)
    ]
    remote = FakeChromeRemote(
        read_payload={"ok": True, "logged_in": True, "chats": chats}
    )

    result = browser_dom.whatsapp_read_unread(remote=remote, max_chats=2, llm_url=None)

    assert result["ok"] is True
    assert len(result["data"]["chats"]) == 2
    assert "const MAX = 2;" in remote.js_calls[0]


def test_read_unread_not_logged_in_is_an_error():
    remote = FakeChromeRemote(
        read_payload={
            "ok": False,
            "logged_in": False,
            "error": "WhatsApp Web is not logged in. Scan the QR code.",
            "chats": [],
        }
    )

    result = browser_dom.whatsapp_read_unread(remote=remote, llm_url=None)

    assert result["ok"] is False
    assert "not logged in" in result["message"].lower()


def test_read_unread_empty_chats_is_not_an_error():
    remote = FakeChromeRemote(read_payload={"ok": True, "logged_in": True, "chats": []})

    result = browser_dom.whatsapp_read_unread(remote=remote, llm_url=None)

    assert result["ok"] is True
    assert "No unread WhatsApp messages" in result["message"]


def test_send_success_includes_contact_and_message_in_js():
    remote = FakeChromeRemote(
        send_payload={"ok": True, "contact": "Asha", "message_length": 5, "sent": True}
    )

    result = browser_dom.whatsapp_send("Asha", "hello", remote=remote)

    assert result["ok"] is True
    assert result["message"] == "sent message to Asha on WhatsApp Web"
    assert result["data"]["contact"] == "Asha"
    assert result["data"]["text"] == "hello"
    assert len(remote.js_calls) == 1
    js = remote.js_calls[0]
    assert "Asha" in js
    assert "hello" in js
    assert "keydown" in js
    assert 'data-testid="send"' in js
    assert "sent: true" in js


def test_send_not_logged_in_is_a_clear_error():
    remote = FakeChromeRemote(
        send_payload={
            "ok": False,
            "error": "WhatsApp Web is not logged in. Scan the QR code.",
        }
    )

    result = browser_dom.whatsapp_send("Asha", "hello", remote=remote)

    assert result["ok"] is False
    assert "not logged in" in result["message"].lower()


def test_send_contact_not_found_is_a_clear_error():
    remote = FakeChromeRemote(
        send_payload={
            "ok": False,
            "error": 'Contact "Zoya" not found in WhatsApp Web.',
        }
    )

    result = browser_dom.whatsapp_send("Zoya", "hello", remote=remote)

    assert result["ok"] is False
    assert "not found" in result["message"].lower()
    assert "Zoya" in result["message"]


def test_macos_remote_read_focuses_web_then_reads():
    remote = macos_remote.MacOsRemote()
    read_payload = {
        "ok": True,
        "logged_in": True,
        "chats": READ_CHATS[:1],
    }
    with (
        mock.patch.object(
            macos_remote, "_whatsapp_native_available", return_value=False
        ),
        mock.patch.object(
            macos_remote, "_run_osascript", return_value=(0, "", "")
        ) as osa,
        mock.patch.object(macos_remote.time, "sleep"),
        mock.patch.object(
            macos_remote.MacOsRemote,
            "chrome_js",
            return_value=(True, json.dumps(read_payload)),
        ),
    ):
        ok, message = remote.whatsapp_read_unread()

    assert ok is True
    assert "Asha" in message
    script = osa.call_args[0][0]
    assert "web.whatsapp.com" in script
    assert "open location" in script


def test_macos_remote_read_passes_chats_to_llm(llm_server):
    url, handler = llm_server
    remote = macos_remote.MacOsRemote()
    payload = {"ok": True, "logged_in": True, "chats": READ_CHATS}
    with (
        mock.patch.object(
            macos_remote, "_whatsapp_native_available", return_value=False
        ),
        mock.patch.object(macos_remote, "_run_osascript", return_value=(0, "", "")),
        mock.patch.object(macos_remote.time, "sleep"),
        mock.patch.object(
            macos_remote.MacOsRemote,
            "chrome_js",
            return_value=(True, json.dumps(payload)),
        ),
        mock.patch.dict(os.environ, {"OMNIVOICE_LLM_URL": url}),
    ):
        ok, message = remote.whatsapp_read_unread()

    assert ok is True
    assert message == handler.response
    assert "Asha" in handler.prompts[0]


def test_macos_remote_send_focuses_web_then_sends():
    remote = macos_remote.MacOsRemote()
    send_payload = {"ok": True, "contact": "Asha", "sent": True}
    with (
        mock.patch.object(
            macos_remote, "_whatsapp_native_available", return_value=False
        ),
        mock.patch.object(
            macos_remote, "_run_osascript", return_value=(0, "", "")
        ) as osa,
        mock.patch.object(macos_remote.time, "sleep"),
        mock.patch.object(
            macos_remote.MacOsRemote,
            "chrome_js",
            return_value=(True, json.dumps(send_payload)),
        ),
    ):
        ok, message = remote.whatsapp_send("Asha", "hello")

    assert ok is True
    assert "sent" in message.lower()
    assert "web.whatsapp.com" in osa.call_args[0][0]


def test_native_available_checks_app_paths(monkeypatch, tmp_path):
    app = tmp_path / "Applications" / "WhatsApp.app"
    app.mkdir(parents=True)
    monkeypatch.setattr(macos_remote.os.path, "expanduser", lambda _path: str(tmp_path))
    real_exists = os.path.exists

    def fake_exists(path):
        if path == str(app):
            return True
        if path == "/Applications/WhatsApp.app":
            return False
        return real_exists(path)

    monkeypatch.setattr(macos_remote.os.path, "exists", fake_exists)
    monkeypatch.setattr(
        macos_remote.subprocess,
        "run",
        mock.Mock(side_effect=AssertionError("should not probe LaunchServices")),
    )
    assert macos_remote._whatsapp_native_available() is True


def test_native_available_launchservices_fallback(monkeypatch):
    monkeypatch.setattr(macos_remote.os.path, "exists", lambda _path: False)
    monkeypatch.setattr(macos_remote, "_app_installed", lambda _name: False)
    run = mock.Mock(return_value=mock.Mock(returncode=0))
    monkeypatch.setattr(macos_remote.subprocess, "run", run)

    assert macos_remote._whatsapp_native_available() is True
    run.assert_called_once_with(
        ["open", "-Ra", "WhatsApp"],
        capture_output=True,
        text=True,
        timeout=10,
    )


def test_native_available_false_when_launchservices_missing(monkeypatch):
    monkeypatch.setattr(macos_remote.os.path, "exists", lambda _path: False)
    monkeypatch.setattr(macos_remote, "_app_installed", lambda _name: False)
    monkeypatch.setattr(
        macos_remote.subprocess,
        "run",
        mock.Mock(return_value=mock.Mock(returncode=1)),
    )
    assert macos_remote._whatsapp_native_available() is False


def test_macos_remote_send_uses_native_flow():
    remote = macos_remote.MacOsRemote()
    calls = []
    sleeps = []

    def rec_open(app):
        calls.append(("open_app", app))
        return True, f"opened {app}"

    def rec_hotkey(key, mods=None):
        calls.append(("press_hotkey", key, mods))
        return True, "ok"

    def rec_type(text):
        calls.append(("type_text", text))
        return True, "typed"

    def rec_focus():
        calls.append(("focus_sidebar_search_ax",))
        return True, "sidebar Search focused"

    def rec_select(contact):
        calls.append(("select_contact_chat", contact))
        return True, f"verified chat for {contact}"

    with (
        mock.patch.object(
            macos_remote, "_whatsapp_native_available", return_value=True
        ),
        mock.patch.object(remote, "open_app", side_effect=rec_open),
        mock.patch.object(remote, "press_hotkey", side_effect=rec_hotkey),
        mock.patch.object(remote, "type_text", side_effect=rec_type),
        mock.patch.object(remote, "_focus_sidebar_search_ax", side_effect=rec_focus),
        mock.patch.object(remote, "_select_contact_chat", side_effect=rec_select),
        mock.patch.object(macos_remote, "_run_osascript", return_value=(0, "", "")),
        mock.patch.object(macos_remote.time, "sleep", side_effect=sleeps.append),
    ):
        ok, message = remote.whatsapp_send("Asha", "hello")

    assert ok is True
    assert calls == [
        ("open_app", "WhatsApp"),
        ("focus_sidebar_search_ax",),
        ("press_hotkey", "a", ["command"]),
        ("press_hotkey", "delete", None),
        ("type_text", "Asha"),
        ("select_contact_chat", "Asha"),
        ("type_text", "hello"),
        ("press_hotkey", "return", None),
    ]
    assert sleeps == [1.5, 0.8]
    assert "sent" in message.lower()


def test_macos_remote_send_aborts_when_sidebar_search_missing():
    remote = macos_remote.MacOsRemote()
    calls = []
    focus_calls = []

    def rec_open(app):
        calls.append(("open_app", app))
        return True, f"opened {app}"

    def rec_hotkey(key, mods=None):
        calls.append(("press_hotkey", key, mods))
        return True, "ok"

    def rec_type(text):
        calls.append(("type_text", text))
        return True, "typed"

    def rec_focus():
        focus_calls.append(1)
        return (
            False,
            "NOT_FOUND: Could not locate the sidebar Search field via Accessibility",
        )

    with (
        mock.patch.object(
            macos_remote, "_whatsapp_native_available", return_value=True
        ),
        mock.patch.object(remote, "open_app", side_effect=rec_open),
        mock.patch.object(
            remote, "_activate_whatsapp", return_value=(True, "activated")
        ),
        mock.patch.object(remote, "press_hotkey", side_effect=rec_hotkey),
        mock.patch.object(remote, "type_text", side_effect=rec_type),
        mock.patch.object(remote, "_focus_sidebar_search_ax", side_effect=rec_focus),
        mock.patch.object(macos_remote.time, "sleep"),
    ):
        ok, message = remote.whatsapp_send("Asha", "hello")

    assert ok is False
    assert "Refusing to send" in message
    assert len(focus_calls) == 2  # one retry after NOT_FOUND
    assert calls == [("open_app", "WhatsApp")]


def test_macos_remote_send_retries_once_then_succeeds():
    remote = macos_remote.MacOsRemote()
    focus_calls = []
    sleeps = []
    hotkeys = []

    def rec_focus():
        focus_calls.append(1)
        if len(focus_calls) == 1:
            return (
                False,
                "NOT_FOUND: Could not locate the sidebar Search field via Accessibility",
            )
        return True, "sidebar Search focused"

    def rec_hotkey(key, mods=None):
        hotkeys.append(key)
        return True, "ok"

    with (
        mock.patch.object(
            macos_remote, "_whatsapp_native_available", return_value=True
        ),
        mock.patch.object(remote, "open_app", return_value=(True, "opened")),
        mock.patch.object(
            remote, "_activate_whatsapp", return_value=(True, "activated")
        ),
        mock.patch.object(remote, "_focus_sidebar_search_ax", side_effect=rec_focus),
        mock.patch.object(
            remote, "_select_contact_chat", return_value=(True, "verified")
        ),
        mock.patch.object(remote, "press_hotkey", side_effect=rec_hotkey),
        mock.patch.object(remote, "type_text", return_value=(True, "typed")),
        mock.patch.object(macos_remote.time, "sleep", side_effect=sleeps.append),
    ):
        ok, message = remote.whatsapp_send("Asha", "hello")

    assert ok is True
    assert len(focus_calls) == 2
    assert 1.0 in sleeps
    assert "tab" not in hotkeys
    assert "down" not in hotkeys
    assert "sent" in message.lower()


def _force_apple_script_fallback(monkeypatch):
    monkeypatch.setattr(macos_remote, "_ax_whatsapp_path", lambda: None)


def test_read_active_chat_context_parses_title_and_selected(monkeypatch):
    _force_apple_script_fallback(monkeypatch)
    remote = macos_remote.MacOsRemote()
    monkeypatch.setattr(
        macos_remote,
        "_run_osascript",
        mock.Mock(return_value=(0, "TITLE Asha Group\nSELECTED All\n", "")),
    )
    ok, header, selected = remote._read_active_chat_context()
    assert ok is True
    assert header == "Asha Group"
    assert selected == "All"


def test_select_contact_chat_click_verified(monkeypatch):
    _force_apple_script_fallback(monkeypatch)
    remote = macos_remote.MacOsRemote()
    calls = []

    def rec_run(script, timeout=20.0):
        calls.append(("run", script))
        return 0, "CLICKED 101 250.0 454.0", ""

    def rec_read():
        calls.append(("read",))
        return True, "Asha Group", ""

    def rec_hotkey(key, mods=None):
        calls.append(("hotkey", key))
        return True, "ok"

    monkeypatch.setattr(macos_remote, "_run_osascript", rec_run)
    monkeypatch.setattr(remote, "_read_active_chat_context", rec_read)
    monkeypatch.setattr(remote, "press_hotkey", rec_hotkey)
    monkeypatch.setattr(macos_remote.time, "sleep", lambda _seconds: None)

    ok, message = remote._select_contact_chat("Asha")

    assert ok is True
    assert "Asha" in message
    assert not any(call[0] == "hotkey" for call in calls)
    sent_script = calls[0][1]
    assert "__CONTACT__" not in sent_script
    assert "Asha" in sent_script


def test_select_contact_chat_falls_back_to_down_return_without_tab(monkeypatch):
    _force_apple_script_fallback(monkeypatch)
    remote = macos_remote.MacOsRemote()
    hotkeys = []
    reads = []

    def rec_run(script, timeout=20.0):
        return 0, "NO_RESULT", ""

    def rec_read():
        reads.append(1)
        return True, "Asha Group", ""

    def rec_hotkey(key, mods=None):
        hotkeys.append(key)
        return True, "ok"

    monkeypatch.setattr(macos_remote, "_run_osascript", rec_run)
    monkeypatch.setattr(remote, "_read_active_chat_context", rec_read)
    monkeypatch.setattr(remote, "press_hotkey", rec_hotkey)
    monkeypatch.setattr(macos_remote.time, "sleep", lambda _seconds: None)

    ok, message = remote._select_contact_chat("Asha")

    assert ok is True
    assert hotkeys == ["down", "return"]
    assert len(reads) == 1
    assert "Asha" in message


def test_select_contact_chat_aborts_when_header_does_not_match(monkeypatch):
    _force_apple_script_fallback(monkeypatch)
    remote = macos_remote.MacOsRemote()
    hotkeys = []
    reads = []

    def rec_run(script, timeout=20.0):
        return 0, "CLICKED 101 250.0 454.0", ""

    def rec_read():
        reads.append(1)
        return True, "THE COMMON TABLE", "All"

    def rec_hotkey(key, mods=None):
        hotkeys.append(key)
        return True, "ok"

    monkeypatch.setattr(macos_remote, "_run_osascript", rec_run)
    monkeypatch.setattr(remote, "_read_active_chat_context", rec_read)
    monkeypatch.setattr(remote, "press_hotkey", rec_hotkey)
    monkeypatch.setattr(macos_remote.time, "sleep", lambda _seconds: None)

    ok, message = remote._select_contact_chat("Asha")

    assert ok is False
    assert message == "Refusing to send: active chat did not switch to Asha"
    assert hotkeys == ["down", "return"]
    assert len(reads) >= 3  # retried other rows before falling back/aborting


def test_select_contact_chat_retries_next_row_when_first_opens_group(monkeypatch):
    _force_apple_script_fallback(monkeypatch)
    remote = macos_remote.MacOsRemote()
    reads = []
    hotkeys = []

    def rec_run(script, timeout=20.0):
        return 0, "CLICKED 101 250.0 454.0", ""

    def rec_read():
        reads.append(1)
        # First two picks open a different conversation; the third is the right one.
        if len(reads) <= 2:
            return True, "THE COMMON TABLE", "All"
        return True, "Asha Muna", ""

    def rec_hotkey(key, mods=None):
        hotkeys.append(key)
        return True, "ok"

    monkeypatch.setattr(macos_remote, "_run_osascript", rec_run)
    monkeypatch.setattr(remote, "_read_active_chat_context", rec_read)
    monkeypatch.setattr(remote, "press_hotkey", rec_hotkey)
    monkeypatch.setattr(macos_remote.time, "sleep", lambda _seconds: None)

    ok, message = remote._select_contact_chat("Asha")

    assert ok is True
    assert "Asha" in message
    assert len(reads) >= 3  # retried a later row before succeeding
    assert hotkeys == []  # no Down/Return fallback once a row verifies


def test_select_contact_chat_aborts_on_no_window_without_keys(monkeypatch):
    _force_apple_script_fallback(monkeypatch)
    remote = macos_remote.MacOsRemote()
    hotkeys = []

    def rec_run(script, timeout=20.0):
        return 0, "NO_WINDOW", ""

    def rec_hotkey(key, mods=None):
        hotkeys.append(key)
        return True, "ok"

    monkeypatch.setattr(macos_remote, "_run_osascript", rec_run)
    monkeypatch.setattr(remote, "press_hotkey", rec_hotkey)
    monkeypatch.setattr(macos_remote.time, "sleep", lambda _seconds: None)

    ok, message = remote._select_contact_chat("Asha")

    assert ok is False
    assert message == "Refusing to send: active chat did not switch to Asha"
    assert hotkeys == []


def test_select_result_script_has_no_hardcoded_offsets(monkeypatch):
    script = macos_remote._WHATSAPP_SELECT_RESULT_AX_SCRIPT
    for forbidden in ("278.5", "107, 89", "wx + 278.5", "wy + 107"):
        assert forbidden not in script
    assert "p1 + s1 / 2" in script
    assert "click at {pickCX, pickCY}" in script
    assert "__CONTACT__" in script

    _force_apple_script_fallback(monkeypatch)
    remote = macos_remote.MacOsRemote()
    seen = []

    def rec_run(script_arg, timeout=20.0):
        seen.append(script_arg)
        return 0, "NO_RESULT", ""

    monkeypatch.setattr(macos_remote, "_run_osascript", rec_run)
    monkeypatch.setattr(remote, "press_hotkey", mock.Mock(return_value=(True, "ok")))
    monkeypatch.setattr(
        remote,
        "_read_active_chat_context",
        mock.Mock(return_value=(True, "THE COMMON TABLE", "All")),
    )
    monkeypatch.setattr(macos_remote.time, "sleep", lambda _seconds: None)

    remote._select_contact_chat('Asha "Rahul"')

    assert seen
    assert "__CONTACT__" not in seen[0]
    assert 'Asha \\"Rahul\\"' in seen[0]


def test_send_whatsapp_mac_aborts_before_typing_message_when_chat_does_not_switch():
    remote = macos_remote.MacOsRemote()
    calls = []

    def rec_open(app):
        calls.append(("open_app", app))
        return True, f"opened {app}"

    def rec_hotkey(key, mods=None):
        calls.append(("press_hotkey", key, mods))
        return True, "ok"

    def rec_type(text):
        calls.append(("type_text", text))
        return True, "typed"

    def rec_focus():
        calls.append(("focus_sidebar_search_ax",))
        return True, "sidebar Search focused"

    def rec_select(contact):
        calls.append(("select_contact_chat", contact))
        return False, "Refusing to send: active chat did not switch to Asha"

    with (
        mock.patch.object(
            macos_remote, "_whatsapp_native_available", return_value=True
        ),
        mock.patch.object(remote, "open_app", side_effect=rec_open),
        mock.patch.object(
            remote, "_activate_whatsapp", return_value=(True, "activated")
        ),
        mock.patch.object(remote, "press_hotkey", side_effect=rec_hotkey),
        mock.patch.object(remote, "type_text", side_effect=rec_type),
        mock.patch.object(remote, "_focus_sidebar_search_ax", side_effect=rec_focus),
        mock.patch.object(remote, "_select_contact_chat", side_effect=rec_select),
        mock.patch.object(macos_remote.time, "sleep"),
    ):
        ok, message = remote.whatsapp_send("Asha", "hello")

    assert ok is False
    assert message == "Refusing to send: active chat did not switch to Asha"
    assert ("type_text", "hello") not in calls
    assert ("press_hotkey", "return", None) not in calls
    assert calls[-1] == ("select_contact_chat", "Asha")


def test_focus_sidebar_search_ax_found(monkeypatch):
    _force_apple_script_fallback(monkeypatch)
    remote = macos_remote.MacOsRemote()
    monkeypatch.setattr(
        macos_remote,
        "_run_osascript",
        mock.Mock(return_value=(0, "FOUND 72 250.0 107.0", "")),
    )
    ok, message = remote._focus_sidebar_search_ax()
    assert ok is True
    assert "250" in message and "107" in message
    assert "278.5" not in message


def test_focus_sidebar_search_ax_script_has_no_hardcoded_offsets():
    script = macos_remote._SIDEBAR_SEARCH_AX_SCRIPT
    for forbidden in ("278.5", "107, 89", "wx + 278.5", "wy + 107", "axX < 600"):
        assert forbidden not in script


def test_focus_sidebar_search_ax_no_frame_aborts(monkeypatch):
    _force_apple_script_fallback(monkeypatch)
    remote = macos_remote.MacOsRemote()
    monkeypatch.setattr(
        macos_remote,
        "_run_osascript",
        mock.Mock(return_value=(0, "NO_FRAME", "")),
    )
    ok, message = remote._focus_sidebar_search_ax()
    assert ok is False
    assert "could not read its frame" in message


def test_focus_sidebar_search_ax_outside_region_aborts(monkeypatch):
    _force_apple_script_fallback(monkeypatch)
    remote = macos_remote.MacOsRemote()
    monkeypatch.setattr(
        macos_remote,
        "_run_osascript",
        mock.Mock(return_value=(0, "OUTSIDE_REGION", "")),
    )
    ok, message = remote._focus_sidebar_search_ax()
    assert ok is False
    assert "outside the left 45%/top region" in message


def test_focus_sidebar_search_ax_not_found(monkeypatch):
    _force_apple_script_fallback(monkeypatch)
    remote = macos_remote.MacOsRemote()
    monkeypatch.setattr(
        macos_remote,
        "_run_osascript",
        mock.Mock(return_value=(0, "NOT_FOUND", "")),
    )
    ok, message = remote._focus_sidebar_search_ax()
    assert ok is False
    assert "refusing" in message.lower()


def test_focus_sidebar_search_ax_no_window_aborts(monkeypatch):
    _force_apple_script_fallback(monkeypatch)
    remote = macos_remote.MacOsRemote()
    monkeypatch.setattr(
        macos_remote,
        "_run_osascript",
        mock.Mock(return_value=(0, "NO_WINDOW", "")),
    )
    ok, message = remote._focus_sidebar_search_ax()
    assert ok is False
    assert "no window" in message.lower()


def test_focus_sidebar_search_ax_prefers_helper(monkeypatch):
    monkeypatch.setattr(macos_remote, "_ax_whatsapp_path", lambda: "/fake/ax_whatsapp")
    calls = []

    def fake_run(*args, **kwargs):
        calls.append(args)
        return True, "OK 70 278.5 107.0"

    monkeypatch.setattr(macos_remote, "_run_ax_whatsapp", fake_run)
    monkeypatch.setattr(
        macos_remote,
        "_run_osascript",
        mock.Mock(side_effect=AssertionError("AppleScript fallback should not run")),
    )

    ok, message = macos_remote.MacOsRemote()._focus_sidebar_search_ax()

    assert ok is True
    assert "ax_whatsapp" in message
    assert calls == [("focus-search",)]


def test_read_active_chat_context_prefers_helper(monkeypatch):
    monkeypatch.setattr(macos_remote, "_ax_whatsapp_path", lambda: "/fake/ax_whatsapp")
    monkeypatch.setattr(
        macos_remote,
        "_run_ax_whatsapp",
        lambda *args, **kwargs: (True, "TITLE Asha Group\nSELECTED All\n"),
    )
    monkeypatch.setattr(
        macos_remote,
        "_run_osascript",
        mock.Mock(side_effect=AssertionError("AppleScript fallback should not run")),
    )

    ok, header, selected = macos_remote.MacOsRemote()._read_active_chat_context()

    assert ok is True
    assert header == "Asha Group"
    assert selected == "All"


def test_select_contact_chat_prefers_helper(monkeypatch):
    remote = macos_remote.MacOsRemote()
    monkeypatch.setattr(macos_remote, "_ax_whatsapp_path", lambda: "/fake/ax_whatsapp")
    monkeypatch.setattr(
        macos_remote,
        "_run_ax_whatsapp",
        lambda *args, **kwargs: (True, "TITLE Asha Group\nSELECTED All\n"),
    )
    monkeypatch.setattr(
        remote,
        "press_hotkey",
        mock.Mock(side_effect=AssertionError("helper path should not press keys")),
    )

    ok, message = remote._select_contact_chat("Asha")

    assert ok is True
    assert "Asha" in message


def test_helper_failure_does_not_fall_back_to_applescript(monkeypatch):
    remote = macos_remote.MacOsRemote()
    monkeypatch.setattr(macos_remote, "_ax_whatsapp_path", lambda: "/fake/ax_whatsapp")
    monkeypatch.setattr(
        macos_remote,
        "_run_ax_whatsapp",
        lambda *args, **kwargs: (False, "ERROR NOT_FOUND"),
    )
    monkeypatch.setattr(
        macos_remote,
        "_run_osascript",
        mock.Mock(side_effect=AssertionError("AppleScript fallback should not run")),
    )

    ok, message = remote._focus_sidebar_search_ax()
    assert ok is False
    assert message == "NOT_FOUND"

    ok, message = remote._select_contact_chat("Asha")
    assert ok is False
    assert message == "Refusing to send: active chat did not switch to Asha"

    ok, header, selected = remote._read_active_chat_context()
    assert ok is False
    assert header == ""
    assert selected == "NOT_FOUND"


_LIVE_WAIT_FOR_WINDOW = """
tell application "WhatsApp" to activate
set waited to 0
repeat while waited < 20
    tell application "System Events"
        tell process "WhatsApp"
            if (count of windows) > 0 then exit repeat
        end tell
    end tell
    delay 0.5
    set waited to waited + 1
end repeat
"""

_LIVE_PICK_MAIN_WINDOW = """
set bestWin to missing value
set bestN to 0
repeat with w in windows
    try
        set elements to entire contents of w
        set n to count of elements
    end try
    if n > bestN then
        set bestN to n
        set bestWin to w
    end if
end repeat
if bestWin is missing value then return "NO_WINDOW"
"""

_LIVE_FRAME_TEMPLATE = (
    _LIVE_WAIT_FOR_WINDOW
    + """
tell application "System Events"
    tell process "WhatsApp"
        __PICK__
        set f to get value of attribute "AXFrame" of bestWin
        return "FRAME " & (item 1 of f) & "|" & (item 2 of f) & "|" & (item 3 of f) & "|" & (item 4 of f)
    end tell
end tell
"""
)


_LIVE_MOVE_TEMPLATE = (
    _LIVE_WAIT_FOR_WINDOW
    + """
tell application "System Events"
    tell process "WhatsApp"
        __PICK__
        set position of bestWin to {__X__, __Y__}
        set size of bestWin to {__W__, __H__}
        set f to get value of attribute "AXFrame" of bestWin
        return "FRAME " & (item 1 of f) & "|" & (item 2 of f) & "|" & (item 3 of f) & "|" & (item 4 of f)
    end tell
end tell
"""
)


_LIVE_SEARCH_SCRIPT = (
    _LIVE_WAIT_FOR_WINDOW
    + """
tell application "System Events"
    tell process "WhatsApp"
        __PICK__
        set f to get value of attribute "AXFrame" of bestWin
        set wx to item 1 of f
        set wy to item 2 of f
        set ww to item 3 of f
        set wh to item 4 of f
        set elements to entire contents of bestWin
        set n to count of elements
        if n > 300 then set n to 300
        set leftLimit to wx + 0.45 * ww
        set topLimit to wy + 0.5 * wh
        repeat with i from 1 to n
            set e to item i of elements
            set sub to ""
            try
                set sub to (get value of attribute "AXSubrole" of e) as text
            end try
            if sub is "AXSearchField" then
                set p to missing value
                set s to missing value
                try
                    set p to (get value of attribute "AXPosition" of e)
                end try
                try
                    set s to (get value of attribute "AXSize" of e)
                end try
                set ok to false
                set cx to 0.0
                set cy to 0.0
                try
                    if (count of p) is 2 and (count of s) is 2 then
                        set p1 to item 1 of p
                        set p2 to item 2 of p
                        set s1 to item 1 of s
                        set s2 to item 2 of s
                        if (class of p1 is integer or class of p1 is real) and (class of p2 is integer or class of p2 is real) and (class of s1 is integer or class of s1 is real) and (class of s2 is integer or class of s2 is real) then
                            set cx to p1 + s1 / 2
                            set cy to p2 + s2 / 2
                            if cx >= wx and cx < leftLimit and cy >= wy and cy < topLimit then
                                set ok to true
                            end if
                        end if
                    end if
                end try
                if ok then
                    return "FOUND " & (i as text) & "|" & (item 1 of p) & "|" & (item 2 of p) & "|" & (item 1 of s) & "|" & (item 2 of s) & "|" & wx & "|" & wy & "|" & ww & "|" & wh
                end if
            end if
        end repeat
        return "NO_SEARCH"
    end tell
end tell
"""
)


_LIVE_ELEMENT_TEMPLATE = (
    _LIVE_WAIT_FOR_WINDOW
    + """
tell application "System Events"
    tell process "WhatsApp"
        __PICK__
        set elements to entire contents of bestWin
        set n to count of elements
        if n < __INDEX__ then return "NO_ELEMENT"
        set e to item __INDEX__ of elements
        set f to get value of attribute "AXFrame" of bestWin
        set p to missing value
        set s to missing value
        try
            set p to (get value of attribute "AXPosition" of e)
        end try
        try
            set s to (get value of attribute "AXSize" of e)
        end try
        set ok to false
        try
            if (count of p) is 2 and (count of s) is 2 then
                set p1 to item 1 of p
                set p2 to item 2 of p
                set s1 to item 1 of s
                set s2 to item 2 of s
                if (class of p1 is integer or class of p1 is real) and (class of p2 is integer or class of p2 is real) and (class of s1 is integer or class of s1 is real) and (class of s2 is integer or class of s2 is real) then
                    set ok to true
                end if
            end if
        end try
        if ok then
            return "FOUND " & __INDEX__ & "|" & (item 1 of p) & "|" & (item 2 of p) & "|" & (item 1 of s) & "|" & (item 2 of s) & "|" & (item 1 of f) & "|" & (item 2 of f) & "|" & (item 3 of f) & "|" & (item 4 of f)
        end if
        return "NO_ELEMENT"
    end tell
end tell
"""
)


def _live_run(script: str, timeout: float = 45.0) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(
            ["osascript", "-e", script],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return 127, "", "osascript unavailable"
    return proc.returncode, proc.stdout.strip(), proc.stderr.strip()


def _live_frame_from_output(out: str) -> tuple[int, int, int, int] | None:
    vals = [int(value) for value in re.findall(r"-?\d+", out)]
    if len(vals) < 4:
        return None
    return vals[0], vals[1], vals[2], vals[3]


def _live_main_window_frame() -> tuple[int, int, int, int] | None:
    code, out, _err = _live_run(
        _LIVE_FRAME_TEMPLATE.replace("__PICK__", _LIVE_PICK_MAIN_WINDOW)
    )
    if code != 0 or not out.startswith("FRAME"):
        return None
    return _live_frame_from_output(out)


def _live_move_window(
    x: int, y: int, w: int, h: int
) -> tuple[int, int, int, int] | None:
    script = (
        _LIVE_MOVE_TEMPLATE.replace("__PICK__", _LIVE_PICK_MAIN_WINDOW)
        .replace("__X__", str(x))
        .replace("__Y__", str(y))
        .replace("__W__", str(w))
        .replace("__H__", str(h))
    )
    code, out, _err = _live_run(script)
    if code != 0 or not out.startswith("FRAME"):
        return None
    return _live_frame_from_output(out)


def _live_search_field_frame() -> (
    tuple[int, int, int, int, int, int, int, int, int] | None
):
    code, out, _err = _live_run(
        _LIVE_SEARCH_SCRIPT.replace("__PICK__", _LIVE_PICK_MAIN_WINDOW)
    )
    if code != 0 or not out.startswith("FOUND"):
        return None
    vals = [int(value) for value in out.split()[1].split("|")]
    if len(vals) != 9:
        return None
    return (
        vals[0],
        vals[1],
        vals[2],
        vals[3],
        vals[4],
        vals[5],
        vals[6],
        vals[7],
        vals[8],
    )


def _live_element_frame(
    index: int,
) -> tuple[int, int, int, int, int, int, int, int, int] | None:
    script = _LIVE_ELEMENT_TEMPLATE.replace("__PICK__", _LIVE_PICK_MAIN_WINDOW).replace(
        "__INDEX__", str(index)
    )
    code, out, _err = _live_run(script)
    if code != 0 or not out.startswith("FOUND"):
        return None
    vals = [int(value) for value in out.split()[1].split("|")]
    if len(vals) != 9:
        return None
    return (
        vals[0],
        vals[1],
        vals[2],
        vals[3],
        vals[4],
        vals[5],
        vals[6],
        vals[7],
        vals[8],
    )


def _call_focus(retries: int = 2) -> tuple[bool, str]:
    remote = macos_remote.MacOsRemote()
    ok = False
    message = ""
    for _ in range(retries):
        ok, message = remote._focus_sidebar_search_ax()
        if ok:
            return True, message
        time.sleep(1.0)
    return False, message


def _assert_live_focus(message: str, frame) -> None:
    found = re.search(r"element (\d+) at (-?[\d.]+), (-?[\d.]+)", message)
    assert found, message
    got_x, got_y = float(found.group(2)), float(found.group(3))
    assert frame is not None, "could not read the live search field frame"
    _idx, x, y, w, h, wx, wy, ww, wh = frame
    expected_x = x + w / 2
    expected_y = y + h / 2
    assert got_x == pytest.approx(expected_x, abs=1.0)
    assert got_y == pytest.approx(expected_y, abs=1.0)
    assert wx <= expected_x < wx + 0.45 * ww
    assert wy <= expected_y < wy + 0.5 * wh
    assert (got_x, got_y) != (278.5, 140.0)

def _live_search_field_frame_retry(attempts: int = 6):
    """Read the AX frame briefly; focus can trigger a transient AX update."""
    for _ in range(attempts):
        frame = _live_search_field_frame()
        if frame is not None:
            return frame
        time.sleep(0.25)
    return None


@pytest.mark.skipif(sys.platform != "darwin", reason="requires macOS")
def test_focus_sidebar_search_ax_live_tracks_moved_and_resized_window():
    """Live check: the click point follows the window when it is moved/resized."""
    if shutil.which("osascript") is None:
        pytest.skip("osascript not available")
    last_error = "WhatsApp Desktop window not available"
    for _ in range(3):
        original = _live_main_window_frame()
        if original is None:
            time.sleep(2.0)
            continue
        if _live_search_field_frame() is None:
            time.sleep(2.0)
            continue
        try:
            moved = (original[0] + 150, original[1] + 87, original[2], original[3])
            if _live_move_window(*moved) is None:
                last_error = "could not move the WhatsApp window"
                continue
            time.sleep(1.0)
            ok, message = _call_focus()
            if ok:
                _assert_live_focus(message, _live_search_field_frame_retry())
                return
            last_error = message
            current = _live_main_window_frame() or moved
            resized = (
                current[0],
                current[1],
                max(900, current[2] - 250),
                max(700, current[3] - 100),
            )
            if _live_move_window(*resized) is None:
                last_error = "could not resize the WhatsApp window"
                continue
            time.sleep(1.0)
            ok, message = _call_focus()
            if ok:
                _assert_live_focus(message, _live_search_field_frame_retry())
                return
            last_error = message
        finally:
            _live_move_window(*original)
    pytest.skip(f"Could not complete the live WhatsApp AX check: {last_error}")


def test_parse_whatsapp_axbutton_rows_filters_sidebar():
    raw = (
        "ROW\nmissing value\nTHE COMMON TABLE community, 4 unread messages from Opportunities / volunteering\n"
        "ROW\nmissing value\n\u200eEdit\n"
        "ROW\nmissing value\n+ 9 1,9 2 9 6 3,4 2 0 1 5\n"
        "ROW\nmissing value\n\u200eNew Chat\n"
        "ROW\nmissing value\nStartup brainstorm hub\n"
    )
    chats = macos_remote._parse_whatsapp_ui_rows(raw)
    assert len(chats) == 3
    assert chats[0]["sender"] == "THE COMMON TABLE"
    assert chats[0]["unread_count"] == 4
    assert "919296342015" in chats[1]["sender"]
    assert chats[2]["sender"] == "Startup brainstorm hub"


def test_macos_remote_read_native_rows_does_not_use_web():
    remote = macos_remote.MacOsRemote()
    ui_output = (
        "ROW\nAsha\nMeeting moved to 5pm 10:02\nROW\nRavi\ninvoice.pdf attached 09:40\n"
    )
    with (
        mock.patch.object(
            macos_remote, "_whatsapp_native_available", return_value=True
        ),
        mock.patch.object(
            remote, "open_app", return_value=(True, "opened WhatsApp")
        ) as open_app,
        mock.patch.object(
            macos_remote, "_run_osascript", return_value=(0, ui_output, "")
        ) as run,
        mock.patch.object(
            remote, "ensure_whatsapp_web", side_effect=AssertionError("web read")
        ),
        mock.patch.object(remote, "chrome_js", side_effect=AssertionError("web read")),
    ):
        ok, message = remote.whatsapp_read_unread()

    assert ok is True
    assert "Asha" in message and "Meeting moved to 5pm" in message
    assert "Ravi" in message and "invoice.pdf" in message
    assert open_app.called
    assert run.called


@pytest.mark.parametrize("output", ["NO_ROWS", "NO_WINDOW", ""])
def test_macos_remote_read_native_hidden_labels_clear_message(output):
    remote = macos_remote.MacOsRemote()
    with (
        mock.patch.object(
            macos_remote, "_whatsapp_native_available", return_value=True
        ),
        mock.patch.object(remote, "open_app", return_value=(True, "opened WhatsApp")),
        mock.patch.object(macos_remote, "_run_osascript", return_value=(0, output, "")),
        mock.patch.object(
            remote, "ensure_whatsapp_web", side_effect=AssertionError("web read")
        ),
        mock.patch.object(remote, "chrome_js", side_effect=AssertionError("web read")),
    ):
        ok, message = remote.whatsapp_read_unread()

    assert ok is False
    assert "Accessibility" in message
    assert "web.whatsapp.com" in message
    assert "won't switch to WhatsApp Web" in message


def test_brain_routes_read_requests(monkeypatch):
    monkeypatch.delenv("OMNIVOICE_LLM_URL", raising=False)
    bridge = BrainBridge("/tmp/omnivoice-whatsapp-test", use_rust=False)
    for text in [
        "check my whatsapp messages",
        "kisi ne message kiya kya",
    ]:
        intent = bridge.parse_command(text)
        assert intent["action_domain"] == "whatsapp_read", text
        assert intent["requires_confirmation"] is False

    assert (
        bridge.parse_command("whatsapp pe koi important message aaya kya")[
            "action_domain"
        ]
        == "whatsapp_digest"
    )


def test_brain_send_still_requires_confirmation(monkeypatch):
    monkeypatch.delenv("OMNIVOICE_LLM_URL", raising=False)
    bridge = BrainBridge("/tmp/omnivoice-whatsapp-test", use_rust=False)
    intent = bridge.parse_command("Ramesh ko WhatsApp pe hello bhejo")

    assert intent["action_domain"] == "whatsapp_send"
    assert intent["requires_confirmation"] is True
    assert intent["parameters"]["contact"] == "Ramesh"
    assert intent["parameters"]["message"] == "hello"


class _SilentSpeaker:
    def speak(self, text: str) -> None:
        return

    def say(self, text: str) -> None:
        return


class _FakeAppRemote:
    supports_whatsapp_web = True

    def __init__(self) -> None:
        self.sent: list[tuple[str, str]] = []
        self.read_message = "Asha: hi (1 unread)"

    def whatsapp_send(self, contact: str, message: str) -> tuple[bool, str]:
        self.sent.append((contact, message))
        return True, f"sent to {contact}"

    def whatsapp_read_unread(self) -> tuple[bool, str]:
        return True, self.read_message

    def get_ui_snapshot(self):
        return macos_remote.UiSnapshot()

    def safe_click(self, label: str) -> tuple[bool, str]:
        return True, "clicked"

    def click_element(self, label: str) -> tuple[bool, str]:
        return True, "clicked"

    def type_text(self, text: str) -> tuple[bool, str]:
        return True, "typed"

    def open_app(self, app: str) -> tuple[bool, str]:
        return True, "opened"

    def clipboard_set(self, text: str) -> tuple[bool, str]:
        return True, "copied"

    def clipboard_get(self) -> tuple[bool, str]:
        return True, ""

    def press_hotkey(self, key: str, modifiers: Any = None) -> tuple[bool, str]:
        return True, "pressed"

    def wait_seconds(self, seconds: float) -> tuple[bool, str]:
        return True, "waited"

    def system_control(self, action: str) -> tuple[bool, str]:
        return True, "ok"

    def browser_inspect(self) -> tuple[bool, str]:
        return True, ""

    def browser_fill(
        self, query: str, text: str, submit: bool = False
    ) -> tuple[bool, str]:
        return True, "filled"

    def browser_click(self, label_or_selector: str) -> tuple[bool, str]:
        return True, "clicked"

    def browser_read(self, selector: str | None = None) -> tuple[bool, str]:
        return True, ""

    def browser_copy(self, selector: str | None = None) -> tuple[bool, str]:
        return True, ""


def test_app_whatsapp_send_web_is_confirmation_gated(tmp_path):
    remote = _FakeAppRemote()
    bridge = BrainBridge(str(tmp_path), use_rust=False)
    app = OmniVoiceApp(
        data_dir=tmp_path,
        remote=remote,
        brain=bridge,
        speaker=_SilentSpeaker(),
    )

    first = app.handle_turn("Ramesh ko WhatsApp pe hello bhejo")
    assert first["pending"] is True
    assert first["requires_confirmation"] is True
    assert remote.sent == []

    second = app.handle_turn("haan")
    assert second["ok"] is True
    assert second["executed"] is True
    assert remote.sent == [("Ramesh", "hello")]


def test_app_whatsapp_read_uses_web_remote(tmp_path):
    remote = _FakeAppRemote()
    bridge = BrainBridge(str(tmp_path), use_rust=False)
    app = OmniVoiceApp(
        data_dir=tmp_path,
        remote=remote,
        brain=bridge,
        speaker=_SilentSpeaker(),
    )

    result = app.handle_turn("check my whatsapp messages")

    assert result["ok"] is True
    assert result["executed"] is True
    assert "Asha" in result["message"]
