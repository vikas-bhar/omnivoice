"""Tests for native browser tab closing and the local tool-calling planner."""

from __future__ import annotations

import json
from datetime import date, timedelta
from types import SimpleNamespace

import pytest

from omnivoice_py import brain_bridge
from omnivoice_py.app import OmniVoiceApp
from omnivoice_py.brain_bridge import BrainBridge, _normalise_voice_slip
from omnivoice_py.remote import macos_remote
from omnivoice_py.tool_registry import ToolValidationError, validate_plan


class _FakeResponse:
    def __init__(self, payload: dict) -> None:
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self) -> bytes:
        return json.dumps(self.payload).encode("utf-8")


class _FakeRemote:
    def __init__(self) -> None:
        self.close_all_calls = 0
        self.close_tab_calls = 0
        self.close_all_apps_calls = 0
        self.clicked: list[str] = []
        self.pointer_clicks: list[tuple[float, float]] = []
        self.opened: list[str] = []
        self.hotkeys: list[tuple[str, list[str] | None]] = []
        self.release_keys_calls = 0

    def get_ui_snapshot(self):
        return SimpleNamespace(
            app_name="Google Chrome",
            window_title="New Tab",
            buttons=[],
            texts=[],
            error="",
        )

    def close_all_tabs(self):
        self.close_all_calls += 1
        return True, "closed all tabs"

    def close_all_apps(self):
        self.close_all_apps_calls += 1
        return True, "closed all eligible apps"

    def close_tab(self):
        self.close_tab_calls += 1
        return True, "closed tab"

    def press_hotkey(self, key: str, modifiers: list[str] | None = None):
        self.hotkeys.append((key, modifiers))
        return True, f"pressed {key}"

    def open_app(self, app: str):
        self.opened.append(app)
        return True, f"opened {app}"

    def release_keys(self):
        self.release_keys_calls += 1
        return True, "released held keys"

    def click_element(self, label: str):
        self.clicked.append(label)
        return True, f"clicked {label}"

    def click_at(self, x: float, y: float):
        self.pointer_clicks.append((float(x), float(y)))
        return True, "clicked at coordinates"

    def locate_on_screen(self, label: str):
        return {"ok": True, "found": True, "box": [10, 10, 100, 40]}

    def wait_seconds(self, seconds: float):
        return True, f"waited {seconds:g}s"


class _Speaker:
    def speak(self, text: str, block: bool = False) -> bool:
        return True


def _app(tmp_path, remote: _FakeRemote, brain: BrainBridge | None = None):
    return OmniVoiceApp(
        data_dir=tmp_path / "data",
        remote=remote,
        brain=brain or BrainBridge(tmp_path / "data", use_rust=False),
        speaker=_Speaker(),
        use_kokoro=False,
        allow_python_speech=False,
    )


@pytest.mark.parametrize(
    "text,expected",
    [
        ("close all taps", "close all tabs"),
        ("close tab", "close tab"),
        ("close this tab", "close this tab"),
        ("new tap", "new tab"),
        ("switch tap", "switch tab"),
        ("close tap", "close tab"),
        ("tap the button", "tap the button"),
    ],
)
def test_normalise_voice_slip_taps_tabs(text, expected):
    assert _normalise_voice_slip(text) == expected


def test_close_all_tabs_requires_confirmation_then_executes(tmp_path):
    remote = _FakeRemote()
    app = _app(tmp_path, remote)
    app.clear_abort()

    first = app.handle_turn("close all taps")

    assert first["pending"] is True
    assert first["requires_confirmation"] is True
    assert remote.close_all_calls == 0

    second = app.handle_turn("haan")

    assert second["ok"] is True
    assert remote.close_all_calls == 1


def test_close_tab_uses_cmd_w_without_visual_click(tmp_path):
    remote = _FakeRemote()
    app = _app(tmp_path, remote)
    app.clear_abort()

    result = app.handle_turn("close this tab")

    assert result["ok"] is True
    assert remote.close_tab_calls == 1
    assert remote.hotkeys == []
    assert remote.close_all_calls == 0


def test_close_all_tabs_falls_back_to_cmd_shift_w(tmp_path):
    class _HotkeyOnlyRemote(_FakeRemote):
        close_all_tabs = None  # type: ignore[assignment]

    remote = _HotkeyOnlyRemote()
    app = _app(tmp_path, remote)
    app.clear_abort()

    first = app.handle_turn("close all tabs")
    assert first["pending"] is True
    second = app.handle_turn("haan")

    assert second["ok"] is True
    assert remote.hotkeys == [("w", ["command", "shift"])]


def test_abort_automation_clears_pending_and_releases_keys(tmp_path):
    remote = _FakeRemote()
    app = _app(tmp_path, remote)
    app.clear_abort()

    first = app.handle_turn("close all tabs")
    assert first["pending"] is True
    assert app._pending is not None

    app.abort_automation()

    assert app._pending is None
    assert remote.release_keys_calls == 1
    assert app._abort_requested() is True


def test_click_ui_prefers_ax_before_visual(tmp_path, monkeypatch):
    from omnivoice_py.drivers import ax_driver

    remote = _FakeRemote()
    app = _app(tmp_path, remote)
    app.clear_abort()
    monkeypatch.setattr(
        ax_driver,
        "click_by_label",
        lambda label, app_name=None: (True, "AX clicked"),
    )

    ok, message = app._locate_and_click_ui("Save", {})

    assert ok is True
    assert "Accessibility" in message
    assert remote.clicked == []


def test_click_ui_falls_back_to_visual_when_ax_press_fails(tmp_path, monkeypatch):
    from omnivoice_py.drivers import ax_driver

    remote = _FakeRemote()
    app = _app(tmp_path, remote)
    app.execution_mode = "drive"
    app.clear_abort()
    monkeypatch.setattr(
        ax_driver,
        "click_by_label",
        lambda label, app_name=None: (False, "AX press failed"),
    )

    ok, message = app._locate_and_click_ui("Save", {})

    assert ok is True
    assert remote.pointer_clicks == [(60.0, 30.0)]
    assert remote.clicked == []
    assert "Accessibility" not in message


def test_background_mode_uses_apple_script_without_pointer(tmp_path, monkeypatch):
    from omnivoice_py.drivers import ax_driver

    remote = _FakeRemote()
    app = _app(tmp_path, remote)
    app.execution_mode = "background"
    app.clear_abort()
    monkeypatch.setattr(
        ax_driver,
        "click_by_label",
        lambda label, app_name=None: (False, "AX press failed"),
    )

    ok, message = app._locate_and_click_ui("Save", {})

    assert ok is True
    assert remote.clicked == ["Save"]
    assert remote.pointer_clicks == []
    assert "AppleScript" in message


def test_dry_run_single_click_plans_only(tmp_path):
    remote = _FakeRemote()
    app = _app(tmp_path, remote)
    app.clear_abort()
    app.set_execution_mode("dry_run")

    result = app._execute(
        {"action_domain": "click_ui", "target": "Save", "parameters": {}}
    )

    assert result["ok"] is True
    assert remote.clicked == []
    assert remote.pointer_clicks == []
    assert result["data"]["steps"][0]["planned"] is True
    assert result["data"]["highlight_box"] == [10, 10, 100, 40]


def test_guide_single_click_never_clicks(tmp_path):
    remote = _FakeRemote()
    app = _app(tmp_path, remote)
    app.clear_abort()
    spoken: list[str] = []
    app._speak = lambda text: spoken.append(str(text))  # type: ignore[method-assign]
    app.set_execution_mode("guide")

    result = app._execute(
        {"action_domain": "click_ui", "target": "Save", "parameters": {}}
    )

    assert result["ok"] is True
    assert remote.clicked == []
    assert remote.pointer_clicks == []
    assert spoken
    assert result["data"]["steps"][0]["guide"] is True


def test_stdio_json_mode_and_step_events(tmp_path):
    import io
    import os

    from omnivoice_py.app import run_stdio_json

    remote = _FakeRemote()
    app = _app(tmp_path, remote)
    app.clear_abort()
    out = io.StringIO()
    old = os.environ.get("OMNIVOICE_STDIO_EVENTS")
    os.environ["OMNIVOICE_STDIO_EVENTS"] = "1"
    try:
        assert (
            run_stdio_json(
                app,
                reader=iter(['{"mode": "dry_run", "text": "click Save"}\n']),
                writer=out,
            )
            == 0
        )
    finally:
        if old is None:
            os.environ.pop("OMNIVOICE_STDIO_EVENTS", None)
        else:
            os.environ["OMNIVOICE_STDIO_EVENTS"] = old

    payloads = [json.loads(line) for line in out.getvalue().splitlines() if line.strip()]
    final = next(p for p in reversed(payloads) if "event" not in p)

    assert remote.clicked == []
    assert remote.pointer_clicks == []
    assert final["result"]["mode"] == "dry_run"


def test_step_events_are_emitted_for_a_plan(tmp_path):
    remote = _FakeRemote()
    app = _app(tmp_path, remote)
    app.clear_abort()
    events: list[dict] = []
    app.set_event_sink(events.append)

    app._execute(
        {
            "action_domain": "multi_step",
            "target": "",
            "steps": [
                {"action_domain": "ui_snapshot", "target": "", "parameters": {}},
                {"tool": "close_all_tabs", "args": {}},
                {"action_domain": "ui_snapshot", "target": "", "parameters": {}},
            ],
        }
    )

    names = [event.get("event") for event in events]
    assert "step_started" in names
    assert "step_done" in names
    assert "step_blocked" in names
    assert remote.close_all_calls == 0


@pytest.mark.parametrize("browser", ["Safari", "Arc"])
def test_close_all_tabs_uses_non_chrome_browser(monkeypatch, browser):
    remote = macos_remote.MacOsRemote()

    def fake_run(script: str, timeout: float = 20.0):
        if f'"{browser}"' in script:
            return 0, "", ""
        return 1, "", "browser failed"

    monkeypatch.setattr(macos_remote, "_run_osascript", fake_run)
    monkeypatch.setattr(
        remote,
        "press_hotkey",
        lambda key, modifiers: (False, "hotkey failed"),
    )

    ok, message = remote.close_all_tabs()

    assert ok is True
    assert browser in message


def test_release_keys_releases_modifiers(monkeypatch):
    remote = macos_remote.MacOsRemote()
    scripts: list[str] = []

    def fake_run(script: str, timeout: float = 20.0):
        scripts.append(script)
        return 0, "", ""

    monkeypatch.setattr(macos_remote, "_run_osascript", fake_run)

    ok, message = remote.release_keys()

    assert ok is True
    assert "released held keys" in message
    assert "key up command" in scripts[0]
    assert "key up option" in scripts[0]
    assert "key up shift" in scripts[0]
    assert "key up control" in scripts[0]


def test_stdio_clear_held_keys_is_silent(tmp_path):
    import io

    from omnivoice_py.app import run_stdio_json

    remote = _FakeRemote()
    app = _app(tmp_path, remote)
    out = io.StringIO()

    assert run_stdio_json(app, reader=iter(["__CLEAR_HELD_KEYS__"]), writer=out) == 0

    assert remote.release_keys_calls == 1
    assert out.getvalue() == ""


def test_close_all_apps_requires_confirmation_then_executes(tmp_path):
    remote = _FakeRemote()
    app = _app(tmp_path, remote)
    app.clear_abort()

    first = app.handle_turn("saare apps band karo")

    assert first["pending"] is True
    assert first["requires_confirmation"] is True
    assert remote.close_all_apps_calls == 0

    second = app.handle_turn("haan")

    assert second["ok"] is True
    assert remote.close_all_apps_calls == 1


def test_close_all_apps_tool_plan_requires_confirmation(tmp_path, monkeypatch):
    remote = _FakeRemote()
    brain = BrainBridge(tmp_path / "data", use_rust=False, llm_url="http://llm/v1")
    _install_planner_mock(
        monkeypatch,
        brain,
        {"close all apps": {"steps": [{"tool": "close_all_apps", "args": {}}]}},
    )
    _force_planner(monkeypatch, brain)
    app = _app(tmp_path, remote, brain=brain)
    app.clear_abort()

    first = app.handle_turn("close all apps")
    assert first["pending"] is True
    assert remote.close_all_apps_calls == 0

    second = app.handle_turn("haan")
    assert second["ok"] is True
    assert remote.close_all_apps_calls == 1


def test_close_all_tabs_preserves_applescript_stderr(monkeypatch):
    remote = macos_remote.MacOsRemote()
    scripts: list[str] = []

    def fake_run(script: str, timeout: float = 20.0):
        scripts.append(script)
        return 1, "", "chrome exploded"

    monkeypatch.setattr(macos_remote, "_run_osascript", fake_run)
    monkeypatch.setattr(
        remote,
        "press_hotkey",
        lambda key, modifiers: (False, "hotkey exploded"),
    )

    ok, message = remote.close_all_tabs()

    assert ok is False
    assert "chrome exploded" in message
    assert "hotkey exploded" in message
    assert any("close (every tab of every window)" in script for script in scripts)


def test_close_all_tabs_uses_every_window_script(monkeypatch):
    remote = macos_remote.MacOsRemote()
    scripts: list[str] = []

    def fake_run(script: str, timeout: float = 20.0):
        scripts.append(script)
        return 0, "", ""

    monkeypatch.setattr(macos_remote, "_run_osascript", fake_run)
    monkeypatch.setattr(
        remote,
        "press_hotkey",
        lambda key, modifiers: (_ for _ in ()).throw(AssertionError("should not fallback")),
    )

    ok, message = remote.close_all_tabs()

    assert ok is True
    assert "closed all tabs in Google Chrome" in message
    assert any("close (every tab of every window)" in script for script in scripts)


def test_close_all_apps_excludes_protected_apps(monkeypatch):
    remote = macos_remote.MacOsRemote()
    scripts: list[str] = []

    def fake_run(script: str, timeout: float = 20.0):
        scripts.append(script)
        return 0, "", ""

    monkeypatch.setattr(macos_remote, "_run_osascript", fake_run)

    ok, message = remote.close_all_apps()

    assert ok is True
    assert "closed all eligible apps" in message
    script = scripts[0]
    for protected in (
        "Finder",
        "OmniVoice",
        "Terminal",
        "System Settings",
        "Dock",
        "ControlCenter",
        "SystemUIServer",
        "WindowServer",
        "loginwindow",
    ):
        assert protected in script


def test_close_all_apps_returns_stderr(monkeypatch):
    remote = macos_remote.MacOsRemote()

    def fake_run(script: str, timeout: float = 20.0):
        return 1, "", "-1743 System Events is not allowed"

    monkeypatch.setattr(macos_remote, "_run_osascript", fake_run)

    ok, message = remote.close_all_apps()

    assert ok is False
    assert "-1743 System Events is not allowed" in message


def _install_planner_mock(monkeypatch, brain: BrainBridge, plans: dict[str, dict]):
    calls: list[str] = []

    def fake_urlopen(request, timeout=None):
        body = json.loads(request.data)
        text = body["messages"][0]["content"]
        command = ""
        for line in text.splitlines():
            if line.startswith("Command: "):
                command = line[len("Command: ") :]
                break
        calls.append(command)
        plan = plans.get(command)
        if plan is None:
            raise AssertionError(f"no mock plan for {command!r}")
        return _FakeResponse(
            {"choices": [{"message": {"content": json.dumps(plan)}}]}
        )

    monkeypatch.setattr(brain_bridge.urllib.request, "urlopen", fake_urlopen)
    return calls


def _force_planner(monkeypatch, brain: BrainBridge):
    monkeypatch.setattr(brain, "_pre_parse", lambda *args, **kwargs: None)
    monkeypatch.setattr(brain, "_fast_path_intent", lambda *args, **kwargs: None)
    monkeypatch.setattr(brain, "_parse_python", lambda *args, **kwargs: None)


@pytest.mark.parametrize(
    "text,plan",
    [
        (
            "tell me next day that learn ai dont waste time",
            {
                "steps": [
                    {
                        "tool": "add_reminder",
                        "args": {
                            "title": "learn ai dont waste time",
                            "due_date": (date.today() + timedelta(days=1)).isoformat(),
                            "time": "09:00",
                        },
                    }
                ]
            },
        ),
        (
            "close all taps",
            {"steps": [{"tool": "close_all_tabs", "args": {}}]},
        ),
        (
            "open vn and open second project",
            {
                "steps": [
                    {"tool": "open_app", "args": {"app": "vn"}},
                    {"tool": "click_ui", "args": {"label": "second project"}},
                ]
            },
        ),
    ],
)
def test_planner_used_for_listed_phrases_without_forcing(
    tmp_path, monkeypatch, text, plan
):
    brain = BrainBridge(tmp_path / "data", use_rust=False, llm_url="http://llm/v1")
    calls = _install_planner_mock(monkeypatch, brain, {text: plan})

    intent = brain.parse_command(text)

    assert intent.get("action_domain") != "clarify"
    assert intent.get("needs_clarification") is not True
    assert brain.last_backend == "tool_planner"
    assert calls == [text]
    assert intent["steps"]


def test_tool_planner_resolves_unknown_phrasing_with_forced_planner(
    tmp_path, monkeypatch
):
    brain = BrainBridge(tmp_path / "data", use_rust=False, llm_url="http://llm/v1")
    _install_planner_mock(
        monkeypatch,
        brain,
        {
            "open vn and open second project": {
                "steps": [
                    {"tool": "open_app", "args": {"app": "vn"}},
                    {"tool": "click_ui", "args": {"label": "second project"}},
                ]
            }
        },
    )
    _force_planner(monkeypatch, brain)

    intent = brain.parse_command("open vn and open second project")

    assert intent.get("action_domain") != "clarify"
    assert brain.last_backend == "tool_planner"
    assert intent["steps"]


def test_tool_planner_rejects_unknown_tools(tmp_path, monkeypatch):
    brain = BrainBridge(tmp_path / "data", use_rust=False, llm_url="http://llm/v1")
    _install_planner_mock(
        monkeypatch,
        brain,
        {
            "open notes": {
                "steps": [{"tool": "delete_everything", "args": {}}]
            }
        },
    )
    _force_planner(monkeypatch, brain)
    monkeypatch.setattr(brain, "_llm_intent", lambda *args, **kwargs: None)

    assert brain.parse_command("open notes").get("action_domain") == "clarify"


def test_tool_registry_validate_plan_rejects_bad_args():
    with pytest.raises(ToolValidationError):
        validate_plan({"steps": [{"tool": "add_reminder", "args": {}}]})
    with pytest.raises(ToolValidationError):
        validate_plan({"steps": [{"tool": "not_a_tool", "args": {}}]})


def test_dry_run_and_guide_plan_without_clicking(tmp_path, monkeypatch):
    remote = _FakeRemote()
    app = _app(tmp_path, remote)
    spoken: list[str] = []
    app._speak = lambda text: spoken.append(str(text))  # type: ignore[method-assign]

    app.set_execution_mode("dry_run")
    dry = app._execute(
        {
            "action_domain": "multi_step",
            "target": "",
            "steps": [
                {"tool": "click_ui", "args": {"label": "Save"}},
                {"tool": "close_all_tabs", "args": {}},
            ],
        }
    )
    assert dry["ok"] is True
    assert dry["data"]["mode"] == "dry_run"
    assert remote.clicked == []
    assert remote.close_all_calls == 0
    assert all(step.get("planned") for step in dry["data"]["steps"])

    app.set_execution_mode("guide")
    guide = app._execute(
        {
            "action_domain": "multi_step",
            "target": "",
            "steps": [
                {"tool": "click_ui", "args": {"label": "Save"}},
                {"tool": "close_all_tabs", "args": {}},
            ],
        }
    )
    assert guide["ok"] is True
    assert guide["data"]["mode"] == "guide"
    assert remote.clicked == []
    assert remote.close_all_calls == 0
    assert spoken


def test_dry_run_single_tool_does_not_ask_or_act(tmp_path):
    remote = _FakeRemote()
    app = _app(tmp_path, remote)
    app.clear_abort()
    app.set_execution_mode("dry_run")

    result = app._execute(
        {
            "action_domain": "multi_step",
            "target": "",
            "steps": [{"tool": "close_all_tabs", "args": {}}],
        }
    )

    assert result["ok"] is True
    assert result["pending"] is False
    assert remote.close_all_calls == 0
    assert result["data"]["steps"][0]["planned"] is True


def test_multi_step_safety_gate_pauses_and_resumes_in_place(tmp_path):
    remote = _FakeRemote()
    app = _app(tmp_path, remote)
    app.clear_abort()

    first = app._execute(
        {
            "action_domain": "multi_step",
            "target": "",
            "steps": [
                {"action_domain": "ui_snapshot", "target": "", "parameters": {}},
                {"tool": "close_all_tabs", "args": {}},
                {"action_domain": "ui_snapshot", "target": "", "parameters": {}},
            ],
        }
    )

    assert first["pending"] is True
    assert remote.close_all_calls == 0
    assert len(first["data"]["steps"]) == 1
    assert first["data"]["resume"]["start_index"] == 2

    second = app.handle_turn("haan")

    assert second["ok"] is True
    assert remote.close_all_calls == 1
    assert len(second["data"]["steps"]) == 3


def test_tool_plan_handles_confirmation_and_app_execution(tmp_path, monkeypatch):
    remote = _FakeRemote()
    brain = BrainBridge(tmp_path / "data", use_rust=False, llm_url="http://llm/v1")
    _install_planner_mock(
        monkeypatch,
        brain,
        {
            "close all tabs": {
                "steps": [{"tool": "close_all_tabs", "args": {}}]
            }
        },
    )
    _force_planner(monkeypatch, brain)
    app = _app(tmp_path, remote, brain=brain)
    app.clear_abort()

    first = app.handle_turn("close all tabs")
    assert first["pending"] is True
    assert remote.close_all_calls == 0
    second = app.handle_turn("haan")
    assert second["ok"] is True
    assert remote.close_all_calls == 1


def test_brain_bridge_tab_close_delegates_to_remote(tmp_path):
    remote = _FakeRemote()
    brain = BrainBridge(tmp_path / "data", use_rust=False, remote=remote)

    assert brain.close_tab() == (True, "closed tab")
    assert brain.close_all_tabs() == (True, "closed all tabs")
    assert remote.close_tab_calls == 1
    assert remote.close_all_calls == 1


def test_app_executes_raw_tool_plan_after_confirmation(tmp_path, monkeypatch):
    class _ToolPlanBrain:
        def __init__(self, plan):
            self.plan = plan

        def parse_command(self, text, *args, **kwargs):
            import copy

            return copy.deepcopy(self.plan)

    remote = _FakeRemote()
    plan = {
        "action_domain": "multi_step",
        "target": "",
        "parameters": {},
        "steps": [{"tool": "close_all_tabs", "args": {}}],
        "requires_confirmation": False,
        "confidence": 0.9,
        "summary": "Close all tabs",
    }
    app = _app(tmp_path, remote, brain=_ToolPlanBrain(plan))
    app.clear_abort()

    first = app.handle_turn("close all tabs")
    assert first["pending"] is True
    assert first["requires_confirmation"] is True
    assert remote.close_all_calls == 0

    second = app.handle_turn("haan")
    assert second["ok"] is True
    assert remote.close_all_calls == 1


def test_brain_bridge_close_methods_fall_back_when_native_reports_false(tmp_path):
    class _FallbackRemote:
        def __init__(self):
            self.presses = []

        def close_all_tabs(self):
            return False, "no browser"

        def close_tab(self):
            return False, "no browser"

        def press_hotkey(self, key, modifiers):
            self.presses.append((key, modifiers))
            return True, "hotkey"

    remote = _FallbackRemote()
    brain = BrainBridge(tmp_path / "data", use_rust=False, remote=remote)

    ok_all, _ = brain.close_all_tabs()
    ok_one, _ = brain.close_tab()

    assert ok_all is True
    assert ok_one is True
    assert remote.presses == [("w", ["command", "shift"]), ("w", ["command"])]


def test_app_raw_tool_plan_falls_back_when_native_returns_false(tmp_path, monkeypatch):
    class _FallbackAppRemote(_FakeRemote):
        def __init__(self):
            super().__init__()
            self.press_calls = []

        def close_all_tabs(self):
            self.close_all_calls += 1
            return False, "no browser"

        def press_hotkey(self, key, modifiers):
            self.press_calls.append((key, modifiers))
            return True, "hotkey"

    class _ToolPlanBrain:
        def __init__(self, plan):
            self.plan = plan

        def parse_command(self, text, *args, **kwargs):
            import copy

            return copy.deepcopy(self.plan)

    remote = _FallbackAppRemote()
    plan = {
        "action_domain": "multi_step",
        "target": "",
        "parameters": {},
        "steps": [{"tool": "close_all_tabs", "args": {}}],
        "requires_confirmation": False,
        "confidence": 0.9,
        "summary": "Close all tabs",
    }
    app = _app(tmp_path, remote, brain=_ToolPlanBrain(plan))
    app.clear_abort()

    assert app.handle_turn("close all tabs")["pending"] is True
    second = app.handle_turn("haan")

    assert second["ok"] is True
    assert remote.close_all_calls == 1
    assert remote.press_calls == [("w", ["command", "shift"])]


def test_app_tool_plan_compound_executes_open_then_click(tmp_path, monkeypatch):
    remote = _FakeRemote()
    brain = BrainBridge(tmp_path / "data", use_rust=False, llm_url="http://llm/v1")
    _install_planner_mock(
        monkeypatch,
        brain,
        {
            "open vn and open second project": {
                "steps": [
                    {"tool": "open_app", "args": {"app": "vn"}},
                    {"tool": "click_ui", "args": {"label": "second project"}},
                ]
            }
        },
    )
    _force_planner(monkeypatch, brain)
    app = _app(tmp_path, remote, brain=brain)
    app.clear_abort()

    result = app.handle_turn("open vn and open second project")

    assert result["ok"] is True
    assert remote.opened == ["vn"]
    assert remote.clicked == ["second project"]