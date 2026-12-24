"""Tests for compound UI steps and broadened reminder parsing."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from types import SimpleNamespace

import pytest

from omnivoice_py.app import OmniVoiceApp
from omnivoice_py.brain_bridge import BrainBridge
from omnivoice_py.tools import productivity
from omnivoice_py.vision import wepm_vision


class _FakeRemote:
    def __init__(self) -> None:
        self.clicks: list[tuple[float, float]] = []
        self.opened: list[str] = []

    def open_app(self, app: str) -> tuple[bool, str]:
        self.opened.append(app)
        return True, f"opened {app}"

    def wait_seconds(self, seconds: float) -> tuple[bool, str]:
        return True, f"waited {seconds:g}s"

    def get_ui_snapshot(self):
        return SimpleNamespace(
            app_name="Notes",
            window_title="Second Project",
            buttons=[],
            texts=[],
        )

    def click_at(self, x: float, y: float) -> tuple[bool, str]:
        self.clicks.append((float(x), float(y)))
        return True, "clicked"

    def click_element(self, label: str) -> tuple[bool, str]:
        return False, "no element"

    def safe_click(self, label: str) -> tuple[bool, str]:
        return False, "no safe click"


class _FakeSpeaker:
    def speak(self, text: str, block: bool = False) -> bool:
        return True


def _app(tmp_path, remote: _FakeRemote):
    data = tmp_path / "data"
    data.mkdir(parents=True, exist_ok=True)
    return OmniVoiceApp(
        data_dir=data,
        remote=remote,
        brain=BrainBridge(data),
        speaker=_FakeSpeaker(),
        use_kokoro=False,
        allow_python_speech=False,
    )


def _compound_intent(bridge: BrainBridge, text: str):
    intent = bridge.parse_command(text)
    assert intent["action_domain"] == "multi_step"
    assert len(intent["steps"]) == 2
    assert intent["steps"][0]["action_domain"] == "open_app"
    assert intent["steps"][1]["action_domain"] == "open_item"
    assert intent["steps"][1]["parameters"]["label"] == "second project"
    return intent


@pytest.mark.parametrize(
    "text",
    [
        "open vn and open second project",
        "open vn then open second project",
        "open vn aur open second project",
        "open vn phir open second project",
    ],
)
def test_compound_parser_splits_and_targets_ui_item(tmp_path, text):
    bridge = BrainBridge(tmp_path)
    _compound_intent(bridge, text)


def test_app_compound_opens_app_and_clicks_located_ui_item(
    tmp_path, monkeypatch
):
    remote = _FakeRemote()
    app = _app(tmp_path, remote)
    app.execution_mode = "drive"
    app.clear_abort()

    def fake_locate(label: str):
        assert label == "second project"
        return {"found": True, "x": 100, "y": 200, "width": 50, "height": 30}

    monkeypatch.setattr(wepm_vision, "locate_on_screen", fake_locate)
    bridge = BrainBridge(tmp_path)
    intent = _compound_intent(bridge, "open vn and open second project")

    result = app._execute_steps(intent, intent["steps"])

    assert result["ok"] is True
    assert remote.opened == ["vn"]
    assert remote.clicks == [(125.0, 215.0)]
    assert result["data"]["steps"][1]["ok"] is True


def test_app_compound_reports_unlocated_ui_item(tmp_path, monkeypatch):
    remote = _FakeRemote()
    app = _app(tmp_path, remote)
    app.execution_mode = "drive"
    app.clear_abort()
    remote.locate_on_screen = lambda label: {"found": False}  # type: ignore[method-assign]
    monkeypatch.setattr(
        wepm_vision, "locate_on_screen", lambda label: {"found": False}
    )
    bridge = BrainBridge(tmp_path)
    intent = _compound_intent(bridge, "open vn and open second project")

    result = app._execute_steps(intent, intent["steps"])

    assert result["ok"] is False
    assert "couldn't find 'second project'" in result["summary"].lower()
    assert remote.opened == ["vn"]
    assert remote.clicks == []


def test_app_compound_aborts_before_ui_click(tmp_path, monkeypatch):
    remote = _FakeRemote()
    app = _app(tmp_path, remote)
    app.clear_abort()
    monkeypatch.setattr(
        wepm_vision,
        "locate_on_screen",
        lambda label: {"found": True, "x": 10, "y": 20, "width": 30, "height": 40},
    )
    app._abort_event.set()
    bridge = BrainBridge(tmp_path)
    intent = _compound_intent(bridge, "open vn and open second project")

    result = app._execute_steps(intent, intent["steps"])

    assert result["ok"] is False
    assert result.get("cancelled") is True
    assert remote.clicks == []


@pytest.mark.parametrize(
    "text,title,day_offset,time",
    [
        (
            "tell me next day that learn ai dont waste time",
            "learn ai dont waste time",
            1,
            "09:00",
        ),
        (
            "tell me tomorrow to learn ai dont waste time",
            "learn ai dont waste time",
            1,
            "09:00",
        ),
        (
            "remind me next day learn ai dont waste time",
            "learn ai dont waste time",
            1,
            "09:00",
        ),
        (
            "kal mujhe yaad dila dena learn ai dont waste time",
            "learn ai dont waste time",
            1,
            "09:00",
        ),
        (
            "kal bata dena learn ai dont waste time",
            "learn ai dont waste time",
            1,
            "09:00",
        ),
        (
            "yaad dilao learn ai dont waste time",
            "learn ai dont waste time",
            0,
            "09:00",
        ),
        (
            "remind me tomorrow at 5 pm learn ai dont waste time",
            "learn ai dont waste time",
            1,
            "17:00",
        ),
    ],
)
def test_parse_broadened_reminders(
    tmp_path, text, title, day_offset, time
):
    bridge = BrainBridge(tmp_path)
    intent = bridge.parse_command(text)

    assert intent["target"] == "add_reminder"
    params = intent["parameters"]
    assert params["title"] == title
    expected_day = date.today() + timedelta(days=day_offset)
    assert params["due_date"] == expected_day.isoformat()
    assert params["time"] == time
    due = datetime.fromisoformat(params["due_iso"])
    assert due.date() == expected_day
    assert due.strftime("%H:%M") == time


def test_remind_me_to_keeps_scheduler_path(tmp_path):
    bridge = BrainBridge(tmp_path)
    intent = bridge.parse_command("remind me to call mom tomorrow")

    assert intent["target"] == "add_schedule"
    assert intent["parameters"]["action_type"] == "reminder"
    assert intent["parameters"]["payload"]["message"] == "call mom"


def test_app_add_reminder_uses_full_due_timestamp(
    tmp_path, monkeypatch
):
    calls: list[tuple[str, str | None]] = []

    def fake_add_reminder(title: str, due_date: str | None = None):
        calls.append((title, due_date))
        return {
            "ok": True,
            "title": title,
            "due_date": due_date,
            "spoken": f"Reminder add ho gaya: {title}",
        }

    monkeypatch.setattr(productivity, "add_reminder", fake_add_reminder)
    app = OmniVoiceApp(
        data_dir=tmp_path / "data",
        remote=object(),
        brain=BrainBridge(tmp_path / "data"),
        speaker=_FakeSpeaker(),
        use_kokoro=False,
        allow_python_speech=False,
    )

    result = app.handle_turn(
        "tell me next day that learn ai dont waste time"
    )

    assert result["ok"] is True
    assert len(calls) == 1
    title, due_date = calls[0]
    assert title == "learn ai dont waste time"
    assert due_date == (
        datetime.combine(date.today() + timedelta(days=1), datetime.min.time().replace(hour=9))
    ).isoformat(timespec="seconds")