"""Tests for the macOS productivity tools (subprocess mocked)."""

from __future__ import annotations

import subprocess
import types
from pathlib import Path

from omnivoice_py.app import OmniVoiceApp
from omnivoice_py.brain_bridge import BrainBridge
from omnivoice_py.tools import productivity


def _completed(args, stdout: str = "", stderr: str = "") -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(args=args, returncode=0, stdout=stdout, stderr=stderr)


def _patch_home(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(productivity.Path, "home", classmethod(lambda cls: tmp_path))


def test_take_screenshot_full_and_window(monkeypatch, tmp_path):
    _patch_home(monkeypatch, tmp_path)
    calls: list[list[str]] = []

    def fake_run(args, **kwargs):
        calls.append(args)
        Path(args[-1]).write_bytes(b"png")
        return _completed(args)

    monkeypatch.setattr(productivity.subprocess, "run", fake_run)

    full = productivity.take_screenshot()
    assert full["ok"] is True
    assert full["mode"] == "full"
    assert full["path"].endswith(".png")
    assert calls[0][0] == "/usr/sbin/screencapture"
    assert "-x" in calls[0]
    assert calls[0][-1] == full["path"]

    window = productivity.take_screenshot(mode="window")
    assert window["ok"] is True
    assert window["mode"] == "window"
    assert "-w" in calls[1]


def test_find_local_images_returns_paths_and_opens(monkeypatch, tmp_path):
    first = tmp_path / "cat.png"
    second = tmp_path / "dog.png"
    first.write_bytes(b"png")
    second.write_bytes(b"png")
    calls: list[list[str]] = []

    def fake_run(args, **kwargs):
        calls.append(args)
        if args[0] == "mdfind":
            return _completed(args, f"{first}\n{second}\n")
        return _completed(args)

    monkeypatch.setattr(productivity.subprocess, "run", fake_run)

    result = productivity.find_local_images(
        "cat", limit=5, open_results=True, open_in="preview"
    )
    assert result["ok"] is True
    assert result["paths"] == [str(first), str(second)]
    assert result["opened"] is True
    assert calls[1][0] == "open"
    assert "Preview" in calls[1]


def test_reminders_add_and_list(monkeypatch):
    calls: list[list[str]] = []

    def fake_run(args, **kwargs):
        calls.append(args)
        script = args[-1]
        if "make new reminder" in script:
            return _completed(args)
        return _completed(args, "Buy milk\nCall dad\n")

    monkeypatch.setattr(productivity.subprocess, "run", fake_run)

    added = productivity.add_reminder("Buy milk")
    assert added["ok"] is True
    assert "Buy milk" in calls[0][-1]

    listed = productivity.list_reminders()
    assert listed["ok"] is True
    assert listed["reminders"] == ["Buy milk", "Call dad"]
    assert "Call dad" in listed["spoken"]


def test_calendar_schedule_and_list(monkeypatch):
    calls: list[list[str]] = []

    def fake_run(args, **kwargs):
        calls.append(args)
        script = args[-1]
        if "make new event" in script:
            return _completed(args)
        return _completed(args, "Standup\nDesign review\n")

    monkeypatch.setattr(productivity.subprocess, "run", fake_run)

    scheduled = productivity.schedule_meeting(
        "Project review", "2026-12-18T15:00:00", duration_min=45
    )
    assert scheduled["ok"] is True
    assert "Project review" in calls[0][-1]
    assert "2026" in calls[0][-1]

    listed = productivity.list_events("tomorrow")
    assert listed["ok"] is True
    assert listed["events"] == ["Standup", "Design review"]


class _Remote:
    def __init__(self) -> None:
        self.opened: list[str] = []

    def get_ui_snapshot(self):
        return types.SimpleNamespace(buttons=[])

    def open_url(self, url: str, browser: str = "Google Chrome"):
        self.opened.append(url)
        return True, "opened"


class _Speaker:
    def speak(self, text: str, block: bool = False) -> bool:
        return True


def _app(tmp_path: Path) -> OmniVoiceApp:
    return OmniVoiceApp(
        data_dir=tmp_path,
        remote=_Remote(),
        brain=BrainBridge(str(tmp_path)),
        speaker=_Speaker(),
    )


def test_parse_command_routes_productivity(tmp_path):
    bridge = BrainBridge(str(tmp_path))
    intent = bridge.parse_command("screenshot lo")
    assert intent["action_domain"] == "productivity"
    assert intent["target"] == "take_screenshot"


def test_app_executes_screenshot_intent(tmp_path, monkeypatch):
    monkeypatch.setattr(
        productivity,
        "take_screenshot",
        lambda mode="full": {
            "ok": True,
            "path": "/tmp/shot.png",
            "mode": mode,
            "spoken": "Screenshot saved",
        },
    )
    app = _app(tmp_path)
    result = app.handle_turn("window screenshot")
    assert result["ok"] is True
    assert result["executed"] is True
    assert result["data"]["mode"] == "window"


def test_app_executes_reminder_intent(tmp_path, monkeypatch):
    seen: list[str] = []

    def fake_add(title: str, due_date=None):
        seen.append(title)
        return {"ok": True, "title": title, "spoken": f"Added {title}"}

    monkeypatch.setattr(productivity, "add_reminder", fake_add)
    app = _app(tmp_path)
    result = app.handle_turn("add task buy milk")
    assert result["ok"] is True
    assert result["executed"] is True
    assert seen == ["buy milk"]


def test_app_confirms_before_creating_meeting(tmp_path, monkeypatch):
    seen: list[tuple[str, str, int]] = []

    def fake_schedule(title: str, start_iso: str, duration_min: int = 30):
        seen.append((title, start_iso, duration_min))
        return {
            "ok": True,
            "title": title,
            "start": start_iso,
            "end": start_iso,
            "spoken": f"Meeting {title}",
        }

    monkeypatch.setattr(productivity, "schedule_meeting", fake_schedule)
    app = _app(tmp_path)
    pending = app.handle_turn("schedule meeting project review tomorrow at 3 pm")
    assert pending["pending"] is True
    assert seen == []
    confirmed = app.handle_turn("haan")
    assert confirmed["ok"] is True
    assert confirmed["executed"] is True
    assert len(seen) == 1
    assert seen[0][0] == "project review"


def test_app_falls_back_to_chrome_image_search(tmp_path, monkeypatch):
    monkeypatch.setattr(
        productivity,
        "find_local_images",
        lambda query, limit=5, open_results=False, open_in="preview": {
            "ok": True,
            "paths": [],
            "images": [],
            "results": [],
            "opened": False,
            "spoken": "none",
        },
    )
    app = _app(tmp_path)
    result = app.handle_turn("find image cat")
    assert result["ok"] is True
    assert result["data"]["web"] is True
    assert app.remote.opened
    assert "cat" in app.remote.opened[0]