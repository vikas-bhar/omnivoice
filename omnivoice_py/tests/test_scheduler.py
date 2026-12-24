"""Tests for the persistent schedule runner."""

from __future__ import annotations

import json
import subprocess
import types
from datetime import date, datetime, timedelta
from pathlib import Path

from omnivoice_py.app import OmniVoiceApp
from omnivoice_py.brain_bridge import BrainBridge
from omnivoice_py.tools import scheduler


def _past() -> str:
    return "2020-01-01T09:00:00"


def _completed(args, stdout: str = "", stderr: str = ""):
    return subprocess.CompletedProcess(
        args=args, returncode=0, stdout=stdout, stderr=stderr
    )


def test_add_list_cancel_persists(tmp_path: Path):
    added = scheduler.add_schedule(
        str(tmp_path), _past(), "reminder", {"message": "Call Ramesh"}
    )
    assert added["ok"] is True
    job_id = added["id"]
    assert added["status"] == "scheduled"

    jobs = scheduler.list_schedules(str(tmp_path))
    assert len(jobs) == 1
    assert jobs[0]["id"] == job_id
    assert jobs[0]["action_type"] == "reminder"
    assert jobs[0]["payload"] == {"message": "Call Ramesh"}
    assert (tmp_path / "schedules.json").exists()

    canceled = scheduler.cancel_schedule(str(tmp_path), job_id)
    assert canceled["ok"] is True
    assert canceled["status"] == "canceled"
    assert any(
        job["id"] == job_id and job["status"] == "canceled"
        for job in scheduler.list_schedules(str(tmp_path))
    )


def test_run_due_jobs_reminder_notifies_and_speaks(tmp_path: Path, monkeypatch):
    added = scheduler.add_schedule(
        str(tmp_path), _past(), "reminder", {"message": "Call Ramesh"}
    )
    notifications: list[str] = []
    spoken: list[str] = []
    monkeypatch.setattr(
        scheduler,
        "_notify",
        lambda message, title="OmniVoice": notifications.append(message),
    )
    monkeypatch.setattr(
        scheduler, "_speak", lambda message: spoken.append(message)
    )

    result = scheduler.run_due_jobs(str(tmp_path), now=datetime(2020, 1, 2))
    assert result["ok"] is True
    assert notifications == ["Call Ramesh"]
    assert spoken == ["Call Ramesh"]
    jobs = {job["id"]: job for job in scheduler.list_schedules(str(tmp_path))}
    assert jobs[added["id"]]["status"] == "done"


def test_run_due_jobs_callable_notify_only_reminders(tmp_path: Path):
    scheduler.add_schedule(
        str(tmp_path), _past(), "reminder", {"message": "Call Ramesh"}
    )
    notifications: list[str] = []
    result = scheduler.run_due_jobs(
        str(tmp_path),
        now=datetime(2020, 1, 2),
        notify=lambda message: notifications.append(message),
        speak=False,
    )
    assert result["ok"] is True
    assert notifications == ["Call Ramesh"]
    assert scheduler.list_schedules(str(tmp_path))[0]["status"] == "done"


def test_run_due_jobs_positional_callable_only_reminders(tmp_path: Path):
    scheduler.add_schedule(
        str(tmp_path), _past(), "reminder", {"message": "Call Ramesh"}
    )
    calls: list[str] = []
    result = scheduler.run_due_jobs(
        str(tmp_path),
        datetime(2020, 1, 2),
        lambda message: calls.append(message),
        speak=False,
    )
    assert result["ok"] is True
    assert calls == ["Call Ramesh"]
    assert scheduler.list_schedules(str(tmp_path))[0]["status"] == "done"


def test_run_due_jobs_keyword_notify_command_only_dispatches(tmp_path: Path):
    scheduler.add_schedule(
        str(tmp_path), _past(), "command", {"command": "hello world"}
    )
    calls: list[str] = []
    result = scheduler.run_due_jobs(
        str(tmp_path),
        now=datetime(2020, 1, 2),
        notify=lambda cmd: calls.append(cmd),
    )
    assert result["ok"] is True
    assert calls == ["hello world"]
    assert scheduler.list_schedules(str(tmp_path))[0]["status"] == "done"


def test_run_due_jobs_callable_notify_with_command_dispatches(tmp_path: Path):
    scheduler.add_schedule(
        str(tmp_path), _past(), "command", {"command": "hello world"}
    )
    calls: list[str] = []
    result = scheduler.run_due_jobs(
        str(tmp_path), datetime(2020, 1, 2), lambda cmd: calls.append(cmd)
    )
    assert result["ok"] is True
    assert calls == ["hello world"]
    assert scheduler.list_schedules(str(tmp_path))[0]["status"] == "done"


def test_run_due_jobs_reminder_uses_osascript_and_say(
    tmp_path: Path, monkeypatch
):
    scheduler.add_schedule(
        str(tmp_path), _past(), "reminder", {"message": "Call Ramesh"}
    )
    calls: list[list[str]] = []

    def fake_run(args, **kwargs):
        calls.append(args)
        return _completed(args)

    monkeypatch.setattr(scheduler.subprocess, "run", fake_run)

    result = scheduler.run_due_jobs(str(tmp_path), now=datetime(2020, 1, 2))
    assert result["ok"] is True
    assert any(
        args[:1] == ["osascript"] and "display notification" in args[-1]
        for args in calls
    )
    assert any(args[:1] == ["say"] for args in calls)
    assert scheduler.list_schedules(str(tmp_path))[0]["status"] == "done"


def test_run_due_jobs_command_dispatches(tmp_path: Path):
    added = scheduler.add_schedule(
        str(tmp_path),
        _past(),
        "command",
        {"command": "open Notes"},
    )
    seen: list[str] = []

    def executor(command: str):
        seen.append(command)
        return {"ok": True, "message": "opened"}

    result = scheduler.run_due_jobs(
        str(tmp_path), now=datetime(2020, 1, 2), executor=executor
    )
    assert result["ok"] is True
    assert seen == ["open Notes"]
    jobs = {job["id"]: job for job in scheduler.list_schedules(str(tmp_path))}
    assert jobs[added["id"]]["status"] == "done"


def test_run_due_jobs_prepare_upload_opens_and_reveals(tmp_path: Path, monkeypatch):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"video")
    added = scheduler.add_schedule(
        str(tmp_path),
        _past(),
        "prepare_upload",
        {
            "url": "https://studio.youtube.com/upload",
            "video_path": str(video),
        },
    )
    calls: list[tuple[str, str]] = []
    notifications: list[str] = []
    monkeypatch.setattr(
        scheduler,
        "_open_url",
        lambda url: calls.append(("open", url)) or True,
    )
    monkeypatch.setattr(
        scheduler,
        "_reveal_in_finder",
        lambda path: calls.append(("reveal", str(path))) or True,
    )
    monkeypatch.setattr(
        scheduler,
        "_notify",
        lambda message, title="OmniVoice": notifications.append(message),
    )

    result = scheduler.run_due_jobs(str(tmp_path), now=datetime(2020, 1, 2))
    assert result["ok"] is True
    assert ("open", "https://studio.youtube.com/upload") in calls
    assert ("reveal", str(video)) in calls
    assert notifications
    assert not any("click" in str(call).lower() for call in calls)
    jobs = {job["id"]: job for job in scheduler.list_schedules(str(tmp_path))}
    assert jobs[added["id"]]["status"] == "done"


def test_scheduler_json_is_readable(tmp_path: Path):
    scheduler.add_schedule(str(tmp_path), _past(), "reminder", {"message": "Hi"})
    data = json.loads((tmp_path / "schedules.json").read_text(encoding="utf-8"))
    assert isinstance(data, list)
    assert data[0]["id"]
    assert data[0]["run_at_iso"]
    assert data[0]["action_type"]
    assert data[0]["payload"]
    assert data[0]["status"]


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
        data_dir=str(tmp_path),
        remote=_Remote(),
        brain=BrainBridge(str(tmp_path)),
        speaker=_Speaker(),
    )


def test_app_confirms_upload_schedule_and_lists(tmp_path: Path):
    app = _app(tmp_path)
    pending = app.handle_turn("schedule upload /tmp/clip.mp4 tomorrow")
    assert pending["pending"] is True
    assert scheduler.list_schedules(str(tmp_path)) == []

    confirmed = app.handle_turn("haan")
    jobs = scheduler.list_schedules(str(tmp_path))
    assert confirmed["ok"] is True
    assert len(jobs) == 1
    assert jobs[0]["action_type"] == "prepare_upload"

    listed = app.handle_turn("list schedules")
    assert listed["ok"] is True
    assert "scheduled job" in listed["summary"].lower()
    assert jobs[0]["id"] in listed["summary"]


def test_app_cancel_requires_confirmation(tmp_path: Path):
    added = scheduler.add_schedule(
        str(tmp_path), _past(), "reminder", {"message": "Call Ramesh"}
    )
    app = _app(tmp_path)
    pending = app.handle_turn(f"cancel schedule {added['id']}")
    assert pending["pending"] is True
    assert scheduler.list_schedules(str(tmp_path))[0]["status"] == "scheduled"

    confirmed = app.handle_turn("haan")
    assert confirmed["ok"] is True
    assert scheduler.list_schedules(str(tmp_path))[0]["status"] == "canceled"


def test_parser_upload_forms(tmp_path: Path):
    tomorrow = (date.today() + timedelta(days=1)).isoformat()
    bridge = BrainBridge(str(tmp_path))
    cases = {
        "schedule upload /tmp/clip.mp4 tomorrow at 5 pm": f"{tomorrow}T17:00:00",
        "schedule upload /tmp/clip.mp4 on tomorrow at 5 pm": f"{tomorrow}T17:00:00",
        "schedule upload /tmp/clip.mp4 5 pm tomorrow": f"{tomorrow}T17:00:00",
        "schedule upload /tmp/clip.mp4 at 5 pm tomorrow": f"{tomorrow}T17:00:00",
        "schedule upload /tmp/clip.mp4 on 2026-12-18T17:00:00": "2026-12-18T17:00:00",
        "schedule upload /tmp/clip.mp4 2026-12-18T17:00:00": "2026-12-18T17:00:00",
        "remind upload /tmp/clip.mp4 tomorrow": f"{tomorrow}T09:00:00",
    }
    for text, expected in cases.items():
        intent = bridge._parse_python(text)
        assert intent["target"] == "add_schedule"
        assert intent["parameters"]["action_type"] == "prepare_upload"
        assert intent["parameters"]["run_at_iso"] == expected
        assert intent["parameters"]["payload"]["video_path"] == "/tmp/clip.mp4"
        assert intent["requires_confirmation"] is True


def test_parser_reminder_day_order(tmp_path: Path):
    tomorrow = (date.today() + timedelta(days=1)).isoformat()
    today = date.today().isoformat()
    bridge = BrainBridge(str(tmp_path))
    cases = {
        "schedule the reminder call mom tomorrow at 5 pm": (
            "call mom",
            f"{tomorrow}T17:00:00",
        ),
        "remind me to call mom tomorrow": ("call mom", f"{tomorrow}T09:00:00"),
        "remind me call mom at 5 pm": ("call mom", f"{today}T17:00:00"),
        "schedule reminder to call mom tomorrow at 5:30 pm": (
            "call mom",
            f"{tomorrow}T17:30:00",
        ),
    }
    for text, (message, run_at) in cases.items():
        intent = bridge._parse_python(text)
        assert intent["target"] == "add_schedule"
        assert intent["parameters"]["action_type"] == "reminder"
        assert intent["parameters"]["payload"]["message"] == message
        assert intent["parameters"]["run_at_iso"] == run_at
        assert intent["requires_confirmation"] is True


def test_app_scheduler_tick_runs_due_job(tmp_path: Path, monkeypatch):
    added = scheduler.add_schedule(
        str(tmp_path), _past(), "reminder", {"message": "Call Ramesh"}
    )
    notifications: list[str] = []
    spoken: list[str] = []
    monkeypatch.setattr(
        scheduler,
        "_notify",
        lambda message, title="OmniVoice": notifications.append(message),
    )
    monkeypatch.setattr(
        scheduler, "_speak", lambda message: spoken.append(message)
    )
    app = _app(tmp_path)
    result = app._scheduler_tick()
    assert result["ok"] is True
    assert notifications == ["Call Ramesh"]
    assert spoken == ["Call Ramesh"]
    assert scheduler.list_schedules(str(tmp_path))[0]["id"] == added["id"]
    assert scheduler.list_schedules(str(tmp_path))[0]["status"] == "done"