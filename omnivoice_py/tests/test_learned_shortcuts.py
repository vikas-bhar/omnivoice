"""Tests for learned shortcut cache hits and failure invalidation."""

from __future__ import annotations

import copy
import io
import json
from pathlib import Path

from omnivoice_py.app import OmniVoiceApp, run_stdio_json
from omnivoice_py.learned_shortcuts import normalize_command
from omnivoice_py.remote.base import UiSnapshot
from omnivoice_py.vision import wepm_vision


class FakeBrain:
    def __init__(self, intent: dict, sequence: list[dict] | None = None):
        self.intent = intent
        self.sequence = sequence
        self.parse_calls = 0

    def parse_command(self, text, buttons=None, area_name=""):
        self.parse_calls += 1
        if self.sequence:
            return copy.deepcopy(
                self.sequence[min(self.parse_calls - 1, len(self.sequence) - 1)]
            )
        return copy.deepcopy(self.intent)

    def apply_correction(self, original, intent, text):
        return copy.deepcopy(intent)


class FakeRemote:
    def __init__(self, ok: bool = True):
        self.ok = ok
        self.calls = []

    def get_ui_snapshot(self):
        return UiSnapshot("FakeApp", "Fake Window", [], [])

    def open_app(self, app_name):
        self.calls.append(("open_app", app_name))
        return self.ok, "opened" if self.ok else "failed"


class SilentSpeaker:
    def speak(self, text, block=False):
        return True


def _open_notes_intent() -> dict:
    return {
        "action_domain": "open_app",
        "target": "Notes",
        "parameters": {"app": "Notes"},
        "confidence": 0.9,
        "requires_confirmation": False,
        "steps": [],
        "summary": "Open Notes",
    }


def test_shortcut_cache_hit_replays_without_llm(tmp_path: Path):
    assert normalize_command("Can you please open notes karo!") == "open notes"
    assert normalize_command("open notes please karo") == "open notes"
    assert normalize_command("open notes, karo") == "open notes"
    assert normalize_command("open notes, karo, please") == "open notes"
    brain = FakeBrain(_open_notes_intent())
    remote = FakeRemote(ok=True)
    app = OmniVoiceApp(
        data_dir=tmp_path, brain=brain, remote=remote, speaker=SilentSpeaker()
    )

    first = app.handle_turn("open notes")
    assert first["ok"] and first["executed"]

    second = app.handle_turn("Open  Notes!")
    assert second["ok"] and second["executed"]

    third = app.handle_turn("please open notes")
    assert third["ok"] and third["executed"]

    # The second/third turns came from the cache, not the LLM/parser.
    assert brain.parse_calls == 1
    assert remote.calls == [
        ("open_app", "Notes"),
        ("open_app", "Notes"),
        ("open_app", "Notes"),
    ]

    cache = json.loads((tmp_path / "learned_shortcuts.json").read_text())
    assert "open notes" in cache["shortcuts"]
    entry = cache["shortcuts"]["open notes"]
    assert entry["intent"]["parameters"]["app"] == "Notes"
    assert entry["action_specs"]["action_domain"] == "open_app"


def test_shortcut_cache_replay_across_app_instances(tmp_path: Path):
    brain = FakeBrain(_open_notes_intent())
    remote = FakeRemote(ok=True)
    first = OmniVoiceApp(
        data_dir=tmp_path, brain=brain, remote=remote, speaker=SilentSpeaker()
    )
    assert first.handle_turn("open notes")["ok"]

    second_brain = FakeBrain(_open_notes_intent())
    second_remote = FakeRemote(ok=True)
    second = OmniVoiceApp(
        data_dir=tmp_path, brain=second_brain, remote=second_remote, speaker=SilentSpeaker()
    )
    replay = second.handle_turn("Open  NOTES karo")

    assert replay["ok"] and replay["executed"]
    assert second_brain.parse_calls == 0
    assert second_remote.calls == [("open_app", "Notes")]


def test_shortcut_cache_accepts_flat_action_specs(tmp_path: Path):
    intent = _open_notes_intent()
    (tmp_path / "learned_shortcuts.json").write_text(
        json.dumps(
            {
                "version": 1,
                "shortcuts": {"open notes": {"action_specs": intent}},
            }
        ),
        encoding="utf-8",
    )
    brain = FakeBrain(intent)
    remote = FakeRemote(ok=True)
    app = OmniVoiceApp(
        data_dir=tmp_path, brain=brain, remote=remote, speaker=SilentSpeaker()
    )

    replay = app.handle_turn("Open Notes!")

    assert replay["ok"] and replay["executed"]
    assert brain.parse_calls == 0
    assert remote.calls == [("open_app", "Notes")]


def test_shortcut_cache_accepts_action_specs_list(tmp_path: Path):
    intent = _open_notes_intent()
    (tmp_path / "learned_shortcuts.json").write_text(
        json.dumps(
            {
                "version": 1,
                "shortcuts": {"open notes": {"action_specs": [intent]}},
            }
        ),
        encoding="utf-8",
    )
    brain = FakeBrain(intent)
    remote = FakeRemote(ok=True)
    app = OmniVoiceApp(
        data_dir=tmp_path, brain=brain, remote=remote, speaker=SilentSpeaker()
    )

    replay = app.handle_turn("Open Notes!")

    assert replay["ok"] and replay["executed"]
    assert brain.parse_calls == 0
    assert remote.calls == [("open_app", "Notes")]


def test_shortcut_cache_invalidated_on_execution_failure(tmp_path: Path):
    brain = FakeBrain(_open_notes_intent())
    remote = FakeRemote(ok=True)
    app = OmniVoiceApp(
        data_dir=tmp_path, brain=brain, remote=remote, speaker=SilentSpeaker()
    )

    assert app.handle_turn("open notes")["ok"]

    remote.ok = False
    failed = app.handle_turn("open notes")
    assert not failed["ok"]

    cache = json.loads((tmp_path / "learned_shortcuts.json").read_text())
    assert "open notes" not in cache["shortcuts"]

    # The failed replay falls through and re-resolves with the parser.
    assert brain.parse_calls == 2


def test_shortcut_cache_invalidated_when_cached_action_fails(tmp_path: Path):
    brain = FakeBrain(_open_notes_intent())
    remote = FakeRemote(ok=True)
    app = OmniVoiceApp(
        data_dir=tmp_path, brain=brain, remote=remote, speaker=SilentSpeaker()
    )

    assert app.handle_turn("open notes")["ok"]
    assert "open notes" in json.loads(
        (tmp_path / "learned_shortcuts.json").read_text()
    )["shortcuts"]

    remote.ok = False
    failed = app.handle_turn("open notes")
    assert not failed["ok"]
    assert "open notes" not in json.loads(
        (tmp_path / "learned_shortcuts.json").read_text()
    )["shortcuts"]

    remote.ok = True
    retried = app.handle_turn("open notes")
    assert retried["ok"] and retried["executed"]
    assert brain.parse_calls == 3
    cache = json.loads((tmp_path / "learned_shortcuts.json").read_text())
    assert "open notes" in cache["shortcuts"]
    assert cache["shortcuts"]["open notes"]["success_count"] == 1


def test_cached_confirmation_asks_before_replay(tmp_path: Path):
    intent = _open_notes_intent()
    intent["requires_confirmation"] = True
    brain = FakeBrain(intent)
    remote = FakeRemote(ok=True)
    app = OmniVoiceApp(
        data_dir=tmp_path, brain=brain, remote=remote, speaker=SilentSpeaker()
    )

    pending = app.handle_turn("open notes")
    assert pending["pending"]

    confirmed = app.handle_turn("haan")
    assert confirmed["ok"] and confirmed["executed"]

    replay = app.handle_turn("Open Notes!")
    assert replay["ok"] and replay["pending"]

    again = app.handle_turn("haan")
    assert again["ok"] and again["executed"]
    # The replay path is cached: no additional LLM/parser call, but the
    # confirmation gate still applies before the side effect.
    assert brain.parse_calls == 1
    assert len(remote.calls) == 2


def test_new_command_clears_stale_abort(tmp_path: Path):
    brain = FakeBrain(_open_notes_intent())
    remote = FakeRemote(ok=True)
    app = OmniVoiceApp(
        data_dir=tmp_path, brain=brain, remote=remote, speaker=SilentSpeaker()
    )
    app.abort_automation()

    result = app.handle_turn("open notes")

    assert result["ok"] and result["executed"]
    assert not result.get("cancelled")
    assert remote.calls == [("open_app", "Notes")]


def test_execute_steps_aborts_between_steps(tmp_path: Path):
    intent = {
        "action_domain": "",
        "target": "",
        "parameters": {},
        "confidence": 0.95,
        "requires_confirmation": False,
        "steps": [
            {
                "action_domain": "open_app",
                "target": "Notes",
                "parameters": {"app": "Notes"},
            },
            {
                "action_domain": "open_app",
                "target": "Safari",
                "parameters": {"app": "Safari"},
            },
        ],
        "summary": "Open Notes then Safari",
    }
    brain = FakeBrain(intent)
    remote = FakeRemote(ok=True)
    app = OmniVoiceApp(
        data_dir=tmp_path, brain=brain, remote=remote, speaker=SilentSpeaker()
    )
    app.clear_abort()

    original = app._run_step
    calls: list[dict] = []

    def run_step(step):
        ok, message = original(step)
        calls.append(step)
        if len(calls) == 1:
            app.abort_automation()
        return ok, message

    app._run_step = run_step
    result = app.handle_turn("open both")

    assert result["cancelled"]
    assert not result["executed"]
    assert len(calls) == 1
    assert len(remote.calls) == 1
    assert len(result["data"]["steps"]) == 1
    app.clear_abort()


def test_stdio_abort_clears_pending(tmp_path: Path):
    intent = _open_notes_intent()
    intent["requires_confirmation"] = True
    ungated = dict(intent)
    ungated["requires_confirmation"] = False
    brain = FakeBrain(intent, sequence=[intent, ungated])
    remote = FakeRemote(ok=True)
    app = OmniVoiceApp(
        data_dir=tmp_path, brain=brain, remote=remote, speaker=SilentSpeaker()
    )
    app.clear_abort()

    reader = io.StringIO(
        "open notes\n__ABORT_AUTOMATION__\nopen notes\n"
    )
    writer = io.StringIO()
    assert run_stdio_json(app, reader, writer) == 0

    payloads = [json.loads(line) for line in writer.getvalue().splitlines() if line.strip()]
    assert len(payloads) == 2
    assert payloads[0]["pending"] is True
    assert payloads[1]["ok"] and payloads[1]["executed"]
    assert not payloads[1]["pending"]
    assert len(remote.calls) == 1


def test_region_image_analyzes_cropped_image(tmp_path: Path, monkeypatch):
    image = tmp_path / "region.png"
    image.write_bytes(b"fake-png")
    calls = []

    def fake_analyze(path, prompt):
        calls.append((path, prompt))
        return "Region text"

    monkeypatch.setattr(wepm_vision, "analyze_image", fake_analyze)
    app = OmniVoiceApp(
        data_dir=tmp_path,
        brain=FakeBrain(_open_notes_intent()),
        remote=FakeRemote(),
        speaker=SilentSpeaker(),
    )

    result = app._execute_region_image(str(image), "Read the region")
    assert result["ok"] and result["executed"]
    assert calls == [(str(image.resolve()), "Read the region")]
    assert result["data"]["image_path"] == str(image.resolve())
    assert result["data"]["message"] == "Region text"


def test_stdio_region_command_analyzes_crop(tmp_path: Path, monkeypatch):
    image = tmp_path / "region.png"
    image.write_bytes(b"fake-png")

    def fake_analyze(path, prompt):
        assert path == str(image.resolve())
        assert prompt == "Read the region"
        return "Region text"

    monkeypatch.setattr(wepm_vision, "analyze_image", fake_analyze)
    app = OmniVoiceApp(
        data_dir=tmp_path,
        brain=FakeBrain(_open_notes_intent()),
        remote=FakeRemote(),
        speaker=SilentSpeaker(),
    )

    reader = io.StringIO(f"__REGION__\t{image}\tRead the region\n")
    writer = io.StringIO()
    assert run_stdio_json(app, reader, writer) == 0

    payload = json.loads(writer.getvalue().strip())
    assert payload["ok"] is True
    assert payload["result"]["message"] == "Region text"
    assert payload["result"]["image_path"] == str(image.resolve())