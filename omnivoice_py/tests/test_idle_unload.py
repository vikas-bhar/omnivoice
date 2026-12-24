"""Tests for idle Whisper unloading and clean WePM shutdown."""

from __future__ import annotations

import io
import time

from omnivoice_py.app import OmniVoiceApp, run_stdio_json
from omnivoice_py.vision import wepm_vision


class _FakeRecorder:
    def __init__(self) -> None:
        self.model = None
        self.unloads = 0
        self.transcribe_calls = 0

    def transcribe_once(self) -> str:
        self.transcribe_calls += 1
        self.model = object()
        return "hello"

    def unload_model(self) -> None:
        self.model = None
        self.unloads += 1


def _make_app(tmp_path, recorder: _FakeRecorder) -> OmniVoiceApp:
    return OmniVoiceApp(
        data_dir=tmp_path,
        mic_recorder=recorder,
        remote=object(),
        brain=object(),
        speaker=object(),
    )


def test_idle_unload_releases_whisper_and_shutdown_calls_wepm(tmp_path, monkeypatch):
    recorder = _FakeRecorder()
    app = _make_app(tmp_path, recorder)

    assert app.capture_mic() == "hello"
    assert recorder.model is not None
    assert app._whisper_lease is not None

    app._last_mic_activity = time.monotonic() - 91
    assert app._maybe_unload_whisper(idle_seconds=90) is True
    assert recorder.model is None
    assert recorder.unloads >= 1
    assert app._whisper_lease is None

    calls: list[bool] = []
    monkeypatch.setattr(wepm_vision, "shutdown", lambda: calls.append(True))
    app.shutdown()

    assert calls == [True]
    assert app._whisper_lease is None


def test_stdio_shutdown_releases_whisper_and_wepm(tmp_path, monkeypatch):
    recorder = _FakeRecorder()
    app = _make_app(tmp_path, recorder)
    assert app.capture_mic() == "hello"
    assert recorder.model is not None

    calls: list[bool] = []
    monkeypatch.setattr(wepm_vision, "shutdown", lambda: calls.append(True))

    reader = io.StringIO("__SHUTDOWN__\n")
    writer = io.StringIO()
    assert run_stdio_json(app, reader=reader, writer=writer) == 0

    assert calls == [True]
    assert recorder.model is None
    assert app._whisper_lease is None