"""Tests for Kokoro TTS availability, barge-in, and app fallback."""

from __future__ import annotations

import io
import json
from pathlib import Path

from omnivoice_py.app import OmniVoiceApp, _stdio_payload, run_stdio_json
from omnivoice_py.brain_bridge import BrainBridge
from omnivoice_py.voice import kokoro_tts
from omnivoice_py.voice.kokoro_tts import KokoroTTS


def _ready_kokoro(tmp_path: Path) -> KokoroTTS:
    python = tmp_path / "python"
    python.write_text("#!/bin/sh\n")
    python.chmod(0o755)
    model = tmp_path / "kokoro-v1.0.int8.onnx"
    model.write_bytes(b"model")
    voices = tmp_path / "voices-v1.0.bin"
    voices.write_bytes(b"voices")
    return KokoroTTS(
        python_bin=str(python),
        model_path=str(model),
        voices_path=str(voices),
        voice="af_heart",
    )


def test_is_ready_requires_python_models_and_voices(tmp_path):
    t = KokoroTTS(
        python_bin=str(tmp_path / "python"),
        model_path=str(tmp_path / "model.onnx"),
        voices_path=str(tmp_path / "voices.bin"),
    )
    assert not t.is_ready()

    python = tmp_path / "python"
    python.write_text("#!/bin/sh\n")
    python.chmod(0o755)
    (tmp_path / "model.onnx").write_bytes(b"model")
    (tmp_path / "voices.bin").write_bytes(b"voices")
    assert t.is_ready()


def test_speak_returns_false_when_not_ready(tmp_path):
    t = KokoroTTS(
        python_bin=str(tmp_path / "missing-python"),
        model_path=str(tmp_path / "model.onnx"),
        voices_path=str(tmp_path / "voices.bin"),
    )
    assert not t.speak("hello")


def test_stop_terminates_playback_and_cleans_temp(tmp_path, monkeypatch):
    t = _ready_kokoro(tmp_path)
    proc = _FakeProc()
    monkeypatch.setattr(t, "_synthesize_wav", lambda text, path: Path(path).write_bytes(b"x" * 100) or True)
    monkeypatch.setattr(
        kokoro_tts.subprocess,
        "Popen",
        lambda args, **kwargs: proc,
    )
    monkeypatch.setattr(
        kokoro_tts.shutil,
        "which",
        lambda name: "/usr/bin/afplay" if name == "afplay" else None,
    )

    assert t.speak("hello") is True
    assert t._process is proc
    temp_path = Path(t._temp_path or "")

    t.stop()

    assert proc.terminated is True
    assert t._process is None
    assert t._temp_path is None
    assert not temp_path.exists()


def test_speak_returns_false_when_synthesis_fails(tmp_path, monkeypatch):
    t = _ready_kokoro(tmp_path)
    monkeypatch.setattr(t, "_synthesize_wav", lambda text, path: False)

    assert t.speak("hello") is False
    assert t._process is None


class _FakeProc:
    def __init__(self):
        self.returncode = None
        self.terminated = False

    def poll(self):
        return self.returncode

    def terminate(self):
        self.terminated = True
        self.returncode = -15

    def wait(self, timeout=None):
        self.returncode = 0
        return 0


class _FakeKokoro:
    def __init__(self, ready=True, result=True):
        self.ready = ready
        self.result = result
        self.spoken = []
        self.stops = 0

    def is_ready(self):
        return self.ready

    def speak(self, text, block=False):
        self.spoken.append(text)
        return self.result

    def stop(self):
        self.stops += 1


class _FakeSpeaker:
    def __init__(self):
        self.spoken = []

    def speak(self, text, block=False):
        self.spoken.append(text)
        return True


def test_app_prefers_kokoro_and_marks_response(tmp_path):
    kokoro = _FakeKokoro(result=True)
    speaker = _FakeSpeaker()
    app = OmniVoiceApp(
        data_dir=tmp_path / "data",
        speaker=speaker,
        use_kokoro=True,
        kokoro=kokoro,
        allow_python_speech=False,
    )

    assert app._speak("hello") is True
    assert kokoro.spoken == ["hello"]
    assert speaker.spoken == []
    assert app._last_speech_backend == "kokoro"

    result = app._result(summary="done", message="done")
    assert result["use_kokoro"] is True
    assert _stdio_payload(result)["use_kokoro"] is True


def test_app_falls_back_to_swift_without_python_speech(tmp_path):
    kokoro = _FakeKokoro(result=False)
    speaker = _FakeSpeaker()
    app = OmniVoiceApp(
        data_dir=tmp_path / "data",
        speaker=speaker,
        use_kokoro=True,
        kokoro=kokoro,
        allow_python_speech=False,
    )

    assert app._speak("hello") is False
    assert speaker.spoken == []
    assert app._last_speech_backend == "none"

    result = app._result(summary="done", message="done")
    assert result["use_kokoro"] is False
    assert _stdio_payload(result)["use_kokoro"] is False


def test_stop_tts_calls_kokoro_stop(tmp_path):
    kokoro = _FakeKokoro()
    app = OmniVoiceApp(
        data_dir=tmp_path / "data",
        speaker=_FakeSpeaker(),
        use_kokoro=True,
        kokoro=kokoro,
        allow_python_speech=False,
    )

    app.stop_tts()

    assert kokoro.stops == 1
    assert app._last_speech_backend == "none"


def test_abort_and_stdio_stop_call_kokoro_stop(tmp_path):
    kokoro = _FakeKokoro()
    app = OmniVoiceApp(
        data_dir=tmp_path / "data",
        speaker=_FakeSpeaker(),
        use_kokoro=True,
        kokoro=kokoro,
        allow_python_speech=False,
    )

    app.abort_automation()
    assert kokoro.stops == 1

    run_stdio_json(
        app,
        reader=io.StringIO("__STOP_TTS__\n"),
        writer=io.StringIO(),
    )
    assert kokoro.stops == 2


def test_capture_mic_calls_kokoro_stop(tmp_path):
    kokoro = _FakeKokoro()
    app = OmniVoiceApp(
        data_dir=tmp_path / "data",
        speaker=_FakeSpeaker(),
        use_kokoro=True,
        kokoro=kokoro,
        allow_python_speech=False,
    )
    app.mic_recorder = type("Recorder", (), {"transcribe_once": lambda self: ""})()

    app.capture_mic()

    assert kokoro.stops == 1


def test_kokoro_tts_module_helpers_use_default_instance(monkeypatch):
    fake = _FakeKokoro()
    monkeypatch.setattr(kokoro_tts, "kokoro", fake)

    assert kokoro_tts.speak("hello") is True
    kokoro_tts.stop()

    assert fake.spoken == ["hello"]
    assert fake.stops == 1


def test_default_kokoro_uses_flat_root_model_paths():
    t = KokoroTTS()
    assert t.model_path == Path.home() / ".cache/omnivoice/kokoro-v1.0.onnx"
    assert t.voices_path == Path.home() / ".cache/omnivoice/voices-v1.0.bin"


def test_app_fallback_logs_and_returns_warning(tmp_path, capsys):
    kokoro = _FakeKokoro(result=False)
    speaker = _FakeSpeaker()
    app = OmniVoiceApp(
        data_dir=tmp_path / "data",
        speaker=speaker,
        use_kokoro=True,
        kokoro=kokoro,
        allow_python_speech=False,
    )

    assert app._speak("hello") is False
    result = app._result(summary="done", message="done")
    warning = result.get("speech_warning") or ""
    assert "Kokoro TTS fallback" in warning
    assert "Kokoro TTS fallback" in result["display"]
    assert "Kokoro TTS fallback" in capsys.readouterr().err
    payload = _stdio_payload(result)
    assert payload["use_kokoro"] is False
    assert "Kokoro TTS fallback" in (payload.get("speech_warning") or "")


def test_run_stdio_json_reports_active_kokoro(tmp_path):
    kokoro = _FakeKokoro(result=True)
    app = OmniVoiceApp(
        data_dir=tmp_path / "data",
        remote=object(),
        brain=BrainBridge(tmp_path / "data"),
        speaker=_FakeSpeaker(),
        use_kokoro=True,
        kokoro=kokoro,
        allow_python_speech=False,
    )
    out = io.StringIO()

    rc = run_stdio_json(
        app,
        reader=io.StringIO("hello\n"),
        writer=out,
        allow_python_speech=False,
    )

    assert rc == 0
    payload = json.loads(out.getvalue().splitlines()[-1])
    assert payload["use_kokoro"] is True
    assert kokoro.spoken
    assert payload.get("speech_warning") is None


def test_run_stdio_json_reports_kokoro_fallback_warning(tmp_path, capsys):
    kokoro = _FakeKokoro(result=False)
    app = OmniVoiceApp(
        data_dir=tmp_path / "data",
        remote=object(),
        brain=BrainBridge(tmp_path / "data"),
        speaker=_FakeSpeaker(),
        use_kokoro=True,
        kokoro=kokoro,
        allow_python_speech=False,
    )
    out = io.StringIO()

    run_stdio_json(
        app,
        reader=io.StringIO("hello\n"),
        writer=out,
        allow_python_speech=False,
    )

    payload = json.loads(out.getvalue().splitlines()[-1])
    assert payload["use_kokoro"] is False
    assert "Kokoro TTS fallback" in (payload.get("speech_warning") or "")
    assert "Kokoro TTS fallback" in capsys.readouterr().err