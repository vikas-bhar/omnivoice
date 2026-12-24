"""Regression tests for quiet built-in microphone capture."""

import math
import struct
import types
from unittest import mock

import numpy as np
import pytest

from omnivoice_py.app import (
    _MIC_INITIAL_PROMPT,
    _MicRecorder,
    _normalise_microphone_audio,
)


def _sine_frames(amplitude: float, seconds: float, sample_rate: int = 16000, freq: float = 220.0) -> bytes:
    count = int(sample_rate * seconds)
    values = [
        int(32767 * amplitude * math.sin(2.0 * math.pi * freq * index / sample_rate))
        for index in range(count)
    ]
    return struct.pack(f"<{count}h", *values)


def _sparse_speech(seconds: float = 0.5, sample_rate: int = 16000) -> bytes:
    """Peak ~0.007 but RMS ~0.0009, like a quiet mic's low-energy speech."""
    count = int(sample_rate * seconds)
    values = [0] * count
    for index in range(0, count, 64):
        values[index] = 229  # 229 / 32768 ~= 0.007 peak
    return struct.pack(f"<{count}h", *values)


def test_mic_record_detects_quiet_speech_above_noise_floor():
    ambient = _sine_frames(0.0012, 0.2)
    speech = _sine_frames(0.007, 0.5)
    silence = b"\x00" * (16000 // 20) * 40  # 2s of 50ms blocks
    chunks = [ambient] + [speech] * 40 + [silence] * 40
    # sounddevice reads 800-sample blocks; split the synthetic chunks too.
    blocks = [
        chunk[offset : offset + 1600]
        for chunk in chunks
        for offset in range(0, len(chunk), 1600)
    ]

    class FakeStream:
        def __init__(self):
            self.index = 0

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self, _blocksize):
            if self.index >= len(blocks):
                raise AssertionError("recorder kept reading after the utterance")
            data = blocks[self.index]
            self.index += 1
            return data, False

    fake = types.ModuleType("sounddevice")
    fake.RawInputStream = lambda **kwargs: FakeStream()
    with mock.patch.dict("sys.modules", {"sounddevice": fake}):
        frames = _MicRecorder()._record()

    assert frames is not None
    assert len(frames) > len(speech)


def test_mic_record_detects_quiet_speech_with_high_peak_low_rms():
    # Ambient RMS ~0.0009 and speech RMS ~0.0009, but speech peaks at ~0.007.
    ambient = _sine_frames(0.00127, 0.2)
    speech = _sparse_speech(0.5)
    silence = b"\x00" * (16000 * 2 * 2)  # 2s of 50ms blocks
    chunks = [ambient, speech, silence]
    # sounddevice reads 800-sample blocks (1600 bytes); split synthetic data.
    block_bytes = 1600
    blocks = [
        chunk[offset : offset + block_bytes]
        for chunk in chunks
        for offset in range(0, len(chunk), block_bytes)
    ]

    class FakeStream:
        def __init__(self):
            self.index = 0

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self, _blocksize):
            if self.index >= len(blocks):
                raise AssertionError("recorder kept reading after the utterance")
            data = blocks[self.index]
            self.index += 1
            return data, False

    fake = types.ModuleType("sounddevice")
    fake.RawInputStream = lambda **kwargs: FakeStream()
    with mock.patch.dict("sys.modules", {"sounddevice": fake}):
        frames = _MicRecorder()._record()

    assert frames is not None
    assert len(frames) > len(speech)
    samples = np.frombuffer(frames, dtype="<i2")
    assert float(np.max(np.abs(samples))) / 32768.0 == pytest.approx(0.007, abs=0.001)

    captured = {}

    class Segment:
        text = "quiet speech"

    class Model:
        def transcribe(self, audio, **kwargs):
            captured["audio"] = audio
            return [Segment()], None

    recorder = _MicRecorder(model_loader=lambda: Model(), record_fn=lambda: frames)
    assert recorder.transcribe_once() == "quiet speech"
    audio = captured["audio"]
    assert isinstance(audio, np.ndarray)
    assert float(np.max(np.abs(audio))) == pytest.approx(0.8, abs=0.01)


def test_normalise_accepts_float_array_and_peaks_at_0_8():
    audio = np.linspace(-0.007, 0.007, 1600, dtype=np.float32)
    normalized = _normalise_microphone_audio(audio)
    assert normalized.dtype == np.float32
    assert float(np.max(np.abs(normalized))) == pytest.approx(0.8, abs=0.01)

    captured = {}

    class Segment:
        text = "float audio"

    class Model:
        def transcribe(self, incoming, **kwargs):
            captured["audio"] = incoming
            return [Segment()], None

    recorder = _MicRecorder(model_loader=lambda: Model(), record_fn=lambda: audio)
    assert recorder.transcribe_once() == "float audio"
    passed = captured["audio"]
    assert passed.dtype == np.float32
    assert float(np.max(np.abs(passed))) == pytest.approx(0.8, abs=0.01)


def test_mic_transcribe_peak_normalises_quiet_audio():
    frames = struct.pack("<h", 229) * 800  # int16 peak ~0.007
    captured = {}

    class Segment:
        text = "hello"

    class Model:
        def transcribe(self, audio, **kwargs):
            captured["audio"] = audio
            captured["kwargs"] = kwargs
            return [Segment()], None

    recorder = _MicRecorder(model_loader=lambda: Model(), record_fn=lambda: frames)
    assert recorder.transcribe_once() == "hello"

    audio = captured["audio"]
    assert isinstance(audio, np.ndarray)
    assert audio.dtype == np.float32
    assert float(np.max(np.abs(audio))) == pytest.approx(0.8, abs=0.01)
    assert captured["kwargs"]["language"] == "en"
    assert captured["kwargs"]["initial_prompt"] == _MIC_INITIAL_PROMPT
    assert captured["kwargs"]["vad_filter"] is True
    assert not any("\u0900" <= char <= "\u097f" for char in _MIC_INITIAL_PROMPT)