"""Offline listening and speaking with graceful degradation.

Audio libraries are optional and imported lazily on first use (mic capture or
speech synthesis), so text-only startup never loads them. The useful
contract is:

* `OfflineSpeaker.speak` tries sherpa-onnx (if a model is configured), then
  macOS `say`, then pyttsx3, then prints `[TTS] <text>`.
* `OfflineListener.listen_once` uses the microphone (16 kHz mono, 4s cap or
  a VAD energy stop) only when `use_mic` is set and the ASR stack is
  importable (faster-whisper `tiny`/`base`); otherwise it falls back to
  `input(prompt)`.
* `OfflineListener.listen_mic_once` is the mic-only variant (no stdin
  fallback) used by the HUD's background voice loop.
* `check_asr_confidence` rejects noisy transcriptions before they reach the
  brain (threshold 0.65, per the product spec).
"""

from __future__ import annotations

import contextlib
import gc
import importlib
import os
import subprocess
import sys
import tempfile
import time
import wave
from typing import Optional

# Heavy audio/TTS libraries are imported lazily on first use (mic capture or
# speech synthesis) so text-only startup never loads them. The globals start
# as _UNSET; _lazy_import resolves each once and honours an explicitly set
# value (e.g. a test patch) without re-importing.
_UNSET = object()

sounddevice = _UNSET  # type: ignore[assignment]
faster_whisper = _UNSET  # type: ignore[assignment]
sherpa_onnx = _UNSET  # type: ignore[assignment]
pyttsx3 = _UNSET  # type: ignore[assignment]


def _lazy_import(name: str):
    """Import an optional audio/TTS module on first use; return it or None.

    Never imports for text-only paths: callers invoke this only when the mic
    or a TTS engine is actually used. An explicit non-sentinel value (already
    loaded, or patched by a test) is returned as-is rather than re-imported.
    """
    global sounddevice, faster_whisper, sherpa_onnx, pyttsx3
    current = {
        "sounddevice": sounddevice,
        "faster_whisper": faster_whisper,
        "sherpa_onnx": sherpa_onnx,
        "pyttsx3": pyttsx3,
    }[name]
    if current is not _UNSET:
        return current
    try:
        module = importlib.import_module(name)
    except ImportError:
        module = None
    if name == "sounddevice":
        sounddevice = module
    elif name == "faster_whisper":
        faster_whisper = module
    elif name == "sherpa_onnx":
        sherpa_onnx = module
    elif name == "pyttsx3":
        pyttsx3 = module
    return module


CONFIDENCE_THRESHOLD = 0.65
LOW_AUDIO_MESSAGE = "Awaaz saaf nahi aayi, shor kam karke dobara boliye."

SAMPLE_RATE = 16000
BLOCK_SECONDS = 0.05
MAX_RECORD_SECONDS = 4.0  # hard cap per utterance (was 8s)
SILENCE_STOP_SECONDS = 1.0  # stop after ~1s of silence following speech
SILENCE_STOP_BLOCKS = max(1, int(SILENCE_STOP_SECONDS / BLOCK_SECONDS))
ENERGY_THRESHOLD = 0.01
DEFAULT_ASR_MODEL = "tiny"  # lightest local faster-whisper model; override via OMNIVOICE_WHISPER_MODEL (e.g. "base")


def check_asr_confidence(text: str, confidence: float) -> tuple[bool, str]:
    """Return (ok, message).

    Anything below 0.65 is treated as noise and rejected with the standard
    Hinglish prompt; empty text is rejected too.
    """
    if not text or not text.strip():
        return (False, LOW_AUDIO_MESSAGE)
    try:
        score = float(confidence)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return (False, LOW_AUDIO_MESSAGE)
    if score < CONFIDENCE_THRESHOLD:
        return (False, LOW_AUDIO_MESSAGE)
    return (True, "")


class OfflineSpeaker:
    """Read text aloud, falling back through sherpa -> say -> pyttsx3 -> print."""

    def __init__(
        self,
        sherpa_model: Optional[str] = None,
        voice: Optional[str] = None,
    ):
        self.sherpa_model = sherpa_model
        self.voice = voice
        self._pyttsx3_engine = None

    def speak(self, text: str, block: bool = False) -> bool:
        if not text:
            return True
        # Resolve the optional TTS engines lazily (never at import/startup).
        _lazy_import("sherpa_onnx")
        _lazy_import("pyttsx3")
        if self.sherpa_model and sherpa_onnx is not None and self._speak_sherpa(text):
            return True
        if sys.platform == "darwin" and self._speak_macos(text, block):
            return True
        if pyttsx3 is not None and self._speak_pyttsx3(text, block):
            return True
        print(f"[TTS] {text}")
        return True

    def _speak_sherpa(self, text: str) -> bool:
        """Best-effort sherpa-onnx synthesis; returns False if unsupported."""
        _lazy_import("sherpa_onnx")
        _lazy_import("sounddevice")
        try:
            tts = sherpa_onnx.OfflineTts(self.sherpa_model)  # type: ignore[attr-defined]
            samples = tts.synthesize(text)
            if sounddevice is not None:
                import numpy as np  # local: only needed for the mic/tts path

                sounddevice.play(np.frombuffer(samples, dtype=np.float32))
                sounddevice.wait()
            return True
        except Exception:
            return False

    def _speak_macos(self, text: str, block: bool) -> bool:
        try:
            if block:
                result = subprocess.run(
                    ["say", text],
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                return result.returncode == 0
            subprocess.Popen(
                ["say", text],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return True
        except (OSError, subprocess.SubprocessError):
            return False

    def _speak_pyttsx3(self, text: str, block: bool) -> bool:
        _lazy_import("pyttsx3")
        try:
            if self._pyttsx3_engine is None:
                self._pyttsx3_engine = pyttsx3.init()
            self._pyttsx3_engine.say(text)
            if block:
                self._pyttsx3_engine.runAndWait()
            return True
        except Exception:
            self._pyttsx3_engine = None
            return False


class OfflineListener:
    """Read a turn: from the microphone when configured, else stdin."""

    def __init__(
        self,
        use_mic: bool = False,
        model_path: Optional[str] = None,
        device=None,
    ):
        self.use_mic = use_mic
        self.model_path = model_path
        self.device = device
        self._asr = None

    def listen_once(self, prompt_label: str = "You (Voice/Text) > ") -> str:
        if self.use_mic and self._mic_available():
            transcript = self._listen_mic(prompt_label)
            if transcript is not None:
                return transcript
        try:
            return input(prompt_label)
        except EOFError:
            return ""

    def listen_mic_once(self, prompt_label: str = "Listening...") -> str:
        """Capture and transcribe one microphone utterance.

        Returns the recognized text, or "" when the mic/ASR stack is
        unavailable or the capture produced nothing usable. Unlike
        :meth:`listen_once` this never falls back to ``input()``, so
        background/UI callers cannot block on the keyboard.
        """
        if not (self.use_mic and self._mic_available()):
            return ""
        transcript = self._listen_mic(prompt_label)
        return transcript or ""

    def _mic_available(self) -> bool:
        # Resolve the optional ASR/audio libs lazily (only when the mic is used);
        # text-only paths never reach this, so they stay unimported.
        _lazy_import("sounddevice")
        _lazy_import("faster_whisper")
        _lazy_import("sherpa_onnx")
        return sounddevice is not None and (
            faster_whisper is not None or sherpa_onnx is not None
        )

    def _listen_mic(self, prompt_label: str) -> Optional[str]:
        try:
            print(prompt_label, end="", flush=True)
            frames = self._record()
            if not frames:
                print()
                del frames
                gc.collect()
                return None
            result = self._transcribe(frames)
            # Release the recorded PCM buffer now that transcription is done.
            del frames
            gc.collect()
            if result is None:
                return None
            text, confidence = result
            ok, message = check_asr_confidence(text, confidence)
            if not ok:
                print(message)
                return None
            print()
            return text
        except Exception:
            # Mic problems are not fatal: fall back to the keyboard.
            gc.collect()
            return None

    def _record(self) -> Optional[bytes]:
        _lazy_import("sounddevice")
        if sounddevice is None:
            return None
        blocksize = int(SAMPLE_RATE * BLOCK_SECONDS)
        chunks: list[bytes] = []
        started = False
        silent_blocks = 0
        deadline = time.time() + MAX_RECORD_SECONDS
        stream = sounddevice.RawInputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="int16",
            blocksize=blocksize,
            device=self.device,
        )
        # Deliberately silent per-chunk: no stdout/debug prints inside this
        # loop, so an idle/looping mic can never flood stdout.
        with stream:
            while time.time() < deadline:
                data, _overflowed = stream.read(blocksize)
                frame = bytes(data)
                if not frame:
                    continue
                rms = self._rms(frame)
                if rms > ENERGY_THRESHOLD:
                    started = True
                    silent_blocks = 0
                elif started:
                    silent_blocks += 1
                    if silent_blocks >= SILENCE_STOP_BLOCKS:
                        break
                if started:
                    chunks.append(frame)
        if not started:
            del chunks
            gc.collect()
            return None
        frames = b"".join(chunks)
        # Release the per-chunk audio buffers as soon as they are joined so a
        # long capture cannot hold every chunk in memory at once.
        del chunks
        gc.collect()
        return frames

    @staticmethod
    def _rms(frame: bytes) -> float:
        """RMS amplitude of an int16 mono frame, normalized to 0..1."""
        samples = len(frame) // 2
        if not samples:
            return 0.0
        total = 0
        for index in range(0, len(frame) - 1, 2):
            value = int.from_bytes(frame[index:index + 2], "little", signed=True)
            total += value * value
        return (total / samples) ** 0.5 / 32768.0

    def _ensure_asr(self):
        """Return the cached ASR model, loading it ONCE per instance.

        The WhisperModel is stored on self._asr on first use and reused by every
        later listen_mic_once()/_transcribe() call - it is never rebuilt inside
        the recording loop (rebuilding would leak ~model memory per capture).

        faster-whisper is imported lazily here (only on the mic/transcribe
        path) and the model defaults to the light "tiny" checkpoint, overridable
        via OMNIVOICE_WHISPER_MODEL or the constructor's model_path.
        """
        if self._asr is not None:
            return self._asr
        _lazy_import("faster_whisper")
        if faster_whisper is None:
            return None
        try:
            model_name = (
                os.environ.get("OMNIVOICE_WHISPER_MODEL")
                or self.model_path
                or DEFAULT_ASR_MODEL
            )
            self._asr = faster_whisper.WhisperModel(model_name, compute_type="int8")
            return self._asr
        except Exception:
            self._asr = False
            return None

    def _transcribe(self, frames: bytes) -> Optional[tuple[str, float]]:
        model = self._ensure_asr()
        if model is None:
            return None
        try:
            with wav_tempfile(frames) as path:
                segments, _info = model.transcribe(path, language="hi")
                segments = list(segments)
                if not segments:
                    result: Optional[tuple[str, float]] = ("", 0.0)
                else:
                    text = " ".join(
                        segment.text.strip()
                        for segment in segments
                        if segment.text.strip()
                    ).strip()
                    logprob = (
                        sum(segment.avg_logprob for segment in segments) / len(segments)
                    )
                    # avg_logprob is negative; map it into a 0..1 confidence.
                    confidence = max(0.0, min(1.0, 1.0 + logprob))
                    result = (text, confidence)
                # Release the in-memory transcription segments immediately so a
                # long utterance cannot hold the full segment list afterwards.
                del segments
                gc.collect()
                return result
        except Exception:
            # The temp WAV is unlinked by wav_tempfile's finally; release any
            # partial buffers here.
            gc.collect()
            return None


@contextlib.contextmanager
def wav_tempfile(frames: bytes):
    """Write int16 mono PCM to a temp WAV and yield its path."""
    descriptor, path = tempfile.mkstemp(suffix=".wav")
    os.close(descriptor)
    try:
        with wave.open(path, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(SAMPLE_RATE)
            wav.writeframes(frames)
        yield path
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass