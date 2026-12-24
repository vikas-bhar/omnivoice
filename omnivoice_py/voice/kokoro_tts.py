"""Kokoro ONNX text-to-speech with non-blocking macOS playback.

Kokoro runs in a small Python 3.12 virtual environment because ``kokoro-onnx``
does not support the system Python 3.14.  Synthesis happens in that venv and
the resulting WAV is played with ``afplay`` so the agent stays responsive.
``stop()`` terminates the current ``afplay`` process for barge-in on Mic /
Option+Space / automation abort.

If the venv, model or voices are missing, or synthesis/playback fails,
``speak`` returns False so the caller can fall back to Swift's
AVSpeechSynthesizer instead of blocking the turn.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Any, Optional

DEFAULT_PYTHON = Path.home() / ".cache/omnivoice/kokoro-venv/bin/python"
DEFAULT_MODEL_DIR = Path.home() / ".cache/omnivoice"
DEFAULT_MODEL = "kokoro-v1.0.onnx"
DEFAULT_FULL_MODEL = "kokoro-v1.0.onnx"
DEFAULT_VOICES = "voices-v1.0.bin"
DEFAULT_VOICE = "af_heart"

_STOP_TIMEOUT_SECONDS = 1.0


class KokoroTTS:
    """Synthesize with Kokoro and play WAV files without blocking the caller."""

    def __init__(
        self,
        python_bin: Optional[str | Path] = None,
        model_path: Optional[str | Path] = None,
        voices_path: Optional[str | Path] = None,
        voice: Optional[str] = None,
    ) -> None:
        self.python_bin = Path(
            os.environ.get("OMNIVOICE_KOKORO_PYTHON")
            or python_bin
            or DEFAULT_PYTHON
        ).expanduser()
        model_dir = DEFAULT_MODEL_DIR
        if model_path is None:
            model_path = os.environ.get("OMNIVOICE_KOKORO_MODEL")
        if model_path is None:
            int8 = model_dir / "kokoro-v1.0.int8.onnx"
            full = model_dir / DEFAULT_FULL_MODEL
            # Support the original ~/.cache/omnivoice/kokoro layout as well as
            # the flat root layout with kokoro-v1.0.onnx / voices-v1.0.bin.
            if not (full.is_file() or int8.is_file()) and (
                (DEFAULT_MODEL_DIR / "kokoro" / DEFAULT_FULL_MODEL).is_file()
                or (DEFAULT_MODEL_DIR / "kokoro" / "kokoro-v1.0.int8.onnx").is_file()
            ):
                model_dir = DEFAULT_MODEL_DIR / "kokoro"
                int8 = model_dir / "kokoro-v1.0.int8.onnx"
                full = model_dir / DEFAULT_FULL_MODEL
            model_path = full if full.is_file() else int8
        self.model_path = Path(model_path).expanduser()
        if voices_path is None:
            voices_path = os.environ.get("OMNIVOICE_KOKORO_VOICES")
        self.voices_path = Path(voices_path or (model_dir / DEFAULT_VOICES)).expanduser()
        self.voice = voice or os.environ.get("OMNIVOICE_KOKORO_VOICE") or DEFAULT_VOICE
        self._process: Optional[subprocess.Popen] = None
        self._temp_path: Optional[str] = None
        self._lock = threading.RLock()

    def is_ready(self) -> bool:
        """Return True when the venv, ONNX model and voice table are usable."""
        return bool(self.health().get("ok"))

    def health(self) -> dict[str, Any]:
        """Return a detailed readiness report with an exact missing/broken reason."""
        checks: dict[str, bool] = {}
        details: dict[str, str] = {}
        try:
            checks["python"] = bool(self.python_bin.is_file() and os.access(self.python_bin, os.X_OK))
            details["python"] = str(self.python_bin)
        except OSError as exc:
            checks["python"] = False
            details["python"] = str(exc)
        for key, path in (("model", self.model_path), ("voices", self.voices_path)):
            try:
                exists = path.is_file()
                size = path.stat().st_size if exists else 0
                checks[key] = bool(exists and size > 0)
                details[key] = f"{path} ({size} bytes)" if exists else f"{path} (missing)"
            except OSError as exc:
                checks[key] = False
                details[key] = f"{path} ({exc})"
        ok = all(checks.values())
        if ok:
            reason = ""
        elif not checks.get("python"):
            reason = f"Kokoro python not executable: {details.get('python')}"
        elif not checks.get("model"):
            reason = f"Kokoro ONNX model missing/empty: {details.get('model')}"
        elif not checks.get("voices"):
            reason = f"Kokoro voices file missing/empty: {details.get('voices')}"
        else:
            reason = "Kokoro dependencies are present but not ready"
        return {"ok": ok, "reason": reason, "checks": checks, "details": details}

    def speak(self, text: str, block: bool = False) -> bool:
        """Synthesize ``text`` and start afplay without blocking.

        Returns False when Kokoro is not ready or synthesis/playback fails.
        Any previous playback is stopped first so rapid replies barge in.
        """
        text = (text or "").strip()
        if not text:
            return True
        if not self.is_ready():
            return False

        with self._lock:
            self._stop_locked()
            descriptor, path = tempfile.mkstemp(
                prefix="omnivoice-kokoro-", suffix=".wav"
            )
            os.close(descriptor)
            try:
                if not self._synthesize_wav(text, path):
                    self._unlink(path)
                    return False
                afplay = shutil.which("afplay")
                if not afplay:
                    self._unlink(path)
                    return False
                process = subprocess.Popen(
                    [afplay, path],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except Exception:
                self._unlink(path)
                return False

            self._process = process
            self._temp_path = path
            if block and process.poll() is None:
                try:
                    process.wait()
                except Exception:  # noqa: S110
                    pass
            return True

    def stop(self) -> None:
        """Stop current Kokoro playback immediately."""
        with self._lock:
            self._stop_locked()

    def _stop_locked(self) -> None:
        process, self._process = self._process, None
        if process is not None and process.poll() is None:
            try:
                process.terminate()
                process.wait(timeout=_STOP_TIMEOUT_SECONDS)
            except Exception:
                try:
                    process.kill()
                    process.wait(timeout=_STOP_TIMEOUT_SECONDS)
                except Exception:  # noqa: S110
                    pass
        self._unlink(self._temp_path)
        self._temp_path = None

    def _synthesize_wav(self, text: str, path: str) -> bool:
        code = (
            "import sys\n"
            "import soundfile as sf\n"
            "from kokoro_onnx import Kokoro\n"
            "model, voices, voice, text, out = sys.argv[1:6]\n"
            "kokoro = Kokoro(model, voices)\n"
            "audio, sample_rate = kokoro.create(\n"
            "    text, voice=voice, lang='en-us'\n"
            ")\n"
            "sf.write(out, audio, sample_rate)\n"
        )
        try:
            subprocess.run(
                [
                    str(self.python_bin),
                    "-c",
                    code,
                    str(self.model_path),
                    str(self.voices_path),
                    self.voice,
                    text,
                    path,
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=120,
            )
        except Exception:
            return False
        return Path(path).is_file() and Path(path).stat().st_size > 44

    @staticmethod
    def _unlink(path: Optional[str]) -> None:
        if not path:
            return
        try:
            os.unlink(path)
        except OSError:
            pass


#: Process-wide instance used by app.py and standalone helpers.
kokoro = KokoroTTS()


def speak(text: str, block: bool = False) -> bool:
    """Speak through the process-wide Kokoro instance."""
    return kokoro.speak(text, block=block)


def stop() -> None:
    """Stop process-wide Kokoro playback."""
    kokoro.stop()


def is_ready() -> bool:
    """Return whether the process-wide Kokoro backend is ready."""
    return kokoro.is_ready()


def health() -> dict[str, Any]:
    """Return the process-wide Kokoro readiness report (with exact reason)."""
    return kokoro.health()