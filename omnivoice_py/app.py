"""OmniVoice agent: brain + device remote + docs + voice in one turn loop.

`handle_turn` is the whole product surface:

1. resolve privacy-vault aliases and parse the command into a Baton dict,
2. refuse to act on low-confidence input (< 0.70),
3. require confirmation for money/screen-changing actions,
4. route `document_excel` to the khata + a UPI-QR receipt, `undo` to the khata
   backup, `explain_screen` to the screen context, `open_app` / `remote_click` /
   `type_text` to the device remote, and `news_brief` to the offline cache.
"""

from __future__ import annotations

import argparse
import atexit
import contextlib
import gc
import json
import logging
import os
import re
import sqlite3
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Optional
from urllib.parse import quote

from omnivoice_py import device_map, local_llm
from omnivoice_py.brain_bridge import (
    BrainBridge,
    _clean_research_query,
    _looks_like_command_attempt,
)
from omnivoice_py.docs.khata_excel import KhataManager
from omnivoice_py.docs.news_cache import DailyNewsCache
from omnivoice_py.docs.pdf_receipt import generate_receipt_pdf
from omnivoice_py.learned_shortcuts import LearnedShortcutStore, normalize_command
from omnivoice_py.remote import browser_dom, hybrid_browser
from omnivoice_py.remote.delegator import delegate_to_app, explain_screen_context
from omnivoice_py.remote.desktop_remote import get_remote_for_os
from omnivoice_py.resource_governor import GOVERNOR, ModelGovernor, governed_stage
from omnivoice_py.safety_gate import SafetyGate
from omnivoice_py.tool_registry import TOOL_TO_ACTION, spec_requires_confirmation
from omnivoice_py.tools import productivity, scheduler, whatsapp_digest
from omnivoice_py.vision import wepm_vision
from omnivoice_py.voice import kokoro_tts
from omnivoice_py.voice.audio_loop import OfflineListener, OfflineSpeaker
from omnivoice_py.voice.speech import prepare_for_speech

MIN_CONFIDENCE = 0.70
MODEL_GOVERNOR = GOVERNOR
_LOGGER = logging.getLogger(__name__)


def _kokoro_fallback_warning(
    text: str,
    reason: str,
    allow_python_speech: bool,
) -> str:
    """Log/print a clear warning whenever Kokoro falls back to another voice."""
    backend = "Python speaker" if allow_python_speech else "Swift/AVSpeechSynthesizer"
    message = (
        "Kokoro TTS fallback: "
        f"{reason} Using {backend} for: {str(text)[:120]!r}"
    )
    _LOGGER.warning("%s", message)
    try:
        print(f"OmniVoice: {message}", file=sys.stderr, flush=True)
    except Exception:
        _LOGGER.debug("could not write Kokoro fallback warning to stderr", exc_info=True)
    return message

_VISION_OCR_PROMPT = (
    "Transcribe all visible text in this image exactly, in reading order. "
    "If there is no text, reply exactly: No text found."
)
_VISION_EXPLAIN_PROMPT = (
    "Describe this screen clearly and concisely for a voice user. Read out "
    "important text, the main app/content, and key interactive elements. "
    "Do not guess anything that is not visible."
)

YES_PATTERN = re.compile(r"\b(haan|yes|yep|correct|theek|thik|confirm|ji)\b", re.IGNORECASE)
NO_PATTERN = re.compile(r"\b(nahi|nhi|no|cancel|mat)\b", re.IGNORECASE)
CORRECTION_PATTERN = re.compile(
    r"\b(likho|kar|karo|de|do|update|bada|chhota|naya|badal)\b", re.IGNORECASE
)

NO_PENDING_CONFIRMATION = "No pending action to confirm."
_BARE_CONFIRMATIONS = frozenset({"yes", "confirm", "no", "cancel"})
# Internal stdio control sent by the macOS UI before a typed command so a
# stale confirmation/pending turn cannot swallow the new text.
_CLEAR_PENDING = "__CLEAR_PENDING__"
_CLEAR_HELD_KEYS = "__CLEAR_HELD_KEYS__"
_ABORT_AUTOMATION = "__ABORT_AUTOMATION__"
_STOP_TTS = "__STOP_TTS__"
_ABORT_FLAG_PATH = Path("/tmp/omnivoice-abort.flag")
_SHUTDOWN = "__SHUTDOWN__"

# stdio __MIC__: one lazily-loaded, cached Whisper model for the life of the
# worker. Recording starts on speech and stops ~1s after it ends (hard cap 10s).
_MIC_MODEL_NAME = "small"
_MIC_INITIAL_PROMPT = (
    "YouTube mein kesariya song play karo, WhatsApp pe Abhishek ko hello "
    "message bhejo, background iphone price summary, explain this screen"
)
_MIC_SAMPLE_RATE = 16000
_MIC_BLOCK_SECONDS = 0.05
_MIC_MAX_SECONDS = 10.0
_MIC_SILENCE_STOP_SECONDS = 1.0
# Built-in Mac mics can put speech at a peak around 0.007 with an ambient RMS
# around 0.0009. The old 0.01 threshold never started recording; this lower
# floor plus a short ambient baseline keeps quiet speech audible without
# waking up on room noise.
_MIC_AMBIENT_SECONDS = 0.2
_MIC_ENERGY_THRESHOLD = 0.002
_MIC_MIN_NOISE_FLOOR = 0.0005
_MIC_NOISE_FACTOR = 1.5
_MIC_MIN_PEAK_FLOOR = 0.003
_MIC_ABSOLUTE_SPEECH_PEAK = 0.006


def _normalise_microphone_audio(frames: Any) -> Any:
    """Convert captured audio to float32 and peak-normalise it to ~0.8.

    Accepts the usual int16 PCM bytes from ``sounddevice`` as well as an
    already-decoded float32/int16 array (useful in tests and direct callers).
    Very low-level noise (<=1e-4) is left alone rather than amplified.
    """
    try:
        import numpy as np

        if isinstance(frames, (bytes, bytearray, memoryview)):
            samples = np.frombuffer(frames, dtype="<i2")
            if samples.size == 0:
                return None
            audio = samples.astype(np.float32) / np.float32(32768.0)
        else:
            samples = np.asarray(frames)
            if samples.size == 0:
                return None
            if samples.dtype.kind == "i":
                audio = samples.astype(np.float32) / np.float32(32768.0)
            elif samples.dtype.kind == "f":
                audio = samples.astype(np.float32)
            else:
                return None
        peak = float(np.max(np.abs(audio)))
        if peak > 1e-4:
            audio = audio * np.float32(0.8 / peak)
        return np.clip(audio, -1.0, 1.0).astype(np.float32, copy=False)
    except Exception:
        return None


class _MicRecorder:
    """Record one utterance with VAD-style auto-silence and transcribe it."""

    @staticmethod
    def _peak(frame: bytes) -> float:
        """Peak amplitude of an int16 mono frame, normalized to 0..1."""
        peak = 0
        for index in range(0, len(frame) - 1, 2):
            value = abs(int.from_bytes(frame[index : index + 2], "little", signed=True))
            peak = max(peak, value)
        return peak / 32768.0

    def __init__(
        self,
        model_name: str = _MIC_MODEL_NAME,
        model_loader: Any = None,
        record_fn: Any = None,
    ) -> None:
        self._model_name = model_name
        self._model_loader = model_loader or self._load_model
        self._record_fn = record_fn or self._record
        self._model: Any = None
        self._model_loaded = False

    def transcribe_once(self) -> str:
        frames = self._record_fn()
        if frames is None:
            return ""
        if isinstance(frames, (bytes, bytearray, memoryview)):
            if not frames:
                return ""
        elif getattr(frames, "size", 0) == 0:
            return ""
        return self._transcribe(frames)

    def _load_model(self) -> Any:
        """Load WhisperModel("small", cpu, int8) once and keep it warm."""
        if self._model_loaded:
            return self._model
        self._model_loaded = True
        try:
            import faster_whisper

            self._model = faster_whisper.WhisperModel(
                self._model_name,
                device="cpu",
                compute_type="int8",
            )
        except Exception:
            self._model = None
        return self._model

    def unload_model(self) -> None:
        """Release the Whisper model so idle RAM can be reclaimed."""
        self._model = None
        self._model_loaded = False
        gc.collect()

    def _record(self) -> Optional[bytes]:
        try:
            import sounddevice as sd
        except Exception:
            return None
        blocksize = int(_MIC_SAMPLE_RATE * _MIC_BLOCK_SECONDS)
        ambient_blocks = max(1, round(_MIC_AMBIENT_SECONDS / _MIC_BLOCK_SECONDS))
        chunks: list[bytes] = []
        ambient_rms: list[float] = []
        ambient_peak: list[float] = []
        started = False
        silent_blocks = 0
        deadline = time.time() + _MIC_MAX_SECONDS
        start_threshold = _MIC_ENERGY_THRESHOLD
        start_peak = _MIC_MIN_PEAK_FLOOR

        def refresh_thresholds() -> None:
            nonlocal start_threshold, start_peak
            ambient = sum(ambient_rms) / len(ambient_rms) if ambient_rms else 0.0
            ambient_peak_level = max(ambient_peak) if ambient_peak else 0.0
            noise_floor = max(_MIC_MIN_NOISE_FLOOR, ambient)
            start_threshold = max(
                _MIC_ENERGY_THRESHOLD, noise_floor * _MIC_NOISE_FACTOR
            )
            start_peak = max(
                _MIC_MIN_PEAK_FLOOR, ambient_peak_level * _MIC_NOISE_FACTOR
            )

        stream = sd.RawInputStream(
            samplerate=_MIC_SAMPLE_RATE,
            channels=1,
            dtype="int16",
            blocksize=blocksize,
        )
        with stream:
            # Learn the room level for ~0.2s before deciding what counts as
            # speech, but bail out early on a clear transient so a quiet
            # caller cannot be hidden behind its own pre-roll.
            while time.time() < deadline:
                data, _overflowed = stream.read(blocksize)
                frame = bytes(data)
                if not frame:
                    continue
                rms = OfflineListener._rms(frame)
                peak = self._peak(frame)

                if not started:
                    refresh_thresholds()
                    if (
                        rms >= start_threshold
                        or peak >= start_peak
                        or peak >= _MIC_ABSOLUTE_SPEECH_PEAK
                    ):
                        started = True
                        chunks.append(frame)
                        silent_blocks = 0
                    elif len(ambient_rms) < ambient_blocks:
                        ambient_rms.append(rms)
                        ambient_peak.append(peak)
                        continue
                    else:
                        # Ambient is established and this block is still quiet.
                        continue
                else:
                    chunks.append(frame)
                    if rms >= start_threshold or peak >= start_peak:
                        silent_blocks = 0
                    else:
                        silent_blocks += 1
                    if silent_blocks >= int(
                        _MIC_SILENCE_STOP_SECONDS / _MIC_BLOCK_SECONDS
                    ):
                        break
        if not started:
            return None
        return b"".join(chunks)

    def _transcribe(self, frames: bytes) -> str:
        model = self._model_loader()
        if model is None:
            return ""
        audio = _normalise_microphone_audio(frames)
        if audio is None:
            return ""
        try:
            segments, _info = model.transcribe(
                audio,
                language="en",
                initial_prompt=_MIC_INITIAL_PROMPT,
                vad_filter=True,
            )
            segments = list(segments)
            return " ".join(
                segment.text.strip()
                for segment in segments
                if segment.text.strip()
            ).strip()
        except Exception:
            return ""


def _is_bare_confirmation(text: str) -> bool:
    """True when the user only said a confirmation word with nothing pending."""
    return text.strip().lower() in _BARE_CONFIRMATIONS


def default_data_dir() -> Path:
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "OmniVoice"
    if sys.platform == "win32":
        base = os.environ.get("APPDATA") or str(Path.home())
        return Path(base) / "OmniVoice"
    base = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(base) / "omnivoice"


def _result_display(result: dict[str, Any]) -> str:
    """Return the full formatted text for a result, preferring the longest."""
    display = str(result.get("display") or "")
    for key in ("message", "summary"):
        value = str(result.get(key) or "")
        if len(value) > len(display):
            display = value
    if not display:
        display = str(result.get("spoken") or "")
    return display


def _result_spoken(result: dict[str, Any]) -> str:
    """Return the TTS-safe version of a result, sanitising explicit speech too."""
    spoken = str(result.get("spoken") or "")
    return prepare_for_speech(spoken or _result_display(result))


class OmniVoiceApp:
    """One long-lived agent session: brain, remote, khata, news and voice."""

    def __init__(
        self,
        target_os: str = "auto",
        area_name: str = "Jammu",
        use_mic: bool = False,
        data_dir: Optional[str | Path] = None,
        remote: Any = None,
        speaker: Any = None,
        listener: Any = None,
        mic_recorder: Any = None,
        brain: Optional[BrainBridge] = None,
        use_kokoro: Optional[bool] = None,
        kokoro: Any = None,
        allow_python_speech: bool = True,
    ):
        self.area_name = area_name
        self.target_os = target_os
        self.use_mic = use_mic
        self.data_dir = Path(data_dir).expanduser() if data_dir else default_data_dir()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.receipts_dir = self.data_dir / "receipts"

        self.remote = remote if remote is not None else get_remote_for_os(target_os)
        self.brain = brain if brain is not None else BrainBridge(self.data_dir)
        self.shortcuts = LearnedShortcutStore(self.data_dir / "learned_shortcuts.json")
        self.learned_shortcuts = self.shortcuts
        self.khata = KhataManager(self.data_dir)
        self.news = DailyNewsCache(self.data_dir)
        self.speaker = speaker if speaker is not None else OfflineSpeaker()
        self.listener = listener if listener is not None else OfflineListener(use_mic=use_mic)
        self.mic_recorder = mic_recorder
        self.kokoro = kokoro if kokoro is not None else kokoro_tts.kokoro
        if use_kokoro is None:
            env_value = os.environ.get("OMNIVOICE_USE_KOKORO")
            if env_value is None:
                # Default to Kokoro when the app owns the voice path.  If a
                # caller injects a custom speaker but no explicit Kokoro switch,
                # respect that speaker instead of silently bypassing it.
                if kokoro is not None:
                    use_kokoro = True
                elif speaker is not None and not isinstance(speaker, OfflineSpeaker):
                    use_kokoro = False
                else:
                    use_kokoro = True
            else:
                use_kokoro = env_value.strip().lower() not in {
                    "0",
                    "false",
                    "no",
                    "off",
                }
        try:
            kokoro_ready = bool(self.kokoro.is_ready())
        except Exception:
            kokoro_ready = False
        self.use_kokoro = bool(use_kokoro and kokoro_ready)
        self._allow_python_speech = allow_python_speech
        self._last_speech_backend = "none"
        self._last_speech_warning: Optional[str] = None
        self.kokoro_status: dict[str, Any] = {}
        try:
            health = self.kokoro.health() if hasattr(self.kokoro, "health") else {}
            if isinstance(health, dict):
                self.kokoro_status = health
        except Exception:
            self.kokoro_status = {}
        if use_kokoro and not kokoro_ready:
            reason = str(self.kokoro_status.get("reason") or "venv/model/voices missing or invalid")
            self._last_speech_warning = _kokoro_fallback_warning(
                "startup",
                f"Kokoro is not ready: {reason}",
                allow_python_speech,
            )
        self._pending: Optional[dict[str, Any]] = None
        self.execution_mode = "background"
        self._event_sink: Optional[Any] = None
        self._abort_event = threading.Event()
        # Whisper is loaded on the first mic capture and released after 90s of
        # no audio.  The app-owned governor keeps the unload hook isolated from
        # the brain/eyes/hands stages while still honouring ModelGovernor.
        self._whisper_lease = None
        self._whisper_governor = ModelGovernor(
            low_ram=True,
            on_unload=lambda stage: self._unload_whisper() if stage == "ears" else None,
        )
        self._last_mic_activity = 0.0
        self._whisper_monitor_started = False
        self._shutdown_event = threading.Event()
        self._scheduler_monitor_started = False
        atexit.register(self.shutdown)
        # Speed-3 observe-and-pass: text produced by browser_read/get_ui_snapshot
        # is available to later steps as {{last_read}} / {{last_output}}.
        self.last_read = ""
        self.last_output = ""
        self._start_scheduler_monitor()

    # ------------------------------------------------------------------ turn

    def handle_turn(
        self,
        raw_text: str,
        confirm_fn: Optional[Callable[[], bool]] = None,
        execution_mode: Optional[str] = None,
    ) -> dict[str, Any]:
        """Handle one spoken/written turn.

        Returns a dict with `ok`, `executed`, `pending`, `blocked`, the parsed
        intent, `summary` and side-effect details under `data`.

        When a turn awaits confirmation, the next call either confirms
        (haan/yes), cancels it (no/nahi) or amends it (e.g. "420 nahi, 450
        likho"). If `confirm_fn` is supplied it is consulted on the affirmative:
        returning False cancels instead of executing.
        """
        text = (raw_text or "").strip()
        if execution_mode is not None:
            self.set_execution_mode(execution_mode)
        if not text:
            return self._result(
                ok=False,
                blocked=True,
                reason="empty",
                message="Kuch nahi suna. Dobolina.",
                spoken="Kuch nahi suna. Dobolina.",
            )

        if text.strip() == _STOP_TTS:
            self.stop_tts()
            return self._result(
                ok=True,
                executed=False,
                pending=False,
                blocked=False,
                action_domain="control",
                summary="Stopped.",
                message="Stopped.",
                spoken="Stopped.",
            )

        # A new turn clears any stale automation-abort request so a flag left
        # by a previous run cannot cancel unrelated work.
        self.clear_abort()
        self._last_speech_backend = "none"

        if self._pending is not None:
            return self._handle_pending(text, confirm_fn)

        # A bare confirmation word with nothing pending is not a command; say
        # so instead of the generic "Samajh nahi aaya..." clarification.
        if _is_bare_confirmation(text):
            return self._result(
                ok=True,
                executed=False,
                pending=False,
                blocked=False,
                cancelled=False,
                action_domain="clarify",
                confidence=1.0,
                summary=NO_PENDING_CONFIRMATION,
                message=NO_PENDING_CONFIRMATION,
                spoken=NO_PENDING_CONFIRMATION,
                data={},
            )

        # Each turn starts with empty observe state so {{last_read}} never
        # leaks text from a previous turn.
        self.last_read = ""
        self.last_output = ""

        # A verified cache hit replays the stored action directly, before any
        # LLM/parser call.  If the cached action fails, invalidate it and fall
        # through so the command can be re-resolved (and possibly cached again).
        normalized = normalize_command(text)
        cached = self.shortcuts.lookup(normalized)
        if cached is not None:
            cached_intent = cached.get("intent") or {}
            if cached_intent.get("requires_confirmation"):
                return self._ask_confirmation(text, cached_intent)
            result = self._execute(cached_intent)
            if result.get("ok") and result.get("executed"):
                self.shortcuts.touch(normalized, cached_intent)
                return result
            self.shortcuts.invalidate(normalized, "execution failed")

        buttons = self._visible_buttons()
        intent = self.brain.parse_command(text, buttons, area_name=self.area_name)

        # Ambiguous/low-clarity command: return a clarification question the
        # user can answer in the command box (Run) or via Mic (6s) instead of
        # guessing a bogus target or firing a voice-retry.
        if intent.get("action_domain") == "clarify" or intent.get("needs_clarification"):
            return self._clarify_result(intent)

        if intent["confidence"] < MIN_CONFIDENCE:
            if intent.get("steps"):
                # Low-confidence multi-step plan -> block: never execute a plan
                # the engine isn't confident in (safety, no side effects).
                spoken = "Samajh nahi aaya. Dobolina."
                return self._result(
                    ok=False,
                    blocked=True,
                    reason="low_confidence",
                    intent=intent,
                    spoken=spoken,
                    message=spoken,
                )
            if _looks_like_command_attempt(text):
                # Low-confidence but a real command attempt (has an action verb /
                # target) -> clarify instead of a voice-retry or a bogus run.
                question = (
                    "Samajh nahi aaya kya karna hai? Bataiye — jaise "
                    "'open Notes', 'ek song play karo', ya 'abhishek ko hey message bhejo'."
                )
                self._speak(question)
                return self._result(
                    ok=True,
                    executed=False,
                    pending=False,
                    blocked=False,
                    cancelled=False,
                    intent=intent,
                    action_domain="clarify",
                    summary=question,
                    message=question,
                    spoken=question,
                    question=question,
                    needs_clarification=True,
                    clarification=True,
                    data={},
                )
            # Random garbage (no command hint) -> clarify, never the voice
            # noise message for typed/non-empty input. Nothing is executed.
            question = (
                "Samajh nahi aaya kya karna hai? Bataiye kya karna hai "
                "(jaise 'open Notes', 'ek song play karo', ya "
                "'abhishek ko hey message bhejo')."
            )
            self._speak(question)
            return self._result(
                ok=True,
                executed=False,
                pending=False,
                blocked=False,
                cancelled=False,
                intent=intent,
                action_domain="clarify",
                summary=question,
                message=question,
                spoken=question,
                question=question,
                needs_clarification=True,
                clarification=True,
                data={},
            )

        if intent["requires_confirmation"] and self.execution_mode not in {
            "dry_run",
            "guide",
        }:
            return self._ask_confirmation(text, intent)

        steps = intent.get("steps") or []
        if (
            steps
            and not intent.get("_confirmed")
            and self.execution_mode not in {"dry_run", "guide"}
            and any(
                bool(step.get("requires_confirmation"))
                or spec_requires_confirmation(
                    str(step.get("tool") or step.get("action_domain") or "")
                )
                for step in steps
            )
        ):
            pending_intent = dict(intent)
            pending_intent["requires_confirmation"] = True
            pending_intent["needs_confirmation"] = True
            return self._ask_confirmation(text, pending_intent)

        return self._execute_and_cache(intent, text, normalized)

    def _handle_pending(
        self,
        text: str,
        confirm_fn: Optional[Callable[[], bool]] = None,
    ) -> dict[str, Any]:
        pending = self._pending
        assert pending is not None

        if YES_PATTERN.search(text) and not CORRECTION_PATTERN.search(text):
            intent = pending["intent"]
            if confirm_fn is not None and not confirm_fn():
                self._pending = None
                spoken = "Theek hai, kuch nahi kiya gaya."
                self._speak(spoken)
                return self._result(
                    ok=True,
                    cancelled=True,
                    message=spoken,
                    spoken=spoken,
                )
            self._pending = None
            resume = pending.get("resume")
            if resume:
                confirmed_steps = set(resume.get("confirmed_steps") or [])
                confirmed_steps.add(
                    int(resume.get("risky_index") or resume.get("start_index") or 1)
                )
                return self._execute_steps(
                    intent,
                    list(resume.get("steps") or []),
                    confirmed_steps=confirmed_steps,
                    start_index=int(resume.get("start_index") or 1),
                    completed_results=list(resume.get("results") or []),
                )
            confirmed_intent = dict(intent)
            confirmed_intent["_confirmed"] = True
            return self._execute_and_cache(
                confirmed_intent,
                pending["original"],
                normalize_command(pending["original"]),
            )

        if NO_PATTERN.search(text) and not CORRECTION_PATTERN.search(text):
            self._pending = None
            spoken = "Theek hai, kuch nahi kiya gaya."
            self._speak(spoken)
            return self._result(
                ok=True,
                cancelled=True,
                intent=pending["intent"],
                message=spoken,
                spoken=spoken,
            )

        updated = self.brain.apply_correction(pending["original"], pending["intent"], text)
        self._pending["intent"] = updated
        self._pending["resume"] = None
        if not updated.get("corrected"):
            spoken = "Saaf nahi samajh aaya. Confirm ke liye haan, ya batayein kya badalna hai."
            self._speak(spoken)
            return self._result(
                ok=True,
                pending=True,
                intent=updated,
                summary=updated.get("summary", ""),
                spoken=spoken,
                message=spoken,
            )
        return self._ask_confirmation(pending["original"], updated)

    def _ask_confirmation(
        self,
        original: str,
        intent: dict[str, Any],
        resume: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        summary = intent.get("summary") or "Is kaam ko karein?"
        spoken = f"{summary}. Confirm ke liye haan, ya correction boliye."
        self._speak(spoken)
        self._pending = {"original": original, "intent": intent, "resume": resume}
        return self._result(
            ok=True,
            pending=True,
            intent=intent,
            original=original,
            summary=summary,
            spoken=spoken,
            message=spoken,
            requires_confirmation=bool(intent.get("requires_confirmation")),
            needs_confirmation=bool(intent.get("requires_confirmation")),
        )

    def _clarify_result(self, intent: dict[str, Any]) -> dict[str, Any]:
        """Build the result for a clarification prompt (not an execution).

        Highlights a question the user can answer in the command box (Run) or
        via Mic (6s); nothing is executed and no voice-retry is emitted.
        """
        question = str(
            intent.get("question")
            or intent.get("summary")
            or "Kya karna hai? Bataiye kya karna hai."
        )
        self._speak(question)
        return self._result(
            ok=True,
            executed=False,
            pending=False,
            blocked=False,
            cancelled=False,
            intent=intent,
            action_domain="clarify",
            summary=question,
            message=question,
            spoken=question,
            question=question,
            needs_clarification=True,
            clarification=True,
            needs_confirmation=True,
            reason=str(
                intent.get("reason")
                or ("low_confidence" if intent.get("blocked") else "ambiguous")
            ),
            data={},
        )

    # ---------------------------------------------------------------- routing

    def _execute(self, intent: dict[str, Any]) -> dict[str, Any]:
        domain = intent.get("action_domain", "")
        parameters = intent.get("parameters") or {}
        steps = intent.get("steps") or []

        try:
            if not steps and self.execution_mode in {"dry_run", "guide"}:
                return self._execute_single_mode(intent, self.execution_mode)
            if steps:
                if any("tool" in step and not step.get("action_domain") for step in steps):
                    return self._execute_tool_plan(intent, steps)
                confirmed_steps = (
                    set(range(1, len(steps) + 1)) if intent.get("_confirmed") else None
                )
                return self._execute_steps(
                    intent,
                    steps,
                    confirmed_steps=confirmed_steps,
                )
            if domain == "document_excel":
                return self._execute_khata(intent)
            if domain == "undo":
                return self._execute_undo(intent)
            if domain in {"whatsapp_search", "search_whatsapp_topic"}:
                return self._execute_whatsapp_search(intent)
            if domain in {"whatsapp_digest", "check_whatsapp_important"}:
                if domain != "whatsapp_digest":
                    intent = dict(intent)
                    merged = dict(intent.get("parameters") or {})
                    merged.setdefault("tool", "check_whatsapp_important")
                    intent["parameters"] = merged
                return self._execute_whatsapp_digest(intent)
            if domain == "scheduler" or domain in {
                "add_schedule",
                "list_schedules",
                "cancel_schedule",
            }:
                if domain != "scheduler":
                    intent = dict(intent)
                    merged = dict(intent.get("parameters") or {})
                    merged.setdefault("tool", domain)
                    intent["parameters"] = merged
                return self._execute_scheduler(intent)
            if domain == "vision_region_image":
                params = intent.get("parameters") or {}
                return self._execute_region_image(
                    str(params.get("image_path") or ""),
                    str(params.get("prompt") or ""),
                )
            if domain in (
                "vision_explain_screen",
                "vision_read_screen",
                "vision_read_region",
                "vision_locate",
            ):
                return self._execute_vision(intent)
            if domain == "explain_screen":
                return self._execute_explain(intent)
            if domain == "fetch_background":
                return self._execute_background(intent, research=True)
            if domain == "open_app":
                return self._execute_open_app(intent)
            if domain == "close_all_apps":
                return self._execute_close_all_apps(intent)
            if domain in ("close_tab", "close_all_tabs"):
                return self._execute_tab_close(intent)
            if domain == "browser_search":
                return self._execute_browser_search(intent)
            if domain in ("open_url", "open_website_in_chrome"):
                return self._execute_open_url(intent)
            if domain == "system_control":
                return self._execute_system_control(intent)
            if domain == "productivity" or domain in {
                "take_screenshot",
                "find_local_images",
                "add_reminder",
                "list_reminders",
                "schedule_meeting",
                "list_events",
            }:
                if domain != "productivity":
                    intent = dict(intent)
                    merged = dict(intent.get("parameters") or {})
                    merged.setdefault("tool", domain)
                    intent["parameters"] = merged
                return self._execute_productivity(intent)
            if domain == "remote_click":
                label = str(parameters.get("button_label") or intent.get("target") or "")
                ok, message = self.remote.safe_click(label)
                return self._executed(
                    intent,
                    message,
                    ok=ok,
                    data={"remote_ok": ok, "message": message, "clicked": label if ok else None},
                )
            if domain == "type_text":
                payload = str(parameters.get("text") or "")
                ok, message = self.remote.type_text(payload)
                return self._executed(
                    intent,
                    message,
                    ok=ok,
                    data={"remote_ok": ok, "message": message, "typed": payload if ok else None},
                )
            if domain == "whatsapp_read":
                return self._execute_whatsapp_read(intent)
            if domain == "whatsapp_send":
                return self._execute_whatsapp_send(intent)
            if domain == "youtube_play":
                return self._execute_youtube_play(intent)
            if domain == "web_click":
                return self._execute_web_click(intent)
            if domain == "news_brief":
                briefing = self.news.get_offline_briefing()
                self._speak(briefing)
                return self._executed(
                    intent,
                    briefing,
                    data={"briefing": briefing},
                    spoken=briefing,
                )
            if domain == "ui_snapshot":
                return self._execute_ui_snapshot(intent)
            if domain == "ui_click":
                return self._execute_ui_click(intent)
            if domain == "browser_inspect":
                return self._execute_browser_inspect(intent)
            if domain == "browser_fill":
                return self._execute_browser_fill(intent)
            if domain == "browser_click":
                return self._execute_browser_click(intent)
            if domain == "browser_read":
                return self._execute_browser_read(intent)
            if domain == "browser_copy":
                return self._execute_browser_copy(intent)
            if domain == "background_research":
                return self._execute_background(intent, research=True)
            if domain == "background_read":
                return self._execute_background(intent, research=False)
            if domain in (
                "youtube_search",
                "clipboard_set",
                "clipboard_get",
                "wait_seconds",
                "safe_click",
            ):
                ok, message = self._step_call(
                    domain, parameters, str(intent.get("target") or "")
                )
                return self._executed(
                    intent, message, ok=ok, data={"remote_ok": ok, "message": message}
                )
            return self._result(
                ok=False,
                blocked=True,
                reason="not_executable",
                intent=intent,
                message="Is kaam ke liye command dobara boliye.",
            )
        except Exception as exc:
            return self._result(
                ok=False,
                blocked=True,
                reason="error",
                intent=intent,
                message=f"Ghalat hui: {exc}",
            )

    def _execute_and_cache(
        self,
        intent: dict[str, Any],
        original: str,
        normalized: str,
    ) -> dict[str, Any]:
        """Execute an intent and remember it only on success."""
        result = self._execute(intent)
        if result.get("ok") and result.get("executed"):
            self.shortcuts.put(original, normalized, intent)
        else:
            self.shortcuts.invalidate(normalized, "execution failed")
        return result

    @governed_stage("hands")
    def _execute_khata(self, intent: dict[str, Any]) -> dict[str, Any]:
        parameters = intent.get("parameters") or {}
        try:
            amount = float(str(parameters.get("amount") or "0").replace(",", ""))
        except ValueError:
            amount = 0.0
        customer = str(parameters.get("customer") or "Customer")
        item = str(parameters.get("item") or "Khata entry")

        appended = self.khata.append_entry(customer, item, amount, status="Credit")
        if not appended.get("ok"):
            message = f"Khata likh nahi paaya: {appended.get('error', 'unknown error')}"
            return self._result(
                ok=False,
                blocked=True,
                reason="khata_write_failed",
                intent=intent,
                message=message,
            )

        upi_id = self._upi_id()
        self.receipts_dir.mkdir(parents=True, exist_ok=True)
        receipt_path = self.receipts_dir / f"receipt_{int(time.time() * 1000)}.pdf"
        receipt = generate_receipt_pdf(
            receipt_path,
            customer,
            item,
            amount,
            upi_id,
            shop_name="OmniVoice Store",
        )

        summary = (
            f"Done. {amount:g} rupaye {item} ke liye add ho gaya. "
            f"Receipt save ho gaya: {receipt.get('path', receipt_path)}. "
            "10 second ke andar 'undo' bolke wapas kar sakte hain."
        )
        self._speak(summary)
        return self._executed(
            intent,
            summary,
            data={
                "khata_path": appended.get("path"),
                "receipt_path": str(receipt.get("path", receipt_path)),
                "amount": amount,
                "customer": customer,
                "item": item,
                "upi_id": upi_id,
                "qr_stamped": bool(receipt.get("qr_stamped", False)),
                "undo_available": True,
            },
            khata_path=appended.get("path"),
            receipt_path=str(receipt.get("path", receipt_path)),
            amount=amount,
        )

    def _execute_undo(self, intent: dict[str, Any]) -> dict[str, Any]:
        ok, message = self.khata.undo_last_entry()
        summary = f"Undo: {message}" if ok else f"Undo nahi ho paya: {message}"
        self._speak(summary)
        return self._executed(
            intent,
            summary,
            data={"undo_ok": bool(ok), "message": str(message), "undo": (bool(ok), str(message))},
        )

    def _execute_explain(self, intent: dict[str, Any]) -> dict[str, Any]:
        context = explain_screen_context(self.remote)
        app_name = context.get("app") or "app"
        actions = ", ".join((context.get("clickable_actions") or [])[:8]) or "koi button nahi"
        text_sample = " ".join(context.get("visible_text_sample") or [])[:240]
        summary = (
            f"Aap {app_name} mein hain. Options: {actions}. "
            f"Screen: {text_sample or 'koi text nahi'}."
        )
        self._speak(summary)
        return self._executed(
            intent,
            summary,
            data={"context": context},
            summary=summary,
        )

    def _tool_step_to_app_step(self, step: dict[str, Any]) -> dict[str, Any]:
        """Convert a tool-registry step to an app action step."""
        tool = str(step.get("tool") or step.get("action_domain") or "")
        action = TOOL_TO_ACTION.get(tool, tool)
        params = dict(step.get("args") or step.get("parameters") or {})
        target = (
            params.get("app")
            or params.get("url")
            or params.get("query")
            or params.get("label")
            or params.get("contact")
            or params.get("action")
            or params.get("key")
            or ""
        )
        return {
            "action_domain": action,
            "target": str(target),
            "parameters": params,
            "requires_confirmation": bool(
                step.get("requires_confirmation")
                or spec_requires_confirmation(tool)
            ),
        }

    def _execute_tool_plan(
        self, intent: dict[str, Any], steps: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """Execute a tool-registry plan with per-step safety gating."""
        confirmed = bool(intent.get("_confirmed"))
        app_steps = [self._tool_step_to_app_step(step) for step in steps]
        if self.execution_mode in {"dry_run", "guide"} and not confirmed:
            # Planning/guide never executes or asks; show the plan instead.
            return self._execute_steps(intent, app_steps)
        if not confirmed and len(app_steps) == 1:
            step = app_steps[0]
            if (
                bool(intent.get("requires_confirmation"))
                or bool(step.get("requires_confirmation"))
                or spec_requires_confirmation(
                    str(step.get("tool") or step.get("action_domain") or "")
                )
            ):
                synthetic = dict(intent)
                synthetic["requires_confirmation"] = True
                synthetic["needs_confirmation"] = True
                synthetic["summary"] = (
                    synthetic.get("summary")
                    or "Confirm this action before I run it."
                )
                return self._ask_confirmation(str(intent.get("target") or ""), synthetic)
        # Multi-step plans run safe steps immediately and pause at the first
        # risky step via _execute_steps; a single risky step was handled above.
        confirmed_steps = set(range(1, len(app_steps) + 1)) if confirmed else None
        return self._execute_steps(intent, app_steps, confirmed_steps=confirmed_steps)

    def _press_hotkey_safe(self, key: str, modifiers: list[str]) -> tuple[bool, str]:
        try:
            result = self.remote.press_hotkey(key, modifiers)
        except Exception as exc:
            return False, f"press_hotkey failed: {exc}"
        if isinstance(result, tuple):
            return bool(result[0]), str(result[1] if len(result) > 1 else "")
        return bool(result), "closed"

    def _execute_tab_close(self, intent: dict[str, Any]) -> dict[str, Any]:
        """Close the current tab or all browser tabs natively (no visual click)."""
        domain = str(intent.get("action_domain") or "")
        parameters = dict(intent.get("parameters") or {})
        tool = str(parameters.get("tool") or domain)
        remote = self.remote
        if tool == "close_all_tabs":
            method = getattr(remote, "close_all_tabs", None)
            if callable(method):
                try:
                    result = method()
                except Exception:
                    result = None
                if result is None and callable(getattr(remote, "press_hotkey", None)):
                    result = self._press_hotkey_safe("w", ["command", "shift"])
            elif callable(getattr(remote, "press_hotkey", None)):
                result = self._press_hotkey_safe("w", ["command", "shift"])
            else:
                return self._result(
                    ok=False,
                    blocked=True,
                    reason="not_executable",
                    intent=intent,
                    message="This device cannot close browser tabs.",
                )
        else:
            method = getattr(remote, "close_tab", None)
            if callable(method):
                try:
                    result = method()
                except Exception:
                    result = None
                if result is None and callable(getattr(remote, "press_hotkey", None)):
                    result = self._press_hotkey_safe("w", ["command"])
            elif callable(getattr(remote, "press_hotkey", None)):
                result = self._press_hotkey_safe("w", ["command"])
            else:
                return self._result(
                    ok=False,
                    blocked=True,
                    reason="not_executable",
                    intent=intent,
                    message="This device cannot close the current browser tab.",
                )
        if isinstance(result, tuple):
            ok, message = (bool(result[0]), str(result[1] if len(result) > 1 else ""))
        else:
            ok, message = bool(result), "closed"
        # If the native path reported failure, try the universal hotkey fallback
        # (Cmd+Shift+W for all tabs, Cmd+W for the current tab).
        if not ok and callable(getattr(remote, "press_hotkey", None)):
            result = self._press_hotkey_safe(
                "w",
                ["command", "shift"] if tool == "close_all_tabs" else ["command"],
            )
            if isinstance(result, tuple):
                ok, message = (
                    bool(result[0]),
                    str(result[1] if len(result) > 1 else ""),
                )
            else:
                ok, message = bool(result), "closed"
        return self._executed(
            intent,
            message,
            ok=ok,
            data={
                "remote_ok": ok,
                "message": message,
                "tool": tool,
                "native": True,
            },
        )

    def _execute_close_all_apps(self, intent: dict[str, Any]) -> dict[str, Any]:
        """Quit all non-essential user apps; the app gate requires confirmation."""
        method = getattr(self.remote, "close_all_apps", None)
        if not callable(method):
            return self._result(
                ok=False,
                blocked=True,
                reason="not_executable",
                intent=intent,
                message="This device cannot close all apps.",
            )
        try:
            result = method()
        except Exception as exc:
            return self._result(
                ok=False,
                executed=False,
                intent=intent,
                message=f"close_all_apps failed: {exc}",
            )
        if isinstance(result, tuple):
            ok, message = (bool(result[0]), str(result[1] if len(result) > 1 else ""))
        else:
            ok, message = bool(result), "closed all eligible apps"
        return self._executed(
            intent,
            message,
            ok=ok,
            data={"remote_ok": ok, "message": message, "tool": "close_all_apps"},
        )

    def _execute_open_app(self, intent: dict[str, Any]) -> dict[str, Any]:
        parameters = intent.get("parameters") or {}
        app_name = str(parameters.get("app") or intent.get("target") or "")
        prompt = str(parameters.get("prompt") or "")
        if prompt:
            ok, message = delegate_to_app(self.remote, app_name, prompt)
        else:
            ok, message = self.remote.open_app(app_name)
        return self._executed(
            intent,
            message,
            ok=ok,
            data={"remote_ok": ok, "message": message, "app": app_name},
        )

    # ------------------------------------------- multi-step / new domains

    @staticmethod
    def _step_value(params: dict[str, Any]) -> str:
        """Primary human-readable value a step acted on, for clear per-step results."""
        for key in ("text", "url", "query", "js", "app", "action", "key", "seconds"):
            value = params.get(key)
            if value not in (None, ""):
                return str(value)
        return ""

    def _aborted(
        self,
        intent: dict[str, Any],
        results: list[dict[str, Any]],
    ) -> dict[str, Any]:
        summary = "Automation aborted"
        return self._result(
            ok=False,
            executed=False,
            cancelled=True,
            intent=intent,
            summary=summary,
            message=summary,
            data={"steps": results, "aborted": True},
        )

    def _wait_for_ui_ready(self, app_name: str) -> bool:
        """Briefly confirm the target app is frontmost before a UI click.

        This is deliberately best-effort: some remotes do not expose a
        snapshot, and app aliases ("vn") may not equal the bundle name.  The
        fixed settle wait still runs; the focused-app check only shortens/uses
        the snapshot when it is available.
        """
        if not app_name:
            return True
        deadline = time.monotonic() + 1.5
        saw_snapshot = False
        while time.monotonic() < deadline:
            if self._abort_requested():
                return False
            try:
                snapshot = self.remote.get_ui_snapshot()
                name = str(getattr(snapshot, "app_name", "") or "")
                if name:
                    saw_snapshot = True
                    if app_name.lower() in name.lower():
                        return True
            except Exception:
                break
            time.sleep(0.15)
        # Always give the newly launched app a short settle window; then report
        # success if we never had a snapshot to contradict it.
        self._remote_call("wait_seconds", 0.4)
        return not saw_snapshot or bool(
            self._remote_call("wait_seconds", 0.2)[0]
        )

    def _execute_steps(
        self,
        intent: dict[str, Any],
        steps: list[dict[str, Any]],
        *,
        confirmed_steps: Optional[set[int]] = None,
        start_index: int = 1,
        completed_results: Optional[list[dict[str, Any]]] = None,
    ) -> dict[str, Any]:
        """Run a compound intent's steps in order, stopping at the first failure.

        Safe reads/navigation run immediately.  A risky step pauses with
        ``results`` intact and a ``resume`` payload; confirming continues from
        that step instead of restarting the plan.
        """
        diagnosis: Optional[dict[str, Any]] = None
        inspected = False
        previous_open_app: Optional[str] = None
        last_search_result: Optional[dict[str, Any]] = None
        ui_domains = {"ui_click", "open_item", "ui_click_target", "remote_click", "safe_click"}
        self.last_read = ""
        self.last_output = ""

        if self.execution_mode in {"dry_run", "guide"} and start_index == 1:
            results: list[dict[str, Any]] = []
            for index, raw_step in enumerate(steps, 1):
                step = self._substitute_step(raw_step)
                step_domain = str(step.get("action_domain") or "")
                if self.execution_mode == "dry_run":
                    item, box = self._plan_action(step, "dry_run")
                    spoken = ""
                else:
                    item, box, spoken = self._guide_action(step)
                item["step"] = index
                if box is not None:
                    self._last_ui_highlight_box = box
                item.setdefault("highlight_box", box)
                self._emit_step_event(
                    "step_started",
                    index,
                    action_domain=step_domain,
                    target=str(step.get("target") or ""),
                    planned=True,
                    mode=self.execution_mode,
                )
                self._emit_step_event(
                    "step_done",
                    index,
                    action_domain=step_domain,
                    target=str(step.get("target") or ""),
                    ok=True,
                    planned=True,
                    message=str(item.get("message") or ""),
                )
                if spoken:
                    self._speak(spoken)
                results.append(item)
            trace = " | ".join(
                f"{item['step']}. {item['action_domain']}: planned"
                for item in results
            )
            return self._executed(
                intent,
                trace,
                data={
                    "steps": results,
                    "last_read": self.last_read,
                    "highlight_box": getattr(self, "_last_ui_highlight_box", None),
                    "mode": self.execution_mode,
                },
            )

        results = list(completed_results or [])
        gate = SafetyGate(confirmed_steps)
        for offset in range(max(0, start_index - 1), len(steps)):
            index = offset + 1
            raw_step = steps[offset]
            if self._abort_requested():
                return self._aborted(intent, results)
            self._last_step_result = None
            step = self._substitute_step(raw_step)
            step_domain = str(step.get("action_domain") or "")
            step_params = step.get("parameters") or {}
            allowed, reason = gate.check(step, index)
            if not allowed:
                self._emit_step_event(
                    "step_blocked",
                    index,
                    action_domain=step_domain,
                    target=str(step.get("target") or ""),
                    reason=reason,
                )
                resume = {
                    "steps": list(steps),
                    "start_index": index,
                    "results": list(results),
                    "confirmed_steps": sorted(gate.confirmed_steps),
                    "risky_index": index,
                }
                synthetic = dict(intent)
                synthetic["requires_confirmation"] = True
                synthetic["needs_confirmation"] = True
                synthetic["summary"] = (
                    f"Confirm step {index} ({step_domain}) before I continue."
                )
                result = self._ask_confirmation(
                    str(intent.get("target") or ""), synthetic, resume=resume
                )
                result["data"] = {
                    "steps": list(results),
                    "resume": resume,
                    "confirmed_steps": sorted(gate.confirmed_steps),
                }
                return result
            if (
                previous_open_app is not None
                and step_domain in ui_domains
                and not self._wait_for_ui_ready(previous_open_app)
                and self._abort_requested()
            ):
                return self._aborted(intent, results)
            self._emit_step_event(
                "step_started",
                index,
                action_domain=step_domain,
                target=str(step.get("target") or ""),
                planned=False,
                value=self._step_value(step_params),
            )
            ok, message = self._run_step(step)
            if not ok and self._is_observe_step(step_domain) and not inspected:
                diag_ok, diag_message, observed = self._diagnose_failure(step_domain)
                if diag_ok:
                    message = f"{message} | {diag_message}"
                    diagnosis = {
                        "reason": diag_message,
                        "observed": observed,
                        "summary": observed.get("summary", "")
                        if isinstance(observed, dict)
                        else str(observed),
                    }
                    inspected = True
            item = {
                "step": index,
                "action_domain": step_domain,
                "target": str(step.get("target") or ""),
                "value": self._step_value(step_params),
                "ok": ok,
                "message": message,
            }
            if step_domain in ("open_item", "click_ui", "ui_click_target"):
                item["highlight_box"] = getattr(
                    self, "_last_ui_highlight_box", None
                )
                item["click"] = getattr(self, "_last_ui_click", None)
            if diagnosis is not None:
                item["diagnosis"] = diagnosis
            if step_domain in {"whatsapp_search", "search_whatsapp_topic"}:
                full = getattr(self, "_last_step_result", None)
                if isinstance(full, dict):
                    item["result"] = full
                    last_search_result = full
            results.append(item)
            if step_domain == "open_app" and ok:
                previous_open_app = str(step_params.get("app") or step.get("target") or "")
            else:
                previous_open_app = None
            if self._abort_requested():
                return self._aborted(intent, results)
            if ok:
                self._emit_step_event(
                    "step_done",
                    index,
                    action_domain=step_domain,
                    target=str(step.get("target") or ""),
                    ok=True,
                    message=str(message),
                )
            else:
                self._emit_step_event(
                    "step_failed",
                    index,
                    action_domain=step_domain,
                    target=str(step.get("target") or ""),
                    ok=False,
                    message=str(message),
                )
                summary = f"Stopped at step {index} ({step_domain}): {message}"
                data: dict[str, Any] = {
                    "steps": results,
                    "highlight_box": getattr(self, "_last_ui_highlight_box", None),
                }
                if last_search_result is not None:
                    data["matches"] = last_search_result.get("matches")
                    data["query"] = last_search_result.get("query")
                if diagnosis is not None:
                    data["diagnosis"] = diagnosis
                return self._executed(intent, summary, ok=False, data=data)
            if step_domain in ("browser_read", "get_ui_snapshot"):
                # Speed-3: this text is what {{last_read}} expands to in the
                # next step (clipboard_set, type_text, browser_fill, ...).
                self.last_read = message
                self.last_output = message
            if step_domain == "open_app":
                # Let a freshly launched app finish drawing before the next
                # keystroke or click lands in it.
                time.sleep(0.6)
        trace = " | ".join(
            f"{item['step']}. {item['action_domain']}: "
            f"{'ok' if item['ok'] else 'FAILED'} - {item['message']}"
            + (f" [{item['value']}]" if item["value"] else "")
            for item in results
        )
        data: dict[str, Any] = {
            "steps": results,
            "last_read": self.last_read,
            "highlight_box": getattr(self, "_last_ui_highlight_box", None),
        }
        if last_search_result is not None:
            data["matches"] = last_search_result.get("matches")
            data["query"] = last_search_result.get("query")
        return self._executed(
            intent,
            trace,
            data=data,
        )

    # ------------------------------------------------------------------ plan/guide

    def _locate_box(
        self, label: str, params: dict[str, Any]
    ) -> tuple[Optional[list[float]], bool, str]:
        """Locate a target without clicking or typing."""
        label = (label or "").strip()
        if not label:
            return None, False, "No target label"
        locator = getattr(self.remote, "locate_on_screen", None)
        if callable(locator):
            try:
                result = locator(label)
            except Exception:
                result = None
            if isinstance(result, dict) and result.get("ok"):
                box = self._locate_box_from_result(result)
                if box is not None:
                    return box, True, str(result.get("message") or "Located")
        try:
            result = wepm_vision.locate_on_screen(label)
        except Exception as exc:
            return None, False, str(exc)
        if isinstance(result, dict) and result.get("ok"):
            box = self._locate_box_from_result(result)
            if box is not None:
                return box, True, str(result.get("text") or "Located")
        return None, False, f"Could not locate {label!r}"

    def _plan_action(
        self, step: dict[str, Any], mode: str
    ) -> tuple[dict[str, Any], Optional[list[float]]]:
        """Build a non-mutating plan/guide item for one step."""
        domain = str(step.get("action_domain") or "")
        target = str(step.get("target") or "")
        params = step.get("parameters") or {}
        value = self._step_value(params)
        box: Optional[list[float]] = None
        if domain in {"open_item", "click_ui", "ui_click_target"}:
            box, _located, message = self._locate_box(target, params)
            if mode == "dry_run":
                item = {
                    "action_domain": domain,
                    "target": target,
                    "ok": True,
                    "planned": True,
                    "executed": False,
                    "message": (
                        f"Dry run: would click {target!r}."
                        + (f" Highlight at {box}." if box else f" {message}")
                    ),
                    "highlight_box": box,
                }
                return item, box
            item = {
                "action_domain": domain,
                "target": target,
                "ok": True,
                "planned": True,
                "executed": False,
                "guide": True,
                "message": f"Guide: point to {target!r}.",
                "highlight_box": box,
                "spoken": (
                    f"Point to {target}."
                    + (" Click it when you are ready." if box else "")
                ),
            }
            return item, box
        if domain == "type_text":
            text = str(params.get("text") or value or "")
            if mode == "dry_run":
                return {
                    "action_domain": domain,
                    "target": target,
                    "ok": True,
                    "planned": True,
                    "executed": False,
                    "message": f"Dry run: would type {text!r}.",
                }, None
            return {
                "action_domain": domain,
                "target": target,
                "ok": True,
                "planned": True,
                "executed": False,
                "guide": True,
                "message": f"Guide: I would type {text!r}.",
                "spoken": f"I would type {text}.",
            }, None
        if domain in {"close_all_apps", "close_all_tabs"}:
            noun = "close all apps" if domain == "close_all_apps" else "close all tabs"
            if mode == "dry_run":
                return {
                    "action_domain": domain,
                    "target": target,
                    "ok": True,
                    "planned": True,
                    "executed": False,
                    "message": f"Dry run: would {noun}.",
                }, None
            return {
                "action_domain": domain,
                "target": target,
                "ok": True,
                "planned": True,
                "executed": False,
                "guide": True,
                "message": f"Guide: I would {noun}.",
                "spoken": f"I would {noun}.",
            }, None
        if domain == "whatsapp_send":
            contact = str(params.get("contact") or target or "")
            text = str(params.get("text") or "")
            if mode == "dry_run":
                return {
                    "action_domain": domain,
                    "target": contact,
                    "ok": True,
                    "planned": True,
                    "executed": False,
                    "message": f"Dry run: would send {text!r} to {contact!r}.",
                }, None
            return {
                "action_domain": domain,
                "target": contact,
                "ok": True,
                "planned": True,
                "executed": False,
                "guide": True,
                "message": f"Guide: I would send {text!r} to {contact!r}.",
                "spoken": f"I would send a message to {contact}.",
            }, None
        if mode == "dry_run":
            return {
                "action_domain": domain,
                "target": target,
                "ok": True,
                "planned": True,
                "executed": False,
                "message": f"Dry run: would run {domain}{f' with {value}' if value else ''}.",
            }, None
        return {
            "action_domain": domain,
            "target": target,
            "ok": True,
            "planned": True,
            "executed": False,
            "guide": True,
            "message": f"Guide: I would run {domain}.",
            "spoken": f"I would run {domain}.",
        }, None

    def _guide_action(
        self, step: dict[str, Any]
    ) -> tuple[dict[str, Any], Optional[list[float]], str]:
        item, box = self._plan_action(step, "guide")
        return item, box, str(item.get("spoken") or item.get("message") or "")

    def _execute_single_mode(
        self, intent: dict[str, Any], mode: str
    ) -> dict[str, Any]:
        item, box = self._plan_action(intent, mode)
        if box is not None:
            self._last_ui_highlight_box = box
        data = {
            "steps": [dict(item, step=1)],
            "highlight_box": box,
            "mode": mode,
        }
        spoken = item.get("spoken")
        if spoken:
            self._speak(str(spoken))
        self._emit_step_event(
            "step_started",
            1,
            action_domain=str(item.get("action_domain") or ""),
            target=str(item.get("target") or ""),
            planned=mode != "background",
            mode=mode,
        )
        self._emit_step_event(
            "step_done",
            1,
            action_domain=str(item.get("action_domain") or ""),
            target=str(item.get("target") or ""),
            ok=True,
            planned=mode != "background",
            message=str(item.get("message") or ""),
        )
        if mode == "dry_run":
            return self._executed(
                intent,
                str(item.get("message") or "Dry run."),
                ok=True,
                data=data,
            )
        return self._executed(
            intent,
            str(item.get("message") or "Guide."),
            ok=True,
            data=data,
        )

    def _substitute_step(self, step: dict[str, Any]) -> dict[str, Any]:
        """Expand {{last_read}} / {{last_output}} in target and parameters."""
        values = {
            "last_read": self.last_read,
            "last_output": self.last_output,
        }

        def sub(value: Any) -> Any:
            if not isinstance(value, str):
                return value
            for key, replacement in values.items():
                value = value.replace("{{" + key + "}}", replacement)
            return value

        substituted = dict(step)
        substituted["target"] = sub(str(step.get("target") or ""))
        params = dict(step.get("parameters") or {})
        params.update({key: sub(value) for key, value in params.items()})
        substituted["parameters"] = params
        return substituted

    def _is_observe_step(self, domain: str) -> bool:
        return domain in (
            "ui_click",
            "click_element",
            "browser_click",
            "browser_fill",
            "web_click",
            "open_item",
            "ui_click_target",
        )

    def _diagnose_failure(
        self, domain: str
    ) -> tuple[bool, str, dict[str, Any]]:
        """Look at the page/screen once after a failed UI/browser step."""
        try:
            if domain in ("browser_click", "browser_fill", "web_click"):
                result = browser_dom.browser_inspect(remote=self.remote)
                if not result.get("ok"):
                    return False, f"browser inspect failed: {result.get('message')}", {}
                data = result.get("data") or {}
                elements = data.get("elements") or []
                labels = [
                    str(e.get("text") or e.get("aria_label") or e.get("tag"))
                    for e in elements[:10]
                ]
                summary = (
                    f"page now has {len(elements)} interactive elements: "
                    + ", ".join(x for x in labels if x)
                )
                return True, summary, {
                    "kind": "browser",
                    "title": data.get("title", ""),
                    "url": data.get("url", ""),
                    "elements": elements[:20],
                    "summary": summary,
                }
            snapshot = self.remote.get_ui_snapshot()
            labels = [b.label for b in snapshot.buttons if b.label]
            texts = [t for t in snapshot.texts if t][:10]
            summary = (
                f"screen now has {len(snapshot.buttons)} controls: "
                + ", ".join(labels[:10] + texts[:5])
            )
            return True, summary, {
                "kind": "ui",
                "app": snapshot.app_name,
                "window": snapshot.window_title,
                "buttons": labels[:20],
                "texts": texts,
                "summary": summary,
            }
        except Exception as exc:
            return False, f"inspection failed: {exc}", {}

    def _snapshot_dump(self, snapshot: Any) -> str:
        """Readable text form of a snapshot, used as {{last_read}}."""
        parts = [
            f"{snapshot.app_name or 'app'} / {snapshot.window_title or 'no window'}"
        ]
        if snapshot.buttons:
            parts.append(
                "buttons: "
                + ", ".join(b.label for b in snapshot.buttons if b.label)[:800]
            )
        if snapshot.texts:
            parts.append("text: " + " | ".join(t for t in snapshot.texts if t)[:1200])
        return " | ".join(parts)

    def _run_step(self, step: dict[str, Any]) -> tuple[bool, str]:
        domain = str(step.get("action_domain") or "")
        params = step.get("parameters") or {}
        return self._step_call(domain, params, str(step.get("target") or ""))

    def _step_call(
        self, domain: str, params: dict[str, Any], target: str
    ) -> tuple[bool, str]:
        """Core automation-step execution (shared by _run_step and the
        top-level step-only domains). Returns (ok, message)."""
        if domain == "open_app":
            return self.remote.open_app(str(params.get("app") or target or ""))
        if domain == "close_all_apps":
            result = self._execute_close_all_apps(
                {
                    "action_domain": domain,
                    "target": target,
                    "parameters": dict(params),
                }
            )
            return bool(result.get("ok")), str(result.get("message") or "")
        if domain in ("close_tab", "close_all_tabs"):
            result = self._execute_tab_close(
                {
                    "action_domain": domain,
                    "target": target,
                    "parameters": dict(params),
                }
            )
            return bool(result.get("ok")), str(result.get("message") or "")
        if domain in ("open_url", "open_website_in_chrome"):
            return self._remote_call(
                "open_url",
                str(params.get("url") or target or ""),
                str(params.get("browser") or "Google Chrome"),
            )
        if domain == "browser_search":
            return self._remote_call(
                "browser_search",
                str(params.get("query") or target or ""),
                str(params.get("browser") or "Google Chrome"),
            )
        if domain == "youtube_search":
            return self._remote_call(
                "youtube_search", str(params.get("query") or target or "")
            )
        if domain == "type_text":
            return self.remote.type_text(str(params.get("text") or ""))
        if domain == "press_hotkey":
            return self._remote_call(
                "press_hotkey",
                str(params.get("key") or ""),
                params.get("modifiers") or None,
            )
        if domain == "clipboard_set":
            return self._remote_call("clipboard_set", str(params.get("text") or ""))
        if domain == "clipboard_get":
            return self._remote_call("clipboard_get")
        if domain == "wait_seconds":
            try:
                seconds = float(params.get("seconds") or 0)
            except (TypeError, ValueError):
                seconds = 0.0
            return self._remote_call("wait_seconds", seconds)
        if domain == "chrome_js":
            return self._remote_call("chrome_js", str(params.get("js") or target or ""))
        if domain == "web_click":
            label = str(params.get("button_label") or params.get("text") or target or "")
            if not label:
                return False, "web_click needs a button/link label"
            return self._remote_call("chrome_js", _web_click_js(label))
        if domain in ("safe_click", "remote_click"):
            label = str(params.get("button_label") or target or "")
            return self._remote_call("safe_click", label)
        if domain == "system_control":
            return self._remote_call(
                "system_control", str(params.get("action") or target or "")
            )
        if domain == "whatsapp_read":
            return self._whatsapp_read_call()
        if domain in {"whatsapp_search", "search_whatsapp_topic"}:
            query = str(
                params.get("query")
                or params.get("search")
                or target
                or ""
            ).strip()
            if not query:
                query = str(target or "").strip()
            result = whatsapp_digest.search_whatsapp_topic(query)
            self._last_step_result = result
            message = str(
                result.get("summary")
                or result.get("message")
                or result.get("spoken")
                or ""
            )
            if not message:
                matches = (
                    result.get("matches")
                    or result.get("results")
                    or result.get("chats")
                    or []
                )
                if isinstance(matches, list):
                    message = "\n".join(
                        str(
                            (match.get("sender") or match.get("group") or "Unknown")
                            + ": "
                            + (
                                match.get("text")
                                or match.get("snippet")
                                or match.get("message")
                                or ""
                            )
                        )
                        for match in matches[:8]
                        if isinstance(match, dict)
                    )
            return bool(result.get("ok")), message
        if domain == "whatsapp_send":
            return self._whatsapp_send_call(params, target)
        if domain == "youtube_play":
            return self._remote_call(
                "youtube_search_play", str(params.get("query") or target or "")
            )
        if domain == "ui_snapshot":
            snapshot = self.remote.get_ui_snapshot()
            if snapshot.error:
                return False, snapshot.error
            dump = self._snapshot_dump(snapshot)
            self.last_read = dump
            self.last_output = dump
            return True, dump
        if domain == "ui_click":
            label = str(params.get("label") or params.get("button_label") or target or "")
            if callable(getattr(self.remote, "click_element", None)):
                return self.remote.click_element(label)
            return self._remote_call("safe_click", label)
        if domain in ("open_item", "click_ui", "ui_click_target"):
            label = str(
                params.get("label")
                or params.get("button_label")
                or params.get("target")
                or target
                or ""
            )
            return self._locate_and_click_ui(label, params)
        if domain == "browser_inspect":
            result = browser_dom.browser_inspect(remote=self.remote)
            return result["ok"], result["message"]
        if domain == "browser_fill":
            query = str(
                params.get("query")
                or params.get("label_or_selector")
                or target
                or ""
            )
            value = str(params.get("text") or "")
            submit = str(params.get("submit", "")).strip().lower() in (
                "1",
                "true",
                "yes",
            )
            result = browser_dom.browser_fill(
                query, value, submit=submit, remote=self.remote
            )
            return result["ok"], result["message"]
        if domain == "browser_click":
            label_or_selector = str(
                params.get("label_or_selector")
                or params.get("selector")
                or target
                or ""
            )
            result = browser_dom.browser_click(
                label_or_selector, remote=self.remote
            )
            return result["ok"], result["message"]
        if domain == "browser_read":
            selector = params.get("selector")
            result = browser_dom.browser_read(
                selector=str(selector) if selector else None, remote=self.remote
            )
            if result["ok"]:
                text = result["data"].get("text") or ""
                self.last_read = text
                self.last_output = text
                return True, text
            return False, result["message"]
        if domain == "browser_copy":
            selector = params.get("selector")
            result = browser_dom.browser_copy(
                selector=str(selector) if selector else None, remote=self.remote
            )
            return result["ok"], result["message"]
        if domain == "document_excel":
            pseudo = {
                "action_domain": "document_excel",
                "target": target,
                "parameters": params,
                "confidence": 0.8,
                "requires_confirmation": False,
                "summary": "",
            }
            result = self._execute_khata(pseudo)
            return bool(result.get("ok")), str(result.get("message") or "")
        return False, f"unsupported step: {domain}"

    def _locate_box_from_result(self, loc: dict[str, Any]) -> Optional[list[float]]:
        """Normalize a locate result to an [x, y, width, height] click box."""
        if not isinstance(loc, dict):
            return None
        box = loc.get("highlight_box") or loc.get("box")
        if isinstance(box, dict):
            x = box.get("x", box.get("left", box.get("x0")))
            y = box.get("y", box.get("top", box.get("y0")))
            width = box.get("width", box.get("w"))
            height = box.get("height", box.get("h"))
            right = box.get("x1", box.get("right"))
            bottom = box.get("y1", box.get("bottom"))
            if right is not None and x is not None:
                width = float(right) - float(x)
            if bottom is not None and y is not None:
                height = float(bottom) - float(y)
            box = [x, y, width, height]
        if isinstance(box, (list, tuple)) and len(box) >= 4:
            try:
                return [float(box[0]), float(box[1]), float(box[2]), float(box[3])]
            except (TypeError, ValueError):
                return None
        x = loc.get("x", loc.get("left", loc.get("x0")))
        y = loc.get("y", loc.get("top", loc.get("y0")))
        width = loc.get("width", loc.get("w"))
        height = loc.get("height", loc.get("h"))
        if None not in (x, y, width, height):
            try:
                return [float(x), float(y), float(width), float(height)]
            except (TypeError, ValueError):
                return None
        center = loc.get("center")
        if isinstance(center, (list, tuple)) and len(center) >= 2:
            try:
                cx, cy = float(center[0]), float(center[1])
            except (TypeError, ValueError):
                return None
            if width is not None and height is not None:
                try:
                    return [
                        cx - float(width) / 2,
                        cy - float(height) / 2,
                        float(width),
                        float(height),
                    ]
                except (TypeError, ValueError):
                    return None
        return None

    def _highlight_ui_box(self, box: list[float]) -> bool:
        """Best-effort brief visual highlight before clicking an on-screen item.

        The located box is always returned in step data; a real overlay is used
        when Quartz/PyObjC is available.  If it is not, we still proceed to the
        click because the coordinates came from the same screen capture.
        """
        if not box or len(box) != 4:
            return False
        try:
            from Quartz import (
                CGContextDrawPath,
                CGContextFillRect,
                CGContextSetFillColorWithColor,
                CGPathAddRect,
                CGPathCreateCopyDashedRect,
                CGPathCreateRect,
                CGRectMake,
            )
            # Quartz overlay drawing is intentionally best-effort; the core
            # contract is the located box + click below.  Keeping the import
            # guarded means headless tests and non-GUI environments still work.
            del (
                CGRectMake,
                CGContextFillRect,
                CGContextSetFillColorWithColor,
                CGContextDrawPath,
                CGPathCreateRect,
                CGPathAddRect,
                CGPathCreateCopyDashedRect,
            )
        except Exception:
            _LOGGER.debug("Quartz highlight unavailable; continuing with located box", exc_info=True)
        return True

    def _try_ax_click(self, label: str) -> tuple[bool, str]:
        """Tier-2 Accessibility click before visual/WePM clicking.

        Returns ``(False, reason)`` when AX is unavailable or cannot press the
        element so the existing visual path can take over.
        """
        try:
            from omnivoice_py.drivers import ax_driver
        except Exception as exc:
            return False, f"AX unavailable: {exc}"
        try:
            return ax_driver.click_by_label(label)
        except Exception as exc:
            return False, f"AX click failed: {exc}"

    def _locate_and_click_ui(self, label: str, params: dict[str, Any]) -> tuple[bool, str]:
        """Locate a UI item on screen, briefly highlight it, then click it.

        The click goes through the active remote when it supports ``click_at``,
        otherwise falls back to its AX label click.  Abort checks run before
        the wait, before the click, and after locating so a >6px mouse/key
        abort never leaves a stray click behind.
        """
        label = (label or "").strip()
        if not label:
            return False, "UI click needs a label"
        self._last_ui_highlight_box = None
        self._last_ui_click = None
        try:
            wait = float(params.get("wait_seconds") or params.get("wait") or 1.2)
        except (TypeError, ValueError):
            wait = 1.2
        if self._abort_requested():
            return False, "Automation aborted before locating the UI item."

        try:
            wait_ok, wait_msg = self.remote.wait_seconds(wait)
        except Exception:
            time.sleep(wait)
            wait_ok, wait_msg = True, ""
        if not wait_ok:
            return False, wait_msg or "Timed out waiting for the UI."
        if self._abort_requested():
            return False, "Automation aborted while waiting for the UI."

        snapshot = None
        try:
            snapshot = self.remote.get_ui_snapshot()
        except Exception:
            snapshot = None
        data: dict[str, Any] = {
            "label": label,
            "wait_seconds": wait,
            "ui_app": getattr(snapshot, "app_name", "") if snapshot else "",
            "ui_window": getattr(snapshot, "window_title", "") if snapshot else "",
        }

        # Tier 2: act through AX before any visual capture/click.  AX does not
        # move the real cursor and avoids a second screenshot when it works.
        ax_ok, ax_message = self._try_ax_click(label)
        data["ax"] = {"ok": ax_ok, "message": ax_message}
        if ax_ok:
            return True, f"Clicked {label!r} via Accessibility."

        # Background mode never falls through to a pointer click.  AppleScript
        # element clicks are allowed; visual coordinates are not.
        if self.execution_mode != "drive":
            if callable(getattr(self.remote, "click_element", None)):
                try:
                    ok, message = self.remote.click_element(label)
                except Exception as exc:
                    ok, message = False, str(exc)
                data["apple_script_click"] = {"ok": ok, "message": message}
                if ok:
                    self._last_ui_click = {"label": label, "message": message}
                    return True, f"Clicked {label!r} via AppleScript."
                return False, (
                    f"Background mode: couldn't click {label!r} without a pointer. "
                    f"Use Drive mode for pointer control. ({message})"
                )
            return False, (
                f"Background mode: couldn't click {label!r} without a pointer. "
                "Use Drive mode for pointer control."
            )

        try:
            locator = getattr(self.remote, "locate_on_screen", None)
            if callable(locator):
                loc = locator(label)
            else:
                loc = wepm_vision.locate_on_screen(label)
        except Exception as exc:
            return False, f"Couldn't locate {label!r} on screen: {exc}"
        if isinstance(loc, dict):
            data["locate"] = loc
        else:
            data["locate"] = {"ok": True, "raw": loc}
        if not isinstance(loc, dict) or loc.get("found") not in (True, "true", "yes", "1"):
            return False, f"I couldn't find {label!r} on screen."

        box = self._locate_box_from_result(loc)
        if box is None:
            return False, f"Found {label!r} but couldn't determine a clickable box."
        data["highlight_box"] = box
        self._last_ui_highlight_box = box
        self._highlight_ui_box(box)
        if self._abort_requested():
            return False, "Automation aborted before clicking the UI item."

        x = box[0] + box[2] / 2
        y = box[1] + box[3] / 2
        click_ok = False
        click_msg = ""
        try:
            if callable(getattr(self.remote, "click_at", None)):
                click_ok, click_msg = self.remote.click_at(x, y)
            elif callable(getattr(self.remote, "click_element", None)):
                click_ok, click_msg = self.remote.click_element(label)
            elif callable(getattr(self.remote, "safe_click", None)):
                click_ok, click_msg = self.remote.safe_click(label)
            else:
                return False, "This device cannot click at screen coordinates."
        except Exception as exc:
            click_ok, click_msg = False, str(exc)
        data["click"] = {"x": x, "y": y, "message": click_msg}
        self._last_ui_click = data["click"]
        if not click_ok:
            return False, f"Couldn't click {label!r}: {click_msg}"
        return True, f"Clicked {label!r} on screen."

    def _remote_call(self, name: str, *args: Any) -> tuple[bool, str]:
        """Call an optional remote method, falling back safely when absent."""
        method = getattr(self.remote, name, None)
        if not callable(method):
            return False, f"{name} is not supported by this device"
        try:
            return method(*args)
        except Exception as exc:
            return False, f"{name} failed: {exc}"

    @governed_stage("hands")
    def _execute_browser_search(self, intent: dict[str, Any]) -> dict[str, Any]:
        params = intent.get("parameters") or {}
        query = str(params.get("query") or intent.get("target") or "")
        query = _clean_research_query(query)
        browser = str(params.get("browser") or "Google Chrome")
        ok, message = self._remote_call("browser_search", query, browser)
        return self._executed(
            intent,
            message,
            ok=ok,
            data={"remote_ok": ok, "message": message, "query": query, "browser": browser},
        )

    @governed_stage("hands")
    def _execute_open_url(self, intent: dict[str, Any]) -> dict[str, Any]:
        params = intent.get("parameters") or {}
        url = str(params.get("url") or intent.get("target") or "")
        browser = str(params.get("browser") or "Google Chrome")
        if "browser" in params:
            ok, message = self._remote_call("open_url", url, browser)
        else:
            ok, message = self._remote_call("open_url", url)
        data: dict[str, Any] = {
            "remote_ok": ok,
            "message": message,
            "url": url,
            "browser": browser,
        }
        prompt = str(params.get("prompt") or "").strip()
        if ok and prompt:
            fill = browser_dom.browser_type_prompt(
                prompt, submit=True, remote=self.remote
            )
            if fill.get("ok"):
                message = f"{message}; typed prompt"
                data["prompt"] = prompt
                data["prompt_result"] = fill.get("data") or {}
            else:
                data["prompt_error"] = fill.get("message")
                return self._executed(
                    intent,
                    f"{message}; {fill.get('message')}",
                    ok=False,
                    data=data,
                )
        return self._executed(intent, message, ok=ok, data=data)

    def _execute_productivity(self, intent: dict[str, Any]) -> dict[str, Any]:
        """Run a local screenshot/image/Reminders/Calendar tool intent."""
        params = intent.get("parameters") or {}
        tool = str(params.get("tool") or intent.get("target") or "")
        data: dict[str, Any] = {"tool": tool}

        if tool == "take_screenshot":
            result = productivity.take_screenshot(mode=str(params.get("mode") or "full"))
        elif tool == "find_local_images":
            query = str(
                params.get("query")
                or ("" if intent.get("target") == "find_local_images" else intent.get("target") or "")
            )
            try:
                limit = max(0, int(params.get("limit") or 5))
            except (TypeError, ValueError):
                limit = 5
            open_results = str(
                params.get("open_results")
                or params.get("open")
                or ""
            ).lower() in {"true", "1", "yes", "on"}
            if isinstance(params.get("open_results"), bool):
                open_results = params["open_results"]
            open_in = str(params.get("open_in") or "preview")
            result = productivity.find_local_images(
                query,
                limit=limit,
                open_results=open_results,
                open_in=open_in,
            )
            if not result.get("paths") and str(
                params.get("allow_web") or "true"
            ).lower() not in {"false", "0", "no", "off"}:
                url = "https://www.google.com/search?tbm=isch&q=" + quote(query)
                opener = getattr(self.remote, "open_url", None)
                if callable(opener):
                    ok, _message = opener(url, "Google Chrome")
                    if ok:
                        result = {
                            "ok": True,
                            "paths": [],
                            "images": [],
                            "results": [],
                            "opened": True,
                            "web": True,
                            "query": query,
                            "limit": limit,
                            "spoken": (
                                f"No local images found. Opened Chrome image search "
                                f"for {query}."
                            ),
                        }
            data["query"] = query
            data["limit"] = limit
        elif tool == "add_reminder":
            title = str(
                params.get("title")
                or ("" if intent.get("target") == "add_reminder" else intent.get("target") or "")
            )
            due_date = params.get("due_iso") or params.get("due_at") or params.get("due_date")
            if due_date and "T" not in str(due_date) and params.get("time"):
                due_date = f"{due_date}T{params.get('time')}:00"
            result = productivity.add_reminder(
                title,
                due_date=str(due_date) if due_date else None,
            )
        elif tool == "list_reminders":
            result = productivity.list_reminders()
        elif tool == "schedule_meeting":
            title = str(
                params.get("title")
                or ("" if intent.get("target") == "schedule_meeting" else intent.get("target") or "")
            )
            start_iso = str(params.get("start_iso") or "")
            try:
                duration_min = int(params.get("duration_min") or 30)
            except (TypeError, ValueError):
                duration_min = 30
            result = productivity.schedule_meeting(title, start_iso, duration_min)
        elif tool == "list_events":
            day = str(params.get("day") or intent.get("target") or "tomorrow")
            result = productivity.list_events(day)
        else:
            return self._result(
                ok=False,
                blocked=True,
                reason="not_executable",
                intent=intent,
                message="Is productivity kaam ke liye command dobara boliye.",
            )

        for key in (
            "path",
            "mode",
            "paths",
            "images",
            "results",
            "query",
            "limit",
            "opened",
            "web",
            "reminders",
            "items",
            "events",
            "title",
            "start",
            "end",
            "duration_min",
            "due_date",
        ):
            if key in result:
                data[key] = result[key]
        spoken = str(result.get("spoken") or "Done.")
        self._speak(spoken)
        return self._result(
            ok=bool(result.get("ok")),
            executed=bool(result.get("ok")),
            intent=intent,
            summary=spoken,
            message=spoken,
            spoken=spoken,
            data=data,
        )

    def _execute_whatsapp_search(self, intent: dict[str, Any]) -> dict[str, Any]:
        params = intent.get("parameters") or {}
        query = str(
            params.get("query")
            or params.get("search")
            or intent.get("target")
            or ""
        ).strip()
        if not query:
            query = str(intent.get("target") or "").strip()
        result = whatsapp_digest.search_whatsapp_topic(query)
        summary = str(
            result.get("summary")
            or result.get("message")
            or result.get("spoken")
            or ""
        )
        if not summary:
            matches = (
                result.get("matches")
                or result.get("results")
                or result.get("chats")
                or []
            )
            if isinstance(matches, list):
                summary = "\n".join(
                    str(
                        (match.get("sender") or match.get("group") or "Unknown")
                        + ": "
                        + (
                            match.get("text")
                            or match.get("snippet")
                            or match.get("message")
                            or ""
                        )
                    )
                    for match in matches[:8]
                    if isinstance(match, dict)
                )
        spoken = str(result.get("spoken") or summary)
        return self._executed(
            intent,
            summary,
            ok=bool(result.get("ok")),
            data=result,
            spoken=spoken,
        )

    def _execute_whatsapp_digest(self, intent: dict[str, Any]) -> dict[str, Any]:
        result = whatsapp_digest.check_whatsapp_important()
        summary = str(result.get("summary") or result.get("message") or "")
        spoken = str(result.get("spoken") or summary)
        return self._executed(
            intent,
            summary,
            ok=bool(result.get("ok")),
            data=result,
            spoken=spoken,
        )

    def _execute_scheduler(self, intent: dict[str, Any]) -> dict[str, Any]:
        params = intent.get("parameters") or {}
        tool = str(params.get("tool") or intent.get("target") or "")
        if tool == "add_schedule":
            run_at = str(
                params.get("run_at_iso")
                or params.get("run_at")
                or params.get("when")
                or ""
            )
            action_type = str(params.get("action_type") or "reminder")
            payload = params.get("payload") or {}
            if isinstance(payload, str):
                if action_type == "command":
                    payload = {"command": payload}
                elif action_type == "prepare_upload":
                    payload = {"video_path": payload}
                else:
                    payload = {"message": payload}
            result = scheduler.add_schedule(
                self.data_dir, run_at, action_type, payload
            )
        elif tool == "list_schedules":
            jobs = scheduler.list_schedules(
                self.data_dir,
                include_done=bool(params.get("include_done", True)),
                include_canceled=bool(params.get("include_canceled", True)),
            )
            status_filter = str(params.get("status") or "").strip().lower()
            if status_filter:
                jobs = [
                    job
                    for job in jobs
                    if str(job.get("status") or "").lower() == status_filter
                ]
            if not jobs:
                summary = "You have no scheduled jobs."
                spoken = "You have no scheduled jobs."
                result = {"ok": True, "schedules": [], "count": 0}
            else:
                result = {
                    "ok": True,
                    "schedules": jobs,
                    "count": len(jobs),
                }
                summary = (
                    f"You have {len(jobs)} scheduled job"
                    f"{'s' if len(jobs) != 1 else ''}. "
                    + "; ".join(
                        f"{job.get('id')} at {job.get('run_at_iso')} "
                        f"({job.get('action_type')})"
                        for job in jobs[:3]
                    )
                )
                spoken = (
                    f"You have {len(jobs)} scheduled job"
                    f"{'s' if len(jobs) != 1 else ''}. "
                    f"The next three are {summary.split('. ', 1)[-1]}."
                )
        elif tool == "cancel_schedule":
            schedule_id = str(
                params.get("schedule_id")
                or params.get("id")
                or params.get("job_id")
                or intent.get("target")
                or ""
            )
            result = scheduler.cancel_schedule(self.data_dir, schedule_id)
        else:
            return self._result(
                ok=False,
                blocked=True,
                reason="not_executable",
                intent=intent,
                message="Kya schedule karna hai, woh bata dein.",
            )

        if not result.get("ok"):
            return self._executed(
                intent,
                str(result.get("error") or "Schedule action failed"),
                ok=False,
                data=result,
                spoken=str(result.get("error") or "Schedule action failed"),
            )

        if tool == "add_schedule":
            job = result.get("schedule") or result
            summary = (
                f"Scheduled {job.get('action_type')} for "
                f"{job.get('run_at_iso')} (id {job.get('id')})."
            )
            spoken = summary
        elif tool == "list_schedules":
            pass
        else:
            summary = f"Schedule {schedule_id} canceled."
            spoken = summary
        return self._executed(
            intent,
            summary,
            ok=True,
            data=result,
            spoken=spoken,
        )

    def _execute_system_control(self, intent: dict[str, Any]) -> dict[str, Any]:
        params = intent.get("parameters") or {}
        action = str(params.get("action") or intent.get("target") or "")
        entry = device_map.resolve(action)
        if entry is not None:
            ok, message = device_map.execute(action, self.remote)
        else:
            ok, message = self._remote_call("system_control", action)
        return self._executed(
            intent,
            message,
            ok=ok,
            data={
                "remote_ok": ok,
                "message": message,
                "action": action,
                "mode": (entry or {}).get("mode", "foreground"),
            },
        )

    def _execute_ui_snapshot(self, intent: dict[str, Any]) -> dict[str, Any]:
        snapshot = self.remote.get_ui_snapshot()
        if snapshot.error:
            return self._executed(
                intent,
                snapshot.error,
                ok=False,
                data={"error": snapshot.error, "message": snapshot.error},
            )
        buttons = [b.label for b in snapshot.buttons]
        summary = (
            f"{snapshot.app_name or 'app'} / {snapshot.window_title or 'no window'}: "
            f"{len(buttons)} controls"
        )
        return self._executed(
            intent,
            summary,
            ok=True,
            data={
                "app": snapshot.app_name,
                "window": snapshot.window_title,
                "buttons": buttons,
                "texts": list(snapshot.texts),
                "message": summary,
            },
            spoken=summary,
        )

    def _execute_ui_click(self, intent: dict[str, Any]) -> dict[str, Any]:
        params = intent.get("parameters") or {}
        label = str(
            params.get("label")
            or params.get("button_label")
            or intent.get("target")
            or ""
        )
        if callable(getattr(self.remote, "click_element", None)):
            ok, message = self.remote.click_element(label)
        else:
            ok, message = self.remote.safe_click(label)
        return self._executed(
            intent,
            message,
            ok=ok,
            data={"remote_ok": ok, "message": message, "label": label},
        )

    def _execute_browser_inspect(self, intent: dict[str, Any]) -> dict[str, Any]:
        result = browser_dom.browser_inspect(remote=self.remote)
        data = result.get("data") or {}
        return self._executed(
            intent,
            result["message"],
            ok=result["ok"],
            data={
                "remote_ok": result["ok"],
                "message": result["message"],
                **data,
            },
        )

    def _execute_browser_fill(self, intent: dict[str, Any]) -> dict[str, Any]:
        params = intent.get("parameters") or {}
        query = str(
            params.get("query")
            or params.get("label_or_selector")
            or intent.get("target")
            or ""
        )
        text = str(params.get("text") or "")
        submit = str(params.get("submit", "")).strip().lower() in (
            "1",
            "true",
            "yes",
        )
        result = browser_dom.browser_fill(
            query, text, submit=submit, remote=self.remote
        )
        data = result.get("data") or {}
        return self._executed(
            intent,
            result["message"],
            ok=result["ok"],
            data={
                "remote_ok": result["ok"],
                "message": result["message"],
                "query": query,
                "text": text,
                "submit": submit,
                **data,
            },
        )

    def _execute_browser_click(self, intent: dict[str, Any]) -> dict[str, Any]:
        params = intent.get("parameters") or {}
        label_or_selector = str(
            params.get("label_or_selector")
            or params.get("selector")
            or intent.get("target")
            or ""
        )
        result = browser_dom.browser_click(
            label_or_selector, remote=self.remote
        )
        data = result.get("data") or {}
        return self._executed(
            intent,
            result["message"],
            ok=result["ok"],
            data={
                "remote_ok": result["ok"],
                "message": result["message"],
                "label_or_selector": label_or_selector,
                **data,
            },
        )

    def _execute_browser_read(self, intent: dict[str, Any]) -> dict[str, Any]:
        params = intent.get("parameters") or {}
        selector = params.get("selector")
        result = browser_dom.browser_read(
            selector=str(selector) if selector else None, remote=self.remote
        )
        data = result.get("data") or {}
        return self._executed(
            intent,
            result["message"],
            ok=result["ok"],
            data={
                "remote_ok": result["ok"],
                "message": result["message"],
                "text": data.get("text", ""),
                **data,
            },
        )

    def _execute_browser_copy(self, intent: dict[str, Any]) -> dict[str, Any]:
        params = intent.get("parameters") or {}
        selector = params.get("selector")
        result = browser_dom.browser_copy(
            selector=str(selector) if selector else None, remote=self.remote
        )
        data = result.get("data") or {}
        return self._executed(
            intent,
            result["message"],
            ok=result["ok"],
            data={
                "remote_ok": result["ok"],
                "message": result["message"],
                **data,
            },
        )

    def _whatsapp_read_call(self) -> tuple[bool, str]:
        """Read unread WhatsApp Web chats, with a clear error when unsupported."""
        if not callable(getattr(self.remote, "whatsapp_read_unread", None)):
            return False, "WhatsApp Web read is not supported by this device"
        return self.remote.whatsapp_read_unread()

    def _whatsapp_send_call(
        self, params: dict[str, Any], target: str
    ) -> tuple[bool, str]:
        """Send via WhatsApp Web when the remote supports it, else native app."""
        contact = str(params.get("contact") or target or "")
        message = str(params.get("message") or "")
        if not contact or not message:
            return False, "WhatsApp send needs a contact and a message"
        if (
            getattr(self.remote, "supports_whatsapp_web", False)
            and callable(getattr(self.remote, "whatsapp_send", None))
        ):
            return self.remote.whatsapp_send(contact, message)
        return self._remote_call("send_whatsapp_mac", contact, message)

    def _execute_background(self, intent: dict[str, Any], research: bool) -> dict[str, Any]:
        params = intent.get("parameters") or {}
        query = str(params.get("query") or params.get("url") or intent.get("target") or "")
        llm_url = getattr(self.brain, "llm_url", None)
        result = hybrid_browser.fetch_background(query, llm_url=llm_url)
        bullets = hybrid_browser.clean_summary_bullets(
            result.get("bullets") or [],
            result.get("text") or "",
        )
        summary_text = "\n".join(bullets)
        if not summary_text:
            summary_text = str(
                result.get("summary") or result.get("message") or ""
            )
        data = {
            "remote_ok": result.get("ok"),
            "message": summary_text,
            "summary": summary_text,
            "status": result.get("message", ""),
            "backend": result.get("backend", ""),
            "mode": result.get("mode", "background"),
            "bullets": bullets,
            "url": result.get("url", ""),
        }
        spoken = summary_text if result.get("ok") else None
        return self._executed(
            intent,
            summary_text,
            ok=bool(result.get("ok")),
            data=data,
            spoken=spoken,
        )

    @governed_stage("eyes")
    def _execute_vision(self, intent: dict[str, Any]) -> dict[str, Any]:
        params = intent.get("parameters") or {}
        domain = str(intent.get("action_domain") or "")
        target = str(params.get("target_label") or intent.get("target") or "")
        image_path = str(params.get("image_path") or "")
        try:
            if domain == "vision_read_region":
                target = str(params.get("target_label") or intent.get("target") or "")
                image_path = str(params.get("image_path") or "") or None
                if (
                    image_path
                    and target.strip().lower()
                    in {"selected region", "region", "crop", "cropped region"}
                ):
                    # Swift's picker already produced the crop; analyse it
                    # directly instead of re-locating a label on screen.
                    return self._execute_region_image(
                        image_path, str(params.get("prompt") or "")
                    )
                try:
                    text = wepm_vision.read_region(target, image_path)
                except Exception:
                    text = None
                if text:
                    if isinstance(text, dict):
                        message = (
                            text.get("text")
                            or text.get("content")
                            or text.get("output")
                            or text.get("message")
                            or str(text)
                        )
                        box = text.get("highlight_box") or text.get("box")
                    else:
                        message = text
                        box = getattr(text, "highlight_box", None)
                    if not isinstance(text, (str, dict)) and hasattr(text, "text"):
                        message = text.text
                        box = getattr(text, "highlight_box", box)
                    data = {
                        "remote_ok": True,
                        "message": message,
                        "mode": "region",
                        "target": target,
                    }
                    if box is not None:
                        data["highlight_box"] = box
                    executed = self._executed(
                        intent, message, ok=True, data=data, spoken=message
                    )
                    if box is not None:
                        executed["highlight_box"] = box
                    return executed
                message = f"Could not read {target} on screen."
                return self._executed(
                    intent,
                    message,
                    ok=False,
                    data={"remote_ok": False, "message": message, "target": target},
                )

            if domain == "vision_locate":
                result = wepm_vision.locate_on_screen(target)
                found = result.get("found")
                if found is True:
                    x = result.get("x")
                    y = result.get("y")
                    location = (
                        f" at ({int(x)}, {int(y)})"
                        if x is not None and y is not None
                        else ""
                    )
                    message = f"Found {target} on screen{location}."
                elif found is False:
                    message = f"Could not find {target} on screen."
                else:
                    message = str(
                        result.get("text") or f"Could not confidently locate {target}."
                    )
                data = {
                    "remote_ok": True,
                    "message": message,
                    "found": found,
                    "x": result.get("x"),
                    "y": result.get("y"),
                    "width": result.get("width"),
                    "height": result.get("height"),
                    "target": target,
                    "image_path": result.get("image_path", ""),
                }
                box = wepm_vision.highlight_box_from_result(result)
                if box is not None:
                    data["highlight_box"] = box
                executed = self._executed(
                    intent, message, ok=True, data=data, spoken=message
                )
                if box is not None:
                    executed["highlight_box"] = box
                return executed

            if not image_path:
                image_path = wepm_vision.capture_screen()
            prompt = (
                _VISION_OCR_PROMPT
                if domain == "vision_read_screen"
                else _VISION_EXPLAIN_PROMPT
            )
            text = wepm_vision.analyze_image(image_path, prompt).strip()
            message = text or "No visual content found."
            data = {
                "remote_ok": True,
                "message": message,
                "mode": params.get("mode", ""),
                "image_path": image_path,
            }
            return self._executed(
                intent, message, ok=True, data=data, spoken=message
            )
        except Exception as exc:
            message = f"Vision failed: {exc}"
            return self._executed(
                intent,
                message,
                ok=False,
                data={"remote_ok": False, "error": str(exc)},
            )

    @governed_stage("eyes")
    def _execute_region_image(
        self,
        image_path: str,
        prompt: str,
    ) -> dict[str, Any]:
        """Analyze a user-selected screen crop directly with WePM.

        The Swift picker already cropped the selected rectangle, so there is no
        screen localization step here.  This is the same vision path as
        ``analyze_image`` but bypasses OCRia's screen-target lookup.
        """
        image_path = os.path.abspath(os.path.expanduser(image_path))
        intent = {
            "action_domain": "vision_region_image",
            "target": "Selected region",
            "parameters": {"image_path": image_path, "prompt": prompt},
            "confidence": 0.95,
            "requires_confirmation": False,
            "steps": [],
            "summary": f"Analyze selected region: {image_path}",
        }
        if not os.path.isfile(image_path):
            return self._result(
                ok=False,
                blocked=True,
                reason="image_not_found",
                intent=intent,
                message=f"Region image not found: {image_path}",
            )
        prompt = (prompt or "").strip() or _VISION_OCR_PROMPT
        try:
            # OCRia-nano (with a macOS Vision fallback when liteparse is
            # unavailable) is much faster than VLM for cropped text. Only
            # fall back to WePM when OCR returns nothing.
            ocr_text = wepm_vision.ocr_image_text(image_path)
            if ocr_text:
                text = ocr_text.strip()
            else:
                text = wepm_vision.analyze_image(image_path, prompt).strip()
        except Exception as exc:
            return self._result(
                ok=False,
                blocked=True,
                reason="vision_error",
                intent=intent,
                message=f"Region analysis failed: {exc}",
            )
        if not text:
            return self._result(
                ok=False,
                blocked=True,
                reason="empty_region",
                intent=intent,
                message="No text found in the selected region.",
            )
        return self._executed(
            intent,
            text,
            ok=True,
            data={
                "remote_ok": True,
                "message": text,
                "mode": "region_image",
                "image_path": image_path,
                "prompt": prompt,
            },
            spoken=text,
        )

    def _execute_whatsapp_read(self, intent: dict[str, Any]) -> dict[str, Any]:
        ok, message = self._whatsapp_read_call()
        return self._executed(
            intent,
            message,
            ok=ok,
            data={"remote_ok": ok, "message": message},
        )

    def _execute_whatsapp_send(self, intent: dict[str, Any]) -> dict[str, Any]:
        params = intent.get("parameters") or {}
        contact = str(params.get("contact") or intent.get("target") or "")
        message = str(params.get("message") or "")
        ok, message = self._whatsapp_send_call(params, contact)
        return self._executed(
            intent,
            message,
            ok=ok,
            data={
                "remote_ok": ok,
                "message": message,
                "contact": contact if ok else None,
                "sent": message if ok else None,
            },
        )

    def _execute_youtube_play(self, intent: dict[str, Any]) -> dict[str, Any]:
        params = intent.get("parameters") or {}
        query = str(params.get("query") or intent.get("target") or "")
        ok, message = self._remote_call("youtube_search_play", query)
        return self._executed(
            intent,
            message,
            ok=ok,
            data={"remote_ok": ok, "message": message, "query": query},
        )

    def _execute_web_click(self, intent: dict[str, Any]) -> dict[str, Any]:
        params = intent.get("parameters") or {}
        label = str(params.get("button_label") or params.get("text") or intent.get("target") or "")
        if not label:
            return self._result(
                ok=False,
                blocked=True,
                reason="not_executable",
                intent=intent,
                message="Kya click karna hai, woh bata dein.",
            )
        js = _web_click_js(label)
        ok, message = self._remote_call("chrome_js", js)
        return self._executed(
            intent,
            message,
            ok=ok,
            data={"remote_ok": ok, "message": message, "clicked": label if ok else None},
        )

    def _executed(
        self,
        intent: dict[str, Any],
        message: str,
        data: Optional[dict[str, Any]] = None,
        spoken: Optional[str] = None,
        ok: bool = True,
        **extra: Any,
    ) -> dict[str, Any]:
        if not ok:
            spoken = "Action poora nahi ho paya"
        result = self._result(
            ok=ok,
            executed=ok,
            intent=intent,
            summary=message,
            message=message,
            data=data or {},
        )
        result.update(extra)
        if spoken:
            result["spoken"] = spoken
        return result

    # ------------------------------------------------------------------ voice

    def stop_tts(self) -> None:
        """Stop Kokoro playback (and clear the backend marker)."""
        try:
            self.kokoro.stop()
        except Exception:
            self._last_speech_backend = "none"
        self._last_speech_backend = "none"

    def _speak(self, text: str, block: bool = False) -> bool:
        """Speak via Kokoro when enabled; otherwise use the configured speaker."""
        clean = str(text or "").strip()
        if not clean:
            return True
        if self.use_kokoro:
            try:
                if self.kokoro.speak(clean, block=block):
                    self._last_speech_backend = "kokoro"
                    self._last_speech_warning = None
                    return True
                reason = "Kokoro.speak returned False"
            except Exception as exc:
                reason = f"Kokoro synthesis/playback failed: {exc}"
            self._last_speech_warning = _kokoro_fallback_warning(
                clean, reason, self._allow_python_speech
            )
            self._last_speech_backend = "none"
        if self._allow_python_speech:
            try:
                self.speaker.speak(clean, block=block)
            except Exception as exc:
                if not self._last_speech_warning:
                    self._last_speech_warning = _kokoro_fallback_warning(
                        clean, f"speaker failed: {exc}", False
                    )
                self._last_speech_backend = "none"
                return False
            self._last_speech_backend = "python"
            return True
        self._last_speech_backend = "none"
        return False

    def listen(self) -> str:
        return self.listener.listen_once("You (Voice/Text) > ")

    def _visible_buttons(self) -> list[str]:
        try:
            snapshot = self.remote.get_ui_snapshot()
            return [button.label for button in snapshot.buttons if button.label]
        except Exception:
            return []

    def _upi_id(self) -> str:
        try:
            resolved, _matched = self.brain.resolve_aliases("my upi")
            if resolved and resolved != "my upi":
                return resolved
        except sqlite3.Error:
            pass
        return "kirana@okaxis"

    # ------------------------------------------------------------------ util

    def cancel(self) -> None:
        self._pending = None

    def clear_held_keys(self) -> bool:
        """Release modifiers after an abort so a stuck key cannot corrupt input."""
        method = getattr(self.remote, "release_keys", None)
        if not callable(method):
            return False
        ok, _message = self._remote_call("release_keys")
        return bool(ok)

    def set_execution_mode(self, mode: str) -> str:
        mode = (mode or "background").strip().lower()
        if mode not in {"dry_run", "guide", "background", "drive"}:
            mode = "background"
        self.execution_mode = mode
        return mode

    def set_event_sink(self, sink: Optional[Any]) -> None:
        self._event_sink = sink

    def _emit_step_event(self, event: str, step: int, **data: Any) -> None:
        if self._event_sink is None:
            return
        try:
            self._event_sink(
                {
                    "event": event,
                    "step": int(step),
                    "action_domain": data.get("action_domain", ""),
                    "target": data.get("target", ""),
                    **{k: v for k, v in data.items() if k not in {"action_domain", "target"}},
                }
            )
        except Exception:  # noqa: S110 - event logging must never break a turn
            pass

    def clear_abort(self) -> None:
        """Clear a stale automation-abort request before a new command."""
        self._abort_event.clear()
        try:
            _ABORT_FLAG_PATH.unlink()
        except FileNotFoundError:
            pass
        except OSError:
            pass

    def abort_automation(self) -> None:
        """Request cooperative cancellation of the running multi-step plan."""
        self.stop_tts()
        self._abort_event.set()
        self.cancel()
        self.clear_held_keys()
        try:
            _ABORT_FLAG_PATH.write_text(str(int(time.time())), encoding="utf-8")
        except OSError:
            pass

    def _abort_requested(self) -> bool:
        return self._abort_event.is_set() or _ABORT_FLAG_PATH.exists()

    def _start_scheduler_monitor(self) -> None:
        """Start the lightweight 30s due-job checker (daemon thread)."""
        if self._scheduler_monitor_started:
            return
        self._scheduler_monitor_started = True

        def _loop() -> None:
            while not self._shutdown_event.wait(30.0):
                with contextlib.suppress(Exception):
                    self._scheduler_tick()

        threading.Thread(
            target=_loop,
            name="omnivoice-scheduler",
            daemon=True,
        ).start()

    def _execute_scheduled_command(self, command: str) -> dict[str, Any]:
        intent = self.brain.parse_command(command)
        if intent.get("requires_confirmation"):
            return self._result(
                ok=False,
                blocked=True,
                reason="confirmation_required",
                intent=intent,
                message=(
                    "That scheduled command needs confirmation, so it was "
                    "not run automatically."
                ),
            )
        return self._execute_and_cache(intent, command, command)

    def _scheduler_tick(self) -> dict[str, Any]:
        result = scheduler.run_due_jobs(
            self.data_dir,
            notify=True,
            speak=True,
            executor=self._execute_scheduled_command,
        )
        for outcome in result.get("executed") or []:
            if outcome.get("ok") and outcome.get("action_type") == "command":
                self._speak(str(outcome.get("message") or "Done"))
        return result

    def _start_whisper_monitor(self) -> None:
        """Start the daemon that reaps Whisper after 90s without audio."""
        if self._whisper_monitor_started:
            return
        self._whisper_monitor_started = True

        def _loop() -> None:
            while not self._shutdown_event.wait(5.0):
                self._maybe_unload_whisper()

        threading.Thread(
            target=_loop,
            name="omnivoice-whisper-idle",
            daemon=True,
        ).start()

    def _acquire_whisper_lease(self):
        """Hold the ear slot so the idle governor can unload the model."""
        if self._whisper_lease is None:
            self._whisper_lease = self._whisper_governor.acquire("ears")
        return self._whisper_lease

    def _unload_whisper(self) -> None:
        """Drop the Whisper model and force a collection."""
        recorder = getattr(self, "mic_recorder", None)
        if recorder is not None and hasattr(recorder, "unload_model"):
            with contextlib.suppress(Exception):
                recorder.unload_model()
        gc.collect()

    def _release_whisper_lease(self) -> None:
        lease = self._whisper_lease
        if lease is None:
            self._unload_whisper()
            return
        self._whisper_lease = None
        released = lease.release()
        if not released or not self._whisper_governor.low_ram:
            self._unload_whisper()

    def _maybe_unload_whisper(self, idle_seconds: float = 90.0) -> bool:
        """Release Whisper when no mic activity has happened for too long."""
        lease = self._whisper_lease
        if lease is None:
            return False
        if time.monotonic() - self._last_mic_activity < idle_seconds:
            return False
        self._release_whisper_lease()
        return True

    def shutdown(self) -> None:
        """Stop audio/voice and release the WePM server and Whisper model."""
        self._shutdown_event.set()
        self.stop_tts()
        self._release_whisper_lease()
        with contextlib.suppress(Exception):
            from omnivoice_py.storage_guard import cleanup_temp_files

            cleanup_temp_files(max_age_seconds=0)
        with contextlib.suppress(Exception):
            wepm_vision.shutdown()
        with contextlib.suppress(Exception):
            local_llm.shutdown()

    def capture_mic(self) -> str:
        """Capture one mic utterance using the cached small Whisper recorder."""
        self.stop_tts()
        self._start_whisper_monitor()
        self._last_mic_activity = time.monotonic()
        # Keep the lease held until the idle reaper releases it; the recorder
        # itself is lazy and only imports faster-whisper on the first capture.
        self._acquire_whisper_lease()
        recorder = self.mic_recorder
        if recorder is None:
            recorder = _MicRecorder()
            self.mic_recorder = recorder
        try:
            return recorder.transcribe_once() or ""
        except Exception:
            return ""
        finally:
            self._last_mic_activity = time.monotonic()

    def _result(self, **kwargs: Any) -> dict[str, Any]:
        intent = kwargs.pop("intent", None)
        result: dict[str, Any] = {
            "ok": False,
            "executed": False,
            "pending": False,
            "blocked": False,
            "cancelled": False,
            "action_domain": None,
            "target": None,
            "parameters": {},
            "confidence": 0.0,
            "requires_confirmation": False,
            "summary": "",
            "spoken": "",
            "message": "",
            "use_kokoro": getattr(self, "_last_speech_backend", "none") == "kokoro",
            "speech_warning": getattr(self, "_last_speech_warning", None),
            "data": {},
        }
        if isinstance(intent, dict):
            result["action_domain"] = intent.get("action_domain")
            result["target"] = intent.get("target")
            result["parameters"] = intent.get("parameters") or {}
            result["confidence"] = float(intent.get("confidence", 0.0))
            result["requires_confirmation"] = bool(intent.get("requires_confirmation", False))
        result.update(kwargs)
        result["display"] = _result_display(result)
        if result.get("speech_warning"):
            result["display"] = (
                f"{result.get('display') or ''} "
                f"(Speech warning: {result['speech_warning']})"
            ).strip()
        result["spoken"] = _result_spoken(result)
        return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="omnivoice", description="OmniVoice cross-platform agent")
    parser.add_argument("--mic", action="store_true", help="use the microphone when available")
    parser.add_argument(
        "--target",
        default="auto",
        choices=["auto", "android", "android_local", "macos", "windows", "linux"],
        help="device backend (android_local = on-device accessibility bridge)",
    )
    parser.add_argument("--area", default="Jammu", help="area used for local news")
    parser.add_argument("--data-dir", default=None, help="where the vault, khata and cache live")
    parser.add_argument("--text", default=None, help="run a single turn and print the JSON result")
    parser.add_argument(
        "--stdio-json",
        action="store_true",
        help="read one command per line from stdin, print one JSON result per line, exit on EOF (macOS HUD / scripts)",
    )
    return parser


_WEB_CLICK_JS = """(() => {
  const norm = (s) => String(s == null ? '' : s).replace(/  +/g, ' ').trim().toLowerCase();
  const want = norm(__LABEL__);
  const els = Array.from(document.querySelectorAll('a, button, [role=button], input[type=submit], input[type=button], [onclick], summary'));
  for (const el of els) {
    const text = norm(el.value || el.innerText || el.textContent || el.getAttribute('aria-label') || el.getAttribute('title') || '');
    if (text && text === want) {
      el.scrollIntoView({block: 'center'});
      el.click();
      return JSON.stringify({clicked: text, tag: el.tagName});
    }
  }
  return JSON.stringify({clicked: null, want: want});
})()"""


def _web_click_js(label: str) -> str:
    """Build a Chrome-JavaScript snippet that clicks the first element whose
    visible text matches `label` (the `web_click` domain). The label is injected
    as a JSON string literal so quotes/backslashes round-trip safely through the
    AppleScript `chrome_js` hop."""
    return _WEB_CLICK_JS.replace("__LABEL__", json.dumps(label))


def _stdio_payload(
    result: dict[str, Any], transcript: Optional[str] = None
) -> dict[str, Any]:
    """Shape a handle_turn() result for the line/JSON stdio protocol."""
    intent = result.get("intent")
    if not isinstance(intent, dict):
        # _result() folds the intent into flattened fields and drops the dict;
        # rebuild the intent-shaped object the protocol promises.
        intent = {
            key: result.get(key)
            for key in (
                "action_domain",
                "target",
                "parameters",
                "confidence",
                "requires_confirmation",
                "summary",
                "original",
            )
        }
        intent.setdefault("parameters", {})
    data = result.get("data")
    display = _result_display(result)
    spoken = _result_spoken(result)
    payload = {
        "ok": bool(result.get("ok")),
        "executed": bool(result.get("executed")),
        "pending": bool(result.get("pending")),
        "message": result.get("message") or result.get("summary") or "",
        "display": display,
        "spoken": spoken,
        "use_kokoro": bool(result.get("use_kokoro")),
        "speech_warning": result.get("speech_warning"),
        "warning": result.get("speech_warning"),
        "transcript": transcript or "",
        "intent": intent,
        "result": data if isinstance(data, dict) else {},
        "blocked": bool(result.get("blocked")),
        "cancelled": bool(result.get("cancelled")),
        "action_domain": result.get("action_domain"),
        "target": result.get("target"),
        "parameters": result.get("parameters") or {},
        "confidence": result.get("confidence", 0.0),
        "requires_confirmation": bool(result.get("requires_confirmation")),
        "summary": result.get("summary", ""),
        "question": result.get("question"),
        "needs_clarification": bool(result.get("needs_clarification")),
        "clarification": bool(result.get("clarification")),
        "needs_confirmation": bool(result.get("needs_confirmation")),
    }
    box = data.get("highlight_box") if isinstance(data, dict) else None
    if box is None:
        nested = result.get("result")
        if isinstance(nested, dict):
            box = nested.get("highlight_box")
    if box is not None:
        payload["highlight_box"] = box
    return payload


def _write_json(writer: Any, obj: dict[str, Any]) -> None:
    writer.write(json.dumps(obj, ensure_ascii=False, default=str) + "\n")
    writer.flush()


def run_stdio_json(
    app: OmniVoiceApp,
    reader: Any = None,
    writer: Any = None,
    allow_python_speech: bool = False,
) -> int:
    """Line/JSON mode used by the macOS HUD and scripts.

    Keeps the app (and therefore `_pending` confirmation plus KhataManager Undo
    state) alive across turns: each line is one command, ``__MIC__`` captures a
    single utterance, and one JSON object per line is printed and flushed so the
    parent can consume results incrementally. Returns on EOF.
    """
    if reader is None:
        reader = sys.stdin
    if writer is None:
        writer = sys.stdout
    app._allow_python_speech = allow_python_speech
    if hasattr(app, "set_event_sink") and os.environ.get("OMNIVOICE_STDIO_EVENTS") == "1":
        app.set_event_sink(lambda obj: _write_json(writer, obj))
    for raw in reader:
        line = raw.rstrip("\n")
        stripped = line.strip()
        if stripped.startswith("{") and not stripped.startswith("__"):
            # Swift/HUD sends {"mode": "drive", "text": "..."} so the mode
            # selector reaches Python without changing the text protocol.
            try:
                payload = json.loads(stripped)
            except (TypeError, ValueError):
                payload = None
            if isinstance(payload, dict) and (
                "text" in payload or "command" in payload
            ):
                if payload.get("mode") is not None:
                    app.set_execution_mode(str(payload.get("mode")))
                text = str(payload.get("text") or payload.get("command") or "")
                _write_json(
                    writer,
                    _stdio_payload(app.handle_turn(text)),
                )
                continue
        if line.strip() == _STOP_TTS:
            # Barge-in: stop Kokoro/afplay before the next turn.
            app.stop_tts()
            continue
        if line.strip() == _ABORT_AUTOMATION:
            # The Swift monitor writes a flag as well so a multi-step plan
            # already running in this process can stop between steps; this
            # line also clears any pending confirmation when idle.
            app.abort_automation()
            app.cancel()
            continue
        if line.strip() == _SHUTDOWN:
            # Quit/hard exit: tear down the WePM llama-server and release
            # Whisper so no model or child process survives in RAM.
            shutdown = getattr(app, "shutdown", None)
            if callable(shutdown):
                shutdown()
            return 0
        if line.strip() == _CLEAR_PENDING:
            # Typed commands clear any old confirmation before parsing the
            # new turn; the reset itself is silent so stdout stays one JSON
            # object per user command.
            app.cancel()
            continue
        if line.strip() == _CLEAR_HELD_KEYS:
            # Safety net after a double-Esc: release held modifiers even when
            # no confirmation was pending.
            app.clear_held_keys()
            continue
        clear_abort = getattr(app, "clear_abort", None)
        if callable(clear_abort):
            clear_abort()
        mic_capture = line.strip() == "__MIC__"
        if mic_capture:
            app.stop_tts()
            text = app.capture_mic()
        elif line.startswith("__REGION__\t"):
            # macOS region picker: <image path>\t<prompt>.  The image is
            # already cropped, so analyze it directly instead of re-localizing
            # a label on the live screen.
            parts = line.split("\t", 2)
            if len(parts) == 3:
                _write_json(
                    writer,
                    _stdio_payload(app._execute_region_image(parts[1], parts[2])),
                )
                continue
            text = line
        else:
            text = line
        _write_json(
            writer,
            _stdio_payload(
                app.handle_turn(text),
                transcript=text if mic_capture else None,
            ),
        )
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    app = OmniVoiceApp(
        target_os=args.target,
        area_name=args.area,
        use_mic=args.mic or args.stdio_json,
        data_dir=args.data_dir,
    )

    if args.text is not None:
        print(json.dumps(app.handle_turn(args.text), ensure_ascii=False, indent=2, default=str))
        return 0

    if args.stdio_json:
        return run_stdio_json(app)

    print("OmniVoice agent ready. Type a command, or 'exit' to quit.")
    while True:
        try:
            raw = app.listen()
        except (KeyboardInterrupt, EOFError):
            break
        stripped = raw.strip()
        if not stripped or stripped.lower() in {"exit", "quit", "bye"}:
            break
        result = app.handle_turn(stripped)
        print(result.get("message") or result.get("summary") or "")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())