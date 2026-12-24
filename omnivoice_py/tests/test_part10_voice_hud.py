"""Part 10: hands-free voice wiring.

Covers two things:

1. :class:`omnivoice_py.ui.hud_app.OmniVoiceHudController` driving the full
   voice loop with a scripted microphone double: speak the confirmation
   prompt, accept "haan"/"no"/"450 likho" by voice, keep going in continuous
   mode, stop on a stop phrase, and fall back cleanly when the mic is off.
2. :mod:`omnivoice_py.voice.audio_loop`: the 4s cap / VAD energy-stop recorder,
   the mic-only ``listen_mic_once``, and the clean text fallback when the
   whisper/ASR stack is missing.

The HUD window itself is tkinter (needs a display) and is deliberately not
instantiated here; the controller it drives is headless, so the whole voice
state machine is testable with fakes.
"""

from __future__ import annotations

import struct
import threading
import unittest
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import mock

from omnivoice_py.app import OmniVoiceApp
from omnivoice_py.remote.base import DeviceRemote, UiButton, UiSnapshot
from omnivoice_py.ui.hud_app import OmniVoiceHudController
from omnivoice_py.voice import audio_loop
from omnivoice_py.voice.audio_loop import OfflineListener

# ---------------------------------------------------------------------------
# doubles
# ---------------------------------------------------------------------------


class FakeRemote(DeviceRemote):
    def __init__(self) -> None:
        self.clicks: list[str] = []
        self.typed: list[str] = []
        self.opened: list[str] = []

    def get_ui_snapshot(self) -> UiSnapshot:
        return UiSnapshot("FakeApp", "Test Window", [UiButton("ok", "OK")], ["Total: 450"])

    def open_app(self, app_name: str):
        self.opened.append(app_name)
        return True, f"opened {app_name}"

    def verify_button_exists(self, app_name: str, button_label: str) -> bool:
        return any(b.label == button_label for b in self.get_ui_snapshot().buttons)

    def _dispatch_click(self, app_name: str, button_label: str):
        self.clicks.append(button_label)
        return True, f"clicked {button_label}"

    def type_text(self, text: str):
        self.typed.append(text)
        return True, f"typed {len(text)} characters"


class FakeSpeaker:
    def __init__(self) -> None:
        self.spoken: list[str] = []

    def speak(self, text: str, block: bool = False) -> bool:
        self.spoken.append(text)
        return True


class FakeListener:
    """Scripted microphone double.

    Returns utterances in order; once exhausted it reports "stop" so a running
    continuous loop terminates naturally in tests.
    """

    def __init__(self, utterances: list[str]) -> None:
        self._utterances = list(utterances)
        self.calls = 0

    def _mic_available(self) -> bool:
        return True

    def listen_mic_once(self, prompt_label: str = "Listening...") -> str:
        self.calls += 1
        if self._utterances:
            return self._utterances.pop(0)
        return "stop"



class _UnavailableListener:
    """Mic present but no ASR stack (e.g. faster_whisper not installed)."""

    def _mic_available(self) -> bool:
        return False

    def listen_mic_once(self, prompt_label: str = "Listening...") -> str:
        return ""


class _NoneCaptureListener:
    """Mic reports available but every capture comes back empty (None)."""

    def __init__(self) -> None:
        self.calls = 0

    def _mic_available(self) -> bool:
        return True

    def listen_mic_once(self, prompt_label: str = "Listening...") -> str:
        self.calls += 1
        return None


def _build(tmp: str, utterances: list[str], mic_on: bool = True, continuous: bool = False):
    speaker = FakeSpeaker()
    app = OmniVoiceApp(data_dir=tmp, remote=FakeRemote(), speaker=speaker)
    listener = FakeListener(utterances)
    controller = OmniVoiceHudController(
        app=app, listener=listener, mic_on=mic_on, continuous=continuous
    )
    return controller, speaker, listener


# ---------------------------------------------------------------------------
# controller voice flow
# ---------------------------------------------------------------------------


class VoiceFlowTests(unittest.TestCase):
    def test_voice_confirm_executes_and_updates_live_transcript(self):
        with TemporaryDirectory() as tmp:
            controller, speaker, _listener = _build(
                tmp, ["char sau bees ka udhaar likho", "haan"]
            )
            views: list[dict] = []
            controller.run_voice_loop(views.append)  # non-continuous: one iteration

            # The khata entry was executed after the voice "haan".
            summary = controller.app.khata.get_summary()
            self.assertEqual(summary["total_entries"], 1)
            self.assertAlmostEqual(summary["credit_total"], 420.0)

            # The confirmation prompt and the result were both spoken.
            joined = " ".join(speaker.spoken)
            self.assertIn("Confirm", joined)
            self.assertIn("420", joined)

            # The live transcript carries the spoken text.
            user_texts = [e["text"] for e in controller.transcript if e["speaker"] == "user"]
            self.assertIn("char sau bees ka udhaar likho", user_texts)
            self.assertIn("haan", user_texts)
            self.assertTrue(any(e["speaker"] == "agent" for e in controller.transcript))

            # Non-continuous: exactly one iteration (command + its answer).
            self.assertEqual(len(views), 1)
            self.assertTrue(views[0]["executed"])
            self.assertFalse(views[0]["pending"])

    def test_voice_cancel_by_no(self):
        with TemporaryDirectory() as tmp:
            controller, speaker, _listener = _build(
                tmp, ["char sau bees ka udhaar likho", "no"]
            )
            views: list[dict] = []
            controller.run_voice_loop(views.append)

            self.assertEqual(controller.app.khata.get_summary()["total_entries"], 0)
            self.assertIsNone(controller.app._pending)
            joined = " ".join(speaker.spoken)
            self.assertIn("Confirm", joined)
            self.assertIn("nahi kiya", joined)
            self.assertFalse(views[0]["executed"])

    def test_voice_correction_updates_pending_to_450(self):
        with TemporaryDirectory() as tmp:
            controller, speaker, _listener = _build(
                tmp, ["char sau bees ka udhaar likho", "420 nahi, 450 likho"]
            )
            views: list[dict] = []
            controller.run_voice_loop(views.append)

            # A correction re-prompts instead of executing; nothing was written.
            self.assertIsNotNone(controller.app._pending)
            self.assertEqual(controller.app.khata.get_summary()["total_entries"], 0)
            amount = str(controller.app._pending["intent"]["parameters"]["amount"])
            self.assertEqual(amount, "450")
            self.assertIn("Confirm", " ".join(speaker.spoken))

    def test_voice_continuous_keeps_going_then_stops(self):
        with TemporaryDirectory() as tmp:
            controller, speaker, _listener = _build(
                tmp,
                ["char sau bees ka udhaar likho", "haan", "undo"],
                continuous=True,
            )
            views: list[dict] = []
            controller.run_voice_loop(views.append)

            # Executed then undone: net zero, but both actions really ran.
            self.assertEqual(controller.app.khata.get_summary()["total_entries"], 0)
            joined = " ".join(speaker.spoken)
            self.assertIn("420", joined)   # khata result
            self.assertIn("Undo", joined)  # undo result
            # Continuous mode did more than one iteration before the loop ended.
            self.assertGreater(len(views), 1)

    def test_stop_phrase_ends_session(self):
        with TemporaryDirectory() as tmp:
            controller, _speaker, listener = _build(tmp, ["stop"], continuous=True)
            views: list[dict] = []
            controller.run_voice_loop(views.append)

            self.assertEqual(listener.calls, 1)
            self.assertTrue(views[-1].get("_stop_session"))
            self.assertEqual(controller.app.khata.get_summary()["total_entries"], 0)

    def test_voice_iteration_requires_mic(self):
        with TemporaryDirectory() as tmp:
            controller, _speaker, listener = _build(tmp, ["x"], mic_on=False)
            view = controller._voice_iteration()
            self.assertIn("Mic is off", view["message"])
            self.assertEqual(listener.calls, 0)

    def test_mic_and_continuous_setters(self):
        with TemporaryDirectory() as tmp:
            controller, _speaker, _listener = _build(tmp, [], mic_on=False)
            self.assertFalse(controller.mic_on)
            view = controller.set_mic(True)
            self.assertTrue(controller.mic_on)
            self.assertIn("Mic on", view["message"])
            view = controller.set_continuous(True)
            self.assertTrue(controller.continuous)
            self.assertIn("Continuous mode on", view["message"])
            controller.set_mic(False)
            self.assertFalse(controller.mic_on)

    def test_run_voice_loop_stops_after_two_empty_captures(self):
        # Continuous mode with an always-empty capture must stop after exactly
        # two consecutive None/empty captures instead of looping forever.
        with TemporaryDirectory() as tmp:
            speaker = FakeSpeaker()
            app = OmniVoiceApp(data_dir=tmp, remote=FakeRemote(), speaker=speaker)
            listener = _NoneCaptureListener()
            controller = OmniVoiceHudController(
                app=app, listener=listener, mic_on=True, continuous=True
            )
            emitted: list[dict] = []
            finished = threading.Event()

            def runner() -> None:
                try:
                    controller.run_voice_loop(emitted.append)
                finally:
                    finished.set()

            thread = threading.Thread(target=runner, daemon=True)
            thread.start()
            thread.join(timeout=5)

            self.assertTrue(finished.is_set(), "run_voice_loop did not return")
            self.assertFalse(
                thread.is_alive(),
                "run_voice_loop kept looping after consecutive empty captures",
            )
            # Exactly two empty captures, then it stopped (no busy spin).
            self.assertEqual(listener.calls, 2)
            # Nothing was captured or executed.
            self.assertEqual(controller.transcript, [])
            self.assertEqual(app.khata.get_summary()["total_entries"], 0)
            self.assertGreaterEqual(len(emitted), 1)


# ---------------------------------------------------------------------------
# audio_loop: recorder (VAD + 4s cap) and graceful fallback
# ---------------------------------------------------------------------------


class _FakeRawInputStream:
    def __init__(self, outer, amps: list[int], read_hook=None) -> None:
        self.outer = outer
        self.amps = list(amps)
        self.i = 0
        self.read_hook = read_hook

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self, blocksize):
        if self.read_hook:
            self.read_hook()
        amp = self.amps[self.i % len(self.amps)]
        self.i += 1
        self.outer.i = self.i  # mirror the read count onto the sounddevice
        return struct.pack("<h", amp) * blocksize, False


class _FakeSounddevice:
    def __init__(self, amps: list[int], read_hook=None) -> None:
        self.amps = amps
        self.read_hook = read_hook
        self.i = 0

    def RawInputStream(self, **kwargs):
        return _FakeRawInputStream(self, self.amps, self.read_hook)


class _FakeClock:
    def __init__(self, step: float = 0.001) -> None:
        self.t = 0.0
        self.step = step

    def __call__(self) -> float:
        self.t += self.step
        return self.t


def _record_with(amps, clock_step: float):
    listener = OfflineListener()
    clock = _FakeClock(clock_step)
    fake_sd = _FakeSounddevice(amps)
    with mock.patch.object(audio_loop, "sounddevice", fake_sd), mock.patch.object(
        audio_loop, "time", SimpleNamespace(time=clock)
    ):
        frames = listener._record()
    return frames, fake_sd


class RecorderTests(unittest.TestCase):
    def test_constants(self):
        self.assertEqual(audio_loop.MAX_RECORD_SECONDS, 4.0)
        self.assertEqual(audio_loop.SILENCE_STOP_BLOCKS, max(1, int(1.0 / audio_loop.BLOCK_SECONDS)))
        self.assertEqual(OfflineListener._rms(b"\x00\x00" * 100), 0.0)
        self.assertGreater(OfflineListener._rms(struct.pack("<h", 10000) * 100), 0.1)

    def test_stops_on_silence_after_speech(self):
        # 5 loud blocks then a long run of silence: the VAD must stop early
        # (well before the silence and well before the 4s cap).
        frames, fake = _record_with([10000] * 5 + [0] * 500, clock_step=0.001)
        self.assertIsNotNone(frames)
        self.assertLess(fake.i, 100)  # stopped by the VAD, not the cap/silence run
        self.assertGreaterEqual(len(frames), 5 * 2 * 800)  # captured the speech
        self.assertLess(len(frames), 500 * 2 * 800)  # did not record all the silence

    def test_hard_caps_at_max_duration(self):
        # Only loud audio and a fast-advancing clock: the 4s cap must end the
        # recording long before the (huge) utterance list is exhausted.
        frames, fake = _record_with([10000] * 100000, clock_step=1.0)
        self.assertIsNotNone(frames)
        self.assertLess(fake.i, 20)  # capped, not 100000
        # Every read was loud, so every frame was appended (no silent break).
        self.assertEqual(len(frames), fake.i * 2 * 800)

    def test_no_speech_returns_none(self):
        frames, _fake = _record_with([0] * 100000, clock_step=1.0)
        self.assertIsNone(frames)


class FallbackTests(unittest.TestCase):
    def _no_asr(self):
        return (
            mock.patch.object(audio_loop, "faster_whisper", None),
            mock.patch.object(audio_loop, "sherpa_onnx", None),
        )

    def test_listen_once_falls_back_to_input_when_whisper_missing(self):
        listener = OfflineListener(use_mic=True)
        p1, p2 = self._no_asr()
        with p1, p2, mock.patch("builtins.input", return_value="typed text"):
            self.assertEqual(listener.listen_once("> "), "typed text")

    def test_listen_mic_once_empty_when_unavailable(self):
        listener = OfflineListener(use_mic=True)
        p1, p2 = self._no_asr()
        with p1, p2:
            self.assertEqual(listener.listen_mic_once(), "")

    def test_listen_once_without_use_mic_uses_input(self):
        listener = OfflineListener(use_mic=False)
        with mock.patch("builtins.input", return_value="typed without mic"):
            self.assertEqual(listener.listen_once("> "), "typed without mic")



class MicUnavailableTests(unittest.TestCase):
    def test_voice_reports_unavailable_mic_and_points_to_typing(self):
        with TemporaryDirectory() as tmp:
            app = OmniVoiceApp(
                data_dir=tmp, remote=FakeRemote(), speaker=FakeSpeaker()
            )
            controller = OmniVoiceHudController(
                app=app, listener=_UnavailableListener(), mic_on=True
            )
            view = controller._voice_iteration()
            self.assertTrue(view.get("_no_speech"))
            self.assertIn("available nahi", view["message"])
            # Nothing was captured or executed.
            self.assertEqual(controller.app.khata.get_summary()["total_entries"], 0)


if __name__ == "__main__":
    unittest.main()
