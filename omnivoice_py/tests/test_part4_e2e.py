"""End-to-end Part 4 coverage: one session, brain + remote + docs + voice.

Runs headless: a FakeRemote stands in for the OS, and a FakeSpeaker records
what the agent would have said, so no audio hardware or UI is needed.
"""

from __future__ import annotations

import json
import sqlite3
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from omnivoice_py.app import OmniVoiceApp
from omnivoice_py.remote.base import DeviceRemote, UiButton, UiSnapshot
from omnivoice_py.voice.audio_loop import check_asr_confidence


class FakeRemote(DeviceRemote):
    """Records clicks/typing instead of touching the desktop."""

    def __init__(self, buttons=None, texts=None):
        self._buttons = list(buttons or [])
        self._texts = list(texts or [])
        self.clicks = []
        self.typed = []
        self.opened = []

    def get_ui_snapshot(self) -> UiSnapshot:
        return UiSnapshot("FakeApp", "Test Window", list(self._buttons), list(self._texts))

    def open_app(self, app_name: str):
        self.opened.append(app_name)
        return True, f"opened {app_name}"

    def verify_button_exists(self, app_name: str, button_label: str) -> bool:
        return any(button.label == button_label for button in self._buttons)

    def _dispatch_click(self, app_name: str, button_label: str):
        self.clicks.append(button_label)
        if button_label:
            self._texts.append(f"Clicked {button_label}")
        return True, f"clicked {button_label}"

    def type_text(self, text: str):
        self.typed.append(text)
        return True, f"typed {len(text)} characters"


class FakeSpeaker:
    def __init__(self):
        self.spoken = []

    def speak(self, text: str, block: bool = False) -> bool:
        self.spoken.append(text)
        return True


class KhataFlowTests(unittest.TestCase):
    def test_khata_correct_confirm_execute_undo(self):
        with TemporaryDirectory() as tmp:
            remote = FakeRemote()
            speaker = FakeSpeaker()
            app = OmniVoiceApp(data_dir=tmp, remote=remote, speaker=speaker)

            first = app.handle_turn("char sau bees ka udhaar likho")
            self.assertTrue(first["pending"], first)
            self.assertFalse(first["executed"])
            self.assertEqual(first["action_domain"], "document_excel")
            self.assertEqual(first["parameters"].get("amount"), "420")
            self.assertTrue(first["requires_confirmation"])
            self.assertEqual(app.khata.get_summary()["total_entries"], 0)
            self.assertFalse(Path(tmp, "receipts").exists())

            corrected = app.handle_turn("420 nahi, 450 likho")
            self.assertTrue(corrected["pending"], corrected)
            self.assertFalse(corrected["executed"])
            self.assertEqual(corrected["parameters"].get("amount"), "450")

            confirmed = app.handle_turn("haan")
            self.assertTrue(confirmed["ok"], confirmed)
            self.assertTrue(confirmed["executed"], confirmed)
            self.assertEqual(confirmed["action_domain"], "document_excel")
            self.assertAlmostEqual(float(confirmed["data"]["amount"]), 450.0)
            self.assertTrue(confirmed["data"]["undo_available"])

            receipt = Path(confirmed["data"]["receipt_path"])
            self.assertTrue(receipt.exists(), receipt)
            self.assertGreater(receipt.stat().st_size, 0)
            self.assertEqual(receipt.read_bytes()[:5], b"%PDF-")

            self.assertEqual(app.khata.get_summary()["total_entries"], 1)
            self.assertAlmostEqual(app.khata.get_summary()["credit_total"], 450.0)

            with sqlite3.connect(app.brain.db_path) as conn:
                rows = conn.execute("SELECT utterance FROM learned_corrections").fetchall()
            self.assertTrue(any("450" in str(row[0]) for row in rows), rows)

            undone = app.handle_turn("undo")
            self.assertTrue(undone["executed"], undone)
            self.assertEqual(app.khata.get_summary()["total_entries"], 0)

    def test_no_cancels_pending(self):
        with TemporaryDirectory() as tmp:
            app = OmniVoiceApp(data_dir=tmp, remote=FakeRemote(), speaker=FakeSpeaker())
            app.handle_turn("char sau bees ka udhaar likho")
            result = app.handle_turn("no")
            self.assertTrue(result["cancelled"], result)
            self.assertEqual(app.khata.get_summary()["total_entries"], 0)

    def test_bare_confirmation_without_pending_is_clear(self):
        with TemporaryDirectory() as tmp:
            app = OmniVoiceApp(data_dir=tmp, remote=FakeRemote(), speaker=FakeSpeaker())
            for word in ("yes", "confirm", "no", "cancel"):
                result = app.handle_turn(word)
                self.assertFalse(result["executed"], result)
                self.assertFalse(result["pending"], result)
                self.assertFalse(result["cancelled"], result)
                self.assertEqual(result["message"], "No pending action to confirm.")
                self.assertEqual(result["spoken"], "No pending action to confirm.")
                self.assertEqual(result["action_domain"], "clarify")
                self.assertNotIn("Samajh nahi aaya", result["message"])

    def test_pending_yes_confirms(self):
        with TemporaryDirectory() as tmp:
            app = OmniVoiceApp(data_dir=tmp, remote=FakeRemote(), speaker=FakeSpeaker())
            self.assertTrue(app.handle_turn("char sau bees ka udhaar likho")["pending"])
            confirmed = app.handle_turn("yes")
            self.assertTrue(confirmed["executed"], confirmed)
            self.assertEqual(confirmed["action_domain"], "document_excel")


class ExplainScreenTests(unittest.TestCase):
    def test_explain_screen_returns_visible_context(self):
        with TemporaryDirectory() as tmp:
            remote = FakeRemote(
                buttons=[UiButton("ok", "OK"), UiButton("cancel", "Cancel")],
                texts=["Total: 450", "Date: today"],
            )
            app = OmniVoiceApp(data_dir=tmp, remote=remote, speaker=FakeSpeaker())

            result = app.handle_turn("Yeh kya likha hai, samjhao")
            self.assertTrue(result["executed"], result)
            self.assertEqual(result["action_domain"], "explain_screen")

            context = result["data"]["context"]
            self.assertIn("OK", context["clickable_actions"])
            self.assertIn("Cancel", context["clickable_actions"])
            self.assertIn("Total: 450", " ".join(context["visible_text_sample"]))
            self.assertTrue(app.speaker.spoken)


class NewsBriefTests(unittest.TestCase):
    def test_news_brief_uses_offline_cache(self):
        now = int(time.time())
        article = {
            "topic": "cricket",
            "title": "India won the match",
            "link": "https://example.invalid/story",
            "fetched_at": now - 120,
            "expires_at": now + 3600,
        }
        with TemporaryDirectory() as tmp:
            Path(tmp, "news_cache.json").write_text(
                json.dumps({"topics": {"cricket": 2}, "articles": [article]}),
                encoding="utf-8",
            )
            app = OmniVoiceApp(data_dir=tmp, remote=FakeRemote(), speaker=FakeSpeaker())

            result = app.handle_turn("Aaj ki news sunao")
            self.assertTrue(result["executed"], result)
            self.assertEqual(result["action_domain"], "news_brief")
            self.assertIn("India won the match", result["data"]["briefing"])
            self.assertTrue(app.speaker.spoken)


class RoutingTests(unittest.TestCase):
    def test_remote_click_requires_confirmation_then_executes(self):
        with TemporaryDirectory() as tmp:
            remote = FakeRemote(buttons=[UiButton("ok", "OK")])
            app = OmniVoiceApp(data_dir=tmp, remote=remote, speaker=FakeSpeaker())

            pending = app.handle_turn("click ok")
            self.assertTrue(pending["pending"], pending)
            self.assertEqual(pending["action_domain"], "remote_click")
            self.assertTrue(pending["requires_confirmation"])
            self.assertEqual(remote.clicks, [])

            done = app.handle_turn("haan")
            self.assertTrue(done["executed"], done)
            self.assertEqual(remote.clicks, ["OK"])

    def test_type_text_routes_to_remote(self):
        with TemporaryDirectory() as tmp:
            remote = FakeRemote()
            app = OmniVoiceApp(data_dir=tmp, remote=remote, speaker=FakeSpeaker())

            result = app.handle_turn("type hello world")
            self.assertTrue(result["executed"], result)
            self.assertEqual(result["action_domain"], "type_text")
            self.assertEqual(remote.typed, ["hello world"])


class SafetyTests(unittest.TestCase):
    def test_low_confidence_garbage_clarifies_without_side_effects(self):
        with TemporaryDirectory() as tmp:
            remote = FakeRemote(buttons=[UiButton("ok", "OK")])
            app = OmniVoiceApp(data_dir=tmp, remote=remote, speaker=FakeSpeaker())
            before = app.khata.get_summary()

            result = app.handle_turn("asdf qwer zzzz xyzzy")
            # Low-confidence random garbage clarifies (never the voice-noise
            # message) and executes nothing.
            self.assertTrue(result["ok"], result)
            self.assertFalse(result["executed"])
            self.assertFalse(result["blocked"])
            self.assertEqual(result["action_domain"], "clarify")
            self.assertTrue(result.get("needs_clarification"))
            self.assertNotIn("Awaaz saaf nahi aayi", result.get("message", ""))
            self.assertEqual(remote.clicks, [])
            self.assertEqual(app.khata.get_summary(), before)
            self.assertFalse(Path(tmp, "receipts").exists())

    def test_confidence_gate_rejects_noisy_audio(self):
        ok, message = check_asr_confidence("hello", 0.5)
        self.assertFalse(ok)
        self.assertIn("shor kam", message)
        self.assertTrue(check_asr_confidence("hello", 0.9)[0])


if __name__ == "__main__":
    unittest.main()