"""Part 5: the compiled Rust CLI wiring and the headless HUD controller.

Run with the usual discovery command. The CLI tests skip themselves when the
release binary has not been built; everything else runs anywhere, including a
machine with no display server.
"""

from __future__ import annotations

import json
import sqlite3
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from omnivoice_py.app import OmniVoiceApp
from omnivoice_py.brain_bridge import BrainBridge
from omnivoice_py.remote.base import DeviceRemote, UiButton, UiSnapshot
from omnivoice_py.ui.hud_app import OmniVoiceHudController

REPO_ROOT = Path(__file__).resolve().parents[2]
CLI = REPO_ROOT / "omnivoice-core" / "target" / "release" / "omnivoice_cli"
HAVE_CLI = CLI.is_file()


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
        return any(button.label == button_label for button in self.get_ui_snapshot().buttons)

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


@unittest.skipUnless(HAVE_CLI, "omnivoice_cli not built (run cargo build --release in omnivoice-core)")
class RustCliTests(unittest.TestCase):
    def _run_cli(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [str(CLI), *args], capture_output=True, text=True, timeout=30
        )

    def test_cli_parse_emits_baton(self):
        with TemporaryDirectory() as tmp:
            result = self._run_cli("--db", str(Path(tmp) / "vault.db"), "--parse", "char sau bees ka udhaar likho")
            self.assertEqual(result.returncode, 0, result.stderr)
            baton = json.loads(result.stdout)
            step = baton["steps"][0]
            self.assertEqual(step["action_domain"], "document_excel")
            self.assertEqual(step["parameters"]["amount"], "420")
            self.assertTrue(step["requires_confirmation"])
            self.assertEqual(baton["version"], 1)

    def test_cli_correct_updates_and_persists(self):
        with TemporaryDirectory() as tmp:
            db = Path(tmp) / "vault.db"
            parsed = self._run_cli("--db", str(db), "--parse", "char sau bees ka udhaar likho")
            self.assertEqual(parsed.returncode, 0, parsed.stderr)
            baton = parsed.stdout

            corrected = self._run_cli(
                "--db",
                str(db),
                "--correct",
                "char sau bees ka udhaar likho",
                "--baton",
                baton,
                "--fix",
                "420 nahi, 450 likho",
            )
            self.assertEqual(corrected.returncode, 0, corrected.stderr)
            step = json.loads(corrected.stdout)["steps"][0]
            self.assertEqual(step["parameters"]["amount"], "450")
            self.assertEqual(step["parameters"]["entry"], "450 ka udhaar likho")

            with sqlite3.connect(db) as conn:
                stored = conn.execute("SELECT utterance FROM learned_corrections").fetchall()
            self.assertIn(("420 nahi, 450 likho",), stored)

    def test_cli_admit_reports_budget_and_k(self):
        roomy = self._run_cli("--admit", "16384", "800", "400")
        self.assertEqual(roomy.returncode, 0, roomy.stderr)
        payload = json.loads(roomy.stdout)
        self.assertIn("admitted", payload)
        self.assertIn("k", payload)
        self.assertIs(payload["admitted"], True)
        self.assertGreaterEqual(payload["k"], 1)

        tight = self._run_cli("--admit", "2048", "800", "400")
        self.assertEqual(tight.returncode, 0, tight.stderr)
        self.assertIs(json.loads(tight.stdout)["admitted"], False)

    def test_bridge_uses_cli_and_parses_valid_json(self):
        with TemporaryDirectory() as tmp:
            bridge = BrainBridge(Path(tmp))
            self.assertEqual(bridge.cli_path, str(CLI))
            intent = bridge.parse_command("char sau bees ka udhaar likho")
            self.assertEqual(bridge.last_backend, "rust")
            self.assertEqual(intent["action_domain"], "document_excel")
            self.assertEqual(intent["parameters"]["amount"], "420")
            self.assertTrue(intent["requires_confirmation"])
            self.assertEqual(
                set(intent),
                {"action_domain", "target", "parameters", "confidence", "requires_confirmation", "summary"},
            )

    def test_bridge_correction_through_cli(self):
        with TemporaryDirectory() as tmp:
            bridge = BrainBridge(Path(tmp))
            intent = bridge.parse_command("char sau bees ka udhaar likho")
            updated = bridge.apply_correction(
                "char sau bees ka udhaar likho", intent, "420 nahi, 450 likho"
            )
            self.assertEqual(updated["parameters"]["amount"], "450")
            self.assertTrue(updated["corrected"])
            with sqlite3.connect(bridge.db_path) as conn:
                stored = conn.execute("SELECT utterance FROM learned_corrections").fetchall()
            self.assertIn(("420 nahi, 450 likho",), stored)

    def test_bridge_falls_back_when_cli_fails(self):
        with TemporaryDirectory() as tmp:
            broken = Path(tmp) / "broken_cli.sh"
            broken.write_text("#!/bin/sh\nexit 1\n")
            broken.chmod(0o755)
            bridge = BrainBridge(Path(tmp), binary=str(broken))
            self.assertEqual(bridge.cli_path, str(broken))
            intent = bridge.parse_command("char sau bees ka udhaar likho")
            self.assertEqual(bridge.last_backend, "python")
            self.assertEqual(intent["parameters"]["amount"], "420")

    def test_type_and_delegate_stay_on_python_shim(self):
        with TemporaryDirectory() as tmp:
            bridge = BrainBridge(Path(tmp))
            typed = bridge.parse_command("type hello world")
            self.assertEqual(typed["action_domain"], "type_text")
            self.assertEqual(bridge.last_backend, "python-shim")

            delegated = bridge.parse_command("open notes and type hello")
            self.assertEqual(delegated["action_domain"], "open_app")
            self.assertEqual(delegated["parameters"]["prompt"], "hello")


class HudControllerTests(unittest.TestCase):
    def _build(self, tmp: str):
        remote = FakeRemote()
        speaker = FakeSpeaker()
        app = OmniVoiceApp(data_dir=tmp, remote=remote, speaker=speaker)
        return OmniVoiceHudController(app=app), remote, speaker

    def test_khata_confirm_receipt_undo_without_display(self):
        with TemporaryDirectory() as tmp:
            controller, _remote, speaker = self._build(tmp)

            view = controller.submit("char sau bees ka udhaar likho")
            self.assertTrue(view["pending"], view)
            self.assertFalse(view["executed"])
            self.assertEqual(controller.app.khata.get_summary()["total_entries"], 0)

            view = controller.submit("420 nahi, 450 likho")
            self.assertTrue(view["pending"], view)
            self.assertIn("450", view["action_json"])

            view = controller.confirm()
            self.assertTrue(view["executed"], view)
            self.assertTrue(view["pending"] is False)
            self.assertTrue(speaker.spoken)

            summary = controller.app.khata.get_summary()
            self.assertEqual(summary["total_entries"], 1)
            self.assertAlmostEqual(summary["credit_total"], 450.0)

            receipts = list((Path(tmp) / "receipts").glob("*.pdf"))
            self.assertEqual(len(receipts), 1)
            self.assertEqual(receipts[0].read_bytes()[:5], b"%PDF-")

            view = controller.submit("undo")
            self.assertTrue(view["executed"], view)
            self.assertEqual(controller.app.khata.get_summary()["total_entries"], 0)

    def test_vault_tags_and_explain_quick_action(self):
        with TemporaryDirectory() as tmp:
            controller, _remote, _speaker = self._build(tmp)

            view = controller.submit("my upi se 100 ka udhaar likho")
            self.assertTrue(view["pending"], view)
            self.assertTrue(any("my upi" in tag for tag in view["vault_tags"]), view["vault_tags"])

            # A pending confirmation owns the next turn, so clear it before a
            # different quick action; otherwise the app treats the new phrase
            # as a correction of the pending entry.
            controller.cancel()

            view = controller.quick_action("explain")
            self.assertTrue(view["executed"], view)
            self.assertEqual(view["intent"]["action_domain"], "explain_screen")
            self.assertIn("FakeApp", view["message"])

    def test_cancel_discards_pending(self):
        with TemporaryDirectory() as tmp:
            controller, _remote, _speaker = self._build(tmp)
            controller.submit("char sau bees ka udhaar likho")
            view = controller.cancel()
            self.assertFalse(view["pending"])
            self.assertFalse(view["executed"])
            self.assertEqual(controller.app.khata.get_summary()["total_entries"], 0)


if __name__ == "__main__":
    unittest.main()