"""Part 7: macro replay, voice-note ingest, and the on-device bridge client.

The macro and ingest tests use a FakeRemote and a temp inbox; the bridge test
runs a real loopback ``http.server`` implementing the same protocol as the
Kotlin service. No adb device, USB, or screen is involved.
"""

from __future__ import annotations

import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory

from omnivoice_py.brain_bridge import BrainBridge
from omnivoice_py.remote.android_ondevice_remote import AndroidOnDeviceRemote
from omnivoice_py.remote.android_remote import AndroidAdbRemote
from omnivoice_py.remote.base import GUARD_DENIED, DeviceRemote, UiButton, UiSnapshot
from omnivoice_py.remote.desktop_remote import get_remote_for_os
from omnivoice_py.remote.macro_recorder import MacroRecorder
from omnivoice_py.voice.voice_note_ingestor import VoiceNoteIngestor

REPO_ROOT = Path(__file__).resolve().parents[2]
RUST_CLI = REPO_ROOT / "omnivoice-core" / "target" / "release" / "omnivoice_cli"
HAVE_RUST_CLI = RUST_CLI.is_file()


class FakeRemote(DeviceRemote):
    """In-memory device that records opens, clicks, and typing."""

    def __init__(self, buttons=()):
        self.buttons = list(buttons)
        self.opened: list[str] = []
        self.clicks: list[str] = []
        self.typed: list[str] = []

    def get_ui_snapshot(self) -> UiSnapshot:
        return UiSnapshot("FakeApp", "Fake Window", list(self.buttons), ["fake text"])

    def open_app(self, app_name: str) -> tuple[bool, str]:
        self.opened.append(app_name)
        return True, f"opened {app_name}"

    def verify_button_exists(self, app_name: str, button_label: str) -> bool:
        return any(button.label == button_label for button in self.buttons)

    def _dispatch_click(self, app_name: str, button_label: str) -> tuple[bool, str]:
        self.clicks.append(button_label)
        return True, f"clicked {button_label}"

    def type_text(self, text: str) -> tuple[bool, str]:
        self.typed.append(text)
        return True, f"typed {text}"


class MacroRecorderTests(unittest.TestCase):
    def test_record_and_replay_with_placeholder(self) -> None:
        with TemporaryDirectory() as tmp:
            store = Path(tmp) / "macros.json"
            recorder = MacroRecorder(store)
            recorder.start_recording("whatsapp_reply")
            recorder.record_step("open_app", "WhatsApp")
            recorder.record_step("click", "{customer} chat")
            macro = recorder.stop_and_save()

            self.assertEqual(macro["name"], "whatsapp_reply")
            self.assertEqual(len(macro["steps"]), 2)

            remote = FakeRemote(buttons=[UiButton("ramech-chat", "Ramesh chat")])
            results = recorder.replay_macro("whatsapp_reply", remote, {"customer": "Ramesh"})

            self.assertTrue(all(ok for ok, _ in results), results)
            self.assertEqual(remote.opened, ["WhatsApp"])
            self.assertEqual(remote.clicks, ["Ramesh chat"])

            saved = json.loads(store.read_text(encoding="utf-8"))
            self.assertIn("whatsapp_reply", saved["macros"])
            self.assertEqual(recorder.list_macros(), ["whatsapp_reply"])

    def test_replay_stops_when_click_guard_fails(self) -> None:
        with TemporaryDirectory() as tmp:
            recorder = MacroRecorder(Path(tmp) / "macros.json")
            recorder.start_recording("guard")
            recorder.record_step("click", "OK")
            recorder.record_step("click", "Save")
            recorder.record_step("click", "Delete")
            recorder.stop_and_save()

            # "Save" is not on the screen, so it is refused and the replay must
            # stop before "Delete" runs.
            remote = FakeRemote(buttons=[UiButton("ok", "OK")])
            results = recorder.replay_macro("guard", remote)

            self.assertEqual(len(results), 2)
            self.assertTrue(results[0][0])
            self.assertFalse(results[1][0])
            self.assertIn("guard", results[1][1].lower())
            self.assertEqual(remote.clicks, ["OK"])

    def test_replay_unknown_macro_returns_failure(self) -> None:
        with TemporaryDirectory() as tmp:
            recorder = MacroRecorder(Path(tmp) / "macros.json")
            results = recorder.replay_macro("missing", FakeRemote())
            self.assertEqual(len(results), 1)
            self.assertFalse(results[0][0])
            self.assertIn("not found", results[0][1])

    def test_replay_substitutes_placeholders_in_values(self) -> None:
        with TemporaryDirectory() as tmp:
            recorder = MacroRecorder(Path(tmp) / "macros.json")
            recorder.start_recording("compose")
            recorder.record_step("type", "", "hello {customer}")
            recorder.stop_and_save()

            remote = FakeRemote()
            results = recorder.replay_macro("compose", remote, {"customer": "Ramesh"})
            self.assertTrue(all(ok for ok, _ in results), results)
            self.assertEqual(remote.typed, ["hello Ramesh"])


class VoiceNoteIngestorTests(unittest.TestCase):
    def test_scan_pending_skips_processed_and_unknown_suffixes(self) -> None:
        with TemporaryDirectory() as tmp:
            inbox = Path(tmp)
            (inbox / "a.txt").write_text("one", encoding="utf-8")
            (inbox / "b.wav").write_bytes(b"RIFF")
            (inbox / "c.txt.processed").write_text("done", encoding="utf-8")
            (inbox / "note.md").write_text("ignore", encoding="utf-8")

            ingestor = VoiceNoteIngestor(inbox)
            self.assertEqual(
                [path.name for path in ingestor.scan_pending()],
                ["a.txt", "b.wav"],
            )

    def test_ingest_txt_note_into_khata_confirmation(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            inbox = root / "inbox"
            inbox.mkdir()
            note = inbox / "voice_note.txt"
            note.write_text(
                "2 kilo cheeni 90 rupaye Ramesh ke khate mein likho",
                encoding="utf-8",
            )

            ingestor = VoiceNoteIngestor(inbox)
            self.assertEqual(len(ingestor.scan_pending()), 1)

            brain = BrainBridge(root / "memory.db")
            payload = ingestor.ingest_next(brain)

            self.assertIsNotNone(payload)
            self.assertEqual(payload["action_domain"], "document_excel")
            self.assertTrue(payload["pending"])
            self.assertTrue(payload["requires_confirmation"])
            self.assertEqual(payload["source"], str(note))
            self.assertIn("90", payload["summary"])
            self.assertTrue(note.with_name("voice_note.txt.processed").exists())
            self.assertFalse(note.exists())
            self.assertEqual(ingestor.scan_pending(), [])

            if HAVE_RUST_CLI:
                self.assertEqual(payload["parameters"]["amount"], "90")
                self.assertEqual(payload["parameters"]["customer"], "Ramesh")
                self.assertEqual(payload["parameters"]["item"], "cheeni")
                self.assertIn("90", payload["summary"])
                self.assertIn("Ramesh", payload["summary"])

    def test_ingest_is_ordered_and_leaves_other_notes(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            inbox = root / "inbox"
            inbox.mkdir()
            first = inbox / "a_first.txt"
            second = inbox / "b_second.txt"
            first.write_text("cheeni 50 rupaye Ramesh ke khate mein likho", encoding="utf-8")
            second.write_text("doodh 60 rupaye Sunita ke khate mein likho", encoding="utf-8")

            ingestor = VoiceNoteIngestor(inbox)
            brain = BrainBridge(root / "memory.db")
            payload = ingestor.ingest_next(brain)

            self.assertEqual(payload["source"], str(first))
            self.assertTrue(first.with_name("a_first.txt.processed").exists())
            self.assertTrue(second.exists())
            self.assertEqual([path.name for path in ingestor.scan_pending()], ["b_second.txt"])

    def test_ingest_next_returns_none_when_empty(self) -> None:
        with TemporaryDirectory() as tmp:
            ingestor = VoiceNoteIngestor(Path(tmp) / "missing")
            self.assertIsNone(ingestor.ingest_next(BrainBridge(Path(tmp) / "memory.db")))

    def test_untranscribable_note_stays_pending(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            inbox = root / "inbox"
            inbox.mkdir()
            note = inbox / "silence.txt"
            note.write_text("   \n", encoding="utf-8")

            ingestor = VoiceNoteIngestor(inbox)
            payload = ingestor.ingest_next(BrainBridge(root / "memory.db"))

            self.assertIsNotNone(payload)
            self.assertFalse(payload["ok"])
            self.assertFalse(payload["pending"])
            # Nothing was parsed, so the note stays for a retry rather than
            # being silently discarded.
            self.assertTrue(note.exists())
            self.assertEqual(ingestor.scan_pending(), [note])


# ------------------------------------------------------------------ mock bridge


class _BridgeState:
    def __init__(self) -> None:
        self.clicks: list[str] = []
        self.typed: list[str] = []
        self.opened: list[str] = []
        self.deny_verify = False
        self.deny_click = False
        self.buttons = [UiButton("ok", "OK")]
        self.texts = ["Total: 450"]


class _BridgeHandler(BaseHTTPRequestHandler):
    def log_message(self, *args: object) -> None:
        pass

    def _send(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path.split("?")[0] != "/snapshot":
            self._send({"ok": False, "error": "not found"}, 404)
            return
        state = self.server.state  # type: ignore[attr-defined]
        buttons = [
            {
                "id": button.id,
                "label": button.label,
                "clickable": button.clickable,
                "editable": button.editable,
            }
            for button in state.buttons
        ]
        self._send(
            {
                "app_name": "com.example.app",
                "window_title": "Test App",
                "buttons": buttons,
                "texts": list(state.texts),
            }
        )

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", 0) or 0)
        raw = self.rfile.read(length) if length else b"{}"
        try:
            payload = json.loads(raw or b"{}")
        except json.JSONDecodeError:
            self._send({"ok": False, "error": "invalid json"}, 400)
            return

        path = self.path.split("?")[0]
        state = self.server.state  # type: ignore[attr-defined]

        if path == "/verify":
            if state.deny_verify:
                self._send({"ok": False, "message": "target not found"})
            else:
                self._send({"ok": True, "message": "found"})
        elif path == "/click":
            if state.deny_click:
                self._send({"ok": False, "message": "click failed"})
            else:
                state.clicks.append(str(payload.get("label")))
                self._send({"ok": True, "message": f"clicked {payload.get('label')}"})
        elif path == "/type":
            state.typed.append(str(payload.get("text")))
            self._send({"ok": True, "message": "typed"})
        elif path == "/open":
            state.opened.append(str(payload.get("app")))
            self._send({"ok": True, "message": "opened"})
        else:
            self._send({"ok": False, "error": "not found"}, 404)


class _MockBridge:
    def __init__(self) -> None:
        self.state = _BridgeState()
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), _BridgeHandler)
        self.httpd.state = self.state  # type: ignore[attr-defined]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        self.base_url = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()

    def __enter__(self) -> _MockBridge:  # noqa: PYI034 - typing.Self is py3.11+
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class OnDeviceRemoteTests(unittest.TestCase):
    def test_snapshot_click_and_type(self) -> None:
        with _MockBridge() as bridge:
            remote = AndroidOnDeviceRemote(bridge.base_url)

            snapshot = remote.get_ui_snapshot()
            self.assertEqual(snapshot.app_name, "com.example.app")
            self.assertEqual(snapshot.window_title, "Test App")
            self.assertTrue(any(button.label == "OK" for button in snapshot.buttons))
            self.assertIn("Total: 450", snapshot.texts)

            ok, message = remote.safe_click("OK")
            self.assertTrue(ok, message)
            self.assertEqual(bridge.state.clicks, ["OK"])

            ok, message = remote.type_text("hello")
            self.assertTrue(ok, message)
            self.assertEqual(bridge.state.typed, ["hello"])

    def test_safe_click_guard_denies_without_clicking(self) -> None:
        with _MockBridge() as bridge:
            bridge.state.deny_verify = True
            remote = AndroidOnDeviceRemote(bridge.base_url)

            ok, message = remote.safe_click("OK")
            self.assertFalse(ok)
            self.assertEqual(message, GUARD_DENIED)
            self.assertEqual(bridge.state.clicks, [])

    def test_unreachable_bridge_reports_error(self) -> None:
        remote = AndroidOnDeviceRemote("http://127.0.0.1:1")

        snapshot = remote.get_ui_snapshot()
        self.assertTrue(snapshot.error)

        ok, message = remote.safe_click("OK")
        self.assertFalse(ok)
        self.assertIn("guard", message.lower())

    def test_factory_registers_android_local(self) -> None:
        local = get_remote_for_os("android_local")
        self.assertIsInstance(local, AndroidOnDeviceRemote)
        self.assertIsInstance(get_remote_for_os("adb"), AndroidAdbRemote)

    def test_app_wires_android_local_target(self) -> None:
        from omnivoice_py.app import OmniVoiceApp, build_parser
        from omnivoice_py.ui.hud_app import TARGET_CHOICES

        with TemporaryDirectory() as tmp:
            app = OmniVoiceApp(target_os="android_local", data_dir=tmp)
            self.assertIsInstance(app.remote, AndroidOnDeviceRemote)

        args = build_parser().parse_args(["--target", "android_local"])
        self.assertEqual(args.target, "android_local")
        self.assertIn("android_local", TARGET_CHOICES)


class _FailingOpenRemote(DeviceRemote):
    """Remote that cannot launch anything, for the failure path."""

    def __init__(self) -> None:
        self.opened: list[str] = []

    def get_ui_snapshot(self) -> UiSnapshot:
        return UiSnapshot("FakeApp", "Fake Window", [], [])

    def open_app(self, app_name: str) -> tuple[bool, str]:
        self.opened.append(app_name)
        return False, f"could not open {app_name}"

    def verify_button_exists(self, app_name: str, button_label: str) -> bool:
        return False

    def _dispatch_click(self, app_name: str, button_label: str) -> tuple[bool, str]:
        return False, "click denied"

    def type_text(self, text: str) -> tuple[bool, str]:
        return False, "type denied"


class _SilentSpeaker:
    def speak(self, text: str, block: bool = False) -> bool:
        return True


class FailingRemoteReportingTests(unittest.TestCase):
    def test_failed_open_app_is_not_reported_as_executed(self) -> None:
        from omnivoice_py.app import OmniVoiceApp

        with TemporaryDirectory() as tmp:
            remote = _FailingOpenRemote()
            app = OmniVoiceApp(
                data_dir=tmp,
                remote=remote,
                speaker=_SilentSpeaker(),
                brain=BrainBridge(Path(tmp), use_rust=False),
            )

            view = app.handle_turn("notes app kholo")

            self.assertFalse(view["ok"], view)
            self.assertFalse(view["executed"], view)
            self.assertEqual(view["spoken"], "Action poora nahi ho paya")
            self.assertEqual(remote.opened, ["notes"])


if __name__ == "__main__":
    unittest.main()