"""Part 9: full Mac control.

Covers the new brain domains (``browser_search``, ``open_url``,
``system_control``) and multi-step compound intents, plus the real
``MacOsRemote`` adapters for URL opening (encoded query) and system control.

App-level tests use an in-memory ``RecordingRemote`` that mirrors
``MacOsRemote``'s new methods, so they are deterministic and need no
Accessibility permission. The adapter tests patch ``subprocess``/``osascript``
so they never touch a real browser, desktop, or volume.
"""

from __future__ import annotations

import subprocess
import unittest
import urllib.parse
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from omnivoice_py.app import OmniVoiceApp
from omnivoice_py.brain_bridge import BrainBridge
from omnivoice_py.remote import macos_remote
from omnivoice_py.remote.base import DeviceRemote, UiSnapshot


class RecordingRemote(DeviceRemote):
    """In-memory remote recording every new-method call for app-level tests."""

    def __init__(self) -> None:
        self.opened = []
        self.typed = []
        self.clicks = []
        self.browser_searches = []
        self.open_url_calls = []
        self.system_controls = []
        self.hotkeys = []

    def get_ui_snapshot(self) -> UiSnapshot:
        return UiSnapshot("FakeApp", "Fake Window", [], [])

    def open_app(self, app_name):
        self.opened.append(app_name)
        return True, f"opened {app_name}"

    def verify_button_exists(self, app_name, button_label):
        return False

    def _dispatch_click(self, app_name, button_label):
        self.clicks.append(button_label)
        return True, f"clicked {button_label}"

    def type_text(self, text):
        self.typed.append(text)
        return True, f"typed {text}"

    def open_url(self, url, browser="Google Chrome"):
        self.open_url_calls.append((url, browser))
        return True, f"opened {url} in {browser}"

    def browser_search(self, query, browser="Google Chrome"):
        self.browser_searches.append((query, browser))
        url = "https://www.google.com/search?q=" + urllib.parse.quote(query, safe="")
        return self.open_url(url, browser)

    def system_control(self, action):
        self.system_controls.append(action)
        return True, f"{action} ok"

    def press_hotkey(self, key, modifiers=None):
        self.hotkeys.append((key, modifiers))
        return True, f"pressed {key}"


class _SilentSpeaker:
    def speak(self, text, block=False):
        return True


def _make_app(remote, tmp):
    return OmniVoiceApp(
        data_dir=tmp,
        remote=remote,
        speaker=_SilentSpeaker(),
        brain=BrainBridge(Path(tmp), use_rust=False),
    )


def _fake_run(recorded):
    def _run(cmd, *args, **kwargs):
        recorded.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, "", "")

    return _run


class MultiStepMacControlTests(unittest.TestCase):
    def test_chrome_search_opens_encoded_google_query(self):
        """'Chrome mein Jammu weather search karo' -> browser_search -> open_url(encoded)."""
        recorded = []
        with TemporaryDirectory() as tmp, mock.patch.object(
            macos_remote, "_run_osascript", return_value=(0, "", "")
        ), mock.patch.object(
            macos_remote.subprocess, "run", side_effect=_fake_run(recorded)
        ):
            remote = macos_remote.MacOsRemote()
            app = _make_app(remote, tmp)
            result = app.handle_turn("Chrome mein Jammu weather search karo")
            self.assertTrue(result["ok"], result)
            self.assertEqual(result["action_domain"], "browser_search")
            opens = [c for c in recorded if c and c[0] == "open" and "-a" in c]
            self.assertTrue(opens, recorded)
            joined = " ".join(opens[0])
            self.assertIn("Google Chrome", joined)
            self.assertIn("https://www.google.com/search?q=Jammu%20weather", joined)

    def test_notes_compound_types_resolved_vault_alias(self):
        """'Notes kholo aur shop gst likho' -> open_app('Notes') then type the alias value."""
        with TemporaryDirectory() as tmp:
            remote = RecordingRemote()
            app = _make_app(remote, tmp)
            result = app.handle_turn("Notes kholo aur shop gst likho")
            self.assertTrue(result["ok"], result)
            self.assertEqual(remote.opened, ["notes"])
            self.assertEqual(remote.typed, ["29ABCDE1234F1Z5"])

    def test_awaaz_kam_karo_is_volume_down(self):
        with TemporaryDirectory() as tmp:
            remote = RecordingRemote()
            app = _make_app(remote, tmp)
            result = app.handle_turn("awaaz kam karo")
            self.assertTrue(result["ok"], result)
            self.assertEqual(result["action_domain"], "system_control")
            self.assertEqual(remote.system_controls, ["volume_down"])


class MacOsRemoteAdapterTests(unittest.TestCase):
    def test_browser_search_calls_open_url_with_encoded_query(self):
        recorded = []
        remote = macos_remote.MacOsRemote()
        with mock.patch.object(
            macos_remote.subprocess, "run", side_effect=_fake_run(recorded)
        ):
            ok, message = remote.browser_search("Jammu weather")
        self.assertTrue(ok, message)
        opens = [c for c in recorded if c and c[0] == "open" and "-a" in c]
        self.assertTrue(opens, recorded)
        self.assertIn("https://www.google.com/search?q=Jammu%20weather", " ".join(opens[0]))

    def test_system_control_dispatches_volume_and_screenshot(self):
        remote = macos_remote.MacOsRemote()
        with mock.patch.object(macos_remote, "_run_osascript", return_value=(0, "", "")) as osa:
            ok, message = remote.system_control("volume_down")
            self.assertTrue(ok, message)
            self.assertEqual(osa.call_count, 1)
            script = osa.call_args[0][0]
            self.assertIn("volume", script.lower())
            self.assertIn("10", script)

        with mock.patch.object(macos_remote, "_run_osascript", return_value=(0, "", "")):
            ok, message = remote.system_control("mute")
            self.assertTrue(ok, message)

        # screenshot shells out to screencapture, not osascript
        with mock.patch.object(macos_remote.subprocess, "run", side_effect=_fake_run([])):
            ok, message = remote.system_control("screenshot")
        self.assertTrue(ok, message)
        self.assertIn("omnivoice_shot.png", message)


class MacOsRemoteSnapshotTests(unittest.TestCase):
    def test_sparse_buttons_enrich_with_menu_toolbar_textfields(self):
        """When the button walk is sparse, pull in toolbar/menu items and text fields."""
        main = "APP\tSafari\nWIN\tTest Window\nB\tBack\nT\tHello\n"
        enrich = "W\tReload\nM\tFile\nF\tSearch query\n"

        def fake_run(script, timeout=20.0):
            if "toolbar item" in script:
                return 0, enrich, ""
            return 0, main, ""

        remote = macos_remote.MacOsRemote()
        with mock.patch.object(macos_remote, "_run_osascript", side_effect=fake_run):
            snapshot = remote.get_ui_snapshot()

        labels = [button.label for button in snapshot.buttons]
        self.assertIn("Back", labels)
        self.assertIn("Reload", labels)  # toolbar item -> button
        self.assertIn("File", labels)  # menu-bar item -> button
        self.assertIn("Hello", snapshot.texts)
        self.assertIn("Search query", snapshot.texts)  # text field -> text


if __name__ == "__main__":
    unittest.main()