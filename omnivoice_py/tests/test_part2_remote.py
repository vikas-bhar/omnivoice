"""Part 2 acceptance tests for the remote layer.

No real device and no real screen are touched: the click-guard and delegation
tests use a FakeRemote, and the Android test feeds a captured uiautomator dump
to the parser.
"""

import sys
import unittest
from unittest import mock

from omnivoice_py.remote import macos_remote
from omnivoice_py.remote.android_remote import AndroidAdbRemote, _parse_hierarchy_xml
from omnivoice_py.remote.base import DeviceRemote, UiButton, UiSnapshot
from omnivoice_py.remote.delegator import delegate_to_app, explain_screen_context
from omnivoice_py.remote.desktop_remote import (
    LinuxRemote,
    MacOsRemote,
    WindowsRemote,
    get_remote_for_os,
)


class FakeRemote(DeviceRemote):
    """In-memory device that flips state when the OK button is tapped."""

    def __init__(
        self,
        buttons=(),
        texts=(),
        app="Notes",
        window="Untitled",
        popup=False,
    ):
        self._buttons = list(buttons)
        self._texts = list(texts)
        self._app = app
        self._window = window
        self._popup = popup
        self.clicks = []
        self.verify_calls = 0
        self.typed = []

    def get_ui_snapshot(self):
        if self._popup:
            return UiSnapshot(
                self._app,
                "Permission popup",
                [UiButton("cancel", "Cancel")],
                [],
            )
        return UiSnapshot(
            self._app, self._window, list(self._buttons), list(self._texts)
        )

    def open_app(self, app_name):
        return True, f"opened {app_name}"

    def verify_button_exists(self, app_name, button_label):
        self.verify_calls += 1
        return any(
            button.label == button_label
            for button in self.get_ui_snapshot().buttons
        )

    def _dispatch_click(self, app_name, button_label):
        self.clicks.append(button_label)
        if button_label == "OK":
            self._window = "After Click"
        return True, f"clicked {button_label}"

    def type_text(self, text):
        self.typed.append(text)
        return True, f"typed {len(text)} chars"


class SafeClickTests(unittest.TestCase):
    def test_safe_click_succeeds_and_detects_state_change(self):
        remote = FakeRemote(buttons=[UiButton("ok", "OK")], texts=["hello"])

        ok, msg = remote.safe_click("OK")

        self.assertTrue(ok)
        self.assertEqual(remote.clicks, ["OK"])
        self.assertEqual(remote.verify_calls, 1)
        self.assertIn("clicked OK", msg)
        self.assertTrue(msg.endswith("state_changed=True"))

    def test_safe_click_blocks_when_popup_removes_the_button(self):
        remote = FakeRemote(buttons=[UiButton("ok", "OK")], popup=True)

        ok, msg = remote.safe_click("OK")

        self.assertFalse(ok)
        self.assertEqual(remote.clicks, [])
        self.assertEqual(
            msg,
            "Blocked by pre-click guard: button missing or screen shifted",
        )


class ExplainScreenTests(unittest.TestCase):
    def test_explain_screen_context_returns_pruned_text_and_actions(self):
        texts = ["", "   ", "First line"] + [f"Line {i}" for i in range(20)]
        remote = FakeRemote(
            buttons=[
                UiButton("save", "Save"),
                UiButton("cancel", "Cancel"),
                UiButton("icon", ""),
            ],
            texts=texts,
        )

        context = explain_screen_context(remote)

        self.assertEqual(context["app"], "Notes")
        self.assertEqual(context["window"], "Untitled")
        self.assertEqual(len(context["visible_text_sample"]), 15)
        self.assertEqual(context["visible_text_sample"][0], "First line")
        self.assertTrue(all(line for line in context["visible_text_sample"]))
        self.assertEqual(context["clickable_actions"], ["Save", "Cancel"])


class DelegateTests(unittest.TestCase):
    def test_delegate_to_app_opens_then_types(self):
        remote = FakeRemote()

        ok, msg = delegate_to_app(remote, "Google Chrome", "what is a baton")

        self.assertTrue(ok)
        self.assertEqual(remote.typed, ["what is a baton"])
        self.assertIn("Google Chrome", msg)

    def test_delegate_to_app_reports_launch_failure(self):
        class FailingRemote(FakeRemote):
            def open_app(self, app_name):
                return False, "no such app"

        ok, msg = delegate_to_app(
            FailingRemote(), "ChatGPT", "hi", pause_seconds=0
        )

        self.assertFalse(ok)
        self.assertIn("open_app(ChatGPT) failed", msg)


class AndroidParserTests(unittest.TestCase):
    def test_dump_is_pruned_and_bounds_become_ids(self):
        xml = (
            '<hierarchy rotation="0">'
            '<node index="0" text="" resource-id="com.example.app/id/container"'
            ' class="android.widget.FrameLayout" package="com.example.app"'
            ' content-desc="" clickable="false" bounds="[0,0][1080,1920]"/>'
            '<node index="1" text="Kirana Store"'
            ' resource-id="com.example.app/id/title"'
            ' class="android.widget.TextView" package="com.example.app"'
            ' content-desc="" clickable="false" bounds="[0,0][1080,120]"/>'
            '<node index="2" text="" resource-id="com.example.app/id/save"'
            ' class="android.widget.Button" package="com.example.app"'
            ' content-desc="" clickable="true" bounds="[40,1600][1040,1720]"/>'
            '<node index="3" text="   "'
            ' resource-id="com.example.app/id/blank"'
            ' class="android.widget.TextView" package="com.example.app"'
            ' content-desc="" clickable="false" bounds="[0,1750][10,1790]"/>'
            "</hierarchy>"
        )

        snapshot = _parse_hierarchy_xml(xml)

        self.assertEqual(snapshot.app_name, "com.example.app")
        self.assertEqual(snapshot.window_title, "Kirana Store")
        self.assertEqual(snapshot.texts, ["Kirana Store"])
        self.assertEqual(len(snapshot.buttons), 2)
        self.assertEqual(snapshot.buttons[1].id, "[40,1600][1040,1720]")
        self.assertTrue(snapshot.buttons[1].clickable)
        self.assertFalse(
            any(button.id == "[0,1750][10,1790]" for button in snapshot.buttons)
        )

    def test_malformed_dump_returns_error_snapshot(self):
        snapshot = _parse_hierarchy_xml("<not-xml")
        self.assertTrue(snapshot.error)
        self.assertEqual(snapshot.buttons, [])


class MacOsAdapterTests(unittest.TestCase):
    def test_snapshot_parses_applescript_protocol(self):
        output = (
            "APP\tNotes\n"
            "WIN\tUntitled\n"
            "B\tSave\n"
            "B\tCancel\n"
            "T\tHello\n"
        )
        with mock.patch.object(
            macos_remote, "_run_osascript", return_value=(0, output, "")
        ):
            snapshot = MacOsRemote().get_ui_snapshot()

        self.assertEqual(snapshot.app_name, "Notes")
        self.assertEqual(snapshot.window_title, "Untitled")
        self.assertEqual([b.label for b in snapshot.buttons], ["Save", "Cancel"])
        self.assertEqual(snapshot.texts, ["Hello"])
        self.assertEqual(snapshot.error, "")

    def test_snapshot_surfaces_osascript_failure(self):
        with mock.patch.object(
            macos_remote,
            "_run_osascript",
            return_value=(127, "", "osascript not found"),
        ):
            snapshot = MacOsRemote().get_ui_snapshot()

        self.assertEqual(snapshot.buttons, [])
        self.assertIn("osascript not found", snapshot.error)


class RemoteFactoryTests(unittest.TestCase):
    def test_auto_returns_host_adapter(self):
        remote = get_remote_for_os("auto")

        self.assertIsInstance(remote, DeviceRemote)
        expected = {
            "darwin": MacOsRemote,
            "win32": WindowsRemote,
            "linux": LinuxRemote,
        }.get(sys.platform)
        if expected is not None:
            self.assertIsInstance(remote, expected)

    def test_android_target_is_pinned(self):
        self.assertIsInstance(get_remote_for_os("android"), AndroidAdbRemote)

    def test_unknown_target_raises(self):
        with self.assertRaises(ValueError):
            get_remote_for_os("plan9")


if __name__ == "__main__":
    unittest.main()