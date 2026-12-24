"""Part 11: native Qt6 HUD — headless/offscreen import + construction test.

Skips cleanly when PySide6 is not installed; otherwise builds the window on the
offscreen Qt platform and exercises the queue -> UI drain path without a display.
"""
from __future__ import annotations

import importlib
import os
import unittest
from tempfile import TemporaryDirectory
from unittest import mock

from omnivoice_py.app import OmniVoiceApp
from omnivoice_py.ui.hud_app import OmniVoiceHudController


def _pyside6_available() -> bool:
    try:
        importlib.import_module("PySide6")
        return True
    except Exception:
        return False


@unittest.skipUnless(_pyside6_available(), "PySide6 not installed; Qt HUD test skipped")
class QtHudTests(unittest.TestCase):
    def test_constructs_offscreen(self) -> None:
        # Must be set before any QApplication is constructed.
        os.environ["QT_QPA_PLATFORM"] = "offscreen"

        from PySide6.QtWidgets import QApplication

        from omnivoice_py.ui import qt_hud

        qapp = QApplication.instance() or QApplication([])
        self.assertIsInstance(qapp, QApplication)

        with TemporaryDirectory() as tmp:
            agent = OmniVoiceApp(
                target_os="macos",
                area_name="Jammu",
                data_dir=tmp,
                remote=mock.MagicMock(),
                speaker=mock.MagicMock(),
            )
            controller = OmniVoiceHudController(
                app=agent, target_os="macos", area_name="Jammu"
            )
            hud = qt_hud.QtHud(controller=controller)
            hud.show()
            for _ in range(5):
                qapp.processEvents()

            self.assertEqual(hud.windowTitle(), "OmniVoice Native App")

            # Exercise the queue -> GUI-thread drain path headlessly.
            controller._queue.put(
                {
                    "message": "hello from the queue",
                    "pending": False,
                    "executed": False,
                    "transcript": [{"speaker": "user", "text": "hi there"}],
                }
            )
            hud._drain()
            self.assertIn("hello from the queue", hud.status_label.text())
            self.assertIn("hi there", hud.transcript_box.toPlainText())

            hud.close()


if __name__ == "__main__":
    unittest.main()