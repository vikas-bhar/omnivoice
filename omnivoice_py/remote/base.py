"""Device contract and the guarded tap shared by every adapter.

The remote layer is the only place that touches a screen. Everything above it
sees plain dataclasses, so neither the brain nor the tests need to know whether
a UI came from macOS, Android, Windows, Linux or a stub.

`safe_click` is the single entry point for tapping. It re-reads the screen
immediately before dispatching so that a popup or a re-layout which swapped the
button aborts the action instead of clicking the wrong thing.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass

#: Seconds to wait for the screen to settle between dispatching and the
#: post-click snapshot.
POST_CLICK_SETTLE_SECONDS = 0.25

#: Returned by `safe_click` when the pre-click guard refuses the tap.
GUARD_DENIED = "Blocked by pre-click guard: button missing or screen shifted"


@dataclass
class UiButton:
    id: str
    label: str
    clickable: bool = True
    editable: bool = False


@dataclass
class UiSnapshot:
    app_name: str
    window_title: str
    buttons: list[UiButton]
    texts: list[str]
    error: str = ""


class DeviceRemote(ABC):
    """One controllable screen: a Mac, an adb device, a Windows box, ..."""

    @abstractmethod
    def get_ui_snapshot(self) -> UiSnapshot:
        """Current app, front window, buttons and visible text."""

    @abstractmethod
    def open_app(self, app_name: str) -> tuple[bool, str]:
        """Launch an application. Returns (ok, message)."""

    @abstractmethod
    def verify_button_exists(self, app_name: str, button_label: str) -> bool:
        """True if `button_label` is present right now (pre-click guard)."""

    @abstractmethod
    def _dispatch_click(self, app_name: str, button_label: str) -> tuple[bool, str]:
        """Perform the tap. Must not re-check existence."""

    @abstractmethod
    def type_text(self, text: str) -> tuple[bool, str]:
        """Type into the currently focused field. Returns (ok, message)."""

    def safe_click(self, button_label: str) -> tuple[bool, str]:
        """Tap `button_label` only if it still exists a moment before tapping.

        Returns (ok, message) where the message always ends with the observed
        `state_changed` flag so callers can tell a no-op click from a real one.
        """
        before = self.get_ui_snapshot()

        if not self.verify_button_exists(before.app_name, button_label):
            return False, GUARD_DENIED

        ok, msg = self._dispatch_click(before.app_name, button_label)
        time.sleep(POST_CLICK_SETTLE_SECONDS)
        after = self.get_ui_snapshot()

        state_changed = (
            before.window_title != after.window_title
            or before.buttons != after.buttons
        )
        return ok, f"{msg} | state_changed={state_changed}"