"""Windows and Linux adapters, plus the OS dispatcher.

Both non-macOS desktop backends are deliberately stub-safe: they construct on
any OS, never raise, and report what they cannot do through `UiSnapshot.error`
or a `(False, message)` tuple. That lets the agent ask the user instead of
guessing.

Windows uses the optional `uiautomation` package when it is installed, with a
PowerShell UIA probe as a fallback for the window title. Linux uses xdotool for
window and keyboard control; xdotool has no widget-tree access, so Linux
snapshots carry the active window but no button labels, and clicks are refused
rather than aimed blindly.

`android_local` targets the phone's own accessibility service over the HTTP
bridge in ``android-bridge/`` (127.0.0.1:8765); `android` still means the USB
adb backend.

These two backends were not exercised against a live Windows/Linux desktop here;
the macOS and Android parsing paths are covered by tests.
"""

from __future__ import annotations

import shutil
import subprocess
import sys

from .android_ondevice_remote import AndroidOnDeviceRemote
from .android_remote import AndroidAdbRemote
from .base import DeviceRemote, UiButton, UiSnapshot
from .macos_remote import MacOsRemote

MAX_WINDOWS_BUTTONS = 40
MAX_WINDOWS_TEXTS = 40
MAX_WALK_DEPTH = 12

_PS_FOREGROUND_SCRIPT = r"""
Add-Type -AssemblyName UIAutomationClient
Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
public static class OmniWin {
    [DllImport("user32.dll")] public static extern int GetForegroundWindow();
}
'@
$fg = [OmniWin]::GetForegroundWindow()
$element = [System.Windows.Automation.AutomationElement]::FromHandle([IntPtr]$fg)
$element.Current.Name
"""


def _run_powershell(script: str, timeout: float = 20.0) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return proc.returncode, proc.stdout, proc.stderr
    except FileNotFoundError:
        return 127, "", "powershell not found"
    except subprocess.TimeoutExpired:
        return 124, "", "powershell timed out"
    except OSError as exc:
        return 1, "", str(exc)


class WindowsRemote(DeviceRemote):
    """Windows UI Automation backend (optional `uiautomation` package)."""

    def __init__(self) -> None:
        self._auto = None
        try:
            import uiautomation as _auto  # type: ignore
        except Exception:
            self._auto = None
        else:
            self._auto = _auto

    def get_ui_snapshot(self) -> UiSnapshot:
        if self._auto is not None:
            try:
                return self._snapshot_via_uiautomation()
            except Exception as exc:
                return UiSnapshot("", "", [], [], error=f"UIAutomation failed: {exc}")

        title = self._foreground_title_powershell()
        if title is None:
            return UiSnapshot("", "", [], [], error=self._unavailable_message())
        # The probe only yields the foreground title, so there are no labels.
        return UiSnapshot("", title, [], [])

    def _unavailable_message(self) -> str:
        return (
            "Windows UI Automation unavailable: install the optional "
            "`uiautomation` package (pip install uiautomation), or run on "
            "Windows with PowerShell 5.1+"
        )

    def _snapshot_via_uiautomation(self) -> UiSnapshot:
        auto = self._auto
        buttons: list[UiButton] = []
        texts: list[str] = []
        self._walk(auto.GetRootControl(), buttons, texts, 0)

        window = self._foreground_window()
        title = ""
        if window is not None:
            title = (getattr(window, "Name", "") or "").strip()
        return UiSnapshot("", title, buttons, texts)

    def _walk(self, element, buttons, texts, depth: int) -> None:
        if depth > MAX_WALK_DEPTH:
            return
        if len(buttons) >= MAX_WINDOWS_BUTTONS and len(texts) >= MAX_WINDOWS_TEXTS:
            return

        control_type = str(getattr(element, "ControlType", "") or "")
        name = (getattr(element, "Name", "") or "").strip()

        if "Button" in control_type and name:
            buttons.append(UiButton(id=name, label=name))
        elif "Text" in control_type and name:
            texts.append(name)

        try:
            children = element.GetChildren()
        except Exception:
            children = []
        for child in children:
            self._walk(child, buttons, texts, depth + 1)

    def _foreground_window(self):
        auto = self._auto
        try:
            element = auto.GetFocusedElement()
        except Exception:
            return None
        for _ in range(MAX_WALK_DEPTH):
            if element is None:
                return None
            control_type = str(getattr(element, "ControlType", "") or "")
            if "Window" in control_type:
                return element
            element = getattr(element, "Parent", None)
        return None

    def _foreground_title_powershell(self) -> str | None:
        if sys.platform != "win32":
            return None
        code, out, _err = _run_powershell(_PS_FOREGROUND_SCRIPT)
        if code != 0:
            return None
        lines = [line.strip() for line in out.splitlines() if line.strip()]
        if not lines:
            return None
        return lines[-1] or None

    def verify_button_exists(self, app_name: str, button_label: str) -> bool:
        snapshot = self.get_ui_snapshot()
        if snapshot.error:
            return False
        return any(button.label == button_label for button in snapshot.buttons)

    def _dispatch_click(self, app_name: str, button_label: str) -> tuple[bool, str]:
        if self._auto is None:
            return False, self._unavailable_message()

        try:
            window = self._foreground_window()
            if window is None:
                return False, "no foreground window found"
            for control in self._iter_controls(window):
                name = (getattr(control, "Name", "") or "").strip()
                if name != button_label:
                    continue
                control.Click()
                return True, f"clicked {button_label}"
        except Exception as exc:
            return False, f"click failed: {exc}"
        return False, f"button not found: {button_label}"

    def _iter_controls(self, element):
        try:
            yield element
        except Exception:
            return
        try:
            children = element.GetChildren()
        except Exception:
            return
        for child in children:
            yield from self._iter_controls(child)

    def open_app(self, app_name: str) -> tuple[bool, str]:
        if not app_name:
            return False, "open_app requires an app name"
        try:
            proc = subprocess.run(
                ["powershell", "-NoProfile", "-Command", f"Start-Process '{app_name}'"],
                capture_output=True,
                text=True,
                timeout=30,
            )
        except FileNotFoundError:
            return False, "powershell not found"
        except subprocess.TimeoutExpired:
            return False, "launch timed out"
        if proc.returncode != 0:
            return False, proc.stderr.strip() or f"launch failed ({proc.returncode})"
        return True, f"opened {app_name}"

    def type_text(self, text: str) -> tuple[bool, str]:
        if not text:
            return True, "nothing to type"
        if self._auto is None:
            return False, self._unavailable_message()
        try:
            focused = self._auto.GetFocusedElement()
            setter = getattr(focused, "SetValue", None)
            if setter is None:
                return False, "focused element does not support text entry"
            setter(text)
            return True, f"typed {len(text)} chars"
        except Exception as exc:
            return False, f"type_text failed: {exc}"


class LinuxRemote(DeviceRemote):
    """Linux backend using xdotool (window + keyboard only)."""

    def __init__(self) -> None:
        self._xdotool = shutil.which("xdotool")

    def _run(self, *args: str, timeout: float = 10.0) -> tuple[int, str, str]:
        try:
            proc = subprocess.run(
                args, capture_output=True, text=True, timeout=timeout
            )
            return proc.returncode, proc.stdout, proc.stderr
        except FileNotFoundError:
            return 127, "", "command not found"
        except subprocess.TimeoutExpired:
            return 124, "", "timed out"
        except OSError as exc:
            return 1, "", str(exc)

    def get_ui_snapshot(self) -> UiSnapshot:
        if self._xdotool is None:
            return UiSnapshot(
                "", "", [], [],
                error="xdotool not found (install it with your package manager)",
            )

        code, out, err = self._run(self._xdotool, "getactivewindow")
        if code != 0:
            return UiSnapshot(
                "", "", [], [],
                error=f"no active window: {err.strip() or 'xdotool failed'}",
            )

        window_id = out.strip()
        code, name, _err = self._run(self._xdotool, "getwindowname", window_id)
        title = name.strip() if code == 0 else ""
        # xdotool cannot enumerate widgets, so there are no clickable labels.
        return UiSnapshot("", title, [], [])

    def open_app(self, app_name: str) -> tuple[bool, str]:
        if not app_name:
            return False, "open_app requires an app name"
        xdg_open = shutil.which("xdg-open")
        if xdg_open:
            code, out, err = self._run(xdg_open, app_name)
            if code == 0:
                return True, f"opened {app_name}"
            detail = err.strip() or out.strip()
        else:
            gio = shutil.which("gio")
            if not gio:
                return False, "no launcher found (install xdg-utils or glib2)"
            code, out, err = self._run(gio, "open", app_name)
            if code == 0:
                return True, f"opened {app_name}"
            detail = err.strip() or out.strip()
        return False, detail or f"could not open {app_name}"

    def verify_button_exists(self, app_name: str, button_label: str) -> bool:
        # xdotool has no accessibility tree, so a button cannot be verified.
        return False

    def _dispatch_click(self, app_name: str, button_label: str) -> tuple[bool, str]:
        return False, (
            "LinuxRemote cannot locate buttons: xdotool does not expose a "
            "widget tree; use a tool with AT-SPI access instead"
        )

    def type_text(self, text: str) -> tuple[bool, str]:
        if self._xdotool is None:
            return False, "xdotool not found"
        code, out, err = self._run(self._xdotool, "type", "--delay", "50", text)
        if code != 0:
            return False, err.strip() or out.strip() or "xdotool type failed"
        return True, f"typed {len(text)} chars"


def get_remote_for_os(target: str = "auto") -> DeviceRemote:
    """Return the adapter for `target` ("android", "android_local", "macos",
    "windows", "linux", or "auto"/"" for the host platform)."""
    chosen = (target or "auto").strip().lower()

    if chosen in ("android_local", "ondevice", "android-ondevice"):
        return AndroidOnDeviceRemote()
    if chosen in ("android", "adb"):
        return AndroidAdbRemote()
    if chosen in ("macos", "macosx", "mac", "darwin", "osx"):
        return MacOsRemote()
    if chosen in ("windows", "win32", "win"):
        return WindowsRemote()
    if chosen in ("linux", "ubuntu", "debian", "fedora"):
        return LinuxRemote()
    if chosen not in ("auto", ""):
        raise ValueError(f"unknown remote target: {target!r}")

    if sys.platform == "darwin":
        return MacOsRemote()
    if sys.platform == "win32":
        return WindowsRemote()
    if sys.platform.startswith("linux"):
        return LinuxRemote()
    raise RuntimeError(f"no remote adapter for platform {sys.platform!r}")