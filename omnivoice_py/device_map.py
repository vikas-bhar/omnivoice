"""Device & App Action Map.

Fast direct routes for core macOS apps and OS controls, each tagged with an
execution ``mode``:

* ``background`` -- CLI/AppleScript without ``activate``, so the active window or
  a playing movie stays uninterrupted (volume, mute, dark mode, screenshot,
  clipboard).
* ``foreground`` -- the action needs its window in front (launching apps,
  opening a folder).

Background execution is preferred whenever possible. :func:`execute` dispatches
through the remote and never activates an app for background controls.
"""

from __future__ import annotations

from typing import Any, Optional

DEVICE_MAP: dict[str, dict[str, Any]] = {
    # core apps (foreground: they need a window)
    "chrome": {
        "label": "Google Chrome",
        "kind": "app",
        "mode": "foreground",
        "route": "open -a 'Google Chrome'",
        "requires_activation": True,
    },
    "notes": {
        "label": "Notes",
        "kind": "app",
        "mode": "foreground",
        "route": "open -a Notes",
        "requires_activation": True,
    },
    "finder": {
        "label": "Finder",
        "kind": "app",
        "mode": "foreground",
        "route": "open -a Finder",
        "requires_activation": True,
    },
    "whatsapp": {
        "label": "WhatsApp",
        "kind": "app",
        "mode": "foreground",
        "route": "open -a WhatsApp",
        "requires_activation": True,
    },
    "system settings": {
        "label": "System Settings",
        "kind": "app",
        "mode": "foreground",
        "route": "open -a 'System Settings'",
        "requires_activation": True,
    },
    "terminal": {
        "label": "Terminal",
        "kind": "app",
        "mode": "foreground",
        "route": "open -a Terminal",
        "requires_activation": True,
    },
    "music": {
        "label": "Music",
        "kind": "app",
        "mode": "foreground",
        "route": "open -a Music",
        "requires_activation": True,
    },
    # OS controls (background: no activate, never steal focus)
    "volume": {
        "label": "Volume",
        "kind": "control",
        "mode": "background",
        "route": "osascript volume toggle",
        "action": "volume_toggle",
        "requires_activation": False,
    },
    "volume_up": {
        "label": "Volume up",
        "kind": "control",
        "mode": "background",
        "route": "osascript volume +10",
        "action": "volume_up",
        "requires_activation": False,
    },
    "volume_down": {
        "label": "Volume down",
        "kind": "control",
        "mode": "background",
        "route": "osascript volume -10",
        "action": "volume_down",
        "requires_activation": False,
    },
    "mute": {
        "label": "Mute",
        "kind": "control",
        "mode": "background",
        "route": "osascript set volume 0",
        "action": "mute",
        "requires_activation": False,
    },
    "dark_mode": {
        "label": "Dark Mode",
        "kind": "control",
        "mode": "background",
        "route": "defaults/osascript toggle",
        "action": "dark_mode_toggle",
        "requires_activation": False,
    },
    "dark_mode_toggle": {
        "label": "Dark Mode toggle",
        "kind": "control",
        "mode": "background",
        "route": "defaults/osascript toggle",
        "action": "dark_mode_toggle",
        "requires_activation": False,
    },
    "screenshot": {
        "label": "Screenshot",
        "kind": "control",
        "mode": "background",
        "route": "screencapture -x",
        "action": "screenshot",
        "requires_activation": False,
    },
    "clipboard": {
        "label": "Clipboard",
        "kind": "control",
        "mode": "background",
        "route": "pbpaste/pbcopy",
        "action": "clipboard_get",
        "requires_activation": False,
    },
    "open_folder": {
        "label": "Open Folder",
        "kind": "control",
        "mode": "foreground",
        "route": "open <path>",
        "action": "open_folder",
        "requires_activation": True,
    },
}

_ALIASES = {
    "chrome": "chrome",
    "google chrome": "chrome",
    "browser": "chrome",
    "notes": "notes",
    "note": "notes",
    "finder": "finder",
    "whatsapp": "whatsapp",
    "whats app": "whatsapp",
    "system settings": "system settings",
    "settings": "system settings",
    "system preference": "system settings",
    "terminal": "terminal",
    "iterm": "terminal",
    "music": "music",
    "itunes": "music",
    "volume": "volume",
    "sound": "volume",
    "volume up": "volume_up",
    "volume down": "volume_down",
    "mute": "mute",
    "mute unmute": "mute",
    "dark mode": "dark_mode",
    "darkmode": "dark_mode",
    "dark": "dark_mode",
    "screenshot": "screenshot",
    "screen shot": "screenshot",
    "capture": "screenshot",
    "clipboard": "clipboard",
    "copy board": "clipboard",
    "pasteboard": "clipboard",
    "open folder": "open_folder",
    "folder": "open_folder",
    "open directory": "open_folder",
}


def normalize(name: str) -> str:
    """Map a spoken/written name to a canonical DEVICE_MAP key."""
    key = (name or "").strip().lower()
    return _ALIASES.get(key, key)


def resolve(name: str) -> Optional[dict[str, Any]]:
    """Return the device-map entry for ``name``, or None."""
    return DEVICE_MAP.get(normalize(name))


def is_background(name: str) -> bool:
    """True when the device/control runs in the background (no activation)."""
    entry = resolve(name)
    return bool(entry and entry.get("mode") == "background")


def plan(name: str) -> Optional[dict[str, Any]]:
    """Return the action plan (entry) for a device/control, or None."""
    return resolve(name)


def execute(
    name: str,
    remote: Any = None,
    path: Optional[str] = None,
) -> tuple[bool, str]:
    """Execute a device/control action, preferring background routes.

    Background controls never call ``open_app``/activate, so the active window is
    left untouched. Foreground apps/folders use the remote's ``open_app`` /
    ``system_control("open_folder:...")``. Returns ``(ok, message)``.
    """
    entry = resolve(name)
    if entry is None:
        return False, f"Unknown device/control: {name}"
    key = normalize(name)
    kind = entry.get("kind", "control")
    mode = entry.get("mode", "foreground")

    if kind == "app":
        if remote is None or not hasattr(remote, "open_app"):
            return False, f"No remote available to open {entry['label']}"
        ok, message = remote.open_app(entry["label"])
        return ok, (
            f"Opened {entry['label']} ({mode})" if ok else f"Failed to open {entry['label']}: {message}"
        )

    if key == "open_folder":
        target = path or ""
        if target and remote is not None and hasattr(remote, "system_control"):
            ok, message = remote.system_control(f"open_folder:{target}")
            return ok, (
                f"Opened folder {target}" if ok else f"Failed to open folder {target}: {message}"
            )
        if remote is not None and hasattr(remote, "open_app"):
            ok, message = remote.open_app("Finder")
            return ok, "Opened Finder" if ok else f"Failed to open Finder: {message}"
        return False, "No remote available to open a folder"

    if key == "clipboard":
        if remote is None or not hasattr(remote, "clipboard_get"):
            return False, f"No remote available to read the {entry['label']}"
        ok, message = remote.clipboard_get()
        if ok:
            return True, f"Clipboard: {str(message)[:200]}"
        return False, f"Clipboard read failed: {message}"

    action = entry.get("action") or key
    if remote is None or not hasattr(remote, "system_control"):
        return False, f"No remote available to run {entry['label']} ({entry['route']})"
    ok, message = remote.system_control(action)
    if ok:
        return True, f"{entry['label']}: {message}"
    return False, f"{entry['label']} failed: {message}"