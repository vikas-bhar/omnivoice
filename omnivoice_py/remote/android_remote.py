"""Android backend through adb.

Uses `uiautomator dump` to read the accessibility tree and `input tap` to
click, so no app needs to be installed or debuggable beyond USB debugging.

Each snapshot costs two device round-trips (dump + cat), and `safe_click` takes
up to four, so expect ~1-4s per click on a real device. That is the price of
honour the pre-click guard without caching stale UI.
"""

from __future__ import annotations

import subprocess
import xml.etree.ElementTree as ET

from .base import DeviceRemote, UiButton, UiSnapshot

DUMP_PATH = "/sdcard/omni_ui.xml"


def _parse_bounds(bounds: str) -> tuple[int, int, int, int] | None:
    """Parse "[x1,y1][x2,y2]" into (x1, y1, x2, y2)."""
    if not bounds:
        return None
    parts = bounds.replace("[", " ").replace("]", " ").split()
    if len(parts) != 4:
        return None
    try:
        x1, y1, x2, y2 = (int(part) for part in parts)
    except ValueError:
        return None
    return x1, y1, x2, y2


def _parse_hierarchy_xml(xml_text: str) -> UiSnapshot:
    """Turn a uiautomator dump into a UiSnapshot.

    Pruning rule: keep nodes that are clickable or carry text. The raw bounds
    string is kept in `UiButton.id` so a click can be translated back into
    screen coordinates without re-parsing.
    """
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        return UiSnapshot("", "", [], [], error=f"malformed uiautomator XML: {exc}")

    package = root.get("package", "") or ""
    if not package:
        # uiautomator puts `package` on every node, not on the root element.
        for node in root.iter("node"):
            package = node.get("package", "") or ""
            if package:
                break
    buttons: list[UiButton] = []
    texts: list[str] = []

    for node in root.iter("node"):
        attrs = node.attrib
        label = (attrs.get("text") or "").strip()
        if not label:
            label = (attrs.get("content-desc") or "").strip()
        # A missing attribute means the dump did not mark it; treat that as
        # tappable (matching UiButton's default) while explicit "false" wins.
        raw_clickable = (attrs.get("clickable") or "").lower()
        if raw_clickable in ("true", "false"):
            clickable = raw_clickable == "true"
        else:
            clickable = True
        bounds = attrs.get("bounds") or ""

        if not clickable and not label:
            continue

        # A clickable node with no label is still a real target; use the
        # content-desc as its identity when present.
        button = UiButton(
            id=bounds,
            label=label,
            clickable=clickable or bool(label),
        )
        buttons.append(button)
        if label:
            texts.append(label)

    return UiSnapshot(
        app_name=package,
        window_title=_extract_window_title(root),
        buttons=buttons,
        texts=texts,
    )


def _extract_window_title(root: ET.Element) -> str:
    """Best-effort window title: a node whose id/class mentions 'title'."""
    for node in root.iter("node"):
        attrs = node.attrib
        resource_id = (attrs.get("resource-id") or "").lower()
        class_name = (attrs.get("class") or "").lower()
        if "title" in resource_id or class_name.endswith("title"):
            text = (attrs.get("text") or attrs.get("content-desc") or "").strip()
            if text:
                return text
    return ""


class AndroidAdbRemote(DeviceRemote):
    """Controls a single device via adb, optionally pinned to a serial."""

    def __init__(self, device_serial: str | None = None) -> None:
        self.device_serial = device_serial

    def _adb(self, *args: str, timeout: float = 30.0) -> tuple[int, str, str]:
        cmd = ["adb"]
        if self.device_serial:
            cmd.extend(["-s", self.device_serial])
        cmd.extend(args)
        try:
            proc = subprocess.run(
                cmd, capture_output=True, text=True, timeout=timeout
            )
            return proc.returncode, proc.stdout, proc.stderr
        except FileNotFoundError:
            return 127, "", "adb not found in PATH"
        except subprocess.TimeoutExpired:
            return 124, "", f"adb {' '.join(args)} timed out"
        except OSError as exc:
            return 1, "", str(exc)

    def get_ui_snapshot(self) -> UiSnapshot:
        code, _out, err = self._adb(
            "shell", "uiautomator", "dump", DUMP_PATH, timeout=60.0
        )
        if code != 0:
            detail = err.strip() or "uiautomator dump failed"
            return UiSnapshot("", "", [], [], error=detail)

        code, xml, err = self._adb("shell", "cat", DUMP_PATH, timeout=30.0)
        if code != 0:
            detail = err.strip() or "could not read dumped XML"
            return UiSnapshot("", "", [], [], error=detail)

        return _parse_hierarchy_xml(xml)

    def verify_button_exists(self, app_name: str, button_label: str) -> bool:
        snapshot = self.get_ui_snapshot()
        if snapshot.error:
            return False
        if app_name and snapshot.app_name and app_name != snapshot.app_name:
            return False
        return any(button.label == button_label for button in snapshot.buttons)

    def _button_center(self, bounds: str) -> tuple[int, int] | None:
        parsed = _parse_bounds(bounds)
        if parsed is None:
            return None
        x1, y1, x2, y2 = parsed
        return ((x1 + x2) // 2, (y1 + y2) // 2)

    def _dispatch_click(self, app_name: str, button_label: str) -> tuple[bool, str]:
        snapshot = self.get_ui_snapshot()
        if snapshot.error:
            return False, f"cannot read UI: {snapshot.error}"

        for button in snapshot.buttons:
            if button.label != button_label:
                continue
            center = self._button_center(button.id)
            if center is None:
                return False, f"cannot parse bounds {button.id!r} for {button_label!r}"
            x, y = center
            code, out, err = self._adb(
                "shell", "input", "tap", str(x), str(y), timeout=30.0
            )
            if code != 0:
                return False, err.strip() or out.strip() or f"tap failed ({code})"
            return True, f"tapped {button_label} at ({x}, {y})"

        return False, f"button not found: {button_label}"

    def open_app(self, package_or_name: str) -> tuple[bool, str]:
        if not package_or_name:
            return False, "open_app requires a package name"
        code, out, err = self._adb(
            "shell",
            "monkey",
            "-p",
            package_or_name,
            "-c",
            "android.intent.category.LAUNCHER",
            "1",
            timeout=60.0,
        )
        if code != 0:
            return False, err.strip() or out.strip() or f"monkey failed ({code})"
        return True, f"launched {package_or_name}"

    def type_text(self, text: str) -> tuple[bool, str]:
        if not text:
            return True, "nothing to type"
        # adb's `input text` uses %s for a space; other values are passed as a
        # single argv element so no shell is involved.
        encoded = text.replace(" ", "%s")
        code, out, err = self._adb("shell", "input", "text", encoded, timeout=30.0)
        if code != 0:
            return False, err.strip() or out.strip() or f"input text failed ({code})"
        return True, f"typed {len(text)} chars"