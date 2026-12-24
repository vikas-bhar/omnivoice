"""Tier 2 macOS Accessibility driver.

This module acts on the target app's AXUIElement tree directly: press buttons,
focus text fields, and write text without moving the real pointer.  It is a
fallback/upgrade for ``click_ui``: callers try it first and fall back to the
visual locator/clicker when AX is unavailable or the element cannot be acted
on.

Accessibility must be granted to OmniVoice.  Every Apple Services call is
wrapped so a missing permission, unsupported app, or stale AX tree degrades
to a normal failure instead of crashing the agent.
"""

from __future__ import annotations

import subprocess
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any, Optional

try:  # AvailabilityServices is a macOS-only module; import failures are fine.
    import ApplicationServices as AS  # type: ignore
except Exception:  # pragma: no cover - exercised on non-macOS/headless CI
    AS = None  # type: ignore


@dataclass
class AXElement:
    """A lightweight description of an AX node (the live ref stays separate)."""

    ref: Any = None
    role: str = ""
    title: str = ""
    description: str = ""
    value: str = ""
    placeholder: str = ""
    x: float = 0.0
    y: float = 0.0
    w: float = 0.0
    h: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)

    def label(self) -> str:
        name = (self.title or self.description or self.value or self.placeholder or "").replace("\n", " ")
        name = " ".join(name.split())
        return name[:80]

    def __str__(self) -> str:  # pragma: no cover - debug helper
        parts = [self.role or "element"]
        if self.label():
            parts.append(f'"{self.label()}"')
        return " ".join(parts)


def _attr(element: Any, name: str) -> Any:
    if AS is None or element is None:
        return None
    try:
        error, value = AS.AXUIElementCopyAttributeValue(element, name, None)
    except Exception:
        return None
    return value if error == 0 else None


def _as_number(value: Any) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _describe(element: Any) -> AXElement:
    out = AXElement(ref=element)
    for source, name in (
        ("role", "AXRole"),
        ("title", "AXTitle"),
        ("description", "AXDescription"),
        ("value", "AXValue"),
        ("placeholder", "AXPlaceholderValue"),
    ):
        raw = _attr(element, name)
        if isinstance(raw, (str, int, float)):
            setattr(out, source, str(raw))
    position = _attr(element, "AXPosition")
    size = _attr(element, "AXSize")
    if position is not None and size is not None:
        try:
            ok_point, point = AS.AXValueGetValue(
                position, AS.kAXValueCGPointType, None
            )
            ok_size, box = AS.AXValueGetValue(size, AS.kAXValueCGSizeType, None)
            if ok_point and ok_size:
                out.x, out.y = float(point.x), float(point.y)
                out.w, out.h = float(box.width), float(box.height)
        except Exception:  # noqa: S110
            pass
    for key, attr in (
        ("help", "AXHelp"),
        ("identifier", "AXIdentifier"),
        ("subrole", "AXSubrole"),
        ("url", "AXURL"),
    ):
        raw = _attr(element, attr)
        if isinstance(raw, (str, int, float)):
            out.extra[key] = str(raw)
    return out


def iter_elements(
    root: Any, max_nodes: int = 2500, max_depth: int = 14
) -> Iterable[AXElement]:
    """Breadth-first walk of an AX tree.  Stops before pathological apps hang."""
    if AS is None or root is None:
        return
    stack: list[tuple[Any, int]] = [(root, 0)]
    seen: set[int] = set()
    visited = 0
    while stack and visited < max_nodes:
        element, depth = stack.pop(0)
        if depth > max_depth:
            continue
        identity = id(element)
        if identity in seen:
            continue
        seen.add(identity)
        visited += 1
        yield _describe(element)
        children = _attr(element, "AXChildren") or []
        if isinstance(children, (list, tuple)):
            for child in reversed(list(children)):
                stack.append((child, depth + 1))


def _matches(element: AXElement, label: str) -> bool:
    needle = " ".join((label or "").split()).casefold()
    if not needle:
        return False
    haystacks = (
        element.label(),
        element.role.removeprefix("AX").casefold(),
        element.extra.get("identifier", ""),
        element.extra.get("subrole", ""),
    )
    return any(needle in str(haystack or "").casefold() for haystack in haystacks)


def find_element(root: Any, label: str, max_nodes: int = 2500) -> Optional[AXElement]:
    """Find the first accessible element whose name/role/subrole matches label."""
    for element in iter_elements(root, max_nodes=max_nodes):
        if _matches(element, label):
            return element
    return None


def _application(pid: int) -> Any:
    return AS.AXUIElementCreateApplication(pid)


def _frontmost_pid() -> int:
    """PID of the frontmost app, without moving the pointer."""
    try:  # Prefer AppKit when available; it is the same frontmost definition.
        from AppKit import NSWorkspace  # type: ignore

        app = NSWorkspace.sharedWorkspace().frontmostApplication()
        if app is not None:
            return int(app.processIdentifier())
    except Exception:  # noqa: S110
        pass
    script = (
        'tell application "System Events" to '
        "get unix id of first application process whose frontmost is true"
    )
    try:
        raw = subprocess.check_output(
            ["osascript", "-e", script], text=True, timeout=2
        ).strip()
        return int(raw)
    except Exception as exc:
        raise RuntimeError(f"could not determine frontmost app: {exc}") from exc


def _pid_for_app(app_name: str) -> int:
    script = f'tell application "System Events" to get unix id of process "{app_name}"'
    try:
        raw = subprocess.check_output(
            ["osascript", "-e", script], text=True, timeout=3
        ).strip()
        return int(raw)
    except Exception as exc:
        raise RuntimeError(f"could not find app {app_name!r}: {exc}") from exc


def _press(element: AXElement) -> bool:
    if AS is None or element.ref is None:
        return False
    try:
        return AS.AXUIElementPerformAction(element.ref, "AXPress") == 0
    except Exception:
        return False


def _set_value(element: AXElement, text: str) -> bool:
    if AS is None or element.ref is None:
        return False
    try:
        return AS.AXUIElementSetAttributeValue(
            element.ref, "AXValue", text
        ) == 0
    except Exception:
        return False


def _focus(element: AXElement) -> bool:
    if AS is None or element.ref is None:
        return False
    try:
        if AS.AXUIElementSetAttributeValue(
            element.ref, "AXFocused", True
        ) == 0:
            return True
    except Exception:  # noqa: S110
        pass
    try:
        return AS.AXUIElementPerformAction(element.ref, "AXFocus") == 0
    except Exception:
        return False


def is_trusted() -> bool:
    """True when Accessibility is enabled for this process."""
    if AS is None:
        return False
    try:
        return bool(AS.AXIsProcessTrusted())
    except Exception:
        return False


def click_by_label(
    label: str, app_name: Optional[str] = None, timeout_s: float = 2.0
) -> tuple[bool, str]:
    """Press the AX element matching *label* in the frontmost/selected app.

    Returns ``(True, message)`` on success and ``(False, reason)`` when AX is
    unavailable, the label is absent, or the element cannot be pressed.  The
    caller is expected to fall back to visual clicking.
    """
    label = (label or "").strip()
    if not label:
        return False, "AX click needs a label"
    if AS is None:
        return False, "AX unavailable (ApplicationServices import failed)"
    try:
        pid = _pid_for_app(app_name) if app_name else _frontmost_pid()
        root = _application(pid)
    except Exception as exc:
        return False, str(exc)
    element = find_element(root, label)
    if element is None:
        return False, f"AX: no element matching {label!r}"
    if _press(element):
        return True, f"AX clicked {label!r}"
    return False, f"AX press failed for {label!r}"


def focus_and_insert_text(
    label: str, text: str, app_name: Optional[str] = None
) -> tuple[bool, str]:
    """Focus a text field and write *text* through AXValue (no synthetic typing).

    Returns ``(True, message)`` when AX accepted the write, otherwise
    ``(False, reason)`` so the caller can use a typing fallback.
    """
    label = (label or "").strip()
    text = "" if text is None else str(text)
    if not label:
        return False, "AX text entry needs a label"
    if AS is None:
        return False, "AX unavailable (ApplicationServices import failed)"
    try:
        pid = _pid_for_app(app_name) if app_name else _frontmost_pid()
        root = _application(pid)
    except Exception as exc:
        return False, str(exc)
    element = find_element(root, label)
    if element is None:
        return False, f"AX: no field matching {label!r}"
    if not _focus(element):
        return False, f"AX could not focus {label!r}"
    if _set_value(element, text):
        return True, f"AX wrote {text!r} to {label!r}"
    return False, f"AX could not set text in {label!r}"


def click_ui_tier(label: str, app_name: Optional[str] = None) -> tuple[bool, str]:
    """Backwards-friendly alias used by app/tool code."""
    return click_by_label(label, app_name=app_name)