"""Skydive-style desktop observation/control for macOS.

This is a local, safety-first approximation of OpenAI's Skydive, not a clone
of its continuous video/audio streaming stack.  It uses macOS Accessibility
snapshots (and optional OCR) to understand the frontmost window, and the
existing ``MacOsRemote`` actions to click/type/open/press keys.  Every
destructive/input action requires an explicit confirmation unless the caller
passes a confirmation callback that approves it.

Typical use::

    python3 -m omnivoice_py.tools.skydive observe
    python3 -m omnivoice_py.tools.skydive watch --interval 2
    python3 -m omnivoice_py.tools.skydive act "click Search" --yes
    python3 -m omnivoice_py.tools.skydive

The interactive mode is the closest everyday experience: observe the screen,
then ask for a click/type/open/key action.  It prompts before acting.
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Optional

from ..remote.base import UiButton, UiSnapshot

Confirm = Callable[["SkydiveAction"], bool]


@dataclass(frozen=True)
class SkydiveAction:
    """A parsed desktop action."""

    kind: str  # click, type, open, key, stop
    value: str = ""
    raw: str = ""
    modifiers: tuple[str, ...] = ()


@dataclass(frozen=True)
class SkydiveObservation:
    """A snapshot of the frontmost window, optionally plus OCR text."""

    app_name: str
    window_title: str
    buttons: tuple[UiButton, ...]
    texts: tuple[str, ...]
    ocr_text: str = ""
    error: str = ""

    @property
    def ok(self) -> bool:
        return not self.error


def _clean(text: object) -> str:
    return " ".join(str(text or "").split())


def observe(
    remote: object,
    ocr_text: Optional[str] = None,
    use_ocr: bool = False,
    ocr_if_empty: bool = True,
) -> SkydiveObservation:
    """Read the current window from ``remote``.

    ``remote`` must expose ``get_ui_snapshot()``.  When the accessibility
    snapshot has no controls/text, OCR is attempted automatically so canvas/
    custom-drawn apps still produce something useful.  ``use_ocr`` forces OCR
    even when AX data exists.  OCR is opt-out via ``ocr_if_empty=False``.
    """
    snapshot = remote.get_ui_snapshot()
    if not isinstance(snapshot, UiSnapshot):
        snapshot = UiSnapshot(
            str(getattr(snapshot, "app_name", "") or ""),
            str(getattr(snapshot, "window_title", "") or ""),
            list(getattr(snapshot, "buttons", []) or []),
            list(getattr(snapshot, "texts", []) or []),
            str(getattr(snapshot, "error", "") or ""),
        )
    ocr = _clean(ocr_text)
    ocr_error = ""
    ax_is_empty = not snapshot.buttons and not snapshot.texts
    if use_ocr or (ocr_if_empty and ax_is_empty):
        try:
            from ..vision import wepm_vision

            image = wepm_vision.capture_screen()
            ocr = _clean(wepm_vision.ocr_image_text(image))
        except Exception as exc:  # pragma: no cover - environment dependent
            ocr_error = str(exc)
    error = str(getattr(snapshot, "error", "") or "")
    if ocr_error and not error:
        error = f"OCR unavailable: {ocr_error}"
    return SkydiveObservation(
        app_name=snapshot.app_name,
        window_title=snapshot.window_title,
        buttons=tuple(snapshot.buttons),
        texts=tuple(snapshot.texts),
        ocr_text=ocr,
        error=error,
    )


def _button_label(button: UiButton) -> str:
    return str(getattr(button, "label", None) or getattr(button, "id", "") or "")


def format_observation(
    observation: SkydiveObservation,
    max_buttons: int = 12,
    max_texts: int = 12,
    max_ocr_chars: int = 600,
) -> str:
    """Return a compact, human-readable screen description."""
    if not any(
        (
            observation.app_name,
            observation.window_title,
            observation.buttons,
            observation.texts,
            observation.ocr_text,
        )
    ) and not observation.error:
        return "No screen data available."

    header = "Screen"
    if observation.app_name:
        header += f": {observation.app_name}"
    if observation.window_title:
        header += f" — {observation.window_title}"
    lines = [header]

    if observation.error:
        lines.append(f"Warning: {observation.error}")

    if observation.buttons:
        labels = [_button_label(button) for button in observation.buttons[:max_buttons]]
        labels = [label for label in labels if label]
        if labels:
            lines.append("Controls: " + ", ".join(labels))
            if len(observation.buttons) > max_buttons:
                lines.append(f"  ... +{len(observation.buttons) - max_buttons} more controls")

    if observation.texts:
        values = [str(value).strip() for value in observation.texts[:max_texts]]
        values = [value for value in values if value]
        if values:
            lines.append("Text: " + " | ".join(values))
            if len(observation.texts) > max_texts:
                lines.append(f"  ... +{len(observation.texts) - max_texts} more text items")

    if observation.ocr_text:
        ocr = observation.ocr_text.strip()
        if len(ocr) > max_ocr_chars:
            ocr = ocr[: max(0, max_ocr_chars - 3)] + "..."
        lines.append("OCR: " + ocr)

    return "\n".join(lines)


_KEY_MODIFIERS = {
    "cmd": "command",
    "command": "command",
    "super": "command",
    "ctrl": "control",
    "control": "control",
    "opt": "option",
    "option": "option",
    "alt": "option",
    "shift": "shift",
}


def _parse_key(value: str, raw: str) -> SkydiveAction:
    text = _clean(value)
    if not text:
        return SkydiveAction("key", raw=raw)
    parts = [part.strip() for part in text.split("+") if part.strip()]
    if len(parts) == 1:
        return SkydiveAction("key", value=parts[0], raw=raw)
    key = parts[-1]
    modifiers = tuple(
        _KEY_MODIFIERS.get(part.lower(), part.lower()) for part in parts[:-1]
    )
    return SkydiveAction("key", value=key, raw=raw, modifiers=modifiers)


def parse_action(command: object) -> Optional[SkydiveAction]:
    """Parse a small natural-language command into a :class:`SkydiveAction`."""
    raw = _clean(command)
    if not raw:
        return None
    lowered = raw.lower()
    if lowered in {"stop", "quit", "exit", "q"}:
        return SkydiveAction("stop", raw=raw)

    match = re.match(r"^(?:press|hit|key|hotkey)\s+(?P<value>.+)$", raw, re.IGNORECASE)
    if match:
        return _parse_key(match.group("value"), raw)

    match = re.match(
        r"^(?:type|write|enter)\s+(?:this\s+)?(?P<value>.+)$",
        raw,
        re.IGNORECASE,
    )
    if match:
        return SkydiveAction("type", value=_clean(match.group("value")), raw=raw)

    match = re.match(r"^(?:open|launch)\s+(?P<value>.+)$", raw, re.IGNORECASE)
    if match:
        return SkydiveAction("open", value=_clean(match.group("value")), raw=raw)

    match = re.match(
        r"^(?:click|tap|select)\s+(?:the\s+)?(?P<value>.+)$",
        raw,
        re.IGNORECASE,
    )
    if match:
        return SkydiveAction("click", value=_clean(match.group("value")), raw=raw)

    return None


def execute_action(
    remote: object,
    action: SkydiveAction,
    confirm: Optional[Confirm] = None,
) -> tuple[bool, str]:
    """Execute a parsed action, honoring ``confirm`` before any mutation."""
    if action.kind == "stop":
        return True, "Stopped."

    if confirm is not None:
        try:
            approved = bool(confirm(action))
        except Exception:
            approved = False
        if not approved:
            return False, f"Cancelled: {action.kind} {action.value}".strip()

    if action.kind == "click":
        if not action.value:
            return False, "Click needs a control label."
        if not hasattr(remote, "safe_click"):
            return False, "This remote does not support safe_click."
        return remote.safe_click(action.value)

    if action.kind == "type":
        if not action.value:
            return False, "Type needs text."
        if not hasattr(remote, "type_text"):
            return False, "This remote does not support type_text."
        return remote.type_text(action.value)

    if action.kind == "open":
        if not action.value:
            return False, "Open needs an app name."
        if not hasattr(remote, "open_app"):
            return False, "This remote does not support open_app."
        return remote.open_app(action.value)

    if action.kind == "key":
        if not action.value:
            return False, "Key needs a key name."
        if not hasattr(remote, "press_hotkey"):
            return False, "This remote does not support press_hotkey."
        modifiers = list(action.modifiers) if action.modifiers else None
        return remote.press_hotkey(action.value, modifiers)

    return False, f"Unknown action: {action.kind}"


class SkydiveSession:
    """A small stateful session around a remote and optional confirmation."""

    def __init__(
        self,
        remote: object,
        confirm: Optional[Confirm] = None,
        use_ocr: bool = False,
        ocr_if_empty: bool = True,
    ) -> None:
        self.remote = remote
        self.confirm = confirm
        self.use_ocr = use_ocr
        self.ocr_if_empty = ocr_if_empty
        self.last_observation: Optional[SkydiveObservation] = None

    def observe(self, ocr_text: Optional[str] = None) -> SkydiveObservation:
        observation = observe(
            self.remote,
            ocr_text=ocr_text,
            use_ocr=self.use_ocr,
            ocr_if_empty=self.ocr_if_empty,
        )
        self.last_observation = observation
        return observation

    def act(
        self,
        command: object,
        confirm: Optional[Confirm] = None,
    ) -> tuple[bool, str]:
        action = parse_action(command)
        if action is None:
            return False, "I did not understand that desktop command."
        if action.kind == "stop":
            return True, "Stopped."
        approval = confirm if confirm is not None else self.confirm
        if approval is None:
            return False, "Confirmation required before changing the screen."
        return execute_action(self.remote, action, confirm=approval)

    def watch(
        self,
        interval: float = 2.0,
        max_iterations: Optional[int] = None,
        on_change: Optional[Callable[[SkydiveObservation], None]] = None,
    ) -> int:
        """Poll the screen until interrupted/max_iterations.

        Returns the number of observations taken.  ``on_change`` is called
        only when the observation changes (including the first one).
        """
        previous: Optional[SkydiveObservation] = None
        iterations = 0
        while max_iterations is None or iterations < max_iterations:
            observation = self.observe()
            if previous is None or observation != previous:
                if on_change is not None:
                    on_change(observation)
                previous = observation
            iterations += 1
            if max_iterations is not None and iterations >= max_iterations:
                break
            time.sleep(max(0.0, float(interval)))
        return iterations


def _default_remote() -> object:
    from ..remote.macos_remote import MacOsRemote

    return MacOsRemote()


def _confirm_prompt(
    action: SkydiveAction,
    input_fn: Callable[[str], str] = input,
    output: Callable[[str], None] = print,
) -> bool:
    label = action.value or action.kind
    answer = input_fn(f"Run {action.kind} {label!r}? [y/N] ").strip().lower()
    return answer in {"y", "yes"}


def _interactive(
    session: SkydiveSession,
    input_fn: Callable[[str], str] = input,
    output: Callable[[str], None] = print,
) -> int:
    output("Skydive-style mode. Commands: observe | watch [seconds] | click/label | type/text | open/App | key/cmd+c | help | quit")
    while True:
        try:
            raw = input_fn("Skydive> ")
        except (EOFError, KeyboardInterrupt):
            output("")
            return 0
        command = _clean(raw)
        if not command:
            continue
        lowered = command.lower()
        if lowered in {"quit", "exit", "stop"}:
            return 0
        if lowered == "observe":
            output(format_observation(session.observe()))
            continue
        if lowered.startswith("watch "):
            try:
                interval = max(0.5, float(command.split(maxsplit=1)[1]))
            except (IndexError, ValueError):
                output("Usage: watch [seconds]")
                continue
            output(f"Watching every {interval:g}s (Ctrl-C to stop).")
            try:
                session.watch(
                    interval=interval,
                    on_change=lambda obs: output(format_observation(obs)),
                )
            except KeyboardInterrupt:
                output("")
            continue
        if lowered == "help":
            output(
                "observe | watch [seconds] | click/label | type/text | "
                "open/App | key/cmd+c | help | quit"
            )
            continue

        def confirm(action: SkydiveAction) -> bool:
            return _confirm_prompt(action, input_fn=input_fn, output=output)

        _ok, message = session.act(command, confirm=confirm)
        output(message)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="omnivoice-skydive",
        description="Skydive-style macOS screen observer/controller (local prototype).",
    )
    subparsers = parser.add_subparsers(dest="command")

    observe = subparsers.add_parser("observe", help="print the current screen")
    observe.add_argument("--ocr", action="store_true", help="also OCR the screen")

    watch = subparsers.add_parser("watch", help="poll the screen and print changes")
    watch.add_argument("--interval", type=float, default=2.0, help="seconds between polls")
    watch.add_argument("--iterations", type=int, default=0, help="0 = until interrupted")
    watch.add_argument("--ocr", action="store_true", help="OCR each poll")

    act = subparsers.add_parser("act", help="run one click/type/open/key command")
    act.add_argument("command", help="e.g. 'click Search' or 'type hello'")
    act.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
    act.add_argument("--ocr", action="store_true", help="OCR before acting")

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    session = SkydiveSession(
        _default_remote(),
        use_ocr=bool(getattr(args, "ocr", False)),
        ocr_if_empty=True,
    )

    command = getattr(args, "command", None)
    if command is None:
        return _interactive(session)

    if command == "observe":
        print(format_observation(session.observe()))
        return 0

    if command == "watch":
        iterations = int(getattr(args, "iterations", 0) or 0)
        try:
            session.watch(
                interval=max(0.5, float(getattr(args, "interval", 2.0))),
                max_iterations=iterations or None,
                on_change=lambda obs: print(format_observation(obs)),
            )
        except KeyboardInterrupt:
            return 0
        return 0

    if command == "act":
        confirm = (lambda action: True) if getattr(args, "yes", False) else None
        ok, message = session.act(args.command, confirm=confirm)
        print(message)
        return 0 if ok else 1

    parser.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())