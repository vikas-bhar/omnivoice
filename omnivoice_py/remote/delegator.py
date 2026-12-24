"""Higher-level composition on top of the remotes.

Two helpers cover the Part 2 use cases: hand the current screen to the local
SLM as plain text, and hand a prompt to another app (browser or AI client).
"""

from __future__ import annotations

import time

from .base import DeviceRemote

#: Cap on lines handed to the SLM so a busy screen cannot blow the prompt.
MAX_TEXT_LINES = 15

#: Default pause after launching an app so it can finish drawing.
DEFAULT_LAUNCH_PAUSE_SECONDS = 1.0


def explain_screen_context(remote: DeviceRemote) -> dict:
    """Prune a snapshot into something a language model can summarize.

    Returns a dict with `app`, `window`, `visible_text_sample` (first 15
    non-empty, stripped lines) and `clickable_actions` (button labels).
    """
    snapshot = remote.get_ui_snapshot()
    visible = [line.strip() for line in snapshot.texts if line and line.strip()]
    actions = [button.label for button in snapshot.buttons if button.label]
    return {
        "app": snapshot.app_name,
        "window": snapshot.window_title,
        "visible_text_sample": visible[:MAX_TEXT_LINES],
        "clickable_actions": actions,
    }


def delegate_to_app(
    remote: DeviceRemote,
    app_name: str,
    prompt_text: str,
    pause_seconds: float = DEFAULT_LAUNCH_PAUSE_SECONDS,
) -> tuple[bool, str]:
    """Open `app_name`, wait for it, then type `prompt_text` into the focus.

    Returns (ok, message). A failed launch short-circuits; a failed type after
    a successful launch reports both what happened and that the app is open.
    """
    ok, msg = remote.open_app(app_name)
    if not ok:
        return False, f"open_app({app_name}) failed: {msg}"

    if pause_seconds > 0:
        time.sleep(pause_seconds)

    typed, type_msg = remote.type_text(prompt_text)
    if not typed:
        return False, f"type_text failed after opening {app_name}: {type_msg}"
    return True, f"delegated to {app_name}: {type_msg}"