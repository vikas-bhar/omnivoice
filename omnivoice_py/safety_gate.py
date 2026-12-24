"""Per-step safety gate for multi-step OmniVoice plans.

The gate runs immediately before every step, not once for the whole plan.  Safe
reads/navigation proceed; a risky step pauses the plan with the steps already
completed intact, and confirmation resumes from that exact step.  This keeps
earlier safe progress instead of restarting a plan after a user says yes.
"""

from __future__ import annotations

from typing import Any, Optional

# Tools/actions that can send, delete, close, schedule, pay, or expose secrets.
RISK_TOOLS = {
    "whatsapp_send",
    "send_whatsapp",
    "send_message",
    "close_all_apps",
    "close_all_tabs",
    "close_tab",
    "delete_file",
    "delete",
    "remove",
    "schedule_meeting",
    "add_schedule",
    "cancel_schedule",
    "payment",
    "pay",
    "transfer",
    "password",
    "type_password",
    "fill_password",
}

RISK_DOMAINS = {
    "whatsapp_send",
    "close_all_apps",
    "close_all_tabs",
    "close_tab",
    "delete_file",
    "delete",
    "schedule_meeting",
    "add_schedule",
    "cancel_schedule",
    "payment",
    "pay",
    "transfer",
    "password",
    "type_password",
    "fill_password",
}

SAFE_READ_DOMAINS = {
    "ui_snapshot",
    "browser_read",
    "browser_inspect",
    "whatsapp_read",
    "whatsapp_digest",
    "list_schedules",
    "list_events",
    "list_reminders",
    "find_local_images",
    "take_screenshot",
    "open_url",
    "browser_search",
    "youtube_search",
    "fetch_background",
    "background_research",
    "background_read",
    "explain_screen",
    "vision_explain_screen",
    "vision_read_screen",
    "vision_locate",
}


def _tool(step: dict[str, Any]) -> str:
    return str(
        step.get("tool")
        or step.get("action_domain")
        or step.get("action")
        or ""
    ).strip().lower()


def _parameters(step: dict[str, Any]) -> dict[str, Any]:
    params = step.get("parameters")
    if not isinstance(params, dict):
        args = step.get("args")
        params = args if isinstance(args, dict) else {}
    return dict(params)


def _haystack(step: dict[str, Any]) -> str:
    pieces = [
        _tool(step),
        str(step.get("target") or ""),
        str(step.get("value") or ""),
    ]
    pieces.extend(str(v) for v in _parameters(step).values())
    return " ".join(pieces).casefold()


def is_risky_step(step: dict[str, Any]) -> bool:
    """True for a step that needs explicit confirmation before it runs."""
    name = _tool(step)
    if name in RISK_TOOLS or name in RISK_DOMAINS:
        return True
    params = _parameters(step)
    # Password/payment-ish values are risky even when the tool name is generic.
    for key, value in params.items():
        if str(key).casefold() in {
            "password",
            "pin",
            "otp",
            "cvv",
            "card_number",
            "upi_pin",
        } and str(value):
            return True
    text = (
        str(step.get("target") or "")
        + " "
        + str(step.get("value") or "")
        + " "
        + " ".join(str(v) for v in params.values())
    ).casefold()
    return bool(
        any(
            word in text
            for word in ("password", "upi pin", "cvv", "otp")
        )
    )


def risk_reason(step: dict[str, Any]) -> str:
    name = _tool(step)
    if name in RISK_TOOLS or name in RISK_DOMAINS:
        return f"{name or 'action'} changes state or sends data"
    if "password" in " ".join(
        str(v) for v in _parameters(step).values()
    ).casefold():
        return "password input is sensitive"
    return "this action can change state or send data"


class SafetyGate:
    """Allow safe steps immediately; gate risky steps unless already confirmed.

    ``confirmed_steps`` is a set of 1-based step indexes.  The app uses it to
    resume after a confirmation without re-running safe steps.
    """

    def __init__(self, confirmed_steps: Optional[set[int]] = None) -> None:
        self.confirmed_steps = set(confirmed_steps or [])

    def check(self, step: dict[str, Any], index: int) -> tuple[bool, str]:
        if not is_risky_step(step):
            return True, "safe"
        if index in self.confirmed_steps:
            return True, "confirmed"
        return False, risk_reason(step)

    def mark_confirmed(self, index: int) -> None:
        self.confirmed_steps.add(int(index))