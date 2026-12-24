"""Unit tests for the per-step safety gate."""

from __future__ import annotations

from omnivoice_py.safety_gate import SafetyGate, is_risky_step, risk_reason


def _step(**kwargs):
    return {"tool": "ui_snapshot", "args": {}, **kwargs}


def test_safe_read_and_navigation_are_allowed():
    assert not is_risky_step(_step(tool="ui_snapshot"))
    assert not is_risky_step(_step(tool="browser_read"))
    assert not is_risky_step(_step(tool="open_url", target="https://example.com"))


def test_risky_actions_require_confirmation():
    risky = [
        {"tool": "whatsapp_send", "args": {"contact": "a", "text": "hi"}},
        {"tool": "close_all_apps", "args": {}},
        {"tool": "close_all_tabs", "args": {}},
        {"tool": "add_schedule", "args": {"action_type": "open_app"}},
        {"tool": "cancel_schedule", "args": {"schedule_id": "1"}},
        {"tool": "type_text", "args": {"text": "password hunter2"}},
    ]
    for step in risky:
        assert is_risky_step(step), step


def test_safety_gate_pauses_risky_and_allows_safe():
    gate = SafetyGate()
    safe = {"tool": "ui_snapshot", "args": {}}
    risky = {"tool": "whatsapp_send", "args": {"contact": "a", "text": "hi"}}

    allowed, reason = gate.check(safe, 1)
    assert allowed is True
    assert reason == "safe"

    allowed, reason = gate.check(risky, 2)
    assert allowed is False
    assert "changes state" in reason

    gate.mark_confirmed(2)
    allowed, reason = gate.check(risky, 2)
    assert allowed is True
    assert reason == "confirmed"


def test_risk_reason_is_specific():
    assert "password" in risk_reason(
        {"tool": "type_text", "args": {"text": "password 123"}}
    )