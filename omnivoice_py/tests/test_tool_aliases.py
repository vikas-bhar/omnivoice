"""Canonical tool aliases are accepted and normalised before execution."""

from __future__ import annotations

import pytest

from omnivoice_py import tool_registry


@pytest.mark.parametrize(
    ("alias", "canonical", "args"),
    [
        ("vision_explain_screen", "explain_screen", {}),
        ("ui_click", "click_ui", {"label": "OK"}),
        ("clipboard_copy", "clipboard_set", {"text": "hello"}),
        ("play_youtube", "youtube_play", {"query": "lofi beats"}),
        ("browser_js", "chrome_js", {"js": "1 + 1"}),
    ],
)
def test_tool_alias_normalises_in_plan(alias: str, canonical: str, args: dict) -> None:
    plan = tool_registry.validate_plan({"steps": [{"tool": alias, "args": args}]})
    assert plan["steps"][0]["tool"] == canonical
    assert tool_registry.canonical_tool(alias) == canonical
    assert tool_registry.TOOL_TO_ACTION[alias] == tool_registry.TOOL_TO_ACTION[canonical]


def test_tool_alias_rejects_unknown_tool() -> None:
    with pytest.raises(tool_registry.ToolValidationError):
        tool_registry.validate_plan({"steps": [{"tool": "not_a_tool", "args": {}}]})