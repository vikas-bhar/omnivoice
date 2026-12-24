"""Accessibility driver unit tests with a fake ApplicationServices module."""

from __future__ import annotations

import pytest

from omnivoice_py.drivers import ax_driver


class _Element:
    def __init__(
        self,
        role: str,
        title: str = "",
        value: str = "",
        children: list[_Element] | None = None,
        pressable: bool = True,
        focused: bool = False,
    ) -> None:
        self.role = role
        self.title = title
        self.value = value
        self.children = children or []
        self.pressable = pressable
        self.focused = focused


class _FakeAS:
    def __init__(self, root: _Element) -> None:
        self.root = root
        self.pressed: list[_Element] = []
        self.set_values: list[tuple[str, object]] = []

    def AXUIElementCopyAttributeValue(self, element, name, _):
        if name == "AXRole":
            return 0, element.role
        if name == "AXTitle":
            return 0, element.title
        if name == "AXValue":
            return 0, element.value
        if name == "AXChildren":
            return 0, element.children
        return -1, None

    def AXUIElementPerformAction(self, element, action):
        if action == "AXPress" and element.pressable:
            self.pressed.append(element)
            return 0
        return -1

    def AXUIElementSetAttributeValue(self, element, name, value):
        if name == "AXValue":
            element.value = str(value)
            self.set_values.append((name, value))
            return 0
        if name == "AXFocused":
            element.focused = bool(value)
            return 0
        return -1

    def AXUIElementCreateApplication(self, _pid):
        return self.root

    def AXIsProcessTrusted(self):
        return True


@pytest.fixture()
def fake_as(monkeypatch):
    button = _Element("AXButton", title="Save")
    field = _Element("AXTextField", title="Name", value="")
    root = _Element("AXApplication", children=[button, field])
    fake = _FakeAS(root)
    monkeypatch.setattr(ax_driver, "AS", fake)
    monkeypatch.setattr(ax_driver, "_frontmost_pid", lambda: 4242)
    return fake, button, field


def test_ax_click_by_label_presses_without_cursor(fake_as):
    fake, button, _field = fake_as

    ok, message = ax_driver.click_by_label("Save")

    assert ok is True
    assert "AX clicked" in message
    assert fake.pressed == [button]


def test_ax_click_missing_label_falls_back_reason(fake_as):
    _fake, _button, _field = fake_as

    ok, message = ax_driver.click_by_label("Not there")

    assert ok is False
    assert "no element" in message


def test_ax_press_failure_reports_for_visual_fallback(fake_as):
    fake, button, _field = fake_as
    button.pressable = False

    ok, message = ax_driver.click_by_label("Save")

    assert ok is False
    assert "AX press failed" in message
    assert fake.pressed == []


def test_ax_focus_and_insert_text_writes_value(fake_as):
    _fake, _button, field = fake_as

    ok, message = ax_driver.focus_and_insert_text("Name", "hello")

    assert ok is True
    assert "AX wrote" in message
    assert field.value == "hello"
    assert field.focused is True


def test_ax_unavailable_returns_fallback_reason(monkeypatch):
    monkeypatch.setattr(ax_driver, "AS", None)

    ok, message = ax_driver.click_by_label("Save")

    assert ok is False
    assert "AX unavailable" in message