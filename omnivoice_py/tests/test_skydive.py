"""Tests for the local Skydive-style screen observer/controller."""

from __future__ import annotations

from omnivoice_py.remote.base import UiButton, UiSnapshot
from omnivoice_py.tools.skydive import (
    SkydiveSession,
    execute_action,
    format_observation,
    observe,
    parse_action,
)


class FakeRemote:
    def __init__(self, snapshot: UiSnapshot) -> None:
        self.snapshot = snapshot
        self.calls: list[tuple[str, str, tuple[str, ...] | None]] = []

    def get_ui_snapshot(self) -> UiSnapshot:
        return self.snapshot

    def safe_click(self, label: str) -> tuple[bool, str]:
        self.calls.append(("click", label, None))
        return True, f"clicked {label}"

    def type_text(self, text: str) -> tuple[bool, str]:
        self.calls.append(("type", text, None))
        return True, f"typed {len(text)} chars"

    def open_app(self, app_name: str) -> tuple[bool, str]:
        self.calls.append(("open", app_name, None))
        return True, f"opened {app_name}"

    def press_hotkey(
        self, key: str, modifiers: list[str] | None = None
    ) -> tuple[bool, str]:
        self.calls.append(("key", key, tuple(modifiers or ())))
        return True, f"pressed {key}"


def _remote() -> FakeRemote:
    snapshot = UiSnapshot(
        app_name="Safari",
        window_title="Example — Safari",
        buttons=[UiButton("1", "Search"), UiButton("2", "URL")],
        texts=["Hello world", "A second line"],
    )
    return FakeRemote(snapshot)


def test_observe_uses_snapshot_and_optional_ocr() -> None:
    remote = _remote()
    observation = observe(remote, ocr_text="OCR text")
    assert observation.app_name == "Safari"
    assert observation.window_title == "Example — Safari"
    assert [button.label for button in observation.buttons] == ["Search", "URL"]
    assert observation.texts == ("Hello world", "A second line")
    assert observation.ocr_text == "OCR text"
    assert observation.ok


def test_empty_ax_snapshot_falls_back_to_ocr(monkeypatch) -> None:
    from omnivoice_py.vision import wepm_vision

    remote = _remote()
    remote.snapshot = UiSnapshot("Chrome", "Empty", [], [])
    monkeypatch.setattr(wepm_vision, "capture_screen", lambda: "/tmp/screen.png")
    monkeypatch.setattr(
        wepm_vision,
        "ocr_image_text",
        lambda path: "OCR fallback text",
    )
    observation = observe(remote)
    assert observation.ocr_text == "OCR fallback text"
    assert observation.texts == ()


def test_observation_format_is_compact() -> None:
    text = format_observation(observe(_remote(), ocr_text="OCR"))
    assert "Screen: Safari" in text
    assert "Example — Safari" in text
    assert "Controls: Search, URL" in text
    assert "Text: Hello world | A second line" in text
    assert "OCR: OCR" in text


def test_parse_action_click_type_open_key_stop() -> None:
    click = parse_action("click the Search button")
    assert click is not None and click.kind == "click"
    assert click.value == "Search button"

    typed = parse_action("type this hello world")
    assert typed is not None and typed.kind == "type"
    assert typed.value == "hello world"

    opened = parse_action("open Safari")
    assert opened is not None and opened.kind == "open"
    assert opened.value == "Safari"

    key = parse_action("press cmd+c")
    assert key is not None and key.kind == "key"
    assert key.value == "c"
    assert key.modifiers == ("command",)

    stopped = parse_action("quit")
    assert stopped is not None and stopped.kind == "stop"


def test_parse_action_key_modifiers() -> None:
    key = parse_action("press cmd+shift+3")
    assert key is not None
    assert key.kind == "key"
    assert key.value == "3"
    assert key.modifiers == ("command", "shift")


def test_execute_action_uses_remote() -> None:
    remote = _remote()
    assert execute_action(remote, parse_action("click Save") or parse_action("click x"))[0]
    assert remote.calls[-1] == ("click", "Save", None)

    assert execute_action(remote, parse_action("type hello"))[0]
    assert remote.calls[-1] == ("type", "hello", None)

    assert execute_action(remote, parse_action("open Notes"))[0]
    assert remote.calls[-1] == ("open", "Notes", None)

    assert execute_action(remote, parse_action("press cmd+s"))[0]
    assert remote.calls[-1] == ("key", "s", ("command",))


def test_execute_action_requires_confirmation() -> None:
    remote = _remote()
    assert not execute_action(
        remote,
        parse_action("click Save") or parse_action("click x"),
        confirm=lambda action: False,
    )[0]
    assert not remote.calls

    assert execute_action(
        remote,
        parse_action("click Save") or parse_action("click x"),
        confirm=lambda action: action.kind == "click",
    )[0]
    assert remote.calls == [("click", "Save", None)]


def test_session_requires_confirmation_by_default() -> None:
    remote = _remote()
    session = SkydiveSession(remote)
    ok, message = session.act("click Save")
    assert not ok
    assert "confirmation required" in message.lower()
    assert not remote.calls


def test_session_observe_and_confirmed_action() -> None:
    remote = _remote()
    session = SkydiveSession(remote, confirm=lambda action: True)
    observation = session.observe()
    assert session.last_observation is observation
    ok, _message = session.act("click Save")
    assert ok
    assert remote.calls == [("click", "Save", None)]


def test_watch_reports_changes() -> None:
    snapshots = [
        UiSnapshot("Safari", "One", [], []),
        UiSnapshot("Safari", "Two", [], []),
        UiSnapshot("Safari", "Two", [], []),
    ]

    class ChangingRemote(FakeRemote):
        def __init__(self) -> None:
            super().__init__(snapshots[0])
            self.index = 0

        def get_ui_snapshot(self) -> UiSnapshot:
            snapshot = snapshots[self.index]
            self.index = min(self.index + 1, len(snapshots) - 1)
            return snapshot

    changing = ChangingRemote()
    seen: list[str] = []
    count = SkydiveSession(changing, ocr_if_empty=False).watch(
        interval=0,
        max_iterations=3,
        on_change=lambda obs: seen.append(obs.window_title),
    )
    assert count == 3
    assert seen == ["One", "Two"]


def test_interactive_observes_and_confirms() -> None:
    remote = _remote()
    session = SkydiveSession(remote, confirm=None)
    outputs: list[str] = []
    answers = iter(["observe", "click Save", "y", "quit"])

    def fake_input(_prompt: str) -> str:
        try:
            return next(answers)
        except StopIteration:
            return "quit"

    from omnivoice_py.tools import skydive

    assert skydive._interactive(session, input_fn=fake_input, output=outputs.append) == 0
    assert any("Screen: Safari" in line for line in outputs)
    assert remote.calls == [("click", "Save", None)]
    assert any("clicked Save" in line for line in outputs)