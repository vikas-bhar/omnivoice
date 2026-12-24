"""Tests for the read-only WhatsApp Desktop digest."""

from __future__ import annotations

import logging
import subprocess
import types
from pathlib import Path

import pytest

from omnivoice_py.app import OmniVoiceApp
from omnivoice_py.brain_bridge import BrainBridge
from omnivoice_py.tools import whatsapp_digest as wd


def _completed(args, stdout: str = "", stderr: str = "") -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(args=args, returncode=0, stdout=stdout, stderr=stderr)


def test_check_whatsapp_important_uses_llm_and_speaks(monkeypatch):
    calls: list[list[str]] = []

    def fake_run(args, **kwargs):
        calls.append(args)
        if args[0].endswith("screencapture"):
            Path(args[-1]).write_bytes(b"fake png")
        return _completed(args)

    monkeypatch.setattr(wd.subprocess, "run", fake_run)
    monkeypatch.setattr(
        wd.wepm_vision,
        "ocr_image_text",
        lambda image_path: "Priya: deadline tomorrow\nMeeting at 3",
    )
    monkeypatch.setattr(
        wd,
        "_chat_completion",
        lambda prompt, llm_url, timeout=8.0: (
            True,
            "Priya needs the deadline tomorrow. There is a meeting at 3.",
        ),
    )

    result = wd.check_whatsapp_important(llm_url="http://llm/v1")
    assert result["ok"] is True
    assert result["llm"] is True
    assert "deadline" in result["summary"].lower()
    assert "meeting" in result["summary"].lower()
    assert result["spoken"]
    assert any("WhatsApp" in " ".join(args) for args in calls if args[:1] == ["osascript"])
    assert any(args[0] == "/usr/sbin/screencapture" for args in calls)
    assert result["image_path"].endswith(".png")


def test_check_whatsapp_important_falls_back_to_keywords(monkeypatch):
    def fake_run(args, **kwargs):
        if args[0].endswith("screencapture"):
            Path(args[-1]).write_bytes(b"fake png")
        return _completed(args)

    monkeypatch.setattr(
        wd.subprocess,
        "run",
        fake_run,
    )
    monkeypatch.setattr(
        wd.wepm_vision,
        "ocr_image_text",
        lambda image_path: "Ramesh: payment pending\nCall me ASAP",
    )
    monkeypatch.setattr(
        wd,
        "_chat_completion",
        lambda prompt, llm_url, timeout=8.0: (False, "offline"),
    )

    result = wd.check_whatsapp_important(
        llm_url="http://llm/v1", llm_timeout=0.1
    )
    assert result["ok"] is True
    assert result["llm"] is False
    assert "payment" in result["summary"].lower()
    assert "asap" in result["summary"].lower()


def test_check_whatsapp_important_reports_empty_ocr(monkeypatch):
    def fake_run(args, **kwargs):
        if args[0].endswith("screencapture"):
            Path(args[-1]).write_bytes(b"fake png")
        return _completed(args)

    monkeypatch.setattr(wd.subprocess, "run", fake_run)
    monkeypatch.setattr(wd.wepm_vision, "ocr_image_text", lambda image_path: None)

    result = wd.check_whatsapp_important(llm_url="http://llm/v1")
    assert result["ok"] is False
    assert result["reason"] == "no_ocr"
    assert result["spoken"]


def test_heuristic_summary_includes_unread_chat_without_keyword():
    chats = [{"sender": "Mom", "text": "lunch", "unread": True}]
    summary, spoken, important = wd._heuristic_summary(chats)
    assert "lunch" in summary.lower()
    assert important == chats
    assert spoken


class _Remote:
    def __init__(self) -> None:
        self.opened: list[str] = []

    def get_ui_snapshot(self):
        return types.SimpleNamespace(buttons=[])

    def open_url(self, url: str, browser: str = "Google Chrome"):
        self.opened.append(url)
        return True, "opened"


class _Speaker:
    def speak(self, text: str, block: bool = False) -> bool:
        return True


def test_whatsapp_read_vs_digest(tmp_path: Path):
    bridge = BrainBridge(str(tmp_path))
    assert bridge.parse_command("check whatsapp")["action_domain"] == "whatsapp_digest"
    assert (
        bridge.parse_command("anything important on whatsapp")["action_domain"]
        == "whatsapp_digest"
    )
    assert (
        bridge.parse_command("whatsapp mein kuch important aya kya")["action_domain"]
        == "whatsapp_digest"
    )
    assert (
        bridge.parse_command("check my whatsapp messages")["action_domain"]
        == "whatsapp_read"
    )
    assert (
        bridge.parse_command("check whatsapp for important messages")["action_domain"]
        == "whatsapp_digest"
    )
    assert (
        bridge.parse_command("check my whatsapp for important messages")["action_domain"]
        == "whatsapp_digest"
    )
    assert (
        bridge.parse_command("check my whatsapp messages")["action_domain"]
        == "whatsapp_read"
    )


@pytest.mark.parametrize(
    "text",
    [
        "TELL ANY IMPOTANT MESSAGES IN WHATSAPP",
        "tell any important messages in whatsapp",
        "important messages in whatsapp",
        "any important messages in whatsapp",
        "unread messages in whatsapp",
        "kuch important messages in whatsapp",
    ],
)
def test_important_phrases_route_digest_not_search(monkeypatch, tmp_path, text):
    bridge = BrainBridge(str(tmp_path))
    assert bridge.parse_command(text)["action_domain"] == "whatsapp_digest"

    search_calls: list[str] = []

    def fake_search(query, **kwargs):
        search_calls.append(query)
        raise AssertionError("digest must not route to whatsapp_search")

    def fake_check(**kwargs):
        return {
            "ok": True,
            "summary": "Priya: deadline tomorrow",
            "spoken": "Priya has a deadline tomorrow.",
            "chats": [{"sender": "Priya", "text": "deadline tomorrow"}],
            "important": [{"sender": "Priya", "text": "deadline tomorrow"}],
            "image_path": "/tmp/whatsapp.png",
            "llm": False,
            "source": "heuristic",
        }

    monkeypatch.setattr(wd, "search_whatsapp_topic", fake_search)
    monkeypatch.setattr(wd, "check_whatsapp_important", fake_check)
    app = OmniVoiceApp(
        data_dir=str(tmp_path),
        remote=_Remote(),
        brain=BrainBridge(str(tmp_path)),
        speaker=_Speaker(),
    )

    result = app.handle_turn(text)

    assert result["ok"] is True
    assert result["executed"] is True
    assert search_calls == []
    assert result["data"]["chats"]


def test_app_routes_whatsapp_digest(monkeypatch, tmp_path):
    calls: list[dict] = []

    def fake_check(**kwargs):
        calls.append(kwargs)
        return {
            "ok": True,
            "summary": "Priya: deadline tomorrow",
            "spoken": "Priya has a deadline tomorrow.",
            "chats": [{"sender": "Priya", "text": "deadline tomorrow"}],
            "important": [{"sender": "Priya", "text": "deadline tomorrow"}],
            "image_path": "/tmp/whatsapp.png",
            "llm": False,
            "source": "heuristic",
        }

    monkeypatch.setattr(wd, "check_whatsapp_important", fake_check)
    app = OmniVoiceApp(
        data_dir=str(tmp_path),
        remote=_Remote(),
        brain=BrainBridge(str(tmp_path)),
        speaker=_Speaker(),
    )
    result = app.handle_turn("whatsapp mein kuch important aya kya")
    assert result["ok"] is True
    assert result["executed"] is True
    assert result["data"]["chats"]
    assert calls == [{}]


@pytest.mark.parametrize(
    "text,keyword",
    [
        ("check there is any job update in whatsapp", "job"),
        ("check hiring in whatsapp", "hiring"),
        ("check job update in whatsapp karo", "job"),
        ("check hiring in whatsapp kar do", "hiring"),
    ],
)
def test_whatsapp_topic_routes_search_not_digest(tmp_path, text, keyword):
    bridge = BrainBridge(str(tmp_path))
    intent = bridge.parse_command(text)

    assert intent["action_domain"] == "whatsapp_search"
    assert intent.get("target") == keyword
    assert intent["parameters"].get("query") == keyword
    assert intent.get("tool") in {None, "whatsapp_search"}


def test_app_routes_whatsapp_topic_search(monkeypatch, tmp_path):
    calls: list[str] = []

    def fake_search(query, **kwargs):
        calls.append(query)
        return {
            "ok": True,
            "summary": "Priya: job opening for AI",
            "spoken": "Priya said job opening for AI.",
            "matches": [{"sender": "Priya", "text": "job opening for AI"}],
            "query": query,
            "llm": False,
            "source": "ocr_search",
        }

    monkeypatch.setattr(wd, "search_whatsapp_topic", fake_search)
    app = OmniVoiceApp(
        data_dir=str(tmp_path),
        remote=_Remote(),
        brain=BrainBridge(str(tmp_path)),
        speaker=_Speaker(),
    )

    result = app.handle_turn("check there is any job update in whatsapp")

    assert result["ok"] is True
    assert result["executed"] is True
    assert calls == ["job"]
    assert result["data"]["matches"]
    assert "Priya" in result["summary"]


def test_search_whatsapp_topic_falls_back_for_empty_or_whatsapp(monkeypatch):
    ui_calls: list[str] = []
    check_calls: list[dict] = []

    def fake_ui(query):
        ui_calls.append(query)
        return False, "should not search"

    def fake_check(**kwargs):
        check_calls.append(kwargs)
        return {
            "ok": True,
            "summary": "Priya: deadline tomorrow",
            "spoken": "Priya has a deadline tomorrow.",
            "chats": [{"sender": "Priya", "text": "deadline tomorrow"}],
            "important": [{"sender": "Priya", "text": "deadline tomorrow"}],
            "image_path": "/tmp/whatsapp.png",
            "llm": False,
            "source": "heuristic",
        }

    monkeypatch.setattr(wd, "_whatsapp_search_ui", fake_ui)
    monkeypatch.setattr(wd, "check_whatsapp_important", fake_check)

    for query in ("", "   ", "whatsapp", "WhatsApp"):
        result = wd.search_whatsapp_topic(query)
        assert result["ok"] is True

    assert ui_calls == []
    assert len(check_calls) == 4


def test_capture_full_screen_fallback_and_logs(monkeypatch, tmp_path, caplog):
    shot = tmp_path / "whatsapp-fallback.png"
    calls: list[list[str]] = []

    def fake_run(args, **kwargs):
        calls.append(args)
        if len(args) > 3 and args[2] in ("-l", "-R"):
            return subprocess.CompletedProcess(
                args, 1, "", "Screen recording permission denied"
            )
        Path(args[-1]).write_bytes(b"fake png")
        return _completed(args)

    monkeypatch.setattr(
        wd, "_whatsapp_window_geometry", lambda: (42, (10, 20, 300, 400))
    )
    monkeypatch.setattr(wd.subprocess, "run", fake_run)

    with caplog.at_level(logging.ERROR, logger=wd.__name__):
        result = wd._capture_whatsapp_window(shot)

    assert result == shot
    assert len(calls) == 3
    assert calls[0][1:3] == ["-x", "-l"]
    assert calls[1][1:3] == ["-x", "-R"]
    assert calls[2][1] == "-x"
    assert len(calls[2]) == 3
    assert calls[2][-1] == str(shot)


def test_capture_logs_all_failures_and_permission(monkeypatch, tmp_path, caplog):
    shot = tmp_path / "whatsapp-all-fail.png"
    calls: list[list[str]] = []

    def fake_run(args, **kwargs):
        calls.append(args)
        return subprocess.CompletedProcess(
            args, 1, "", "Screen recording permission denied"
        )

    monkeypatch.setattr(
        wd, "_whatsapp_window_geometry", lambda: (42, (10, 20, 300, 400))
    )
    monkeypatch.setattr(wd.subprocess, "run", fake_run)

    with caplog.at_level(logging.ERROR, logger=wd.__name__):
        result = wd._capture_whatsapp_window(shot)

    assert result is None
    assert len(calls) == 3
    assert "returncode=1" in caplog.text
    assert "Screen recording permission denied" in caplog.text
    assert "Screen Recording permission is required" in caplog.text


def test_tool_registry_normalizes_impotant():
    from omnivoice_py.tool_registry import validate_tool_args

    effective = validate_tool_args(
        "whatsapp_search",
        {"query": "TELL ANY IMPOTANT MESSAGES"},
    )
    assert effective["query"] == "TELL ANY IMPORTANT MESSAGES"


def test_search_whatsapp_topic_falls_back_to_vlm_only_when_ocr_empty(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(wd, "_whatsapp_search_ui", lambda query: (True, ""))
    shot = tmp_path / "whatsapp-search-empty.png"
    shot.write_text("fake screenshot")
    monkeypatch.setattr(
        wd, "_capture_whatsapp_window", lambda target=None: str(shot)
    )
    monkeypatch.setattr(wd, "ocr_image_text", lambda path: None)
    calls: list[str] = []

    def fake_vlm(image_path, prompt):
        calls.append(str(image_path))
        return "Priya: job opening for AI"

    monkeypatch.setattr(wd.wepm_vision, "analyze_image", fake_vlm)
    monkeypatch.setattr(
        wd,
        "_chat_completion",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("LLM called")),
    )

    result = wd.search_whatsapp_topic("job")

    assert result["ok"] is True
    assert result["llm"] is False
    assert calls == [str(shot)]
    assert any("Priya" in (m.get("sender") or "") for m in result["matches"])


def test_app_tool_plan_whatsapp_search(monkeypatch, tmp_path):
    calls: list[str] = []

    def fake_search(query, **kwargs):
        calls.append(query)
        return {
            "ok": True,
            "summary": "Priya: job opening for AI",
            "spoken": "Priya said job opening for AI.",
            "matches": [{"sender": "Priya", "text": "job opening for AI"}],
            "query": query,
            "llm": False,
            "source": "ocr_search",
        }

    class _ToolPlanBrain:
        def parse_command(self, text, *args, **kwargs):
            return {
                "action_domain": "multi_step",
                "target": "",
                "parameters": {},
                "steps": [
                    {
                        "tool": "whatsapp_search",
                        "args": {"query": "job"},
                        "requires_confirmation": False,
                    }
                ],
                "requires_confirmation": False,
                "confidence": 0.9,
                "summary": "Search WhatsApp",
            }

    monkeypatch.setattr(wd, "search_whatsapp_topic", fake_search)
    app = OmniVoiceApp(
        data_dir=str(tmp_path),
        remote=_Remote(),
        brain=_ToolPlanBrain(),
        speaker=_Speaker(),
    )

    result = app.handle_turn("check job")

    assert result["ok"] is True
    assert result["executed"] is True
    assert calls == ["job"]
    assert "Priya" in result["data"]["steps"][0]["result"]["matches"][0]["sender"]
    assert result["data"]["matches"]
    assert "Priya" in result["summary"]


def test_search_whatsapp_topic_uses_ocr_and_returns_matches(monkeypatch, tmp_path):
    calls: dict[str, list] = {"ocr": [], "llm": 0, "vlm": 0, "run": []}
    shot = tmp_path / "whatsapp-search.png"
    shot.write_text("fake screenshot")

    monkeypatch.setattr(wd, "_activate_whatsapp", lambda: (True, ""))
    monkeypatch.setattr(wd, "_capture_whatsapp_window", lambda target=None: str(shot))

    def fake_run(args, **kwargs):
        calls["run"].append(args)
        return _completed(args)

    monkeypatch.setattr(wd.subprocess, "run", fake_run)

    def fake_ocr(path):
        calls["ocr"].append(path)
        return "Priya: job opening for AI\nRahul: job interview\nNo urgent items."

    monkeypatch.setattr(wd, "ocr_image_text", fake_ocr)

    def fake_vlm(*args, **kwargs):
        calls["vlm"] += 1
        return "VLM result"

    monkeypatch.setattr(wd.wepm_vision, "analyze_image", fake_vlm)

    def fake_llm(*args, **kwargs):
        calls["llm"] += 1
        return True, "LLM result"

    monkeypatch.setattr(wd, "_chat_completion", fake_llm)

    result = wd.search_whatsapp_topic("job")

    assert result["ok"] is True
    assert result["llm"] is False
    assert result["query"] == "job"
    assert calls["ocr"] == [str(shot)]
    assert calls["llm"] == 0
    assert calls["vlm"] == 0
    assert any("osascript" in " ".join(args) for args in calls["run"])
    scripts = [" ".join(args) for args in calls["run"]]
    assert any('keystroke "f"' in script and "command" in script for script in scripts)
    assert any('keystroke "job"' in script for script in scripts)

    matches = result.get("matches") or result.get("chats") or []
    assert any("Priya" in (m.get("sender") or "") for m in matches)
    assert any("job opening" in (m.get("text") or "").lower() for m in matches)
    assert any("Rahul" in (m.get("sender") or "") for m in matches)

    summary = f"{result.get('summary', '')} {result.get('spoken', '')}".lower()
    assert "job opening" in summary
    assert "no urgent items" not in summary