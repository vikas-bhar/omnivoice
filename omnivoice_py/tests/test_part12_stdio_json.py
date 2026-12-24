"""Part 12: stdio-json backend, in-app domains, and cross-turn state.

Covers:
- brain_bridge parsing for whatsapp_send / youtube_play / web_click.
- MacOsRemote command construction for chrome_js / youtube_search_play /
  send_whatsapp_mac (open -> Cmd+F -> type contact -> Return -> type message
  -> Return), including the open-failure path.
- OmniVoiceApp wiring: whatsapp is confirmation-gated and only sends on "haan";
  youtube_play and web_click dispatch to the new remote methods.
- run_stdio_json(): one JSON object per line, keeps _pending + KhataManager Undo
  state alive across turns, supports __MIC__, and emits the documented keys.
"""

from __future__ import annotations

import io
import json
import subprocess
import unittest
import urllib.parse
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from omnivoice_py.app import (
    _MIC_BLOCK_SECONDS,
    _MIC_INITIAL_PROMPT,
    _MIC_SILENCE_STOP_SECONDS,
    _VISION_EXPLAIN_PROMPT,
    _VISION_OCR_PROMPT,
    OmniVoiceApp,
    _MicRecorder,
    run_stdio_json,
)
from omnivoice_py.brain_bridge import BrainBridge, _normalise_voice_slip
from omnivoice_py.remote import macos_remote
from omnivoice_py.remote.base import DeviceRemote, UiSnapshot
from omnivoice_py.vision import wepm_vision


class RecordingRemote(DeviceRemote):
    """In-memory remote that also records the new in-app domains."""

    def __init__(self) -> None:
        self.opened = []
        self.typed = []
        self.clicks = []
        self.browser_searches = []
        self.open_url_calls = []
        self.system_controls = []
        self.hotkeys = []
        self.js_calls = []
        self.whatsapp = []
        self.youtube = []
        self.waits = []
        self.whatsapp_result = (True, "sent message to contact on WhatsApp")
        self.youtube_result = (True, "opened YouTube in Google Chrome")
        self.js_result = (True, "clicked: Login")

    def get_ui_snapshot(self) -> UiSnapshot:
        return UiSnapshot("FakeApp", "Fake Window", [], [])

    def open_app(self, app_name):
        self.opened.append(app_name)
        return True, f"opened {app_name}"

    def verify_button_exists(self, app_name, button_label):
        return False

    def _dispatch_click(self, app_name, button_label):
        self.clicks.append(button_label)
        return True, f"clicked {button_label}"

    def type_text(self, text):
        self.typed.append(text)
        return True, f"typed {text}"

    def open_url(self, url, browser="Google Chrome"):
        self.open_url_calls.append((url, browser))
        return True, f"opened {url} in {browser}"

    def browser_search(self, query, browser="Google Chrome"):
        self.browser_searches.append((query, browser))
        url = "https://www.google.com/search?q=" + urllib.parse.quote(query, safe="")
        return self.open_url(url, browser)

    def system_control(self, action):
        self.system_controls.append(action)
        return True, f"{action} ok"

    def press_hotkey(self, key, modifiers=None):
        self.hotkeys.append((key, modifiers))
        return True, f"pressed {key}"

    # --- new in-app domains -------------------------------------------------
    def chrome_js(self, js_code):
        self.js_calls.append(js_code)
        return self.js_result

    def send_whatsapp_mac(self, contact, message):
        self.whatsapp.append((contact, message))
        return self.whatsapp_result

    def youtube_search_play(self, query):
        self.youtube.append(query)
        return self.youtube_result

    def youtube_search(self, query):
        self.youtube.append(query)
        return True, f"searched YouTube for {query}"

    def wait_seconds(self, seconds):
        self.waits.append(seconds)
        return True, f"waited {seconds}s"


class _SilentSpeaker:
    def speak(self, text, block=False):
        return True


class _FakeListener:
    def __init__(self, mic_text: str = ""):
        self.mic_text = mic_text
        self.mic_calls = 0

    def listen_mic_once(self, prompt: str = "") -> str:
        self.mic_calls += 1
        return self.mic_text

    def listen_once(self, prompt: str = "") -> str:
        return self.mic_text


class _FakeRecorder:
    def __init__(self, text: str):
        self.text = text
        self.calls = 0

    def transcribe_once(self) -> str:
        self.calls += 1
        return self.text


def _make_app(remote, tmp, listener=None, mic_recorder=None):
    kwargs = {
        "data_dir": tmp,
        "remote": remote,
        "speaker": _SilentSpeaker(),
        "brain": BrainBridge(Path(tmp), use_rust=False),
    }
    if listener is not None:
        kwargs["listener"] = listener
    if mic_recorder is not None:
        kwargs["mic_recorder"] = mic_recorder
    return OmniVoiceApp(**kwargs)


def _vision_intent(domain, parameters, target="screen"):
    return {
        "action_domain": domain,
        "target": target,
        "parameters": parameters,
        "confidence": 0.9,
        "requires_confirmation": False,
        "summary": f"Run {domain}",
    }


def test_app_vision_explain_screen_captures_and_describes(monkeypatch, tmp_path):
    app = _make_app(RecordingRemote(), tmp_path)
    calls = {}

    def fake_analyze(path, prompt):
        calls["path"] = path
        calls["prompt"] = prompt
        return "Notes is open with a reminder"

    monkeypatch.setattr(
        wepm_vision, "capture_screen", lambda path=None: "/tmp/omnivoice-shot.png"
    )
    monkeypatch.setattr(wepm_vision, "analyze_image", fake_analyze)

    result = app._execute(_vision_intent("vision_explain_screen", {"mode": "explain"}))

    assert result["ok"] is True
    assert "Notes is open" in result["summary"]
    assert calls["path"] == "/tmp/omnivoice-shot.png"
    assert calls["prompt"] == _VISION_EXPLAIN_PROMPT
    assert result["data"]["mode"] == "explain"


def test_app_vision_read_screen_uses_ocr_prompt(monkeypatch, tmp_path):
    app = _make_app(RecordingRemote(), tmp_path)
    calls = {}

    def fake_analyze(path, prompt):
        calls["path"] = path
        calls["prompt"] = prompt
        return "One\nTwo"

    monkeypatch.setattr(
        wepm_vision, "capture_screen", lambda path=None: "/tmp/omnivoice-ocr.png"
    )
    monkeypatch.setattr(wepm_vision, "analyze_image", fake_analyze)

    result = app._execute(
        _vision_intent("vision_read_screen", {"mode": "ocr", "image_path": ""})
    )

    assert result["ok"] is True
    assert "One\nTwo" in result["summary"]
    assert calls["path"] == "/tmp/omnivoice-ocr.png"
    assert calls["prompt"] == _VISION_OCR_PROMPT


def test_app_vision_read_screen_uses_explicit_image(monkeypatch, tmp_path):
    app = _make_app(RecordingRemote(), tmp_path)
    calls = {}

    def fake_analyze(path, prompt):
        calls["path"] = path
        calls["prompt"] = prompt
        return "Provided text"

    monkeypatch.setattr(
        wepm_vision,
        "capture_screen",
        mock.Mock(side_effect=AssertionError("should not capture when a path is supplied")),
    )
    monkeypatch.setattr(wepm_vision, "analyze_image", fake_analyze)

    result = app._execute(
        _vision_intent(
            "vision_read_screen",
            {"mode": "ocr", "image_path": "/tmp/provided.png"},
        )
    )

    assert result["ok"] is True
    assert calls["path"] == "/tmp/provided.png"


def test_app_vision_locate_reports_hit_and_miss(monkeypatch, tmp_path):
    app = _make_app(RecordingRemote(), tmp_path)

    def hit(target):
        return {
            "ok": True,
            "target": target,
            "image_path": "/tmp/shot.png",
            "text": "{}",
            "found": True,
            "x": 12,
            "y": 34,
            "width": 40,
            "height": 50,
        }

    def miss(target):
        return {
            "ok": True,
            "target": target,
            "image_path": "/tmp/shot.png",
            "text": "{}",
            "found": False,
            "x": None,
            "y": None,
            "width": None,
            "height": None,
        }

    monkeypatch.setattr(wepm_vision, "locate_on_screen", hit)
    result = app._execute(
        _vision_intent("vision_locate", {"target_label": "Settings"}, target="Settings")
    )
    assert result["ok"] is True
    assert "Found Settings on screen at (12, 34)" in result["summary"]
    assert result["data"]["found"] is True
    assert result["data"]["x"] == 12
    assert result["highlight_box"] == [12, 34, 40, 50]
    assert result["data"]["highlight_box"] == [12, 34, 40, 50]

    monkeypatch.setattr(wepm_vision, "locate_on_screen", miss)
    result = app._execute(
        _vision_intent("vision_locate", {"target_label": "Settings"}, target="Settings")
    )
    assert result["ok"] is True
    assert "Could not find Settings on screen." in result["summary"]
    assert result["data"]["found"] is False


def test_app_vision_failure_is_reported(monkeypatch, tmp_path):
    app = _make_app(RecordingRemote(), tmp_path)
    monkeypatch.setattr(
        wepm_vision, "capture_screen", lambda path=None: "/tmp/shot.png"
    )
    monkeypatch.setattr(
        wepm_vision, "analyze_image", mock.Mock(side_effect=RuntimeError("model down"))
    )

    result = app._execute(_vision_intent("vision_explain_screen", {"mode": "explain"}))

    assert result["ok"] is False
    assert "Vision failed" in result["summary"]
    assert result["data"]["error"] == "model down"


def test_app_vision_read_region_uses_read_region(monkeypatch, tmp_path):
    app = _make_app(RecordingRemote(), tmp_path)
    calls = {}

    def fake_read_region(target, image_path=None):
        calls["target"] = target
        calls["image_path"] = image_path
        return wepm_vision.RegionText("Balance: 500", [10, 20, 30, 40])

    monkeypatch.setattr(wepm_vision, "read_region", fake_read_region)

    result = app._execute(
        _vision_intent(
            "vision_read_region",
            {"target_label": "Balance", "mode": "region"},
            target="Balance",
        )
    )

    assert result["ok"] is True
    assert result["summary"] == "Balance: 500"
    assert result["highlight_box"] == [10, 20, 30, 40]
    assert result["data"]["highlight_box"] == [10, 20, 30, 40]
    assert calls == {"target": "Balance", "image_path": None}


def test_app_vision_read_region_accepts_mapping_result(monkeypatch, tmp_path):
    app = _make_app(RecordingRemote(), tmp_path)

    def fake_read_region(target, image_path=None):
        return {
            "text": "Balance: 500",
            "highlight_box": [10, 20, 30, 40],
        }

    monkeypatch.setattr(wepm_vision, "read_region", fake_read_region)

    result = app._execute(
        _vision_intent(
            "vision_read_region",
            {"target_label": "Balance", "mode": "region"},
            target="Balance",
        )
    )

    assert result["ok"] is True
    assert result["summary"] == "Balance: 500"
    assert result["highlight_box"] == [10, 20, 30, 40]
    assert result["data"]["highlight_box"] == [10, 20, 30, 40]


def test_vision_command_through_handle_turn(monkeypatch, tmp_path):
    app = _make_app(RecordingRemote(), tmp_path)
    calls = {}

    def fake_analyze(path, prompt):
        calls["path"] = path
        calls["prompt"] = prompt
        return "Screen text from WePM"

    monkeypatch.setattr(
        wepm_vision, "capture_screen", lambda path=None: "/tmp/omnivoice-shot.png"
    )
    monkeypatch.setattr(wepm_vision, "analyze_image", fake_analyze)

    result = app.handle_turn("explain this screen")

    assert result["ok"] is True
    assert "Screen text from WePM" in result["summary"]
    assert calls["path"] == "/tmp/omnivoice-shot.png"


def test_execute_background_puts_full_bullets_in_summary_and_message(monkeypatch, tmp_path):
    from omnivoice_py.remote import hybrid_browser

    bullets = ["first bullet point", "second bullet point", "third bullet point"]
    monkeypatch.setattr(
        hybrid_browser,
        "fetch_background",
        lambda query, llm_url=None: {
            "ok": True,
            "message": "Background search summarised (3 bullets)",
            "bullets": bullets,
            "backend": "obscura",
            "mode": "background",
            "url": "https://example.com",
            "query": True,
        },
    )
    app = _make_app(RecordingRemote(), tmp_path)
    result = app._execute_background(
        {"action_domain": "background", "parameters": {"query": "test"}},
        research=False,
    )
    expected_bullets = [f"• {bullet}" for bullet in bullets]
    expected = "\n".join(expected_bullets)
    assert result["ok"] is True
    assert result["summary"] == expected
    assert result["message"] == expected
    assert result["data"]["bullets"] == expected_bullets
    assert result["data"]["summary"] == expected
    # The short backend status remains available for diagnostics, but the
    # full bullet summary is not hidden inside data.
    assert result["data"]["status"] == "Background search summarised (3 bullets)"


def test_execute_fetch_background_domain_uses_fetch_background(monkeypatch, tmp_path):
    from omnivoice_py.remote import hybrid_browser

    seen = {}

    def fake_fetch(query, llm_url=None):
        seen["query"] = query
        seen["llm_url"] = llm_url
        return {
            "ok": True,
            "message": "Weather fetched",
            "bullets": ["weather is sunny"],
            "backend": "obscura",
            "mode": "background",
            "url": "",
            "query": True,
        }

    monkeypatch.setattr(hybrid_browser, "fetch_background", fake_fetch)
    app = _make_app(RecordingRemote(), tmp_path)
    result = app._execute(
        {
            "action_domain": "fetch_background",
            "target": "weather",
            "parameters": {"query": "weather"},
        }
    )
    assert result["ok"] is True
    assert seen["query"] == "weather"
    assert "weather is sunny" in result["summary"]


def test_execute_region_image_prefers_ocr_before_vision(tmp_path, monkeypatch):
    image = tmp_path / "region.png"
    image.write_bytes(b"not-a-real-image")
    vision_calls = []

    def forbidden_analyze(path, prompt):
        vision_calls.append((path, prompt))
        raise AssertionError("WePM should not run when OCR succeeds")

    monkeypatch.setattr(wepm_vision, "ocr_image_text", lambda path: "OCR text")
    monkeypatch.setattr(wepm_vision, "analyze_image", forbidden_analyze)
    app = _make_app(RecordingRemote(), tmp_path)

    result = app._execute_region_image(str(image), "Read the region")

    assert result["ok"] is True
    assert result["summary"] == "OCR text"
    assert vision_calls == []


def _run_lines(app, lines):
    reader = io.StringIO("\n".join(lines) + "\n")
    writer = io.StringIO()
    run_stdio_json(app, reader=reader, writer=writer)
    return [json.loads(line) for line in writer.getvalue().splitlines() if line.strip()]


def _fake_run(recorded):
    def _run(cmd, *args, **kwargs):
        recorded.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, "", "")

    return _run


# --------------------------------------------------------------------------- brain


class TestBrainParsing(unittest.TestCase):
    def setUp(self):
        self.brain = BrainBridge(Path("."), use_rust=False)

    def test_whatsapp_parse_is_confirmation_gated(self):
        intent = self.brain.parse_command("Ramesh ko WhatsApp pe hello bhejo", [])
        self.assertEqual(intent["action_domain"], "whatsapp_send")
        self.assertTrue(intent["requires_confirmation"])
        self.assertEqual(intent["parameters"]["contact"], "Ramesh")
        self.assertEqual(intent["parameters"]["message"], "hello")

    def test_vision_commands_parse_to_wepm_intents(self):
        explain = self.brain.parse_command("explain this screen", [])
        self.assertEqual(explain["action_domain"], "vision_explain_screen")
        self.assertEqual(explain["parameters"]["mode"], "explain")

        dekho = self.brain.parse_command("screen dekho", [])
        self.assertEqual(dekho["action_domain"], "vision_explain_screen")

        read = self.brain.parse_command("image read karo", [])
        self.assertEqual(read["action_domain"], "vision_read_screen")
        self.assertEqual(read["parameters"]["mode"], "ocr")
        self.assertEqual(read["parameters"]["image_path"], "")

        locate = self.brain.parse_command("locate Settings on screen", [])
        self.assertEqual(locate["action_domain"], "vision_locate")
        self.assertEqual(locate["parameters"]["target_label"], "Settings")

        longer = self.brain.parse_command("locate Settings app on screen", [])
        self.assertEqual(longer["parameters"]["target_label"], "Settings app")

    def test_voice_slip_normaliser(self):
        self.assertEqual(_normalise_voice_slip("what's up"), "whatsapp")
        self.assertEqual(_normalise_voice_slip("what app"), "whatsapp")
        self.assertEqual(_normalise_voice_slip("you tube"), "youtube")
        self.assertEqual(_normalise_voice_slip("ja ka"), "jake")
        # "ja ka" is a YouTube filler in the common playback phrase; do not
        # turn it into the contact name Jake there.
        self.assertEqual(
            _normalise_voice_slip("bhai chrome ja ka youtube mein song play karo"),
            "bhai chrome ja ka youtube mein song play karo",
        )

    def test_whatsapp_voice_slip_parses_as_send(self):
        intent = self.brain.parse_command("what's up abhishek ko hello bhejo", [])
        self.assertEqual(intent["action_domain"], "whatsapp_send")
        self.assertEqual(intent["parameters"]["contact"], "abhishek")
        self.assertEqual(intent["parameters"]["message"], "hello")

    def test_youtube_play_parse(self):
        intent = self.brain.parse_command("YouTube pe Arijit Singh chalao", [])
        # General play rule: any YouTube play -> search -> wait -> click plan.
        self.assertEqual(intent["action_domain"], "multi_step")
        steps = intent["steps"]
        self.assertEqual(steps[0]["action_domain"], "youtube_search")
        self.assertEqual(steps[0]["target"], "Arijit Singh")
        self.assertEqual(steps[1]["action_domain"], "wait_seconds")
        self.assertEqual(steps[1]["parameters"].get("seconds"), 2)
        self.assertEqual(steps[2]["action_domain"], "chrome_js")
        self.assertIn("ytd-video-renderer a#video-title", steps[2]["parameters"]["js"])
        self.assertFalse(intent["requires_confirmation"])

    def test_web_click_parse(self):
        intent = self.brain.parse_command("page pe Login click karo", [])
        self.assertEqual(intent["action_domain"], "web_click")
        self.assertEqual(intent["parameters"]["button_label"], "Login")

    def test_khata_parse_is_document_excel(self):
        intent = self.brain.parse_command(
            "cheeni 90 rupaye Ramesh ke khate mein likho", []
        )
        self.assertEqual(intent["action_domain"], "document_excel")
        self.assertEqual(float(intent["parameters"]["amount"]), 90.0)


# --------------------------------------------------------------------------- adapter


class TestMacOsRemoteInAppDomains(unittest.TestCase):
    def test_chrome_js_embeds_script_in_chrome_applescript(self):
        remote = macos_remote.MacOsRemote()
        js = "document.querySelector('Login').click()"
        with mock.patch.object(
            macos_remote, "_run_osascript", return_value=(0, "clicked: Login", "")
        ) as osa:
            ok, message = remote.chrome_js(js)
        self.assertTrue(ok, message)
        self.assertEqual(message, "clicked: Login")
        script = osa.call_args[0][0]
        self.assertIn("Google Chrome", script)
        self.assertIn("execute front window's active tab javascript", script)
        self.assertIn("document.querySelector", script)

    def test_chrome_js_surfaces_page_errors(self):
        remote = macos_remote.MacOsRemote()
        with mock.patch.object(
            macos_remote, "_run_osascript", return_value=(0, "ERROR: no front window", "")
        ):
            ok, message = remote.chrome_js("1 + 1")
        self.assertFalse(ok)
        self.assertIn("ERROR", message)

    def test_chrome_js_handles_osascript_failure(self):
        remote = macos_remote.MacOsRemote()
        with mock.patch.object(macos_remote, "_run_osascript", return_value=(1, "", "boom")):
            ok, message = remote.chrome_js("1 + 1")
        self.assertFalse(ok)
        self.assertEqual(message, "boom")

    def test_youtube_search_play_opens_encoded_url(self):
        recorded = []
        remote = macos_remote.MacOsRemote()
        with mock.patch.object(
            macos_remote.subprocess, "run", side_effect=_fake_run(recorded)
        ):
            ok, message = remote.youtube_search_play("Arijit Singh")
        self.assertTrue(ok, message)
        opens = [c for c in recorded if c and c[0] == "open" and "-a" in c]
        self.assertTrue(opens, recorded)
        expected = "https://www.youtube.com/results?search_query=" + urllib.parse.quote(
            "Arijit Singh", safe=""
        )
        self.assertIn(expected, " ".join(opens[0]))
        self.assertIn("Google Chrome", " ".join(opens[0]))

    def test_send_whatsapp_mac_sends_after_opening(self):
        recorded = []
        remote = macos_remote.MacOsRemote()
        with mock.patch.object(macos_remote, "WHATSAPP_LAUNCH_PAUSE_SECONDS", 0), mock.patch.object(
            macos_remote, "WHATSAPP_CHAT_PAUSE_SECONDS", 0
        ), mock.patch.object(
            macos_remote.subprocess, "run", side_effect=_fake_run(recorded)
        ), mock.patch.object(
            macos_remote, "_run_osascript", return_value=(0, "", "")
        ) as osa, mock.patch.object(
            macos_remote, "_whatsapp_native_available", return_value=True
        ), mock.patch.object(
            remote, "_focus_sidebar_search_ax", return_value=(True, "sidebar Search focused")
        ), mock.patch.object(
            remote, "_select_contact_chat", return_value=(True, "verified")
        ):
            ok, message = remote.send_whatsapp_mac("Ramesh", "hello")
        self.assertTrue(ok, message)
        # open -a WhatsApp via the `open` command
        self.assertIn(["open", "-a", "WhatsApp"], recorded, recorded)
        # Accessibility sidebar-search focus, Cmd+A+Delete clear, contact,
        # select/verify the chat, message, Return. The finder is mocked; the
        # scripts for the clear/type/send steps are asserted below.
        self.assertGreater(osa.call_count, 5, osa.call_count)
        self.assertTrue(any("activate" in call[0][0] for call in osa.call_args_list))
        self.assertTrue(any("frontmost" in call[0][0] for call in osa.call_args_list))
        joined = " ".join(call[0][0] for call in osa.call_args_list)
        self.assertIn("Ramesh", joined)
        self.assertIn("hello", joined)
        self.assertIn('keystroke "a" using {command down}', joined)  # Cmd+A clear
        self.assertIn("key code 51", joined)  # Delete (51 on this build)
        self.assertNotIn('keystroke "f" using command down', joined)  # no Cmd+F
        self.assertLess(joined.index("Ramesh"), joined.index("hello"))

    def test_send_whatsapp_mac_aborts_when_open_fails(self):
        remote = macos_remote.MacOsRemote()

        def failing_run(cmd, *args, **kwargs):
            return subprocess.CompletedProcess(cmd, 1, "", "boom")

        with mock.patch.object(
            macos_remote, "WHATSAPP_LAUNCH_PAUSE_SECONDS", 0
        ), mock.patch.object(
            macos_remote, "WHATSAPP_CHAT_PAUSE_SECONDS", 0
        ), mock.patch.object(
            macos_remote.subprocess, "run", side_effect=failing_run
        ), mock.patch.object(
            macos_remote, "_run_osascript", return_value=(0, "", "")
        ) as osa, mock.patch.object(
            macos_remote, "_whatsapp_native_available", return_value=True
        ):
            ok, message = remote.send_whatsapp_mac("Ramesh", "hello")
        self.assertFalse(ok)
        self.assertIn("open WhatsApp failed", message)
        self.assertEqual(osa.call_count, 0)  # no keystrokes after a failed open



    def test_open_app_whatsapp_falls_back_to_web_when_missing(self):
        recorded = []
        remote = macos_remote.MacOsRemote()
        with mock.patch.object(
            macos_remote, "_whatsapp_native_available", return_value=False
        ), mock.patch.object(
            macos_remote.subprocess, "run", side_effect=_fake_run(recorded)
        ), mock.patch.object(
            macos_remote, "_run_osascript", return_value=(0, "", "")
        ), mock.patch.object(macos_remote.time, "sleep", return_value=None):
            ok, message = remote.open_app("WhatsApp")
        self.assertTrue(ok, message)
        # Never launches the (missing) app; opens the web app in Chrome instead.
        self.assertNotIn(["open", "-a", "WhatsApp"], recorded, recorded)
        self.assertIn(
            ["open", "-a", "Google Chrome", "https://web.whatsapp.com"],
            recorded,
            recorded,
        )



    def test_whatsapp_native_available_path(self):
        with mock.patch.object(macos_remote.os.path, "exists", return_value=True):
            self.assertTrue(macos_remote._whatsapp_native_available())

    def test_whatsapp_native_available_launchservices(self):
        # Not in /Applications, but registered with LaunchServices (open -Ra).
        with mock.patch.object(macos_remote.os.path, "exists", return_value=False), mock.patch.object(
            macos_remote.subprocess,
            "run",
            return_value=subprocess.CompletedProcess(["open", "-Ra", "WhatsApp"], 0, "", ""),
        ) as run:
            self.assertTrue(macos_remote._whatsapp_native_available())
        run.assert_called_once()
        self.assertEqual(run.call_args[0][0], ["open", "-Ra", "WhatsApp"])

    def test_whatsapp_native_available_missing(self):
        with mock.patch.object(macos_remote.os.path, "exists", return_value=False), mock.patch.object(
            macos_remote.subprocess,
            "run",
            return_value=subprocess.CompletedProcess(["open", "-Ra", "WhatsApp"], 1, "", "not installed"),
        ):
            self.assertFalse(macos_remote._whatsapp_native_available())

    def test_open_app_whatsapp_uses_native_when_installed(self):
        recorded = []
        remote = macos_remote.MacOsRemote()
        with mock.patch.object(
            macos_remote, "_whatsapp_native_available", return_value=True
        ), mock.patch.object(
            macos_remote.subprocess, "run", side_effect=_fake_run(recorded)
        ), mock.patch.object(
            macos_remote, "_run_osascript", return_value=(0, "", "")
        ), mock.patch.object(macos_remote.time, "sleep", return_value=None):
            ok, message = remote.open_app("WhatsApp")
        self.assertTrue(ok, message)
        # Native app launched directly; no web fallback.
        self.assertIn(["open", "-a", "WhatsApp"], recorded, recorded)
        self.assertNotIn(
            ["open", "-a", "Google Chrome", "https://web.whatsapp.com"], recorded, recorded
        )


# --------------------------------------------------------------------------- wiring


class TestStdioWiring(unittest.TestCase):
    def test_whatsapp_pending_then_confirm_executes_once(self):
        with TemporaryDirectory() as tmp:
            remote = RecordingRemote()
            app = _make_app(remote, tmp)
            # turn 1: asks for confirmation, must NOT send yet
            first = _run_lines(app, ["Ramesh ko WhatsApp pe hello bhejo"])
            self.assertEqual(len(first), 1)
            self.assertTrue(first[0]["pending"])
            self.assertFalse(first[0]["executed"])
            self.assertEqual(remote.whatsapp, [])
            # turn 2: confirm -> executes
            second = _run_lines(app, ["haan"])
            self.assertEqual(len(second), 1)
            self.assertTrue(second[0]["executed"])
            self.assertFalse(second[0]["pending"])
            self.assertEqual(remote.whatsapp, [("Ramesh", "hello")])

    def test_typed_command_clears_stale_pending(self):
        with TemporaryDirectory() as tmp:
            remote = RecordingRemote()
            app = _make_app(remote, tmp)
            first = _run_lines(app, ["Ramesh ko WhatsApp pe hello bhejo"])
            self.assertTrue(first[0]["pending"])
            # The macOS UI sends this before a typed command; the reset is
            # silent and the following command must execute as a new turn.
            second = _run_lines(app, ["__CLEAR_PENDING__", "open Notes"])
            self.assertEqual(len(second), 1)
            self.assertTrue(second[0]["executed"])
            self.assertFalse(second[0]["pending"])
            self.assertEqual(remote.whatsapp, [])
            self.assertIn("Notes", remote.opened)

    def test_browser_search_query_cleaned_before_remote(self):
        with TemporaryDirectory() as tmp:
            remote = RecordingRemote()
            app = _make_app(remote, tmp)
            out = _run_lines(app, ["search me iphone ka prize ka summary"])
            self.assertTrue(out[0]["executed"])
            self.assertTrue(remote.browser_searches)
            self.assertEqual(remote.browser_searches[-1][0], "iphone price")

    def test_confirmation_aliases_resolve_pending(self):
        with TemporaryDirectory() as tmp:
            remote = RecordingRemote()
            app = _make_app(remote, tmp)
            for word in ("yes", "confirm"):
                lines = _run_lines(app, ["Ramesh ko WhatsApp pe hello bhejo", word])
                self.assertTrue(lines[0]["pending"])
                self.assertTrue(lines[1]["executed"])
                self.assertEqual(len(remote.whatsapp), 1)
                remote.whatsapp.clear()
            for word in ("no", "cancel"):
                lines = _run_lines(app, ["Ramesh ko WhatsApp pe hello bhejo", word])
                self.assertTrue(lines[0]["pending"])
                self.assertFalse(lines[1]["executed"])
                self.assertTrue(lines[1]["cancelled"])
                self.assertEqual(remote.whatsapp, [])

    def test_stdio_flushes_each_line(self):
        class _FlushWriter(io.StringIO):
            def __init__(self) -> None:
                super().__init__()
                self.flushes = 0

            def flush(self) -> None:
                self.flushes += 1
                super().flush()

        with TemporaryDirectory() as tmp:
            remote = RecordingRemote()
            app = _make_app(remote, tmp)
            writer = _FlushWriter()
            run_stdio_json(
                app,
                reader=io.StringIO("open notes\nopen notes\n"),
                writer=writer,
            )
            self.assertEqual(writer.flushes, 2)
            lines = [
                json.loads(line)
                for line in writer.getvalue().splitlines()
                if line.strip()
            ]
            self.assertEqual(len(lines), 2)
            self.assertTrue(all(line["executed"] for line in lines))

    def test_youtube_play_executes(self):
        with TemporaryDirectory() as tmp:
            remote = RecordingRemote()
            app = _make_app(remote, tmp)
            lines = _run_lines(app, ["YouTube pe Arijit Singh chalao"])
            self.assertEqual(len(lines), 1)
            self.assertTrue(lines[0]["executed"])
            self.assertEqual(lines[0]["intent"]["action_domain"], "multi_step")
            # Executes as youtube_search -> wait_seconds -> chrome_js (click first video)
            self.assertEqual(remote.youtube, ["Arijit Singh"])
            self.assertEqual(remote.waits, [2])
            self.assertTrue(remote.js_calls)
            self.assertIn("ytd-video-renderer a#video-title", remote.js_calls[0])

    def test_web_click_executes_with_chrome_js(self):
        with TemporaryDirectory() as tmp:
            remote = RecordingRemote()
            app = _make_app(remote, tmp)
            lines = _run_lines(app, ["page pe Login click karo"])
            self.assertEqual(len(lines), 1)
            self.assertTrue(lines[0]["executed"])
            self.assertEqual(lines[0]["intent"]["action_domain"], "web_click")
            self.assertEqual(len(remote.js_calls), 1)
            self.assertIn("Login", remote.js_calls[0])

    def test_whatsapp_failure_is_reported_not_executed(self):
        with TemporaryDirectory() as tmp:
            remote = RecordingRemote()
            remote.whatsapp_result = (False, "WhatsApp not found")
            app = _make_app(remote, tmp)
            lines = _run_lines(app, ["Ramesh ko WhatsApp pe hello bhejo", "haan"])
            self.assertEqual(len(lines), 2)
            self.assertTrue(lines[0]["pending"])
            self.assertFalse(lines[1]["executed"])
            self.assertFalse(lines[1]["ok"])
            self.assertEqual(remote.whatsapp, [("Ramesh", "hello")])  # called, but failed

    def test_stdio_payload_has_protocol_keys(self):
        with TemporaryDirectory() as tmp:
            remote = RecordingRemote()
            app = _make_app(remote, tmp)
            lines = _run_lines(app, ["YouTube pe Arijit Singh chalao"])
            payload = lines[0]
            for key in ("ok", "executed", "pending", "message", "intent", "result"):
                self.assertIn(key, payload)
            self.assertIsInstance(payload["intent"], dict)
            self.assertIn("action_domain", payload["intent"])


# --------------------------------------------------------------------------- state


class TestStdioStateAcrossTurns(unittest.TestCase):
    def test_khata_append_then_undo_across_turns(self):
        with TemporaryDirectory() as tmp, mock.patch(
            "omnivoice_py.app.generate_receipt_pdf",
            return_value={"path": "fake.pdf", "qr_stamped": False},
        ):
            remote = RecordingRemote()
            app = _make_app(remote, tmp)
            # turn 1: ask for confirmation, then confirm to append
            lines = _run_lines(
                app,
                ["cheeni 90 rupaye Ramesh ke khate mein likho", "haan"],
            )
            self.assertEqual(len(lines), 2)
            # 1) parse asks for confirmation
            self.assertTrue(lines[0]["pending"])
            self.assertEqual(lines[0]["intent"]["action_domain"], "document_excel")
            # 2) confirm appends the entry (khata state persists in the process)
            self.assertTrue(lines[1]["executed"])
            khata_path = lines[1]["result"]["khata_path"]
            self.assertTrue(khata_path)
            self.assertEqual(app.khata.get_summary()["total_entries"], 1)
            # turn 2: undo removes it (state alive across turns, same process)
            undone = _run_lines(app, ["undo"])
            self.assertEqual(len(undone), 1)
            self.assertTrue(undone[0]["executed"])
            self.assertTrue(undone[0]["result"]["undo_ok"])
            self.assertEqual(app.khata.get_summary()["total_entries"], 0)

    def test_mic_capture_feeds_the_turn(self):
        with TemporaryDirectory() as tmp:
            remote = RecordingRemote()
            recorder = _FakeRecorder("open notes")
            app = _make_app(remote, tmp, mic_recorder=recorder)
            lines = _run_lines(app, ["__MIC__"])
            self.assertEqual(len(lines), 1)
            self.assertTrue(lines[0]["executed"])
            self.assertEqual(lines[0]["transcript"], "open notes")
            self.assertEqual(lines[0]["intent"]["action_domain"], "open_app")
            self.assertIn("notes", [a.lower() for a in remote.opened])
            self.assertEqual(recorder.calls, 1)

    def test_mic_recorder_loads_whisper_small_once(self):
        import sys
        import types

        calls = []

        class FakeModel:
            def __init__(self, *args, **kwargs):
                calls.append((args, kwargs))

        fake = types.ModuleType("faster_whisper")
        fake.WhisperModel = FakeModel
        with mock.patch.dict(sys.modules, {"faster_whisper": fake}):
            recorder = _MicRecorder()
            first = recorder._load_model()
            second = recorder._load_model()
            self.assertIs(first, second)
            self.assertEqual(len(calls), 1)
            args, kwargs = calls[0]
            self.assertEqual(args[0], "small")
            self.assertEqual(kwargs, {"device": "cpu", "compute_type": "int8"})

    def test_mic_transcribe_forces_english_and_roman_prompt(self):
        import struct

        class Segment:
            def __init__(self, text):
                self.text = text

        class Model:
            def __init__(self):
                self.kwargs = None

            def transcribe(self, _path, **kwargs):
                self.kwargs = kwargs
                return [Segment(" hello ")], None

        model = Model()
        frames = struct.pack("<h", 1000) * 800
        recorder = _MicRecorder(
            model_loader=lambda: model,
            record_fn=lambda: frames,
        )
        self.assertEqual(recorder.transcribe_once(), "hello")
        self.assertEqual(model.kwargs["language"], "en")
        self.assertEqual(model.kwargs["initial_prompt"], _MIC_INITIAL_PROMPT)
        self.assertTrue(model.kwargs["vad_filter"])
        self.assertNotRegex(
            _MIC_INITIAL_PROMPT,
            r"[\u0900-\u097f]",
            "Whisper prompt must stay in Roman script",
        )
        for phrase in (
            "YouTube mein kesariya song play karo",
            "WhatsApp pe Abhishek ko hello message bhejo",
            "background iphone price summary",
            "explain this screen",
        ):
            self.assertIn(phrase, _MIC_INITIAL_PROMPT)

    def test_mic_recorder_stops_after_one_second_silence(self):
        import struct
        import sys
        import types

        block = 800  # 16 kHz * 0.05s
        block_bytes = block * 2
        # The recorder now spends ~0.2s learning the ambient floor first.
        blocks = [b"\x00" * block_bytes] * 4
        blocks.append(struct.pack("<h", 10000) * (block_bytes // 2))
        blocks.extend([b"\x00" * block_bytes] * 20)

        class FakeStream:
            def __init__(self):
                self.index = 0

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def read(self, _blocksize):
                if self.index >= len(blocks):
                    raise AssertionError("recorder kept reading after silence")
                data = blocks[self.index]
                self.index += 1
                return data, False

        fake = types.ModuleType("sounddevice")
        fake.RawInputStream = lambda **kwargs: FakeStream()
        with mock.patch.dict(sys.modules, {"sounddevice": fake}):
            frames = _MicRecorder()._record()
        self.assertIsNotNone(frames)
        # Ambient blocks are consumed as the noise floor, not included in the clip.
        expected_blocks = 1 + int(_MIC_SILENCE_STOP_SECONDS / _MIC_BLOCK_SECONDS)
        self.assertEqual(len(frames), expected_blocks * block_bytes)


if __name__ == "__main__":
    unittest.main()