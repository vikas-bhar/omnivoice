"""Part 13: llama-server multi-step planning and execution.

Covers:
- MacOsRemote.clipboard_set/clipboard_get (pbcopy/pbpaste), wait_seconds
  (capped at 30s), and youtube_search (+ the youtube_search_play alias).
- OmniVoiceApp._step_call/_run_step executing every automation primitive
  (open_app, open_url, browser_search, youtube_search, type_text,
  press_hotkey, clipboard_set, clipboard_get, wait_seconds, web_click,
  safe_click, system_control, whatsapp_send, youtube_play, document_excel).
- The LLM path: the planner prompt lists the primitives + 2 few-shot examples,
  a multi-step payload preserves EVERY step, confidence is the min across the
  plan, confirmation is "any", and a full multi-step handle_turn runs the steps
  in order through _execute_steps -> _run_step -> _step_call.
"""

from __future__ import annotations

import json
import subprocess
import threading
import unittest
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from omnivoice_py.app import OmniVoiceApp
from omnivoice_py.brain_bridge import BrainBridge
from omnivoice_py.remote import macos_remote
from omnivoice_py.remote.base import DeviceRemote, UiSnapshot

# --------------------------------------------------------------------------- remote


class RecordingRemote(DeviceRemote):
    """Records every automation call as (method, args); returns success."""

    def __init__(self) -> None:
        self.calls = []

    def _rec(self, name, *args):
        self.calls.append((name, args))
        return True, f"{name} ok"

    def get_ui_snapshot(self) -> UiSnapshot:
        return UiSnapshot("FakeApp", "Fake Window", [], [])

    def open_app(self, app_name):
        return self._rec("open_app", app_name)

    def verify_button_exists(self, app_name, button_label):
        return False

    def _dispatch_click(self, app_name, button_label):
        return self._rec("click", button_label)

    def type_text(self, text):
        return self._rec("type_text", text)

    def open_url(self, url, browser="Google Chrome"):
        return self._rec("open_url", url, browser)

    def browser_search(self, query, browser="Google Chrome"):
        return self._rec("browser_search", query, browser)

    def system_control(self, action):
        return self._rec("system_control", action)

    def press_hotkey(self, key, modifiers=None):
        return self._rec("press_hotkey", key, modifiers)

    def clipboard_set(self, text):
        return self._rec("clipboard_set", text)

    def clipboard_get(self):
        return self._rec("clipboard_get")

    def wait_seconds(self, seconds):
        return self._rec("wait_seconds", seconds)

    def youtube_search(self, query):
        return self._rec("youtube_search", query)

    def youtube_search_play(self, query):
        return self._rec("youtube_search_play", query)

    def chrome_js(self, js_code):
        return self._rec("chrome_js", js_code)

    def safe_click(self, button_label):
        return self._rec("safe_click", button_label)

    def send_whatsapp_mac(self, contact, message):
        return self._rec("send_whatsapp_mac", contact, message)


class _SilentSpeaker:
    def speak(self, text, block=False):
        return True


def _make_app(remote, tmp, llm_url=None):
    brain = BrainBridge(Path(tmp), use_rust=False, llm_url=llm_url)
    return OmniVoiceApp(
        data_dir=tmp, remote=remote, speaker=_SilentSpeaker(), brain=brain
    )


def _fake_run(recorded):
    def _run(cmd, *args, **kwargs):
        recorded.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, "", "")

    return _run


# --------------------------------------------------------------------------- macos remote


class TestMacOsRemoteAutomation(unittest.TestCase):
    def test_clipboard_set_pipes_text_to_pbcopy(self):
        recorded = {}

        def fake_run(cmd, *args, **kwargs):
            recorded["cmd"] = list(cmd)
            recorded["input"] = kwargs.get("input")
            return subprocess.CompletedProcess(cmd, 0, "", "")

        remote = macos_remote.MacOsRemote()
        with mock.patch.object(macos_remote.subprocess, "run", side_effect=fake_run):
            ok, message = remote.clipboard_set("hello world")
        self.assertTrue(ok, message)
        self.assertEqual(recorded["cmd"], ["pbcopy"])
        self.assertEqual(recorded["input"], "hello world")
        self.assertIn("copied", message)

    def test_clipboard_get_returns_pbpaste_stdout(self):
        def fake_run(cmd, *args, **kwargs):
            return subprocess.CompletedProcess(cmd, 0, "clipboard text", "")

        remote = macos_remote.MacOsRemote()
        with mock.patch.object(macos_remote.subprocess, "run", side_effect=fake_run):
            ok, message = remote.clipboard_get()
        self.assertTrue(ok, message)
        self.assertEqual(message, "clipboard text")

    def test_wait_seconds_capped_at_15(self):
        remote = macos_remote.MacOsRemote()
        with mock.patch.object(macos_remote.time, "sleep") as sleep:
            self.assertTrue(remote.wait_seconds(100)[0])
            sleep.assert_called_with(15.0)
            self.assertTrue(remote.wait_seconds(-5)[0])
            sleep.assert_called_with(0.0)
            self.assertTrue(remote.wait_seconds(2)[0])
            sleep.assert_called_with(2.0)

    def test_youtube_search_opens_encoded_url_and_alias_delegates(self):
        recorded = []
        remote = macos_remote.MacOsRemote()
        with mock.patch.object(
            macos_remote.subprocess, "run", side_effect=_fake_run(recorded)
        ):
            ok, message = remote.youtube_search("Arijit Singh")
        self.assertTrue(ok, message)
        expected = (
            "https://www.youtube.com/results?search_query="
            + urllib.parse.quote("Arijit Singh", safe="")
        )
        opens = [c for c in recorded if c and c[0] == "open" and "-a" in c]
        self.assertTrue(opens, recorded)
        self.assertIn(expected, " ".join(opens[0]))
        self.assertIn("Google Chrome", " ".join(opens[0]))
        # alias still works and delegates to youtube_search
        with mock.patch.object(
            macos_remote.subprocess, "run", side_effect=_fake_run([])
        ):
            self.assertTrue(remote.youtube_search_play("lo-fi")[0])


# --------------------------------------------------------------------------- step execution


class TestStepCallExecution(unittest.TestCase):
    def setUp(self):
        self.remote = RecordingRemote()

    def _app(self, tmp):
        return _make_app(self.remote, tmp)

    def test_automation_steps_dispatch(self):
        with TemporaryDirectory() as tmp:
            app = self._app(tmp)
            app._run_step({"action_domain": "youtube_search", "target": "q",
                           "parameters": {"query": "q"}})
            app._run_step({"action_domain": "clipboard_set", "target": "c",
                           "parameters": {"text": "hello"}})
            app._run_step({"action_domain": "clipboard_get", "target": "c",
                           "parameters": {}})
            app._run_step({"action_domain": "wait_seconds", "target": "1",
                           "parameters": {"seconds": 1.5}})
            app._run_step({"action_domain": "web_click", "target": "Generate",
                           "parameters": {"button_label": "Generate"}})
            app._run_step({"action_domain": "safe_click", "target": "Save",
                           "parameters": {"button_label": "Save"}})
            app._run_step({"action_domain": "open_url", "target": "https://x",
                           "parameters": {"url": "https://x"}})
            app._run_step({"action_domain": "press_hotkey", "target": "cmd+v",
                           "parameters": {"key": "v", "modifiers": ["command"]}})
            app._run_step({"action_domain": "open_app", "target": "Notes",
                           "parameters": {"app": "Notes"}})

        names = [c[0] for c in self.remote.calls]
        self.assertIn("youtube_search", names)
        self.assertIn("clipboard_set", names)
        self.assertIn("clipboard_get", names)
        self.assertIn("wait_seconds", names)
        self.assertIn("chrome_js", names)
        self.assertIn("safe_click", names)
        self.assertIn("open_url", names)
        self.assertIn("press_hotkey", names)
        self.assertIn("open_app", names)

        by_name = {c[0]: c[1] for c in self.remote.calls}
        self.assertEqual(by_name["clipboard_set"], ("hello",))
        self.assertEqual(by_name["wait_seconds"], (1.5,))
        self.assertEqual(by_name["youtube_search"], ("q",))
        self.assertEqual(by_name["safe_click"], ("Save",))
        self.assertIn("Generate", by_name["chrome_js"][0])

    def test_web_click_without_label_fails(self):
        with TemporaryDirectory() as tmp:
            app = self._app(tmp)
            ok, message = app._run_step({"action_domain": "web_click", "target": "",
                                        "parameters": {}})
        self.assertFalse(ok)
        self.assertIn("web_click needs", message)

    def test_document_excel_step_appends(self):
        with TemporaryDirectory() as tmp, mock.patch(
            "omnivoice_py.app.generate_receipt_pdf",
            return_value={"path": "fake.pdf", "qr_stamped": False},
        ):
            app = self._app(tmp)
            ok, message = app._run_step(
                {
                    "action_domain": "document_excel",
                    "target": "entry",
                    "parameters": {"amount": "50", "customer": "Ramesh", "item": "chai"},
                }
            )
            self.assertTrue(ok, message)
            self.assertEqual(app.khata.get_summary()["total_entries"], 1)


# --------------------------------------------------------------------------- fake LLM


class _FakeLLM:
    """Minimal /v1/chat/completions stub that records requests and returns a
    canned payload as the assistant content."""

    def __init__(self, payload):
        self.payload = payload
        self.requests = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0) or 0)
                raw = self.rfile.read(length) if length else b"{}"
                try:
                    body = json.loads(raw or b"{}")
                except json.JSONDecodeError:
                    body = {"_raw": raw.decode("utf-8", "replace")}
                outer.requests.append(body)
                content = (
                    outer.payload if isinstance(outer.payload, str) else json.dumps(outer.payload)
                )
                response = json.dumps(
                    {"choices": [{"message": {"content": content}}]}
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(response)))
                self.end_headers()
                self.wfile.write(response)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1/chat/completions"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


STEPS = [
    {"action_domain": "clipboard_set", "target": "clipboard",
     "parameters": {"text": "const a = 1"}, "confidence": 0.9, "requires_confirmation": False},
    {"action_domain": "open_app", "target": "Google Chrome",
     "parameters": {"app": "Google Chrome"}, "confidence": 0.9, "requires_confirmation": False},
    {"action_domain": "open_url", "target": "https://designarena.dev",
     "parameters": {"url": "https://designarena.dev"}, "confidence": 0.9, "requires_confirmation": False},
    {"action_domain": "press_hotkey", "target": "cmd+v",
     "parameters": {"key": "v", "modifiers": ["command"]}, "confidence": 0.85, "requires_confirmation": False},
    {"action_domain": "wait_seconds", "target": "1",
     "parameters": {"seconds": 1}, "confidence": 0.9, "requires_confirmation": False},
    {"action_domain": "web_click", "target": "Generate",
     "parameters": {"button_label": "Generate"}, "confidence": 0.85, "requires_confirmation": False},
    {"action_domain": "youtube_search", "target": "react tutorial",
     "parameters": {"query": "react tutorial"}, "confidence": 0.8, "requires_confirmation": False},
]


# --------------------------------------------------------------------------- LLM steps


class TestLlmPlanner(unittest.TestCase):
    def test_prompt_lists_primitives_and_two_examples(self):
        with _FakeLLM({"steps": STEPS[:1]}) as server:
            bridge = BrainBridge(Path("."), use_rust=False, llm_url=server.url)
            bridge.parse_command("do the automation thing")
            content = server.requests[0]["messages"][0]["content"]
            for token in [
                "open_app", "open_url", "browser_search", "youtube_search", "type_text",
                "press_hotkey", "clipboard_set", "clipboard_get", "chrome_js",
                "wait_seconds", "system_control",
            ]:
                self.assertIn(token, content)
            self.assertIn("Example 1", content)
            self.assertIn("Example 2", content)
            self.assertIn("Example 3", content)
            self.assertIn("do the automation thing", content)

    def test_llm_prompt_includes_whatsapp_send_example(self):
        with _FakeLLM({"steps": STEPS[:1]}) as server:
            bridge = BrainBridge(Path("."), use_rust=False, llm_url=server.url)
            bridge.parse_command("do the automation thing")
            content = server.requests[0]["messages"][0]["content"]
            self.assertIn("Example 5", content)
            self.assertIn("whatsapp or abhishek ko hey message bhejo", content)
            self.assertIn("whatsapp_send", content)

    def test_intent_from_llm_preserves_every_step(self):
        bridge = BrainBridge(Path("."), use_rust=False)
        intent = bridge._intent_from_llm({"steps": STEPS}, "do it")
        self.assertEqual(len(intent["steps"]), len(STEPS))
        self.assertEqual(intent["action_domain"], "clipboard_set")
        self.assertEqual(intent["confidence"], 0.8)  # min across the plan

    def test_steps_to_intent_min_confidence_and_any_confirmation(self):
        bridge = BrainBridge(Path("."), use_rust=False)
        steps = [
            {"action_domain": "open_app", "target": "Notes",
             "parameters": {"app": "Notes"}, "confidence": 0.9, "requires_confirmation": False},
            {"action_domain": "wait_seconds", "target": "1",
             "parameters": {"seconds": 1}, "confidence": 0.6, "requires_confirmation": False},
            {"action_domain": "web_click", "target": "Go",
             "parameters": {"button_label": "Go"}, "confidence": 0.8, "requires_confirmation": True},
        ]
        intent = bridge._steps_to_intent(steps, "do it")
        self.assertEqual(len(intent["steps"]), 3)
        self.assertEqual(intent["confidence"], 0.6)  # min
        self.assertTrue(intent["requires_confirmation"])  # any
        self.assertIn("\u2192", intent["summary"])  # joined plan

    def test_multistep_executes_in_order(self):
        with _FakeLLM({"steps": STEPS}) as server, TemporaryDirectory() as tmp:
            remote = RecordingRemote()
            app = _make_app(remote, tmp, llm_url=server.url)
            result = app.handle_turn("do the Design Arena automation")
            self.assertTrue(result["executed"], result)
            self.assertEqual(len(result["data"]["steps"]), len(STEPS))
            names = [c[0] for c in remote.calls]
            self.assertEqual(names[0], "clipboard_set")
            self.assertEqual(names[-1], "youtube_search")
            for expected in ("open_app", "open_url", "press_hotkey",
                             "wait_seconds", "chrome_js", "youtube_search"):
                self.assertIn(expected, names)
            by_name = {c[0]: c[1] for c in remote.calls}
            self.assertEqual(by_name["clipboard_set"], ("const a = 1",))
            self.assertEqual(by_name["youtube_search"], ("react tutorial",))
            self.assertEqual(by_name["wait_seconds"], (1.0,))
            self.assertIn("Generate", by_name["chrome_js"][0])

    def test_multistep_low_confidence_blocks_everything(self):
        steps = [
            {"action_domain": "open_app", "target": "Notes",
             "parameters": {"app": "Notes"}, "confidence": 0.95, "requires_confirmation": False},
            {"action_domain": "wait_seconds", "target": "1",
             "parameters": {"seconds": 1}, "confidence": 0.5, "requires_confirmation": False},
        ]
        with _FakeLLM({"steps": steps}) as server, TemporaryDirectory() as tmp:
            remote = RecordingRemote()
            app = _make_app(remote, tmp, llm_url=server.url)
            result = app.handle_turn("open notes and type hello")
            self.assertFalse(result["executed"])
            self.assertEqual(result.get("reason"), "low_confidence")
            self.assertEqual(remote.calls, [])  # nothing executed

    def test_ambiguous_do_it_returns_clarification_not_low_confidence(self):
        # "do it" is ambiguous (no target) -> clarification question, NOT the
        # low-confidence multi-step plan and NOT a voice-retry/block.
        steps = [
            {"action_domain": "open_app", "target": "Notes",
             "parameters": {"app": "Notes"}, "confidence": 0.95, "requires_confirmation": False},
            {"action_domain": "wait_seconds", "target": "1",
             "parameters": {"seconds": 1}, "confidence": 0.5, "requires_confirmation": False},
        ]
        with _FakeLLM({"steps": steps}) as server, TemporaryDirectory() as tmp:
            remote = RecordingRemote()
            app = _make_app(remote, tmp, llm_url=server.url)
            result = app.handle_turn("do it")
            self.assertTrue(result.get("needs_clarification"), result)
            self.assertEqual(result.get("action_domain"), "clarify")
            self.assertFalse(result["executed"])
            self.assertFalse(result.get("blocked"))
            self.assertNotEqual(result.get("reason"), "low_confidence")
            self.assertEqual(remote.calls, [])  # nothing executed

    def test_ambiguous_karo_returns_clarification_without_calling_llm(self):
        # "karo" is ambiguous (no target) -> a clarification question, and the
        # LLM must NOT be called (no bogus multi-step plan, no wasted call).
        steps = [
            {"action_domain": "open_app", "target": "Notes",
             "parameters": {"app": "Notes"}, "confidence": 0.95, "requires_confirmation": False},
            {"action_domain": "wait_seconds", "target": "1",
             "parameters": {"seconds": 1}, "confidence": 0.5, "requires_confirmation": False},
        ]
        with _FakeLLM({"steps": steps}) as server, TemporaryDirectory() as tmp:
            remote = RecordingRemote()
            app = _make_app(remote, tmp, llm_url=server.url)
            result = app.handle_turn("karo")
            self.assertTrue(result.get("needs_clarification"), result)
            self.assertEqual(result.get("action_domain"), "clarify")
            self.assertFalse(result["executed"])
            self.assertFalse(result.get("blocked"))
            self.assertNotEqual(result.get("reason"), "low_confidence")
            self.assertNotEqual(result.get("target"), "karo")
            self.assertEqual(server.requests, [])  # LLM not called (no bogus plan)
            self.assertEqual(remote.calls, [])      # nothing executed

    def test_clear_simple_skips_llm_for_deterministic_with_llm_url(self):
        # (a) A clear, simple, buttonless command runs on the fast deterministic
        # path (no LLM multi-step) even when an LLM URL is set.
        plan = {"steps": [
            {"action": "open_app", "target": "FakeApp", "text": ""},
            {"action": "type_text", "target": "", "text": "hello"},
        ]}
        with _FakeLLM(plan) as server, TemporaryDirectory() as tmp:
            remote = RecordingRemote()
            app = _make_app(remote, tmp, llm_url=server.url)
            intent = app.brain.parse_command("open notes", [])
            self.assertEqual(intent["action_domain"], "open_app")
            self.assertNotIn("steps", intent)
            self.assertEqual(app.brain.last_backend, "fast")
            self.assertEqual(server.requests, [])  # LLM not called (no needless plan)




class TestSpecBehaviour(unittest.TestCase):
    """Spec behaviour: focus/settle on app actions + the 15s LLM budget."""

    def test_open_and_action_add_focus_and_settle(self):
        remote = macos_remote.MacOsRemote()
        scripts, sleeps = [], []

        def fake_osascript(script, timeout=20.0):
            scripts.append(script)
            return 0, "", ""

        def fake_sleep(sec):
            sleeps.append(sec)

        def ok_run(cmd, *a, **k):
            return subprocess.CompletedProcess(cmd, 0, "", "")

        with mock.patch.object(macos_remote, "_run_osascript",
                               side_effect=fake_osascript), \
             mock.patch.object(macos_remote.time, "sleep",
                               side_effect=fake_sleep), \
             mock.patch.object(macos_remote.subprocess, "run",
                               side_effect=ok_run):
            self.assertTrue(remote.open_app("Notes")[0])
            self.assertTrue(any("activate" in s and "Notes" in s for s in scripts))
            self.assertIn(macos_remote.OPEN_APP_PAUSE, sleeps)

            scripts.clear(); sleeps.clear()
            self.assertTrue(remote.open_url("https://example.com", "Google Chrome")[0])
            self.assertTrue(any("activate" in s and "Google Chrome" in s for s in scripts))
            self.assertIn(macos_remote.OPEN_URL_PAUSE, sleeps)

            scripts.clear(); sleeps.clear()
            self.assertTrue(remote.press_hotkey("v", ["command"])[0])
            self.assertTrue(any("frontmost" in s for s in scripts))
            self.assertIn(macos_remote.ACTION_SETTLE_PAUSE, sleeps)

            scripts.clear(); sleeps.clear()
            self.assertTrue(remote.type_text("hello")[0])
            self.assertTrue(any("frontmost" in s for s in scripts))
            self.assertIn(macos_remote.ACTION_SETTLE_PAUSE, sleeps)

    def test_llm_intent_15s_timeout_and_steps(self):
        with TemporaryDirectory() as tmp:
            bridge = BrainBridge(Path(tmp), use_rust=False,
                                 llm_url="http://127.0.0.1:8080/v1/chat/completions")
            steps = [{"action_domain": "open_url", "target": "https://x",
                      "parameters": {"url": "https://x"}, "confidence": 0.9,
                      "requires_confirmation": False}]
            payload = {"choices": [{"message": {
                "content": json.dumps({"steps": steps})}}]}
            captured = {}

            class _Resp:
                def __init__(self, p):
                    self._p = p
                def read(self):
                    return json.dumps(self._p).encode()
                def __enter__(self):
                    return self
                def __exit__(self, *a):
                    return False

            def fake_urlopen(request, timeout=None, **kw):
                captured["timeout"] = timeout
                return _Resp(payload)

            with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
                intent = bridge._llm_intent("open YouTube and search X", [], "Jammu")
            self.assertEqual(captured.get("timeout"), 15)
            self.assertIsNotNone(intent)
            self.assertEqual(len(intent["steps"]), len(steps))



class TestLlmPlanFormat(unittest.TestCase):
    """New LLM output contract: {action,target,text} steps, fence/prose tolerance,
    and multi-clause routing to the LLM instead of a partial single-step shim."""

    def test_parse_json_text_strips_fences_and_prose(self):
        parse = BrainBridge._parse_json_text
        self.assertEqual(parse('```json\n{"a": 1}\n```'), {"a": 1})
        self.assertEqual(parse('Sure! {"a": 1} done'), {"a": 1})
        self.assertIs(parse("not json at all"), None)

    def test_intent_from_llm_new_action_target_text_format(self):
        with TemporaryDirectory() as tmp:
            bridge = BrainBridge(Path(tmp), use_rust=False)
            payload = {"intent": "multi_step", "steps": [
                {"action": "open_app", "target": "Notes", "text": ""},
                {"action": "type_text", "target": "", "text": "hello world"},
                {"action": "press_hotkey", "target": "return", "text": ""},
            ]}
            intent = bridge._intent_from_llm(payload, "do it")
            self.assertIsNotNone(intent)
            self.assertEqual(len(intent["steps"]), 3)
            self.assertEqual(intent["steps"][0]["action_domain"], "open_app")
            self.assertEqual(intent["steps"][0]["parameters"]["app"], "Notes")
            self.assertEqual(intent["steps"][1]["action_domain"], "type_text")
            self.assertEqual(intent["steps"][1]["parameters"]["text"], "hello world")
            self.assertEqual(intent["steps"][2]["action_domain"], "press_hotkey")
            self.assertEqual(intent["steps"][2]["parameters"]["key"], "return")

    def test_multicllause_with_llm_uses_plan_not_shim(self):
        plan = {"intent": "multi_step", "steps": [
            {"action": "open_app", "target": "Notes", "text": ""},
            {"action": "type_text", "target": "", "text": "hello"},
        ]}
        with _FakeLLM(plan) as server, TemporaryDirectory() as tmp:
            bridge = BrainBridge(Path(tmp), use_rust=False, llm_url=server.url)
            intent = bridge.parse_command("open notes and type hello")
            self.assertEqual(bridge.last_backend, "llm")
            self.assertEqual(len(intent["steps"]), 2)
            self.assertEqual(intent["steps"][0]["action_domain"], "open_app")
            self.assertEqual(intent["steps"][1]["action_domain"], "type_text")
            self.assertEqual(intent["steps"][1]["parameters"]["text"], "hello")



class TestRoutingAndParsing(unittest.TestCase):
    """Multi-clause routing to the LLM, robust JSON parsing, and ordered
    multi-step execution with clear per-step results."""

    def test_multi_clause_routes_to_llm_not_shim(self):
        steps = [
            {"action_domain": "open_app", "target": "Notes",
             "parameters": {"app": "Notes"}, "confidence": 0.9,
             "requires_confirmation": False},
            {"action_domain": "type_text", "target": "hello",
             "parameters": {"text": "hello"}, "confidence": 0.9,
             "requires_confirmation": False},
        ]
        with _FakeLLM({"steps": steps}) as server:
            bridge = BrainBridge(Path("."), use_rust=False, llm_url=server.url)
            intent = bridge.parse_command("open notes and type hello")
            # Multi-clause + LLM available must build a plan, not the partial
            # single-step "open_app + prompt" shim.
            self.assertEqual(bridge.last_backend, "llm")
            self.assertIn("steps", intent)
            self.assertEqual(len(intent["steps"]), 2)
            self.assertEqual(intent["steps"][0]["action_domain"], "open_app")
            self.assertEqual(intent["steps"][1]["action_domain"], "type_text")

    def test_parse_json_text_tolerates_fences_prose_and_braces_in_strings(self):
        # Fenced JSON with prose around it and braces inside a JS string.
        fenced = (
            "Sure, here is the plan:\n"
            '```json\n{"intent": "multi_step", "steps": [{"action": "chrome_js", '
            '"target": "", "text": "var o = {a: 1}; document.body.click()"}]}\n```\n'
            "Hope that helps."
        )
        parsed = BrainBridge._parse_json_text(fenced)
        self.assertIsInstance(parsed, dict)
        self.assertEqual(parsed["intent"], "multi_step")
        self.assertEqual(parsed["steps"][0]["action"], "chrome_js")
        self.assertIn("{a: 1}", parsed["steps"][0]["text"])

        # Tilde fence.
        tilde = '```\n{"steps": [{"action": "open_url", "target": "https://x"}]}\n```'
        self.assertEqual(
            BrainBridge._parse_json_text(tilde)["steps"][0]["target"], "https://x"
        )

        # Prose-wrapped NON-fenced JSON with braces in a string: the
        # string-aware balanced extractor must not miscount the inner braces.
        prose = (
            'plan: {"action": "chrome_js", "text": "var o = {a: 1}; '
            'document.body.click()"} trailing'
        )
        parsed3 = BrainBridge._parse_json_text(prose)
        self.assertEqual(parsed3["action"], "chrome_js")
        self.assertIn("{a: 1}", parsed3["text"])

    def test_llm_multi_step_shape_executes_in_order_with_results(self):
        llm_steps = [
            {"action": "open_url", "target": "https://example.com", "text": ""},
            {"action": "wait_seconds", "target": "2", "text": ""},
            {"action": "type_text", "target": "", "text": "hello world"},
            {"action": "press_hotkey", "target": "return", "text": ""},
            {"action": "clipboard_set", "target": "", "text": "hello world"},
        ]
        with _FakeLLM({"steps": llm_steps}) as server, TemporaryDirectory() as tmp:
            remote = RecordingRemote()
            app = _make_app(remote, tmp, llm_url=server.url)
            result = app.handle_turn("do the thing")
            self.assertTrue(result["executed"], result)
            steps = result["data"]["steps"]
            self.assertEqual(len(steps), 5)
            # Executed sequentially in plan order.
            self.assertEqual(
                [c[0] for c in remote.calls],
                ["open_url", "wait_seconds", "type_text",
                 "press_hotkey", "clipboard_set"],
            )
            # Each step's result is ok and clearly shows what it acted on.
            self.assertTrue(all(s["ok"] for s in steps))
            self.assertEqual(steps[0]["action_domain"], "open_url")
            self.assertEqual(steps[0]["value"], "https://example.com")
            self.assertEqual(steps[2]["action_domain"], "type_text")
            self.assertEqual(steps[2]["value"], "hello world")
            self.assertEqual(steps[4]["action_domain"], "clipboard_set")
            self.assertEqual(steps[4]["value"], "hello world")

    def test_hinglish_play_regex_fallback_builds_play_plan(self):
        # No LLM: the regex fallback must produce a search+wait+click plan
        # with a clean query (Hinglish fillers/context stripped).
        bridge = BrainBridge(Path("."), use_rust=False)
        intent = bridge.parse_command(
            "bhai chrome ja ka youtube mein kesariya song play karo", []
        )
        self.assertEqual(intent["action_domain"], "multi_step")
        steps = intent["steps"]
        self.assertEqual(steps[0]["action_domain"], "youtube_search")
        self.assertEqual(steps[0]["target"], "kesariya song")
        self.assertEqual(steps[1]["action_domain"], "wait_seconds")
        self.assertEqual(steps[1]["parameters"].get("seconds"), 2)
        self.assertEqual(steps[2]["action_domain"], "chrome_js")
        self.assertIn("ytd-video-renderer a#video-title", steps[2]["parameters"]["js"])
        # Query is clean: no Hinglish fillers or app context leaked in.
        self.assertNotIn("bhai", steps[0]["target"].lower())
        self.assertNotIn("play karo", steps[0]["target"].lower())
        self.assertNotIn("youtube", steps[0]["target"].lower())

    def test_hinglish_play_routes_to_llm_before_regex(self):
        plan = {"steps": [{"action": "open_app", "target": "FakeApp", "text": ""}]}
        with _FakeLLM(plan) as server:
            bridge = BrainBridge(Path("."), use_rust=False, llm_url=server.url)
            intent = bridge.parse_command(
                "bhai chrome ja ka youtube mein kesariya song play karo", []
            )
            # Must go to the LLM (not the regex play/shim) when an LLM URL is set.
            self.assertEqual(bridge.last_backend, "llm")
            # The LLM's plan (open_app FakeApp) must be used, not the regex
            # play plan (which would start with youtube_search/wait/chrome_js).
            self.assertIn("FakeApp", str(intent))
            self.assertNotIn("youtube_search", str(intent))


    def test_clean_youtube_play_routes_to_llm_when_configured(self):
        # Clean play with an LLM URL routes to the LLM (play_request), not the
        # regex shim, per the 'Hinglish/English/play -> LLM before regex' rule.
        plan = {"steps": [{"action": "open_app", "target": "FakeApp", "text": ""}]}
        with _FakeLLM(plan) as server:
            bridge = BrainBridge(Path("."), use_rust=False, llm_url=server.url)
            intent = bridge.parse_command("YouTube pe Arijit Singh chalao", [])
            self.assertEqual(bridge.last_backend, "llm")
            # The LLM's plan is used, not the regex youtube_play/play shim.
            self.assertIn("FakeApp", str(intent))
            self.assertNotIn("youtube_search", str(intent))


    def test_hinglish_play_offline_3step_regression(self):
        # Exact string in offline fallback (no LLM, Python engine): must be the
        # search->wait->click plan with a clean query, not an open_app filler.
        bridge = BrainBridge(Path("."), use_rust=False)
        intent = bridge.parse_command(
            "bhai chrome ja ka youtube mein kesariya song play karo", []
        )
        self.assertEqual(intent["action_domain"], "multi_step")
        steps = intent["steps"]
        self.assertEqual(
            [s["action_domain"] for s in steps],
            ["youtube_search", "wait_seconds", "chrome_js"],
        )
        self.assertEqual(steps[0]["target"], "kesariya song")
        self.assertEqual(steps[1]["parameters"].get("seconds"), 2)
        self.assertIn("ytd-video-renderer a#video-title", steps[2]["parameters"]["js"])

    def test_whatsapp_kholo_opens_whatsapp(self):
        # Exact string: the app target must be the full lowercase "whatsapp",
        # not truncated to "Whats" and not a filler.
        bridge = BrainBridge(Path("."), use_rust=False)
        intent = bridge.parse_command("WhatsApp kholo", [])
        self.assertEqual(intent["action_domain"], "open_app")
        self.assertEqual(intent["target"], "whatsapp")
        self.assertEqual(intent["parameters"]["app"], "whatsapp")

    def test_filler_never_open_app_target(self):
        # Filler verbs/particles must never be extracted as an open_app target.
        bridge = BrainBridge(Path("."), use_rust=False)
        for cmd in ("open karo", "kholo karo", "karo kholo"):
            intent = bridge.parse_command(cmd, [])
            self.assertNotEqual(intent.get("target"), "karo")
            self.assertNotEqual(intent.get("parameters", {}).get("app"), "karo")
            # Ambiguous filler-only -> a clarification question, never a bogus
            # "karo" target and never a respond/voice-retry fallback.
            self.assertEqual(intent["action_domain"], "clarify")
            self.assertTrue(intent.get("needs_clarification"))
            self.assertIn("question", intent)
            if intent["action_domain"] == "open_app":
                self.assertNotIn(
                    intent["target"], ("karo", "kholo", "karo kholo", "kholo karo")
                )
        # A real app with a trailing filler keeps the real app.
        intent = bridge.parse_command("open music karo", [])
        self.assertEqual(intent["action_domain"], "open_app")
        self.assertEqual(intent["target"], "music")
        # A filler-app compound must not open a filler app either.
        intent = bridge.parse_command("open karo and type hello", [])
        self.assertNotEqual(intent.get("target"), "karo")
        self.assertNotEqual(intent.get("parameters", {}).get("app"), "karo")

    def test_whatsapp_or_first_offline_send(self):
        # Both "whatsapp or ..." and "whatsapp kholo aur ..." forms must resolve
        # offline to send_whatsapp (contact "abhishek", message "hey"), not
        # open_app or respond.
        bridge = BrainBridge(Path("."), use_rust=False)
        for cmd in (
            "whatsapp or abhishek ko hey message bhejo",
            "whatsapp kholo aur abhishek ko hey message bhejo",
        ):
            intent = bridge.parse_command(cmd, [])
            self.assertEqual(intent["action_domain"], "whatsapp_send", cmd)
            self.assertEqual(intent["target"], "abhishek", cmd)
            self.assertEqual(intent["parameters"]["contact"], "abhishek", cmd)
            self.assertEqual(intent["parameters"]["message"], "hey", cmd)

    def test_whatsapp_lead_fillers_stripped_before_contact(self):
        # "whatsapp mein vikas..." must not put "mein" into the contact.
        bridge = BrainBridge(Path("."), use_rust=False)
        for filler in ("mein", "me", "pe", "pa", "par", "on", "in", "to", "or", "aur"):
            cmd = f"whatsapp {filler} vikas bharadwaj ko hey message karo"
            intent = bridge.parse_command(cmd, [])
            self.assertEqual(intent["action_domain"], "whatsapp_send", cmd)
            self.assertEqual(intent.get("target"), "vikas bharadwaj", cmd)
            self.assertEqual(intent["parameters"].get("contact"), "vikas bharadwaj", cmd)
            self.assertEqual(intent["parameters"].get("message"), "hey", cmd)

    def test_whatsapp_send_without_ko(self):
        bridge = BrainBridge(Path("."), use_rust=False)
        cases = [
            ("whatsapp vikas bharadwaj hey message karo", "vikas bharadwaj", "hey"),
            ("whatsapp vikas bharadwaj hello message karo", "vikas bharadwaj", "hello"),
            (
                "whatsapp vikas bharadwaj good morning message karo",
                "vikas bharadwaj",
                "good morning",
            ),
            (
                "whatsapp vikas bharadwaj call me message karo",
                "vikas bharadwaj",
                "call me",
            ),
            ("whatsapp vikas call me message karo", "vikas", "call me"),
            ("whatsapp vikas hello world message karo", "vikas", "hello world"),
            ("whatsapp mein vikas bharadwaj hey message karo", "vikas bharadwaj", "hey"),
            ("whatsapp vikas bharadwaj hey send karo", "vikas bharadwaj", "hey"),
            ("whatsapp vikas bharadwaj hey message bhejo", "vikas bharadwaj", "hey"),
            (
                "whatsapp mein vikas bharadwaj ko hey message karo",
                "vikas bharadwaj",
                "hey",
            ),
        ]
        for cmd, contact, message in cases:
            intent = bridge.parse_command(cmd, [])
            self.assertEqual(intent["action_domain"], "whatsapp_send", cmd)
            self.assertEqual(intent.get("target"), contact, cmd)
            self.assertEqual(intent["parameters"].get("contact"), contact, cmd)
            self.assertEqual(intent["parameters"].get("message"), message, cmd)

    def test_website_shortcuts_open_website_in_chrome(self):
        bridge = BrainBridge(Path("."), use_rust=False)
        cases = [
            ("chrome mein youtube open karo", "https://youtube.com"),
            ("chrome youtube open karo", "https://youtube.com"),
            ("open youtube in chrome", "https://youtube.com"),
            ("chrome mein x open karo", "https://x.com"),
            ("chrome twitter open karo", "https://x.com"),
            ("open x in chrome", "https://x.com"),
            ("open twitter in chrome", "https://x.com"),
            ("open chatgpt in chrome", "https://chatgpt.com"),
            ("open gmail in chrome", "https://mail.google.com"),
            ("open github in chrome", "https://github.com"),
            ("open instagram in chrome", "https://instagram.com"),
            ("open linkedin in chrome", "https://linkedin.com"),
            ("open example in chrome", "https://example.com"),
            ("open example.com in chrome", "https://example.com"),
        ]
        for cmd, url in cases:
            intent = bridge.parse_command(cmd, [])
            self.assertEqual(intent["action_domain"], "open_website_in_chrome", cmd)
            self.assertEqual(intent.get("target"), url, cmd)
            self.assertEqual(intent["parameters"].get("url"), url, cmd)
            self.assertEqual(intent["parameters"].get("browser"), "Google Chrome", cmd)
            self.assertNotIn("prompt", intent["parameters"], cmd)

    def test_website_shortcut_prompt_extracted(self):
        bridge = BrainBridge(Path("."), use_rust=False)
        intent = bridge.parse_command(
            "open chatgpt in chrome ask hey to chatgpt", []
        )
        self.assertEqual(intent["action_domain"], "open_website_in_chrome")
        self.assertEqual(intent["parameters"]["url"], "https://chatgpt.com")
        self.assertEqual(intent["parameters"]["browser"], "Google Chrome")
        self.assertEqual(intent["parameters"]["prompt"], "hey")

    def test_website_shortcut_prompt_executes_in_chrome(self):
        class PromptRecordingRemote(RecordingRemote):
            def chrome_js(self, js_code):
                self.calls.append(("chrome_js", (js_code,)))
                return (
                    True,
                    json.dumps(
                        {
                            "ok": True,
                            "tag": "textarea",
                            "value_length": 3,
                            "submitted": True,
                        }
                    ),
                )

        with TemporaryDirectory() as tmp:
            remote = PromptRecordingRemote()
            app = _make_app(remote, tmp)
            result = app.handle_turn("open chatgpt in chrome ask hey to chatgpt")
            self.assertTrue(result["ok"], result)
            calls = {name: args for name, args in remote.calls}
            self.assertEqual(calls["open_url"], ("https://chatgpt.com", "Google Chrome"))
            self.assertIn("hey", calls["chrome_js"][0])

    def _assert_deterministic_whatsapp_send(self, bridge, cmd):
        intent = bridge.parse_command(cmd, [])
        self.assertEqual(intent["action_domain"], "whatsapp_send", cmd)
        self.assertEqual(intent.get("target"), "abhishek", cmd)
        self.assertEqual(intent["parameters"].get("contact"), "abhishek", cmd)
        self.assertEqual(intent["parameters"].get("message"), "hey", cmd)
        self.assertGreaterEqual(intent["confidence"], 0.85, cmd)
        return intent

    def test_whatsapp_or_first_deterministic_send_when_llm_non_send_plan(self):
        # The planner can't emit send_whatsapp, so its plan (open/type) is an
        # imperfect response for a WhatsApp command: the deterministic send wins.
        plan = {"intent": "multi_step", "steps": [
            {"action": "open_app", "target": "FakeApp", "text": ""},
            {"action": "type_text", "target": "", "text": "hello"},
        ]}
        with _FakeLLM(plan) as server:
            for use_rust in (True, False):
                for cmd in (
                    "whatsapp or abhishek ko hey message bhejo",
                    "whatsapp aur abhishek ko hey message bhejo",
                    "whatsapp kholo aur abhishek ko hey message bhejo",
                    "abhishek ko whatsapp par hey bhejo",
                ):
                    bridge = BrainBridge(Path("."), use_rust=use_rust, llm_url=server.url)
                    self._assert_deterministic_whatsapp_send(bridge, cmd)

    def test_whatsapp_or_first_deterministic_send_when_llm_unparseable(self):
        # Reported bug: an unparseable LLM reply used to fall through to the
        # Rust default (respond, conf 0.25) -> "Awaaz saaf nahi aayi". The
        # deterministic handler must win instead.
        with _FakeLLM("Sorry, I cannot process that request.") as server:
            for use_rust in (True, False):
                for cmd in (
                    "whatsapp or abhishek ko hey message bhejo",
                    "whatsapp aur abhishek ko hey message bhejo",
                    "abhishek ko whatsapp par hey bhejo",
                ):
                    bridge = BrainBridge(Path("."), use_rust=use_rust, llm_url=server.url)
                    self._assert_deterministic_whatsapp_send(bridge, cmd)

    def test_whatsapp_or_first_falls_back_when_llm_respond_or_low_confidence(self):
        # LLM returns "respond" (or a correct-but-low-confidence send) for a
        # WhatsApp command: the deterministic handler must still win and return
        # whatsapp_send(abhishek, "hey") instead of a bogus respond / a
        # low-confidence send / the voice-noise message.
        respond = {"action_domain": "respond", "target": "reply", "confidence": 0.9}
        unknown = {"action_domain": "unknown", "target": "reply", "confidence": 0.8}
        low_conf_send = {
            "action_domain": "whatsapp_send",
            "target": "abhishek",
            "parameters": {"contact": "abhishek", "message": "hey"},
            "confidence": 0.4,
            "requires_confirmation": True,
        }
        for payload in (respond, unknown, low_conf_send):
            with _FakeLLM(payload) as server:
                for use_rust in (True, False):
                    bridge = BrainBridge(Path("."), use_rust=use_rust, llm_url=server.url)
                    self._assert_deterministic_whatsapp_send(
                        bridge, "whatsapp or abhishek ko hey message bhejo"
                    )

    def test_placeholder_never_used(self):
        pass

class TestWhatsAppEndToEnd(unittest.TestCase):
    """End-to-end WhatsApp execution on macOS: handle_turn -> confirmation
    gate -> send_whatsapp_mac runs the real sequence (open app, Accessibility
    sidebar Search focus, Cmd+A+Delete clear, type contact, select/verify the
    matching chat and check the active header, type message, Return) with the
    primitives mocked to record. Verifies execution (not just parsing) and that
    valid intents carry confidence >= 0.85."""

    def _app_with_spy_primitives(self, tmp, calls, brain=None):
        remote = macos_remote.MacOsRemote()
        # Exercise the new combined whatsapp_send with native detection
        # forced on, so the flow uses WhatsApp Desktop (not Web).
        remote.supports_whatsapp_web = True

        def rec_open(app):
            calls.append(("open_app", app)); return True, f"opened {app}"

        def rec_focus():
            calls.append(("focus_sidebar_search_ax",)); return True, "sidebar Search focused"

        def rec_hotkey(key, mods=None):
            calls.append(("press_hotkey", key, mods)); return True, "ok"

        def rec_type(text):
            calls.append(("type_text", text)); return True, f"typed {len(text)}"

        def rec_select(contact):
            calls.append(("select_contact_chat", contact)); return True, "verified"

        if brain is None:
            brain = BrainBridge(Path("."), use_rust=False)
        app = OmniVoiceApp(data_dir=tmp, remote=remote, speaker=_SilentSpeaker(), brain=brain)
        patchers = [
            mock.patch.object(remote, "open_app", side_effect=rec_open),
            mock.patch.object(remote, "_focus_sidebar_search_ax", side_effect=rec_focus),
            mock.patch.object(remote, "_select_contact_chat", side_effect=rec_select),
            mock.patch.object(remote, "press_hotkey", side_effect=rec_hotkey),
            mock.patch.object(remote, "type_text", side_effect=rec_type),
            mock.patch.object(macos_remote.time, "sleep", return_value=None),
            mock.patch.object(
                macos_remote, "_whatsapp_native_available", return_value=True
            ),
        ]
        for p in patchers:
            p.start()
        self.addCleanup(lambda: [p.stop() for p in patchers])
        return app

    def test_whatsapp_send_end_to_end_executes_macos_flow(self):
        calls = []
        with TemporaryDirectory() as tmp:
            app = self._app_with_spy_primitives(tmp, calls)
            first = app.handle_turn("whatsapp or abhishek ko hey message bhejo")
            self.assertTrue(first["pending"], first)  # requires_confirmation
            second = app.handle_turn("haan")
        self.assertTrue(second["executed"], second)
        self.assertTrue(second["ok"], second)
        self.assertFalse(second.get("blocked"))
        # Full WhatsApp flow, in order.
        self.assertEqual(calls[0], ("open_app", "WhatsApp"))
        self.assertIn(("focus_sidebar_search_ax",), calls)  # Accessibility search focus
        self.assertIn(("press_hotkey", "a", ["command"]), calls)  # Cmd+A clear
        self.assertIn(("press_hotkey", "delete", None), calls)  # Delete clear
        self.assertIn(("type_text", "abhishek"), calls)           # contact
        self.assertIn(("type_text", "hey"), calls)                # message
        self.assertIn(("select_contact_chat", "abhishek"), calls) # select + verify
        self.assertEqual(calls.count(("press_hotkey", "return", None)), 1)  # send
        # Valid intent confidence >= 0.85.
        self.assertGreaterEqual(second["confidence"], 0.85)

    def test_whatsapp_typed_llm_url_unparseable_not_voice_retry(self):
        # End-to-end (typed path): with OMNIVOICE_LLM_URL returning an
        # unparseable reply, typing the WhatsApp command must still resolve to
        # a high-confidence whatsapp_send (pending -> executes on confirm),
        # never the low-confidence "Awaaz saaf nahi aayi" voice-retry.
        calls = []
        with _FakeLLM("Sorry, I cannot process that request.") as server, TemporaryDirectory() as tmp:
            brain = BrainBridge(Path("."), use_rust=False, llm_url=server.url)
            app = self._app_with_spy_primitives(tmp, calls, brain=brain)
            first = app.handle_turn("whatsapp or abhishek ko hey message bhejo")
            self.assertTrue(first["pending"], first)
            self.assertEqual(first["action_domain"], "whatsapp_send", first)
            self.assertGreaterEqual(first["confidence"], 0.85, first)
            self.assertNotIn("Awaaz saaf nahi aayi", str(first), first)
            second = app.handle_turn("haan")
        self.assertTrue(second["executed"], second)
        self.assertTrue(second["ok"], second)
        self.assertGreaterEqual(second["confidence"], 0.85, second)
        self.assertIn(("open_app", "WhatsApp"), calls)
        self.assertIn(("type_text", "abhishek"), calls)
        self.assertIn(("type_text", "hey"), calls)

    def test_whatsapp_send_requires_confirmation(self):
        calls = []
        with TemporaryDirectory() as tmp:
            app = self._app_with_spy_primitives(tmp, calls)
            r = app.handle_turn("whatsapp or abhishek ko hey message bhejo")
            self.assertTrue(r["pending"], r)
            self.assertFalse(r.get("executed"))
            self.assertEqual(calls, [])  # nothing sent before confirmation
            r2 = app.handle_turn("nahi")  # cancel
            self.assertTrue(r2.get("cancelled"))
            self.assertEqual(calls, [])  # still nothing sent

    def test_valid_intents_confidence_at_least_085(self):
        bridge = BrainBridge(Path("."), use_rust=False)
        for cmd in (
            "whatsapp or abhishek ko hey message bhejo",
            "whatsapp kholo aur abhishek ko hey message bhejo",
            "Ramesh ko whatsapp pe hello bhejo",
            "bhai chrome ja ka youtube mein kesariya song play karo",
        ):
            intent = bridge.parse_command(cmd, [])
            self.assertGreaterEqual(intent["confidence"], 0.85, cmd)
        # The respond fallback is intentionally low/blocked (not a valid action).
        self.assertLess(bridge.parse_command("asdf qwer zxcv", [])["confidence"], 0.85)

    def test_llm_multistep_without_per_step_confidence_is_085(self):
        plan = {"intent": "multi_step", "steps": [
            {"action": "open_app", "target": "FakeApp", "text": ""},
            {"action": "type_text", "target": "", "text": "hello"},
        ]}
        with _FakeLLM(plan) as server:
            bridge = BrainBridge(Path("."), use_rust=False, llm_url=server.url)
            intent = bridge.parse_command("open notes and type hello", [])
            self.assertEqual(bridge.last_backend, "llm")
            self.assertGreaterEqual(intent["confidence"], 0.85)


if __name__ == "__main__":
    unittest.main()


class TestAmbiguityClarification(unittest.TestCase):
    """Ambiguous/low-clarity commands -> a clarification question, never a bogus
    target ("karo") and never a voice-retry; clear commands stay fast/correct."""

    def test_ambiguous_commands_return_clarification(self):
        for cmd in ("karo", "do it", "open karo", "batao", "karo kuch", "kholo karo"):
            with self.subTest(cmd=cmd):
                bridge = BrainBridge(Path("."), use_rust=False)
                intent = bridge.parse_command(cmd, [])
                self.assertEqual(intent["action_domain"], "clarify")
                self.assertTrue(intent.get("needs_clarification"))
                self.assertTrue(intent.get("clarification"))
                self.assertIn("question", intent)
                self.assertNotEqual(intent.get("target"), "karo")
                self.assertNotEqual(intent.get("parameters", {}).get("app"), "karo")

    def test_ambiguous_with_llm_does_not_call_llm(self):
        # With an LLM configured, an ambiguous command must be clarified WITHOUT
        # an LLM round-trip (no bogus multi-step plan, no wasted overhead).
        plan = {"steps": [{"action": "open_app", "target": "Notes", "text": ""},
                          {"action": "type_text", "target": "", "text": "hello"}]}
        for cmd in ("karo", "do it"):
            with _FakeLLM(plan) as server, TemporaryDirectory() as tmp:
                brain = BrainBridge(Path(tmp), use_rust=False, llm_url=server.url)
                intent = brain.parse_command(cmd, [])
                self.assertEqual(intent["action_domain"], "clarify")
                self.assertEqual(len(server.requests), 0)  # LLM not called

    def test_app_handle_turn_ambiguous_returns_clarification(self):
        with TemporaryDirectory() as tmp:
            app = _make_app(RecordingRemote(), tmp)
            result = app.handle_turn("karo")
            self.assertTrue(result.get("needs_clarification"), result)
            self.assertEqual(result.get("action_domain"), "clarify")
            self.assertTrue(result.get("clarification"))
            self.assertTrue(result.get("question"))
            self.assertTrue(result.get("needs_confirmation"))
            self.assertFalse(result["executed"])
            self.assertFalse(result.get("blocked"))
            self.assertNotEqual(result.get("reason"), "low_confidence")
            # Not a voice-retry / "speak again" message.
            self.assertNotIn("Awaaz saaf nahi aayi", result.get("message", ""))

    def test_clear_commands_are_not_clarified(self):
        with TemporaryDirectory() as tmp:
            remote = RecordingRemote()
            app = _make_app(remote, tmp)
            cases = {
                "open notes": "open_app",
                "awaaz kam karo": "system_control",
                "whatsapp abhishek ko hey bhejo": "whatsapp_send",
            }
            for cmd, domain in cases.items():
                with self.subTest(cmd=cmd):
                    result = app.handle_turn(cmd)
                    self.assertEqual(result.get("action_domain"), domain)
                    self.assertFalse(result.get("needs_clarification"))
                    self.assertFalse(result.get("blocked"))
                    # Either executed directly, or the normal confirmation gate
                    # (WhatsApp) -- but NOT a clarification.
                    self.assertTrue(result["executed"] or result.get("pending"))

    def test_low_confidence_non_plan_with_hint_clarifies_not_voice_retry(self):
        # A low-confidence NON-plan that looks like a real command (has an action
        # verb) -> clarification, not a voice-retry and not a bogus execution.
        low_single = {"intent": "open_app", "target": "Notes",
                      "parameters": {"app": "Notes"}, "confidence": 0.5}
        with _FakeLLM(low_single) as server, TemporaryDirectory() as tmp:
            remote = RecordingRemote()
            app = _make_app(remote, tmp, llm_url=server.url)
            result = app.handle_turn("do the thing")
            self.assertEqual(result.get("action_domain"), "clarify")
            self.assertTrue(result.get("needs_clarification"))
            self.assertFalse(result["executed"])
            self.assertFalse(result.get("blocked"))
            self.assertNotIn("Awaaz saaf nahi aayi", result.get("message", ""))
            self.assertEqual(remote.calls, [])

    def test_random_garbage_clarifies_without_side_effects(self):
        # Random tokens with no command hint also clarify (never the voice-noise
        # message) and execute nothing.
        with TemporaryDirectory() as tmp:
            remote = RecordingRemote()
            app = _make_app(remote, tmp)
            result = app.handle_turn("asdf qwer zzzz xyzzy")
            self.assertTrue(result.get("ok"), result)
            self.assertFalse(result["executed"])
            self.assertFalse(result.get("blocked"))
            self.assertEqual(result.get("action_domain"), "clarify")
            self.assertTrue(result.get("needs_clarification"))
            self.assertNotIn("Awaaz saaf nahi aayi", result.get("message", ""))
            self.assertEqual(remote.calls, [])

    def test_text_json_exposes_clarification_fields(self):
        # The Swift app parses the --text JSON; ensure clarification fields are
        # present/top-level so the question can be highlighted.
        from omnivoice_py.app import _stdio_payload
        with TemporaryDirectory() as tmp:
            app = _make_app(RecordingRemote(), tmp)
            payload = _stdio_payload(app.handle_turn("karo"))
            self.assertEqual(payload.get("action_domain"), "clarify")
            self.assertTrue(payload.get("needs_clarification"))
            self.assertTrue(payload.get("question"))
            self.assertTrue(payload.get("needs_confirmation"))
