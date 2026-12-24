"""Part 8: the optional llama-server front-end and the packaged Android bridge.

The LLM tests run a real loopback ``http.server`` that mimics
``/v1/chat/completions``; no llama-server, network or display is involved. The
manifest test only parses the XML the Gradle project ships.
"""

from __future__ import annotations

import json
import threading
import unittest
import xml.etree.ElementTree as ET
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory

from omnivoice_py.brain_bridge import BrainBridge

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST = (
    REPO_ROOT
    / "android-bridge"
    / "app"
    / "src"
    / "main"
    / "AndroidManifest.xml"
)
CONFIG_XML = (
    REPO_ROOT
    / "android-bridge"
    / "app"
    / "src"
    / "main"
    / "res"
    / "xml"
    / "omni_accessibility_config.xml"
)
ANDROID_NS = "http://schemas.android.com/apk/res/android"

LLM_INTENT = {
    "action_domain": "open_app",
    "target": "notes",
    "parameters": {"app": "notes"},
    "confidence": 0.9,
    "requires_confirmation": False,
    "summary": "Open notes",
}


class _LlamaState:
    def __init__(self, payload: dict) -> None:
        self.payload = payload
        self.requests: list[dict] = []


class _LlamaHandler(BaseHTTPRequestHandler):
    def log_message(self, *args: object) -> None:
        pass

    def _send(self, payload: dict, status: int = 200) -> None:
        data = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", 0) or 0)
        raw = self.rfile.read(length) if length else b"{}"
        try:
            body = json.loads(raw or b"{}")
        except json.JSONDecodeError:
            body = {"_raw": raw.decode("utf-8", "replace")}

        state = self.server.state  # type: ignore[attr-defined]
        state.requests.append(body)

        if self.path.split("?")[0] != "/v1/chat/completions":
            self._send({"error": "not found"}, 404)
            return
        self._send(state.payload)


class _LlamaServer:
    def __init__(self, payload: dict) -> None:
        self.state = _LlamaState(payload)
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), _LlamaHandler)
        self.httpd.state = self.state  # type: ignore[attr-defined]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        self.url = (
            f"http://127.0.0.1:{self.httpd.server_address[1]}/v1/chat/completions"
        )

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()

    def __enter__(self) -> _LlamaServer:  # noqa: PYI034 - Self needs 3.11
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def _chat_completion(content: str | dict) -> dict:
    if isinstance(content, str):
        raw = content
    else:
        raw = json.dumps(content)
    return {"choices": [{"message": {"content": raw}}]}


class LlmIntentTests(unittest.TestCase):
    def test_llm_intent_is_used_and_prompt_has_buttons_and_corrections(self) -> None:
        with _LlamaServer(_chat_completion(LLM_INTENT)) as server:  # noqa: SIM117
            with TemporaryDirectory() as tmp:
                bridge = BrainBridge(Path(tmp), llm_url=server.url)
                bridge.save_correction(
                    "char sau bees ka udhaar likho", json.dumps({"amount": "420"})
                )

                parsed = bridge.parse_command(
                    "open notes app and show me the buttons",
                    ["Save", "Cancel"],
                )

                self.assertEqual(bridge.last_backend, "llm")
                self.assertEqual(parsed["action_domain"], "open_app")
                self.assertEqual(parsed["target"], "notes")
                self.assertEqual(parsed["parameters"]["app"], "notes")

                self.assertEqual(len(server.state.requests), 1)
                content = server.state.requests[0]["messages"][0]["content"]
                self.assertIn("open notes app and show me the buttons", content)
                self.assertIn("Save", content)
                self.assertIn("Cancel", content)
                self.assertIn("char sau bees ka udhaar likho", content)
                self.assertIn("420", content)


class LlmFallbackTests(unittest.TestCase):
    def test_unreachable_llm_falls_back_to_rust_or_python(self) -> None:
        with TemporaryDirectory() as tmp:
            bridge = BrainBridge(
                Path(tmp),
                llm_url="http://127.0.0.1:1/v1/chat/completions",
            )

            parsed = bridge.parse_command("notes app kholo")

            self.assertIn(bridge.last_backend, {"rust", "python"})
            self.assertEqual(parsed["action_domain"], "open_app")
            self.assertEqual(parsed["target"], "notes")

    def test_unreachable_llm_falls_back_to_python_engine(self) -> None:
        with TemporaryDirectory() as tmp:
            bridge = BrainBridge(
                Path(tmp),
                use_rust=False,
                llm_url="http://127.0.0.1:1/v1/chat/completions",
            )

            parsed = bridge.parse_command(
                "cheeni 90 rupaye Ramesh ke khate mein likho"
            )

            self.assertEqual(bridge.last_backend, "python")
            self.assertEqual(parsed["action_domain"], "document_excel")
            self.assertEqual(parsed["parameters"]["amount"], "90")


class AndroidManifestTests(unittest.TestCase):
    def test_manifest_parses_and_declares_accessibility_service(self) -> None:
        self.assertTrue(MANIFEST.is_file(), MANIFEST)
        root = ET.parse(MANIFEST).getroot()
        self.assertEqual(root.tag, "manifest")

        permissions = [
            element.get(f"{{{ANDROID_NS}}}name")
            for element in root.iter("uses-permission")
        ]
        self.assertIn("android.permission.INTERNET", permissions)

        services = [
            service
            for service in root.iter("service")
            if service.get(f"{{{ANDROID_NS}}}name", "").endswith("OmniRemoteService")
        ]
        self.assertEqual(len(services), 1)
        service = services[0]
        self.assertEqual(
            service.get(f"{{{ANDROID_NS}}}permission"),
            "android.permission.BIND_ACCESSIBILITY_SERVICE",
        )
        self.assertEqual(service.get(f"{{{ANDROID_NS}}}exported"), "true")

        meta = service.find("meta-data")
        self.assertIsNotNone(meta)
        self.assertEqual(
            meta.get(f"{{{ANDROID_NS}}}name"), "android.accessibilityservice"
        )
        self.assertIn(
            "omni_accessibility_config",
            meta.get(f"{{{ANDROID_NS}}}resource", ""),
        )
        self.assertTrue(CONFIG_XML.is_file(), CONFIG_XML)


if __name__ == "__main__":
    unittest.main()