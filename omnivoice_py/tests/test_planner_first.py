"""Planner-first routing: text-only context, overrides, and deterministic fallback."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from omnivoice_py.brain_bridge import BrainBridge


class _PlannerHandler(BaseHTTPRequestHandler):
    plan: dict
    records: list[dict]

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        body = json.loads(raw) if raw else {}
        self.records.append({"body": body, "headers": dict(self.headers)})
        response = {
            "id": "planner-test",
            "object": "chat.completion",
            "created": 0,
            "model": body.get("model", "test-model"),
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": json.dumps(self.plan),
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }
        payload = json.dumps(response).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, fmt, *args):  # silence test noise
        return


def _start_planner(plan: dict, records: list[dict] | None = None):
    records = records if records is not None else []
    handler_cls = type(
        "_PlannerHandler",
        (_PlannerHandler,),
        {"plan": plan, "records": records},
    )
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{server.server_port}/v1/chat/completions", records


def _plan(*steps: dict) -> dict:
    return {"intent": "multi_step", "steps": list(steps)}


def _open_notes_step() -> dict:
    return {
        "action": "open_app",
        "target": "Notes",
        "args": {"app": "Notes"},
        "requires_confirmation": False,
        "confidence": 0.95,
    }


def test_planner_context_is_text_only_and_injected(tmp_path: Path):
    records: list[dict] = []
    server, url, records = _start_planner(_plan(_open_notes_step()), records)
    try:
        brain = BrainBridge(
            tmp_path,
            use_rust=False,
            planner_url=url,
            planner_api_key="test-planner-key",
            planner_model="test-planner-model",
        )
        brain.parse_command("open notes")
        brain.parse_command("impotant messages aaya")

        assert len(records) == 2
        first, second = records
        for request in (first, second):
            body = request["body"]
            context = body["context"]
            assert context["current_datetime"]
            assert "frontmost_app" in context
            assert isinstance(context["open_apps"], list)
            assert "user_text" in context
            assert "last_command" in context
            assert context["tool_registry_schemas"]
            assert "open_website_in_chrome" in json.dumps(
                context["tool_registry_schemas"]
            )
            # Text-only planning: no media payloads or image/audio keys.
            for forbidden in ("image", "audio", "screenshot", "base64"):
                assert forbidden not in context
        assert first["body"]["context"]["last_command"] == ""
        assert second["body"]["context"]["last_command"] == "open notes"
        assert second["body"]["context"]["user_text"] == "impotant messages aaya"
        assert first["body"]["model"] == "test-planner-model"
        assert first["headers"]["Authorization"] == "Bearer test-planner-key"
    finally:
        server.shutdown()
        server.server_close()


def test_planner_override_falls_back_to_deterministic_shim(tmp_path: Path):
    records: list[dict] = []
    server, url, records = _start_planner(
        {"steps": [{"action": "definitely_not_a_real_tool", "target": "x"}]},
        records,
    )
    try:
        brain = BrainBridge(tmp_path, use_rust=False, planner_url=url)
        intent = brain.parse_command("open notes")
        assert intent is not None
        assert intent.get("action_domain") == "open_app"
        assert brain.last_backend != "tool_planner"
        assert len(records) == 1
    finally:
        server.shutdown()
        server.server_close()


def test_planner_env_override_is_used(tmp_path: Path, monkeypatch):
    records: list[dict] = []
    server, url, records = _start_planner(_plan(_open_notes_step()), records)
    try:
        monkeypatch.setenv("OMNIVOICE_PLANNER_URL", url)
        monkeypatch.setenv("OMNIVOICE_PLANNER_API_KEY", "env-key")
        monkeypatch.setenv("OMNIVOICE_PLANNER_MODEL", "env-model")
        brain = BrainBridge(tmp_path, use_rust=False)
        intent = brain.parse_command("open notes")
        assert intent is not None
        assert len(records) == 1
        assert records[0]["body"]["model"] == "env-model"
        assert records[0]["headers"]["Authorization"] == "Bearer env-key"
        assert records[0]["body"]["context"]["tool_registry_schemas"]
    finally:
        server.shutdown()
        server.server_close()


def test_planner_defaults_to_local_without_url(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("OMNIVOICE_PLANNER_URL", raising=False)
    monkeypatch.delenv("OMNIVOICE_PLANNER_API_KEY", raising=False)
    monkeypatch.delenv("OMNIVOICE_PLANNER_MODEL", raising=False)
    brain = BrainBridge(tmp_path, use_rust=False)
    assert brain.planner_url == "http://127.0.0.1:8080/v1/chat/completions"
    assert brain.planner_model == "llama3"
    # Without an explicit override/LLM URL the deterministic paths stay fast;
    # the local endpoint is still configured as the default planner target.
    assert brain.planner_explicit is False


def test_chrome_x_and_whatsapp_digest_regressions(tmp_path: Path):
    brain = BrainBridge(tmp_path, use_rust=False)
    chrome = brain.parse_command("chrome mein x open karo")
    assert chrome["action_domain"] == "open_website_in_chrome"
    assert chrome["parameters"]["url"] == "https://x.com"
    digest = brain.parse_command("tell any important messages in whatsapp")
    assert digest["action_domain"] == "whatsapp_digest"
    assert digest["target"] == "check_whatsapp_important"


def test_learned_shortcut_bypasses_planner(tmp_path: Path):
    records: list[dict] = []
    server, url, records = _start_planner(_plan(_open_notes_step()), records)
    intent = {
        "action_domain": "open_app",
        "target": "Notes",
        "parameters": {"app": "Notes"},
        "confidence": 0.9,
        "requires_confirmation": False,
        "steps": [],
        "summary": "Open Notes",
    }
    (tmp_path / "learned_shortcuts.json").write_text(
        json.dumps(
            {
                "version": 1,
                "shortcuts": {"open notes": {"action_specs": intent}},
            }
        ),
        encoding="utf-8",
    )
    try:
        brain = BrainBridge(tmp_path, use_rust=False, planner_url=url)
        parsed = brain.parse_command("open notes")
        assert parsed is not None
        assert parsed.get("learned_shortcut") is True
        assert parsed.get("action_domain") == "open_app"
        assert records == []
    finally:
        server.shutdown()
        server.server_close()