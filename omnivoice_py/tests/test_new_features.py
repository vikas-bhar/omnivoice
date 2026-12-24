"""Tests for the command bucket, failover chain, webhook/MCP planners, and plugins."""

from __future__ import annotations

import json
import os
import sys

from omnivoice_py.command_bucket import CommandBucket
from omnivoice_py.planner_provider import (
    PlannerProvider,
    PlannerRateLimit,
    WebhookPlanner,
    plan_with_failover,
)
from omnivoice_py.plugin_loader import load_plugins, plugins_enabled


def _plan(tool: str = "respond", text: str = "ok") -> dict:
    return {"steps": [{"tool": tool, "args": {"text": text} if tool == "respond" else {}}]}


def test_bucket_records_and_exports_training_example(tmp_path):
    bucket = CommandBucket(tmp_path / "data")
    entry = {
        "id": "cmd-1",
        "ts": 1700000000,
        "user_text": "open Notes",
        "context": {"current_datetime": "2026-01-01T00:00:00+00:00", "frontmost_app": "Notes"},
        "provider": "local",
        "model": "local",
        "plan": {"steps": [{"tool": "open_app", "args": {"app": "Notes"}}]},
        "status": "ok",
        "error": "",
        "duration_ms": 12,
        "fallback_from": "",
    }
    bucket.record(entry)
    assert bucket.path.exists()
    assert json.loads(bucket.path.read_text().splitlines()[0])["user_text"] == "open Notes"

    exported = bucket.export_for_training(tmp_path / "train.jsonl")
    assert len(exported) == 1
    row = json.loads((tmp_path / "train.jsonl").read_text().splitlines()[0])
    assert row["user"]["user_text"] == "open Notes"
    assert row["assistant"]["steps"][0]["tool"] == "open_app"


def test_bucket_caps_rows_and_stays_valid_jsonl(tmp_path):
    bucket = CommandBucket(tmp_path / "data", max_rows=4)
    for index in range(10):
        bucket.record(
            {
                "id": f"c{index}",
                "user_text": f"hello {index}",
                "status": "ok",
                "plan": {"steps": [{"tool": "respond", "args": {"text": "x"}}]},
            }
        )
    rows = [json.loads(line) for line in bucket.path.read_text().splitlines() if line.strip()]
    assert len(rows) <= 4
    assert [row["id"] for row in rows] == [f"c{index}" for index in range(6, 10)]


def test_429_fails_over_and_logs_fallback(tmp_path, monkeypatch):
    calls: list[str] = []

    def fake_post(url, payload, **kwargs):
        calls.append(url)
        if "gemini" in url:
            raise PlannerRateLimit("429 rate limited")
        return {"choices": [{"message": {"content": json.dumps(_plan())}}]}

    monkeypatch.setattr("omnivoice_py.planner_provider._post_json", fake_post)
    monkeypatch.setenv("OMNIVOICE_GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("OMNIVOICE_LLM_URL", "http://127.0.0.1:1/v1/chat/completions")
    provider = PlannerProvider(["gemini", "local"], data_dir=tmp_path / "data")
    result = provider.plan("open Notes", {"frontmost_app": "Notes"}, {"open_app": {}})

    assert result["ok"] is True
    assert result["provider"] == "local"
    assert result["fallback_from"] == "gemini"
    assert len(calls) == 2
    finals = [row for row in provider.bucket.entries() if row.get("event") == "final"]
    assert finals[-1]["fallback_from"] == "gemini"
    assert finals[-1]["status"] == "ok"


def test_remote_daily_cap_falls_back_without_extra_remote_calls(tmp_path, monkeypatch):
    calls: list[str] = []

    def fake_post(url, payload, **kwargs):
        calls.append(url)
        return {"choices": [{"message": {"content": json.dumps(_plan())}}]}

    monkeypatch.setattr("omnivoice_py.planner_provider._post_json", fake_post)
    monkeypatch.setenv("OMNIVOICE_GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("OMNIVOICE_LLM_URL", "http://127.0.0.1:1/v1/chat/completions")
    provider = PlannerProvider(
        ["gemini", "local"],
        data_dir=tmp_path / "data",
        max_remote_calls_per_day=1,
    )
    first = provider.plan("one", {}, {"open_app": {}})
    second = provider.plan("two", {}, {"open_app": {}})
    assert first["ok"] and second["ok"]
    assert second["provider"] == "local"
    assert sum("gemini" in url for url in calls) == 1
    remote_entries = [row for row in provider.bucket.entries() if row.get("event") == "remote_call"]
    assert len(remote_entries) == 1


def test_compact_remote_payload_and_160_token_limit(tmp_path, monkeypatch):
    captured: dict = {}

    def fake_post(url, payload, **kwargs):
        captured.update(payload)
        return {"choices": [{"message": {"content": json.dumps(_plan())}}]}

    monkeypatch.setattr("omnivoice_py.planner_provider._post_json", fake_post)
    monkeypatch.setenv("OMNIVOICE_LLM_URL", "http://127.0.0.1:1/v1/chat/completions")
    schemas = {
        "open_app": {
            "description": "Open an app",
            "parameters": {
                "type": "object",
                "properties": {"app": {"type": "string", "description": "app"}, "extra": {"type": "string"}},
                "required": ["app"],
            },
        }
    }
    result = plan_with_failover(
        ["local"],
        "open Notes",
        {"frontmost_app": "Notes"},
        schemas,
        data_dir=tmp_path / "data",
    )
    assert result["ok"] is True
    assert captured["temperature"] == 0
    assert captured["max_tokens"] == 160
    compact_names = {item["name"] for item in captured["tool_schemas"]}
    assert compact_names == {"open_app"}
    assert "extra" not in json.dumps(captured["tool_schemas"])


def test_webhook_planner_sends_text_only_payload(monkeypatch):
    captured: dict = {}

    def fake_post(url, payload, **kwargs):
        captured["url"] = url
        captured["payload"] = payload
        captured["headers"] = kwargs.get("headers") or {}
        return {"steps": [{"tool": "respond", "args": {"text": "from webhook"}}]}

    monkeypatch.setattr("omnivoice_py.planner_provider._post_json", fake_post)
    planner = WebhookPlanner(
        "http://localhost:5678/webhook",
        secret="secret",
        header="X-Agent-Token",
        timeout=2,
    )
    result = planner.plan(
        "open Notes",
        {"frontmost_app": "Notes", "image_path": "/tmp/secret.png"},
        {"open_app": {}},
    )
    assert result["steps"][0]["tool"] == "respond"
    assert set(captured["payload"]) == {"user_text", "context", "tool_schemas"}
    assert captured["payload"]["user_text"] == "open Notes"
    assert "image_path" not in captured["payload"]["context"]
    assert captured["headers"]["X-Agent-Token"] == "secret"


def test_mcp_planner_mock(tmp_path):
    script = tmp_path / "mcp_agent.py"
    script.write_text(
        "import json, sys\n"
        "payload = json.load(sys.stdin)\n"
        "assert payload['user_text'] == 'open Notes'\n"
        "print(json.dumps({'steps': [{'tool': 'respond', 'args': {'text': 'mcp'}}]}))\n"
    )
    # Use the provider so the command env is the only configuration needed.
    os.environ["OMNIVOICE_MCP_PLANNER_CMD"] = f"{sys.executable} {script}"
    try:
        result = plan_with_failover(["mcp"], "open Notes", {}, {"respond": {}}, data_dir=tmp_path / "data")
    finally:
        os.environ.pop("OMNIVOICE_MCP_PLANNER_CMD", None)
    assert result["ok"] is True
    assert result["provider"] == "mcp"
    assert result["plan"]["steps"][0]["args"]["text"] == "mcp"


def test_plugins_disabled_by_default_and_opt_in(tmp_path, monkeypatch):
    plugin_dir = tmp_path / "data" / "plugins"
    plugin_dir.mkdir(parents=True)
    plugin = plugin_dir / "notes.py"
    plugin.write_text(
        "PLUGIN_TOOLS = {'add_note': 'Add a note'}\n"
        "def run(args):\n"
        "    return {'ok': True, 'args': args}\n"
    )

    # Disabled: never import the plugin.
    monkeypatch.setenv("OMNIVOICE_ENABLE_PLUGINS", "0")
    assert plugins_enabled() is False
    assert load_plugins(tmp_path / "data") == []

    monkeypatch.setenv("OMNIVOICE_ENABLE_PLUGINS", "1")
    plugins = load_plugins(tmp_path / "data")
    assert len(plugins) == 1
    assert plugins[0].tools == ["add_note"]
    assert plugins[0].run_tool({"text": "hello"}) == {"ok": True, "args": {"text": "hello"}}

    from omnivoice_py import tool_registry

    tool_registry.register_plugin_tools(tmp_path / "data")
    plan = tool_registry.validate_plan({"steps": [{"tool": "add_note", "args": {"text": "hello"}}]})
    assert plan["steps"][0]["tool"] == "add_note"
    assert "add_note" in tool_registry.build_registry_prompt()

    # Turning the opt-in back off must remove the plugin from validation/prompt.
    monkeypatch.setenv("OMNIVOICE_ENABLE_PLUGINS", "0")
    tool_registry.register_plugin_tools(tmp_path / "data", enabled=False)
    assert "add_note" not in tool_registry.TOOL_SCHEMAS
    assert "add_note" not in tool_registry.build_registry_prompt()


def test_429_cooldown_blocks_immediate_retry(tmp_path, monkeypatch):
    calls: list[str] = []

    def fake_post(url, payload, **kwargs):
        calls.append(url)
        if "gemini" in url:
            raise PlannerRateLimit("429")
        return {"choices": [{"message": {"content": json.dumps(_plan())}}]}

    monkeypatch.setattr("omnivoice_py.planner_provider._post_json", fake_post)
    monkeypatch.setenv("OMNIVOICE_GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("OMNIVOICE_LLM_URL", "http://127.0.0.1:1/v1/chat/completions")
    provider = PlannerProvider(["gemini", "local"], data_dir=tmp_path / "data")
    first = provider.plan("one", {}, {"open_app": {}})
    assert first["ok"] and first["provider"] == "local"
    before = len(calls)
    second = provider.plan("two", {}, {"open_app": {}})
    assert second["ok"] and second["provider"] == "local"
    # The cooled-down Gemini provider must not be retried; only Local runs.
    assert len(calls) == before + 1
    assert all("gemini" not in url for url in calls[before:])


def test_kokoro_health_reports_exact_missing_reason(tmp_path):
    from omnivoice_py.voice.kokoro_tts import KokoroTTS

    t = KokoroTTS(
        python_bin=str(tmp_path / "python"),
        model_path=str(tmp_path / "model.onnx"),
        voices_path=str(tmp_path / "voices.bin"),
    )
    report = t.health()
    assert report["ok"] is False
    assert "python not executable" in report["reason"] or "model missing" in report["reason"]
    assert report["details"]["model"] == f"{tmp_path / 'model.onnx'} (missing)"


def test_storage_guard_cleans_omnivoice_temp_files(tmp_path):
    from omnivoice_py.storage_guard import cleanup_temp_files

    wav = tmp_path / "omnivoice-test.wav"
    png = tmp_path / "omnivoice-screenshot.png"
    keep = tmp_path / "keep-me.txt"
    wav.write_bytes(b"wav")
    png.write_bytes(b"png")
    keep.write_text("keep")
    assert cleanup_temp_files(tmp_path) == 2
    assert not wav.exists() and not png.exists()
    assert keep.exists()
