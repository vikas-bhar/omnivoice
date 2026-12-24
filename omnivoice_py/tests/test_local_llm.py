"""Tests for the lazy local llama-server helper."""

from __future__ import annotations

from typing import Optional

import pytest

from omnivoice_py import local_llm


class _FakeProcess:
    def __init__(self) -> None:
        self.pid = 999999
        self.returncode = None
        self.terminated = False
        self.waited = False

    def poll(self):
        return None

    def terminate(self):
        self.terminated = True

    def wait(self, timeout=None):
        self.waited = True
        return 0


def test_ensure_local_llm_launches_on_demand_and_shuts_down(tmp_path, monkeypatch):
    binary = tmp_path / "llama-server"
    binary.write_text("#!/bin/sh\n")
    monkeypatch.setenv("OMNIVOICE_LLM_BIN", str(binary))
    monkeypatch.setenv("OMNIVOICE_LLM_PORT", "8080")
    monkeypatch.setenv("OMNIVOICE_LLM_IDLE_SECONDS", "120")

    process = _FakeProcess()
    launches: list[list[str]] = []
    health = iter([False, True])

    def fake_popen(command, **kwargs):
        launches.append(command)
        return process

    monkeypatch.setattr(
        local_llm,
        "_health",
        lambda timeout=1.0, endpoint=None: next(health),
    )
    monkeypatch.setattr(local_llm.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(local_llm.time, "sleep", lambda seconds: None)

    local_llm.ensure_local_llm()

    assert local_llm._MANAGED is True
    assert local_llm._PROCESS is process
    assert len(launches) == 1
    command = launches[0]
    assert command[0] == str(binary)
    assert command[command.index("--port") + 1] == "8080"

    local_llm.shutdown()

    assert process.terminated is True
    assert local_llm._PROCESS is None
    assert local_llm._MANAGED is False


def test_ensure_local_llm_uses_router_model_and_4096_context(tmp_path, monkeypatch):
    binary = tmp_path / "llama-server"
    binary.write_text("#!/bin/sh\n")
    model = tmp_path / "router.gguf"
    model.write_text("")
    monkeypatch.setenv("OMNIVOICE_LLM_BIN", str(binary))
    monkeypatch.setenv("OMNIVOICE_LLM_PORT", "8080")
    monkeypatch.setenv("OMNIVOICE_ROUTER_MODEL", str(model))
    monkeypatch.setenv("OMNIVOICE_LLM_CONTEXT_SIZE", "2048")
    monkeypatch.setenv("OMNIVOICE_LLM_IDLE_SECONDS", "120")

    process = _FakeProcess()
    launches: list[list[str]] = []
    health = iter([False, True])

    def fake_popen(command, **kwargs):
        launches.append(command)
        return process

    monkeypatch.setattr(
        local_llm,
        "_health",
        lambda timeout=1.0, endpoint=None: next(health),
    )
    monkeypatch.setattr(local_llm.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(local_llm.time, "sleep", lambda seconds: None)

    local_llm.ensure_local_llm()

    command = launches[0]
    assert command[command.index("-m") + 1] == str(model)
    assert command[command.index("-c") + 1] == "4096"
    local_llm.shutdown()


def test_maybe_terminate_idle_stops_managed_process(monkeypatch):
    monkeypatch.setenv("OMNIVOICE_LLM_IDLE_SECONDS", "0.01")
    process = _FakeProcess()
    local_llm._MANAGED = True
    local_llm._PROCESS = process
    local_llm._LAST_ACTIVITY = 0.0

    local_llm.maybe_terminate_idle()

    assert process.terminated is True
    assert local_llm._PROCESS is None
    assert local_llm._MANAGED is False
    assert local_llm._LAST_ACTIVITY is None


def test_ensure_local_llm_does_not_launch_when_healthy(monkeypatch):
    monkeypatch.setenv("OMNIVOICE_LLM_BIN", "/tmp/does-not-need-to-exist")

    def healthy(timeout: float = 1.0, endpoint: Optional[str] = None) -> bool:
        return True

    def no_launch(*args, **kwargs):
        raise AssertionError("must not launch a healthy server")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(local_llm, "_health", healthy)
        patch.setattr(local_llm.subprocess, "Popen", no_launch)
        local_llm.ensure_local_llm()

    assert local_llm._MANAGED is False