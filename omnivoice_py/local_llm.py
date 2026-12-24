"""Lazy local llama-server for the LLM planner (port 8080).

The macOS app must not start this server just because it launched.  It starts
only when a command actually needs the LLM, and shuts it down on app shutdown
or after an idle period.  The server runs in its own session so a clean shutdown
can target the whole process group.
"""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import threading
import time
import urllib.parse
import urllib.request
from typing import Any, Optional

DEFAULT_LLM_BIN = (
    "/Users/rakesh/.hermes/tools/llamacpp-metal-11671-darwin-arm64/llama-server"
)
DEFAULT_ROUTER_MODEL = os.path.expanduser(
    "~/.cache/omnivoice/models/omnivoice-router-1.5b-q4_k_m.gguf"
)
DEFAULT_LLM_MODEL = DEFAULT_ROUTER_MODEL
DEFAULT_PORT = 8080
DEFAULT_IDLE_SECONDS = 600.0
DEFAULT_LAUNCH_TIMEOUT_SECONDS = 120.0
DEFAULT_CONTEXT_SIZE = 4096

_PROCESS: Any = None
_MANAGED = False
_LAST_ACTIVITY: Optional[float] = None
_WATCHDOG: Optional[threading.Thread] = None
_LOCK = threading.RLock()


class LocalLLMError(RuntimeError):
    """Raised when the local LLM server cannot be started or reached."""


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, "") or default)
    except ValueError:
        return default


def _endpoint() -> str:
    return os.environ.get("OMNIVOICE_LLM_URL", f"http://127.0.0.1:{DEFAULT_PORT}/v1/chat/completions").strip()


def _endpoint_value(url: Optional[str]) -> str:
    return (url or _endpoint()).strip()


def _health_url(url: Optional[str] = None) -> str:
    override = os.environ.get("OMNIVOICE_LLM_HEALTH_URL", "").strip()
    if override:
        return override
    parsed = urllib.parse.urlparse(_endpoint_value(url))
    if parsed.scheme and parsed.netloc:
        return f"{parsed.scheme}://{parsed.netloc}/health"
    return f"http://127.0.0.1:{DEFAULT_PORT}/health"


def _model() -> str:
    override = os.environ.get("OMNIVOICE_ROUTER_MODEL", "").strip()
    if override:
        return override
    if os.path.isfile(DEFAULT_ROUTER_MODEL):
        return DEFAULT_ROUTER_MODEL
    legacy = os.environ.get("OMNIVOICE_LLM_MODEL", "").strip()
    if legacy:
        return legacy
    return DEFAULT_LLM_MODEL


def _context_size() -> int:
    """Return the llama-server context size, never below 4096.

    The full 50-tool registry prompt plus planner context needs at least this
    much; larger values are allowed through OMNIVOICE_LLM_CONTEXT_SIZE.
    """
    try:
        requested = int(os.environ.get("OMNIVOICE_LLM_CONTEXT_SIZE", "") or DEFAULT_CONTEXT_SIZE)
    except ValueError:
        requested = DEFAULT_CONTEXT_SIZE
    return max(DEFAULT_CONTEXT_SIZE, requested)


def _port(url: Optional[str] = None) -> int:
    override = os.environ.get("OMNIVOICE_LLM_PORT", "").strip()
    if override:
        try:
            return max(1, int(override))
        except ValueError:
            pass
    parsed = urllib.parse.urlparse(_endpoint_value(url))
    return parsed.port or DEFAULT_PORT


def should_manage_local_llm(endpoint: Optional[str] = None) -> bool:
    """True only for the local default endpoint this module can launch.

    Custom/remote LLM endpoints must not be started or killed here.
    """
    parsed = urllib.parse.urlparse(_endpoint_value(endpoint))
    host = (parsed.hostname or "").lower()
    port = parsed.port or DEFAULT_PORT
    return host in {"127.0.0.1", "localhost", "::1"} and port == DEFAULT_PORT


def _idle_timeout() -> float:
    return max(0.0, _env_float("OMNIVOICE_LLM_IDLE_SECONDS", DEFAULT_IDLE_SECONDS))


def _launch_timeout() -> float:
    return max(
        1.0,
        _env_float(
            "OMNIVOICE_LLM_LAUNCH_TIMEOUT_SECONDS",
            DEFAULT_LAUNCH_TIMEOUT_SECONDS,
        ),
    )


def _health(timeout: float = 1.0, endpoint: Optional[str] = None) -> bool:
    request = urllib.request.Request(
        _health_url(endpoint),
        headers={"Accept": "application/json"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return 200 <= int(getattr(response, "status", 200)) < 300
    except Exception:
        return False


def _stop_process(process: Any) -> None:
    """Terminate a process and, when it is a group leader, its group."""
    pid = getattr(process, "pid", None)
    if pid:
        with contextlib.suppress(Exception):
            os.killpg(os.getpgid(pid), signal.SIGTERM)
    with contextlib.suppress(Exception):
        process.terminate()
    with contextlib.suppress(Exception):
        process.wait(timeout=3.0)
    if getattr(process, "poll", lambda: None)() is None and pid:
        with contextlib.suppress(Exception):
            os.killpg(os.getpgid(pid), signal.SIGKILL)
    with contextlib.suppress(Exception):
        process.kill()
    with contextlib.suppress(Exception):
        process.wait(timeout=2.0)


def _terminate_locked() -> None:
    global _PROCESS, _MANAGED, _LAST_ACTIVITY, _WATCHDOG
    process = _PROCESS
    _PROCESS = None
    _MANAGED = False
    _LAST_ACTIVITY = None
    _WATCHDOG = None
    if process is not None:
        _stop_process(process)


def _maybe_terminate_idle_locked() -> None:
    global _PROCESS, _MANAGED, _LAST_ACTIVITY, _WATCHDOG
    if not _MANAGED or _PROCESS is None or _LAST_ACTIVITY is None:
        return
    if time.monotonic() - _LAST_ACTIVITY < _idle_timeout():
        return
    process = _PROCESS
    _PROCESS = None
    _MANAGED = False
    _LAST_ACTIVITY = None
    _WATCHDOG = None
    _stop_process(process)


def _start_idle_watchdog_locked() -> None:
    global _WATCHDOG
    if _WATCHDOG is not None and _WATCHDOG.is_alive():
        return
    _WATCHDOG = threading.Thread(
        target=_idle_watchdog,
        name="omnivoice-local-llm-idle",
        daemon=True,
    )
    _WATCHDOG.start()


def _idle_watchdog() -> None:
    while True:
        time.sleep(5.0)
        with _LOCK:
            if not _MANAGED or _PROCESS is None:
                return
            if time.monotonic() - (_LAST_ACTIVITY or 0.0) >= _idle_timeout():
                _maybe_terminate_idle_locked()
                return


def ensure_local_llm(endpoint: Optional[str] = None) -> None:
    """Start :8080 only when it is not already healthy.  Call before LLM use."""
    global _PROCESS, _MANAGED, _LAST_ACTIVITY
    url = _endpoint_value(endpoint)
    _maybe_terminate_idle_locked()
    with _LOCK:
        if _health(timeout=1.0, endpoint=url):
            _MANAGED = _MANAGED or _PROCESS is not None
            _LAST_ACTIVITY = time.monotonic()
            if _MANAGED:
                _start_idle_watchdog_locked()
            return
        if _PROCESS is not None and _PROCESS.poll() is None:
            _stop_process(_PROCESS)
        binary = os.environ.get("OMNIVOICE_LLM_BIN", DEFAULT_LLM_BIN).strip()
        if not binary or not os.path.isfile(binary):
            raise LocalLLMError(f"llama-server not found: {binary}")
        model = _model()
        command = [binary]
        if os.path.isfile(model):
            command.extend(["-m", model])
        else:
            command.extend(["-hf", model])
        command.extend(
            [
                "--port",
                str(_port(url)),
                "-np",
                "1",
                "-c",
                str(_context_size()),
            ]
        )
        log_path = os.path.expanduser(
            os.environ.get("OMNIVOICE_LLM_LOG", "~/omnivoice-llama-server.log")
        )
        log_dir = os.path.dirname(log_path)
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
        try:
            with open(log_path, "ab", buffering=0) as log_handle:
                process = subprocess.Popen(
                    command,
                    stdout=log_handle,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                    close_fds=True,
                )
        except Exception as exc:
            raise LocalLLMError(f"Could not launch local LLM: {exc}") from exc

        deadline = time.monotonic() + _launch_timeout()
        while time.monotonic() < deadline:
            if process.poll() is not None:
                _stop_process(process)
                raise LocalLLMError(
                    f"local LLM exited during launch (code {process.returncode}); see {log_path}"
                )
            if _health(timeout=1.0):
                _PROCESS = process
                _MANAGED = True
                _LAST_ACTIVITY = time.monotonic()
                _start_idle_watchdog_locked()
                return
            time.sleep(0.25)
        _stop_process(process)
        raise LocalLLMError(f"local LLM did not become healthy at {_health_url()}; see {log_path}")


def shutdown() -> None:
    """Stop a local LLM server this module launched (and clear idle state)."""
    with _LOCK:
        _terminate_locked()


def maybe_terminate_idle() -> None:
    """Stop a managed server that has been idle past the timeout."""
    with _LOCK:
        _maybe_terminate_idle_locked()