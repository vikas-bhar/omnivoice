"""Voice macro recorder and replay.

Records a short sequence of device actions (open an app, tap a button, type
text) and replays them later, substituting ``{placeholders}`` from a params
dict. Replay goes through the same :class:`DeviceRemote` contract as everything
else, so a macro run against a fake remote in a test is structurally identical
to one run against a real screen.

A failed pre-click guard aborts the replay immediately: tapping the rest of a
macro against the wrong screen is worse than stopping halfway.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .base import DeviceRemote

STORE_VERSION = 1
PLACEHOLDER = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")

_OPEN_ACTIONS = {"open", "open_app", "app", "launch"}
_CLICK_ACTIONS = {"click", "tap", "safe_click", "click_button"}
_TYPE_ACTIONS = {"type", "type_text", "text", "input"}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")  # noqa: UP017 - py39 target


def _substitute(text: str, params: dict[str, str]) -> str:
    """Replace ``{name}`` placeholders, leaving unknown ones untouched."""

    def replace(match: re.Match[str]) -> str:
        key = match.group(1)
        if key in params:
            return params[key]
        return match.group(0)

    return PLACEHOLDER.sub(replace, text or "")


class MacroRecorder:
    """Record device steps into ``macros.json`` and replay them by name."""

    def __init__(self, store_path: Path):
        self.store_path = Path(store_path)
        self._name: str | None = None
        self._steps: list[dict[str, str]] = []
        self._created_at: str = ""

    @property
    def is_recording(self) -> bool:
        return self._name is not None

    # ---------------------------------------------------------------- recording

    def start_recording(self, name: str) -> dict[str, Any]:
        clean = (name or "").strip()
        if not clean:
            raise ValueError("macro name is required")
        self._name = clean
        self._steps = []
        self._created_at = _now()
        return {"name": clean, "steps": 0, "recording": True}

    def record_step(self, action: str, target: str, value: str = "") -> dict[str, str]:
        if self._name is None:
            raise RuntimeError("start_recording() must be called before record_step()")
        step = {
            "action": (action or "").strip().lower(),
            "target": target or "",
            "value": value or "",
        }
        self._steps.append(step)
        return step

    def stop_and_save(self) -> dict[str, Any]:
        if self._name is None:
            raise RuntimeError("no recording in progress")
        macro = {
            "name": self._name,
            "steps": [dict(step) for step in self._steps],
            "created_at": self._created_at or _now(),
            "updated_at": _now(),
        }
        self._write_macro(self._name, macro)
        self._name = None
        self._steps = []
        return macro

    # ------------------------------------------------------------------ replay

    def replay_macro(
        self,
        name: str,
        remote: DeviceRemote,
        params: dict[str, str] | None = None,
    ) -> list[tuple[bool, str]]:
        macro = self.get_macro(name)
        if macro is None:
            return [(False, f"macro not found: {name}")]

        substitutions = {str(key): str(value) for key, value in (params or {}).items()}
        results: list[tuple[bool, str]] = []

        for step in macro.get("steps") or []:
            action = str(step.get("action") or "").lower()
            target = _substitute(str(step.get("target") or ""), substitutions)
            value = _substitute(str(step.get("value") or ""), substitutions)

            if action in _OPEN_ACTIONS:
                ok, message = remote.open_app(target)
            elif action in _CLICK_ACTIONS:
                ok, message = remote.safe_click(target)
            elif action in _TYPE_ACTIONS:
                ok, message = remote.type_text(value or target)
            else:
                ok, message = False, f"unknown action: {action or step.get('action')}"

            results.append((ok, message))
            if not ok:
                # Stop on the first failure, especially a refused pre-click
                # guard: the remaining steps may belong to a different screen.
                return results

        return results

    # ------------------------------------------------------------------ store

    def get_macro(self, name: str) -> dict[str, Any] | None:
        macro = self._load_store().get("macros", {}).get(name)
        return dict(macro) if isinstance(macro, dict) else None

    def list_macros(self) -> list[str]:
        return sorted(self._load_store().get("macros", {}))

    def _load_store(self) -> dict[str, Any]:
        if not self.store_path.exists():
            return {"version": STORE_VERSION, "macros": {}}
        try:
            data = json.loads(self.store_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {"version": STORE_VERSION, "macros": {}}
        if not isinstance(data, dict):
            return {"version": STORE_VERSION, "macros": {}}
        data.setdefault("version", STORE_VERSION)
        macros = data.get("macros")
        data["macros"] = macros if isinstance(macros, dict) else {}
        return data

    def _write_macro(self, name: str, macro: dict[str, Any]) -> None:
        store = self._load_store()
        store["macros"][name] = macro

        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        # Atomic replace: a crash mid-write cannot leave a truncated macros.json.
        fd, temp_name = tempfile.mkstemp(
            prefix=".macros-", suffix=".json", dir=str(self.store_path.parent)
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(store, handle, ensure_ascii=False, indent=2)
                handle.write("\n")
            os.replace(temp_name, self.store_path)
        finally:
            if os.path.exists(temp_name):
                os.unlink(temp_name)