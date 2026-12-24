"""Persistent cache of successfully executed commands -> deterministic actions.

The app uses this to avoid paying for the LLM on repeat commands.  Entries are
keyed by a normalized command (case/whitespace/punctuation insensitive) and
store the resolved intent (including any multi-step plan).  A successful
execution keeps/refreshes the entry; a failed execution removes it so the next
attempt can be re-parsed instead of replaying a stale action.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import threading
import time
import unicodedata
from pathlib import Path
from typing import Any, Optional

SCHEMA_VERSION = 1
MAX_ENTRIES = 500


def normalize_command(text: str) -> str:
    """Normalize a command for cache lookup without changing its meaning.

    Case, runs of whitespace, and surrounding punctuation are ignored.  We
    deliberately do not drop words: dropping arbitrary words can merge two
    different commands (e.g. "open notes" vs "open notes app").
    """
    value = unicodedata.normalize("NFKC", text or "").casefold()
    value = re.sub(r"\s+", " ", value).strip()
    value = value.strip(" \t\r\n.,!?;:'\"")
    particle = r"(?:please|era|karo|kare|karein|kro|kar do|kijiye|bhej do)"
    value = re.sub(rf"\s*[,;]\s*(?={particle}\s*$)", " ", value)
    for _ in range(10):
        previous = value
        value = value.strip(" \t\r\n.,!?;:'\"")
        value = re.sub(rf"\s*[,;]\s*(?={particle}\s*$)", " ", value)
        value = re.sub(
            r"^(?:please|can you|could you|will you|era)\s+",
            "",
            value,
        )
        value = re.sub(r"\s+(?:please|era)\s*$", "", value)
        value = re.sub(
            r"\s+(?:karo|kare|karein|kro|kar do|kijiye|bhej do)\s*$",
            "",
            value,
        )
        value = value.strip(" \t\r\n.,!?;:'\"")
        if value == previous:
            break
    while len(value) >= 2 and value[0] in "([{" and value[-1] in ")]}":
        if (value[0], value[-1]) in {("(", ")"), ("[", "]"), ("{", "}")}:
            value = value[1:-1].strip()
            continue
        break
    return value.strip(" \t\r\n.,!?;:'\"")


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _coerce_action_spec(value: Any) -> Any:
    """Return a usable action spec (dict or non-empty list of step dicts)."""
    if isinstance(value, dict):
        return value
    if isinstance(value, list) and value and all(
        isinstance(step, dict) for step in value
    ):
        return value
    return None


class LearnedShortcutStore:
    """Tiny JSON-backed shortcut store with atomic writes."""

    def __init__(self, path: str | Path):
        self.path = Path(path).expanduser()
        self._lock = threading.RLock()
        self._data = self._load()

    # -- storage -----------------------------------------------------------

    def _empty(self) -> dict[str, Any]:
        return {"version": SCHEMA_VERSION, "shortcuts": {}}

    def _load(self) -> dict[str, Any]:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            return self._empty()
        if not isinstance(raw, dict):
            return self._empty()
        shortcuts = raw.get("shortcuts")
        if not isinstance(shortcuts, dict):
            return self._empty()
        clean: dict[str, Any] = {}
        for key, entry in shortcuts.items():
            if not isinstance(key, str) or not isinstance(entry, dict):
                continue
            intent = entry.get("intent")
            if not isinstance(intent, dict):
                # Accept files written with a flat action_specs/action shape.
                candidate = _coerce_action_spec(
                    entry.get("action_specs")
                ) or _coerce_action_spec(entry.get("action"))
                if candidate is None:
                    continue
                entry = dict(entry)
                if isinstance(candidate, dict):
                    entry["intent"] = candidate
                    if not entry.get("action"):
                        entry["action"] = candidate
                    if not entry.get("action_specs"):
                        entry["action_specs"] = candidate
                else:
                    first = candidate[0]
                    entry["intent"] = {
                        "action_domain": first.get("action_domain", ""),
                        "target": first.get("target", ""),
                        "parameters": first.get("parameters") or {},
                        "confidence": 1.0,
                        "requires_confirmation": bool(
                            entry.get("requires_confirmation", False)
                        ),
                        "steps": candidate,
                        "summary": first.get("summary", ""),
                    }
                    if not entry.get("action") or not (
                        isinstance(entry.get("action"), list)
                        and all(
                            isinstance(step, dict) for step in entry["action"]
                        )
                    ):
                        entry["action"] = candidate
                    if not entry.get("action_specs") or not (
                        isinstance(entry.get("action_specs"), list)
                        and all(
                            isinstance(step, dict)
                            for step in entry["action_specs"]
                        )
                    ):
                        entry["action_specs"] = candidate
                intent = entry["intent"]
            if not entry.get("action_specs"):
                entry["action_specs"] = intent
            if not entry.get("action"):
                entry["action"] = intent
            clean[key] = entry
        return {"version": SCHEMA_VERSION, "shortcuts": clean}

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(
            self._data,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            default=str,
        )
        fd, temporary = tempfile.mkstemp(
            prefix=self.path.name + ".",
            suffix=".tmp",
            dir=str(self.path.parent),
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, self.path)
        except Exception:
            try:
                os.unlink(temporary)
            except OSError:
                pass
            raise

    def _prune_locked(self) -> None:
        shortcuts = self._data["shortcuts"]
        if len(shortcuts) <= MAX_ENTRIES:
            return
        def updated(entry: dict[str, Any]) -> str:
            return str(entry.get("updated_at") or entry.get("created_at") or "")

        ordered = sorted(shortcuts.items(), key=lambda item: updated(item[1]), reverse=True)
        self._data["shortcuts"] = dict(ordered[:MAX_ENTRIES])

    # -- public API --------------------------------------------------------

    def lookup(self, normalized: str) -> Optional[dict[str, Any]]:
        """Return a cached entry, or None if missing/corrupt/expired."""
        with self._lock:
            entry = self._data["shortcuts"].get(normalized)
            if entry is None:
                return None
            intent = entry.get("intent")
            if not isinstance(intent, dict):
                self.invalidate(normalized, "missing intent")
                return None
            if intent.get("action_domain") in {"clarify", "not_executable"}:
                self.invalidate(normalized, "not executable")
                return None
            return json.loads(json.dumps(entry, default=str))

    def put(
        self,
        command: str,
        normalized: str,
        intent: dict[str, Any],
    ) -> None:
        """Store/replace the action spec for a successful execution."""
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with self._lock:
            previous = self._data["shortcuts"].get(normalized) or {}
            entry = {
                "command": command,
                "normalized": normalized,
                "intent": _json_safe(intent),
                "action": _json_safe(intent),
                "action_specs": _json_safe(intent),
                "created_at": previous.get("created_at") or now,
                "updated_at": now,
                "success_count": int(previous.get("success_count", 0)) + 1,
                "last_success": now,
                "last_used": now,
                "last_error": None,
            }
            self._data["shortcuts"][normalized] = entry
            self._prune_locked()
            self._save()

    def touch(self, normalized: str, intent: Optional[dict[str, Any]] = None) -> None:
        """Refresh a cache hit (keeps the original action spec unless given)."""
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with self._lock:
            entry = self._data["shortcuts"].get(normalized)
            if entry is None:
                return
            if intent is not None:
                entry["intent"] = _json_safe(intent)
                entry["action"] = _json_safe(intent)
                entry["action_specs"] = _json_safe(intent)
            entry["updated_at"] = now
            entry["last_success"] = now
            entry["last_used"] = now
            entry["success_count"] = int(entry.get("success_count", 0)) + 1
            entry["last_error"] = None
            self._save()

    def get(self, normalized: str) -> Optional[dict[str, Any]]:
        return self.lookup(normalized)

    def learn(self, command: str, intent: dict[str, Any]) -> None:
        self.put(command, normalize_command(command), intent)

    def invalidate(self, normalized: str, reason: str = "") -> None:
        """Remove an entry (for example after a failed execution)."""
        with self._lock:
            if normalized not in self._data["shortcuts"]:
                return
            del self._data["shortcuts"][normalized]
            self._save()

    def clear(self) -> None:
        with self._lock:
            self._data = self._empty()
            self._save()


# Convenience aliases for callers/tests that use a shorter name.
ShortcutStore = LearnedShortcutStore
ShortcutCache = LearnedShortcutStore
LearnedShortcuts = LearnedShortcutStore