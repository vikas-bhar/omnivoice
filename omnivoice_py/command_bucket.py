"""Local, append-only command bucket for OmniVoice.

The bucket is intentionally stdlib-only and gitignored.  It records every
command that reaches the planner/remote providers, including failed attempts,
so it can later be used as a reusable fine-tuning source (``export_for_training``)
and for per-provider/day cost accounting.

Storage policy
--------------
* One JSON object per line in ``data_dir/command_bucket.jsonl``.
* Capped at ``OMNIVOICE_BUCKET_MAX_BYTES`` (default 5 MiB) and
  ``OMNIVOICE_BUCKET_MAX_ROWS`` (default 10,000 rows); oldest rows are pruned.
* Never imported by the app at startup beyond lazy access, so it costs no idle RAM.
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Optional

DEFAULT_MAX_BYTES = 5 * 1024 * 1024
DEFAULT_MAX_ROWS = 10_000
SUCCESS_STATUSES = {"ok", "success", "executed", "completed", "valid"}
ATTEMPT_EVENT = "attempt"
FINAL_EVENT = "final"


def _env_int(name: str, default: int) -> int:
    try:
        value = int(os.environ.get(name, "") or default)
    except (TypeError, ValueError):
        return default
    return max(0, value)


def default_data_dir() -> Path:
    """Mirror :func:`omnivoice_py.app.default_data_dir` without importing it."""
    if os.environ.get("OMNIVOICE_DATA_DIR"):
        return Path(os.environ["OMNIVOICE_DATA_DIR"]).expanduser()
    if os.path.isdir("/Library/Application Support/OmniVoice") and os.uname().sysname == "Darwin":
        # On macOS the app's canonical data dir is under Application Support.
        # If it does not exist yet, use the plain user path below rather than
        # creating a hidden app-support directory from a CLI/test import.
        pass
    if os.uname().sysname == "Darwin":
        return Path.home() / "Library" / "Application Support" / "OmniVoice"
    base = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(base) / "omnivoice"


def _utc_day(ts: float | None = None) -> str:
    return time.strftime("%Y-%m-%d", time.gmtime(ts or time.time()))


def _plan_from(entry: dict[str, Any]) -> dict[str, Any]:
    plan = entry.get("plan")
    if isinstance(plan, dict):
        return plan
    if isinstance(entry.get("response"), dict):
        return entry["response"]
    return {}


def _is_success(entry: dict[str, Any]) -> bool:
    status = str(entry.get("status") or "").strip().lower()
    if status in SUCCESS_STATUSES:
        return True
    return bool(entry.get("ok")) and not bool(entry.get("error"))


def _normalise_entry(raw: dict[str, Any]) -> dict[str, Any]:
    entry = dict(raw)
    entry.setdefault("id", uuid.uuid4().hex)
    entry["ts"] = float(entry.get("ts") or time.time())
    entry.setdefault("user_text", str(entry.get("user_text") or ""))
    entry.setdefault("context", entry.get("context") or {})
    entry.setdefault("provider", entry.get("provider") or "local")
    entry.setdefault("model", entry.get("model") or "")
    entry.setdefault("status", entry.get("status") or "unknown")
    entry.setdefault("error", entry.get("error") or "")
    entry.setdefault("duration_ms", int(entry.get("duration_ms") or 0))
    entry.setdefault("fallback_from", entry.get("fallback_from") or "")
    entry.setdefault("plan", entry.get("plan") or entry.get("response") or {})
    return entry


class CommandBucket:
    """Append-only JSONL command log with lightweight rotation/export."""

    def __init__(
        self,
        data_dir: str | os.PathLike[str] | None = None,
        *,
        path: str | os.PathLike[str] | None = None,
        max_bytes: int | None = None,
        max_rows: int | None = None,
    ) -> None:
        if path is not None:
            self.path = Path(path).expanduser()
            self.data_dir = self.path.parent
        else:
            self.data_dir = Path(data_dir or default_data_dir()).expanduser()
            self.path = self.data_dir / "command_bucket.jsonl"
        self.max_bytes = int(max_bytes if max_bytes is not None else _env_int("OMNIVOICE_BUCKET_MAX_BYTES", DEFAULT_MAX_BYTES))
        self.max_rows = int(max_rows if max_rows is not None else _env_int("OMNIVOICE_BUCKET_MAX_ROWS", DEFAULT_MAX_ROWS))
        self._lock = threading.Lock()

    # -- writing ---------------------------------------------------------
    def record(self, entry: dict[str, Any]) -> dict[str, Any]:
        """Append one command record and prune old rows if necessary."""
        if not isinstance(entry, dict):
            raise TypeError("entry must be a dict")
        entry = _normalise_entry(entry)
        with self._lock:
            self.data_dir.mkdir(parents=True, exist_ok=True)
            line = json.dumps(entry, ensure_ascii=False, separators=(",", ":"), default=str) + "\n"
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(line)
            self._prune()
        return entry

    # Common aliases so callers can use whichever name reads naturally.
    append = record
    log = record

    def record_command(self, entry: dict[str, Any]) -> dict[str, Any]:
        return self.record(entry)

    def record_attempt(self, entry: dict[str, Any]) -> dict[str, Any]:
        """Record one provider attempt (does not count as a final command)."""
        row = _normalise_entry(dict(entry))
        row.setdefault("event", ATTEMPT_EVENT)
        return self.record(row)

    def record_final(self, entry: dict[str, Any]) -> dict[str, Any]:
        """Record the final/fallback result for a command."""
        row = _normalise_entry(dict(entry))
        row.setdefault("event", FINAL_EVENT)
        return self.record(row)

    def record_remote_call(self, entry: dict[str, Any]) -> dict[str, Any]:
        """Record a remote provider attempt for daily cost accounting."""
        row = _normalise_entry(dict(entry))
        row.setdefault("event", ATTEMPT_EVENT)
        row.setdefault("remote_call", True)
        return self.record(row)

    # -- reading ---------------------------------------------------------
    def entries(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        out: list[dict[str, Any]] = []
        try:
            with self.path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        value = json.loads(line)
                    except json.JSONDecodeError:
                        # A partial final line (e.g. process killed mid-write)
                        # should not make the bucket unreadable.
                        continue
                    if isinstance(value, dict):
                        out.append(value)
        except OSError:
            return []
        return out

    def iter_entries(self) -> Iterator[dict[str, Any]]:
        yield from self.entries()

    def count(self, status: Optional[str] = None) -> int:
        rows = self.entries()
        if status is None:
            return len(rows)
        wanted = status.strip().lower()
        return sum(1 for row in rows if str(row.get("status") or "").lower() == wanted)

    # -- rotation / cleanup ---------------------------------------------
    def _prune(self) -> None:
        """Prune oldest rows when either byte or row cap is exceeded.

        The bucket is append-only by contract, but pruning rewrites the file
        atomically while preserving order.  This keeps disk usage bounded.
        """
        if self.max_bytes <= 0 and self.max_rows <= 0:
            return
        rows = self.entries()
        if len(rows) <= self.max_rows and self.path.stat().st_size <= self.max_bytes:
            return
        # Trim from the oldest end until both caps are respected.  Always keep
        # at least one row so a malformed tiny file does not vanish.
        kept: list[dict[str, Any]] = []
        kept_bytes = 0
        for row in reversed(rows):
            try:
                encoded = (json.dumps(row, ensure_ascii=False, separators=(",", ":"), default=str) + "\n").encode("utf-8")
            except (TypeError, ValueError):
                continue
            if len(kept) + 1 > self.max_rows and self.max_rows > 0:
                break
            if self.max_bytes > 0 and kept_bytes + len(encoded) > self.max_bytes and kept:
                break
            kept.append(row)
            kept_bytes += len(encoded)
        kept.reverse()
        if len(kept) == len(rows):
            return
        self._rewrite(kept)

    def _rewrite(self, rows: list[dict[str, Any]]) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        descriptor, tmp_name = tempfile.mkstemp(prefix="command_bucket.", suffix=".tmp", dir=self.data_dir)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                for row in rows:
                    handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":"), default=str) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, self.path)
        finally:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass

    def prune(self) -> int:
        """Force rotation; returns the number of rows dropped."""
        before = len(self.entries())
        self._prune()
        return before - len(self.entries())

    def clear(self) -> None:
        try:
            self.path.unlink()
        except FileNotFoundError:
            pass

    # -- export ----------------------------------------------------------
    def export_for_training(
        self,
        path: str | os.PathLike[str] | None = None,
        *,
        append: bool = False,
        include_failed: bool = False,
        min_status: str = "ok",
    ) -> list[dict[str, Any]]:
        """Export successful plans in ``training/train.jsonl`` format.

        The generated objects use the same ``messages``/``user``/``assistant``
        shape as the router dataset: a system tool contract, a JSON user context,
        and an assistant validated tool plan.  Failed attempts and plans that do
        not pass ``tool_registry.validate_plan`` are skipped by default.
        """
        try:
            from omnivoice_py import tool_registry
        except Exception:
            tool_registry = None  # type: ignore[assignment]

        exported: list[dict[str, Any]] = []
        for row in self.entries():
            if include_failed:
                pass
            else:
                if str(row.get("event") or "") == ATTEMPT_EVENT:
                    continue
                if not _is_success(row):
                    continue
            plan = _plan_from(row)
            if not plan:
                continue
            if tool_registry is not None:
                try:
                    plan = tool_registry.validate_plan(plan)
                except Exception:
                    if include_failed:
                        continue
                    # For clarity-only exports, a valid clarification is still
                    # useful, but a genuinely malformed plan is skipped.
                    if not (isinstance(plan, dict) and "clarify" in plan):
                        continue
            context = row.get("context") if isinstance(row.get("context"), dict) else {}
            user = {
                "current_datetime": context.get("current_datetime")
                or time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "frontmost_app": context.get("frontmost_app") or "",
                "open_apps": context.get("open_apps") or [],
                "user_text": row.get("user_text") or "",
            }
            # Preserve any extra planner context keys that are JSON-safe and
            # non-sensitive, without injecting screenshots/audio.
            for key, value in context.items():
                if key in {"user_text", "text", "command", "tool_registry_schemas", "tools", "tool_registry_prompt"}:
                    continue
                if key not in user and isinstance(value, (str, int, float, bool, list, dict, type(None))):
                    user[key] = value
            if isinstance(plan, dict) and "clarify" in plan and not plan.get("steps"):
                assistant: dict[str, Any] = {"clarify": plan.get("clarify")}
            else:
                assistant = {"steps": plan.get("steps") or []}
            example = {
                "system": tool_registry.build_registry_prompt() if tool_registry is not None else "",
                "user": user,
                "assistant": assistant,
            }
            exported.append(example)
        if exported:
            if path is not None:
                target = Path(path).expanduser()
            else:
                target = Path(__file__).resolve().parents[1] / "training" / "train.jsonl"
            target.parent.mkdir(parents=True, exist_ok=True)
            existing: list[dict[str, Any]] = []
            if append and target.exists():
                try:
                    existing = [json.loads(line) for line in target.read_text(encoding="utf-8").splitlines() if line.strip()]
                except (OSError, json.JSONDecodeError):
                    existing = []
            all_examples = existing + exported
            with target.open("w", encoding="utf-8") as handle:
                for example in all_examples:
                    handle.write(json.dumps(example, ensure_ascii=False, separators=(",", ":"), default=str) + "\n")
        return exported


# Module-level convenience API (uses the default data dir).
_default_bucket: Optional[CommandBucket] = None


def get_bucket(data_dir: str | os.PathLike[str] | None = None) -> CommandBucket:
    global _default_bucket
    if data_dir is not None:
        return CommandBucket(data_dir)
    if _default_bucket is None:
        _default_bucket = CommandBucket()
    return _default_bucket


def record_command(entry: dict[str, Any]) -> dict[str, Any]:
    return get_bucket().record(entry)


def log_command(entry: dict[str, Any]) -> dict[str, Any]:
    return record_command(entry)


def export_for_training(path: str | os.PathLike[str] | None = None, **kwargs: Any) -> list[dict[str, Any]]:
    return get_bucket().export_for_training(path, **kwargs)

# Convenience aliases.
CommandLog = CommandBucket
Bucket = CommandBucket
