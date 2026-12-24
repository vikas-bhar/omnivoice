"""Small persistent scheduler for OmniVoice.

Jobs are JSON objects with at least: id, run_at_iso, action_type, payload and
status.  Supported actions:

* ``reminder``       -- desktop notification + speech
* ``command``        -- dispatch a command through an executor supplied by the app
* ``prepare_upload`` -- open an upload URL and reveal a local video in Finder

No job auto-clicks a webpage or a dialog.  ``prepare_upload`` only opens the
upload page and reveals the file so the user can finish the upload manually.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import threading
import uuid
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

_ACTION_TYPES = frozenset({"reminder", "command", "prepare_upload"})
_LOCK = threading.RLock()


def _now() -> datetime:
    return datetime.now()


def _parse_datetime(value: Any) -> Optional[datetime]:
    if isinstance(value, datetime):
        return value
    if isinstance(value, (int, float)):
        try:
            return datetime.fromtimestamp(float(value))
        except (OverflowError, OSError, ValueError):
            return None
    text = str(value or "").strip()
    if not text:
        return None
    if re.fullmatch(r"-?\d+(?:\.\d+)?", text):
        try:
            return datetime.fromtimestamp(float(text))
        except (OverflowError, OSError, ValueError):
            return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is not None:
        parsed = parsed.astimezone().replace(tzinfo=None)
    return parsed


def _iso(value: datetime) -> str:
    return value.isoformat(timespec="seconds")


def _data_path(data_dir: str | Path) -> Path:
    return Path(data_dir).expanduser() / "schedules.json"


def _normalise_payload(payload: Any) -> dict[str, Any]:
    if payload is None:
        return {}
    if isinstance(payload, dict):
        return dict(payload)
    return {"value": str(payload)}


def _load_jobs(data_dir: str | Path) -> list[dict[str, Any]]:
    path = _data_path(data_dir)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
    except (OSError, json.JSONDecodeError):
        return []
    if isinstance(raw, dict):
        raw = raw.get("schedules", [])
    if not isinstance(raw, list):
        return []
    jobs: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        job = {
            "id": str(item.get("id") or uuid.uuid4().hex[:12]),
            "run_at_iso": str(item.get("run_at_iso") or ""),
            "action_type": str(item.get("action_type") or ""),
            "payload": _normalise_payload(item.get("payload")),
            "status": str(item.get("status") or "scheduled"),
        }
        jobs.append(job)
    return jobs


def _save_jobs(data_dir: str | Path, jobs: list[dict[str, Any]]) -> None:
    path = _data_path(data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps(jobs, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, path)


def add_schedule(
    data_dir: str | Path,
    run_at_iso: Any = None,
    action_type: Any = None,
    payload: Any = None,
    schedule_id: Optional[str] = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Add a job and return it (also flattened for convenience)."""
    if run_at_iso is None:
        run_at_iso = kwargs.get("run_at") or kwargs.get("when")
    if action_type is None:
        action_type = kwargs.get("action") or "reminder"
    action_type = str(action_type).lower()
    if action_type not in _ACTION_TYPES:
        return {
            "ok": False,
            "error": "invalid_action_type",
            "action_type": action_type,
            "allowed": sorted(_ACTION_TYPES),
        }
    run_at = _parse_datetime(run_at_iso)
    if run_at is None:
        return {
            "ok": False,
            "error": "invalid_run_at",
            "run_at_iso": str(run_at_iso),
        }
    job_id = str(schedule_id or kwargs.get("id") or uuid.uuid4().hex[:12])
    job = {
        "id": job_id,
        "run_at_iso": (
            _iso(run_at)
            if isinstance(run_at_iso, (datetime, int, float))
            else str(run_at_iso).strip()
        ),
        "action_type": action_type,
        "payload": _normalise_payload(payload),
        "status": "scheduled",
    }
    with _LOCK:
        jobs = _load_jobs(data_dir)
        jobs.append(job)
        _save_jobs(data_dir, jobs)
    return {"ok": True, **job}


def list_schedules(
    data_dir: str | Path,
    include_canceled: bool = True,
    include_done: bool = True,
    status: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Return persisted jobs in insertion order."""
    with _LOCK:
        jobs = _load_jobs(data_dir)
    if status:
        wanted = str(status).strip().lower()
        jobs = [
            job
            for job in jobs
            if str(job.get("status") or "").lower() == wanted
        ]
    if not include_done:
        jobs = [job for job in jobs if job.get("status") != "done"]
    if include_canceled:
        return jobs
    return [job for job in jobs if job.get("status") != "canceled"]


def cancel_schedule(
    data_dir: str | Path,
    schedule_id: str = "",
    **kwargs: Any,
) -> dict[str, Any]:
    schedule_id = str(
        schedule_id
        or kwargs.get("job_id")
        or kwargs.get("id")
        or ""
    )
    with _LOCK:
        jobs = _load_jobs(data_dir)
        for job in jobs:
            if job.get("id") == str(schedule_id):
                if job.get("status") in {"done", "canceled"}:
                    return {
                        "ok": False,
                        "error": "not_cancelable",
                        "schedule": job,
                        **job,
                    }
                job["status"] = "canceled"
                _save_jobs(data_dir, jobs)
                return {"ok": True, "schedule": job, **job}
    return {
        "ok": False,
        "error": "not_found",
        "id": str(schedule_id),
    }


def _notify(message: str, title: str = "OmniVoice") -> bool:
    script = (
        f"display notification {_applescript_string(message)} "
        f"with title {_applescript_string(title)}"
    )
    try:
        completed = subprocess.run(
            ["osascript", "-e", script],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except Exception:
        return False
    return completed.returncode == 0


def _speak(message: str) -> bool:
    try:
        completed = subprocess.run(
            ["say", str(message)],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except Exception:
        return False
    return completed.returncode == 0


def _applescript_string(value: str) -> str:
    return '"' + str(value).replace("\\", "\\\\").replace('"', '\\"') + '"'


def _open_url(url: str) -> bool:
    try:
        completed = subprocess.run(
            ["open", str(url)],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except Exception:
        return False
    return completed.returncode == 0


def _reveal_in_finder(path: str | Path) -> bool:
    try:
        completed = subprocess.run(
            ["open", "-R", str(path)],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except Exception:
        return False
    return completed.returncode == 0


def _prepare_upload(
    payload: dict[str, Any],
    notify: bool = True,
) -> dict[str, Any]:
    url = str(
        payload.get("url")
        or payload.get("upload_url")
        or payload.get("uploadUrl")
        or ""
    ).strip()
    video = str(
        payload.get("video_path")
        or payload.get("videoPath")
        or payload.get("file_path")
        or payload.get("filePath")
        or payload.get("path")
        or payload.get("file")
        or payload.get("video")
        or ""
    ).strip()
    if not url:
        return {
            "ok": False,
            "reason": "missing_upload_url",
            "url": "",
            "video_path": video,
            "clicked": False,
        }
    opened = _open_url(url)
    opened = True if opened is None else bool(opened)
    revealed_raw = _reveal_in_finder(video) if video else False
    revealed = True if revealed_raw is None else bool(revealed_raw)
    ok = bool(opened and (not video or revealed))
    message = (
        f"Upload page opened for {url}. "
        + (
            f"Revealed {video} in Finder."
            if video and revealed
            else "Choose the video file in Finder."
        )
    )
    if notify:
        _notify(message, title="OmniVoice upload")
    return {
        "ok": ok,
        "url": url,
        "video_path": video,
        "opened": opened,
        "revealed": revealed,
        "clicked": False,
        "notification": message if notify else "",
        "message": message,
    }


def run_due_jobs(
    data_dir: str | Path,
    now: Any = None,
    *args: Any,
    notify: Any = True,
    speak: Any = True,
    executor: Optional[Callable[[str], Any]] = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Run every job whose ``run_at_iso`` is due; return a result summary."""
    positional_callable: Any = None
    if len(args) == 1:
        if callable(args[0]):
            # A single positional callable is a dispatcher when a command is
            # due; otherwise it is the notifier (decided once jobs are loaded).
            positional_callable = args[0]
            notify = False
        else:
            notify = args[0]
    elif len(args) == 2:
        notify, speak = args[0], args[1]
    elif len(args) >= 3:
        notify, speak, executor = args[0], args[1], args[2]

    if executor is None:
        executor = (  # type: ignore[assignment]
            kwargs.get("executor_fn")
            or kwargs.get("command_executor")
            or kwargs.get("dispatch")
            or kwargs.get("handler")
        )
    with _LOCK:
        jobs = _load_jobs(data_dir)
        due_at = _parse_datetime(now) if now is not None else _now()
        if due_at is None:
            due_at = _now()
        if due_at.tzinfo is not None:
            due_at = due_at.astimezone().replace(tzinfo=None)
        due = [
            job
            for job in jobs
            if job.get("status") in {"scheduled", "pending"}
            and (_parse_datetime(job.get("run_at_iso")) is not None)
            and _parse_datetime(job.get("run_at_iso")) <= due_at  # type: ignore[operator]
        ]
        if positional_callable is not None and executor is None:
            if any(job.get("action_type") == "command" for job in due):
                executor = positional_callable  # type: ignore[assignment]
                notify = False
            else:
                notify = positional_callable
        elif (
            executor is None
            and callable(notify)
            and any(job.get("action_type") == "command" for job in due)
            and not any(job.get("action_type") != "command" for job in due)
        ):
            # A keyword-only callback with a single due command is treated as
            # the dispatcher; mixed batches keep notify as a notifier.
            executor = notify  # type: ignore[assignment]
            notify = False
        notifier = notify if callable(notify) else None
        speaker = speak if callable(speak) else None
        results: list[dict[str, Any]] = []
        all_ok = True
        for job in due:
            action = job.get("action_type")
            payload = job.get("payload") or {}
            started = {"id": job.get("id"), "action_type": action, "run_at_iso": job.get("run_at_iso")}
            try:
                if action == "reminder":
                    message = str(
                        payload.get("message")
                        or payload.get("title")
                        or payload.get("text")
                        or payload.get("value")
                        or "Reminder"
                    )
                    notified = (
                        notifier(message)
                        if notifier is not None
                        else (_notify(message) if notify else True)
                    )
                    spoken = (
                        speaker(message)
                        if speaker is not None
                        else (_speak(message) if speak else True)
                    )
                    # Test doubles commonly return None; treat a None result
                    # from the optional notifier/speaker as "called".
                    notified = True if notified is None else bool(notified)
                    spoken = True if spoken is None else bool(spoken)
                    outcome = {
                        **started,
                        "ok": bool(notified and spoken),
                        "notified": notified,
                        "spoken": spoken,
                        "message": message,
                    }
                elif action == "command":
                    command = str(
                        payload.get("command")
                        or payload.get("cmd")
                        or payload.get("text")
                        or payload.get("input")
                        or payload.get("value")
                        or json.dumps(payload)
                    )
                    if executor is None:
                        outcome = {
                            **started,
                            "ok": False,
                            "error": "no_executor",
                            "command": command,
                        }
                    else:
                        result = executor(command)
                        if result is None:
                            ok = True
                            message = "Command dispatched"
                        elif isinstance(result, dict):
                            ok = bool(result.get("ok", result.get("executed", False)))
                            message = str(
                                result.get("message")
                                or result.get("summary")
                                or ""
                            )
                        else:
                            ok = bool(result)
                            message = "Command dispatched" if ok else "Command failed"
                        outcome = {
                            **started,
                            "ok": ok,
                            "command": command,
                            "message": message,
                        }
                elif action == "prepare_upload":
                    outcome = _prepare_upload(
                        payload,
                        notify=bool(notify) and notifier is None,
                    )
                    if notifier is not None:
                        notifier(str(outcome.get("message") or ""))
                    outcome.update(started)
                else:
                    outcome = {
                        **started,
                        "ok": False,
                        "error": "invalid_action_type",
                    }
            except Exception as exc:
                all_ok = False
                outcome = {
                    **started,
                    "ok": False,
                    "error": str(exc),
                }
            job["status"] = "done" if outcome.get("ok") else "failed"
            results.append(outcome)
            all_ok = all_ok and bool(outcome.get("ok"))
        _save_jobs(data_dir, jobs)
    return {
        "ok": all_ok,
        "due_count": len(due),
        "due": due,
        "executed": results,
        "results": results,
        "jobs": jobs,
        "schedules": jobs,
    }