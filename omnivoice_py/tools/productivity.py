"""macOS productivity helpers: screenshots, local image search, Reminders, Calendar."""

from __future__ import annotations

import subprocess
import time
from datetime import date, datetime, timedelta
from datetime import time as dtime
from pathlib import Path
from typing import Any, Optional


def _escape_apple(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"')


def _run_osascript(script: str, timeout: float = 20.0) -> tuple[int, str, str]:
    """Run an AppleScript snippet and return (returncode, stdout, stderr)."""
    try:
        proc = subprocess.run(
            ["osascript", "-e", script],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return proc.returncode, proc.stdout, proc.stderr
    except FileNotFoundError:
        return 127, "", "osascript not found (this adapter targets macOS)"
    except subprocess.TimeoutExpired:
        return 124, "", "osascript timed out"
    except OSError as exc:
        return 1, "", str(exc)


def _apple_date(value: datetime) -> str:
    return value.strftime("%A, %B %d, %Y %I:%M:%S %p")


def _parse_iso(value: str) -> Optional[datetime]:
    raw = (value or "").strip()
    if not raw:
        return None
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(raw)
    except ValueError:
        return None


def take_screenshot(mode: str = "full") -> dict[str, Any]:
    """Capture the full screen or front window and save it under Pictures.

    Returns a dict with ``ok``, ``path``, ``spoken`` and ``mode``.  The file is
    written by /usr/sbin/screencapture; this function only chooses the path and
    reports a spoken confirmation.
    """
    mode_name = "window" if str(mode).lower() == "window" else "full"
    pictures = Path.home() / "Pictures" / "OmniVoice"
    try:
        pictures.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        return {
            "ok": False,
            "path": "",
            "mode": mode_name,
            "spoken": f"Screenshot nahi bacha, folder ban nahi paaya: {exc}",
        }

    stamp = time.strftime("%Y%m%d_%H%M%S")
    path = pictures / f"shot_{stamp}.png"
    suffix = 2
    while path.exists():
        path = pictures / f"shot_{stamp}_{suffix}.png"
        suffix += 1

    command = ["/usr/sbin/screencapture", "-x"]
    if mode_name == "window":
        command.append("-w")
    command.append(str(path))
    try:
        proc = subprocess.run(
            command, capture_output=True, text=True, timeout=30
        )
    except FileNotFoundError:
        return {
            "ok": False,
            "path": "",
            "mode": mode_name,
            "spoken": "screencapture nahi mila.",
        }
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "path": "",
            "mode": mode_name,
            "spoken": "Screenshot capture time out ho gaya.",
        }
    except OSError as exc:
        return {
            "ok": False,
            "path": "",
            "mode": mode_name,
            "spoken": f"Screenshot nahi bacha: {exc}",
        }

    if proc.returncode != 0:
        return {
            "ok": False,
            "path": "",
            "mode": mode_name,
            "spoken": proc.stderr.strip() or "Screenshot capture fail ho gaya.",
        }
    return {
        "ok": True,
        "path": str(path),
        "mode": mode_name,
        "spoken": f"Screenshot save ho gaya: {path}",
    }


def find_local_images(
    query: str,
    limit: int = 5,
    open_results: Optional[bool] = None,
    open_in: str = "preview",
    **kwargs: Any,
) -> dict[str, Any]:
    """Search local images with mdfind and optionally open them.

    ``query`` is matched against display names; ``screenshot`` queries switch to
    the recent Screenshot naming convention.  ``open_results`` opens the found
    files in Preview (default) or reveals them in Finder.
    """
    if open_results is None:
        open_results = bool(kwargs.pop("open", False))
    open_in = str(kwargs.pop("open_in", open_in) or "preview").lower()
    query = (query or "").strip()
    if not query and "screenshot" not in query.lower():
        return {
            "ok": False,
            "paths": [],
            "images": [],
            "results": [],
            "spoken": "Kis image ko dhoondna hai? Query bata dein.",
        }

    needle = "Screenshot" if "screenshot" in query.lower() else query
    mdfind_query = (
        "kMDItemContentTypeTree == 'public.image' && "
        f"kMDItemDisplayName == '*{needle}*'"
    )
    try:
        proc = subprocess.run(
            ["mdfind", mdfind_query],
            capture_output=True,
            text=True,
            timeout=20,
        )
    except FileNotFoundError:
        return {
            "ok": False,
            "paths": [],
            "images": [],
            "results": [],
            "spoken": "mdfind nahi mila (macOS only).",
        }
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "paths": [],
            "images": [],
            "results": [],
            "spoken": "Image search time out ho gaya.",
        }
    except OSError as exc:
        return {
            "ok": False,
            "paths": [],
            "images": [],
            "results": [],
            "spoken": f"Image search fail ho gaya: {exc}",
        }

    if proc.returncode != 0:
        return {
            "ok": False,
            "paths": [],
            "images": [],
            "results": [],
            "spoken": proc.stderr.strip() or "Image search fail ho gaya.",
        }

    paths = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    if "screenshot" in query.lower() and all(Path(p).exists() for p in paths):
        # Prefer genuinely recent files when they exist; otherwise keep mdfind's
        # order so a mock/partial result set still behaves predictably.
        paths.sort(key=lambda p: Path(p).stat().st_mtime, reverse=True)
    try:
        limit_value = max(0, int(limit))
    except (TypeError, ValueError):
        limit_value = 5
    paths = paths[:limit_value]
    images = list(paths)

    opened = False
    if open_results and paths:
        if open_in == "finder":
            command = ["open", "-R", *paths]
        else:
            command = ["open", "-a", "Preview", *paths]
        try:
            opened_proc = subprocess.run(
                command, capture_output=True, text=True, timeout=15
            )
            opened = opened_proc.returncode == 0
        except (OSError, subprocess.SubprocessError):
            opened = False

    count = len(paths)
    if count == 0:
        spoken = f"Koi local image nahi mili for '{query}'."
    elif opened:
        spoken = f"{count} image{('s' if count != 1 else '')} khol di gayi."
    else:
        spoken = f"{count} image{('s' if count != 1 else '')} mili: " + ", ".join(paths[:3])
    return {
        "ok": True,
        "paths": paths,
        "images": images,
        "results": images,
        "query": query,
        "limit": limit_value,
        "opened": opened,
        "spoken": spoken,
    }


def _reminder_script(title: str, due_date: Optional[str] = None) -> str:
    props = f'name:"{_escape_apple(title)}"'
    if due_date:
        parsed = _parse_iso(due_date)
        if parsed is not None:
            props += f', due date:date "{_apple_date(parsed)}"'
    return (
        'tell application "Reminders"\n'
        "  if (count of lists) > 0 then\n"
        "    tell first list\n"
        f"      make new reminder with properties {{{props}}}\n"
        "    end tell\n"
        "  end if\n"
        "end tell\n"
    )


def _reminders_list_script() -> str:
    return (
        'tell application "Reminders"\n'
        '  set output to ""\n'
        "  repeat with aList in lists\n"
        "    repeat with aReminder in reminders of aList\n"
        "      set output to output & (name of aReminder) & linefeed\n"
        "    end repeat\n"
        "  end repeat\n"
        "  return output\n"
        "end tell\n"
    )


def add_reminder(title: str, due_date: Optional[str] = None) -> dict[str, Any]:
    """Create a Reminders entry.  Creation is not gated here; the app gates it."""
    clean = (title or "").strip()
    if not clean:
        return {
            "ok": False,
            "title": "",
            "spoken": "Reminder ka title kya rahega?",
        }
    code, _out, err = _run_osascript(_reminder_script(clean, due_date))
    if code != 0:
        return {
            "ok": False,
            "title": clean,
            "spoken": err.strip() or "Reminder add nahi ho paya.",
        }
    return {
        "ok": True,
        "title": clean,
        "due_date": due_date,
        "spoken": f"Reminder add ho gaya: {clean}",
    }


def list_reminders() -> dict[str, Any]:
    """List Reminder titles via AppleScript."""
    code, out, err = _run_osascript(_reminders_list_script())
    if code != 0:
        return {
            "ok": False,
            "reminders": [],
            "items": [],
            "spoken": err.strip() or "Reminders list nahi nikal paaya.",
        }
    reminders = [line.strip() for line in out.splitlines() if line.strip()]
    if not reminders:
        spoken = "Koi reminder nahi hai."
    else:
        spoken = f"{len(reminders)} reminder{('' if len(reminders) == 1 else 's')}: " + ", ".join(reminders[:5])
    return {
        "ok": True,
        "reminders": reminders,
        "items": reminders,
        "spoken": spoken,
    }


def _calendar_event_script(title: str, start_iso: str, duration_min: int) -> str:
    start = _parse_iso(start_iso)
    if start is None:
        raise ValueError("invalid start_iso")
    end = start + timedelta(minutes=max(1, int(duration_min)))
    props = (
        f'summary:"{_escape_apple(title)}", '
        f'start date:date "{_apple_date(start)}", '
        f'end date:date "{_apple_date(end)}"'
    )
    return (
        'tell application "Calendar"\n'
        '  tell calendar "Calendar"\n'
        f"    make new event with properties {{{props}}}\n"
        "  end tell\n"
        "end tell\n"
    )


def _events_list_script(day: str) -> str:
    if day.lower() in {"tomorrow", "kal"}:
        target = date.today() + timedelta(days=1)
    elif day.lower() in {"today", "aje"}:
        target = date.today()
    else:
        try:
            target = date.fromisoformat(day)
        except ValueError:
            target = date.today() + timedelta(days=1)
    start = datetime.combine(target, dtime.min)
    end = datetime.combine(target, dtime.max)
    return (
        'tell application "Calendar"\n'
        '  set output to ""\n'
        f"  set dayStart to date \"{_apple_date(start)}\"\n"
        f"  set dayEnd to date \"{_apple_date(end)}\"\n"
        "  repeat with aCal in calendars\n"
        "    repeat with anEvent in events of aCal\n"
        "      try\n"
        "        set s to start date of anEvent\n"
        "        if s is not missing value then\n"
        "          if s ≥ dayStart and s < dayEnd then\n"
        "            set output to output & (summary of anEvent) & linefeed\n"
        "          end if\n"
        "        end if\n"
        "      end try\n"
        "    end repeat\n"
        "  end repeat\n"
        "  return output\n"
        "end tell\n"
    )


def schedule_meeting(
    title: str,
    start_iso: str,
    duration_min: int = 30,
) -> dict[str, Any]:
    """Create a Calendar event after the app's confirmation gate."""
    clean = (title or "").strip()
    start = _parse_iso(start_iso)
    if not clean or start is None:
        return {
            "ok": False,
            "title": clean,
            "start": start_iso,
            "spoken": "Meeting ka title/time galat hai.",
        }
    try:
        duration = max(1, int(duration_min))
    except (TypeError, ValueError):
        duration = 30
    end = start + timedelta(minutes=duration)
    try:
        script = _calendar_event_script(clean, start.isoformat(), duration)
    except ValueError:
        return {
            "ok": False,
            "title": clean,
            "start": start_iso,
            "spoken": "Meeting time samajh nahi aaya.",
        }
    code, _out, err = _run_osascript(script)
    if code != 0:
        return {
            "ok": False,
            "title": clean,
            "start": start.isoformat(),
            "end": end.isoformat(),
            "spoken": err.strip() or "Meeting calendar mein add nahi ho paya.",
        }
    return {
        "ok": True,
        "title": clean,
        "start": start.isoformat(),
        "end": end.isoformat(),
        "duration_min": duration,
        "spoken": f"Meeting add ho gaya: {clean} at {start:%I:%M %p}, {duration} minutes.",
    }


def list_events(day: str = "tomorrow") -> dict[str, Any]:
    """List Calendar events for today/tomorrow/a given ISO date."""
    code, out, err = _run_osascript(_events_list_script(day))
    if code != 0:
        return {
            "ok": False,
            "events": [],
            "spoken": err.strip() or "Calendar list nahi nikal paaya.",
        }
    events = [line.strip() for line in out.splitlines() if line.strip()]
    if not events:
        spoken = "Kal ke koi event nahi hai." if day.lower() in {"tomorrow", "kal"} else "Is din ke koi event nahi hai."
    else:
        noun = "event" if len(events) == 1 else "events"
        spoken = f"{len(events)} {noun}: " + ", ".join(events[:5])
    return {
        "ok": True,
        "events": events,
        "day": day,
        "spoken": spoken,
    }