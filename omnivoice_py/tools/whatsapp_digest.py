"""Read-only WhatsApp Desktop digest and fast topic search.

This module deliberately uses only local, user-visible surfaces: activating
WhatsApp Desktop, capturing its front window, running OCR (OCRia-nano / macOS
Vision), and optionally asking the local OpenAI-compatible LLM for a short
digest summary.  It never reads WhatsApp's database, uses unofficial APIs, or
sends messages.
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import time
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from omnivoice_py.vision import wepm_vision

logger = logging.getLogger(__name__)

_SCREENSHOT_DIR = Path.home() / "Pictures" / "OmniVoice"
_IMPORTANT_PATTERNS = (
    "urgent",
    "asap",
    "deadline",
    "call",
    "meeting",
    "payment",
    "?",
    "tomorrow",
    "today",
    "unread",
)
_UNREAD_PATTERN = re.compile(r"\bunread\b", re.IGNORECASE)
_QUESTION_PATTERN = re.compile(r"\?")
_TIMESTAMP_PREFIX = re.compile(
    r"^(?:(?:Yesterday|Today|Tomorrow|\d{1,2}/\d{1,2}/\d{2,4})\s*,?\s*)?"
    r"(?:\d{1,2}:\d{2}\s*(?:AM|PM)?\s*(?:[-–—|]\s*,?\s*)?)?",
    re.IGNORECASE,
)
_SENDER_PATTERN = re.compile(
    r"^(?P<sender>(?!(?:https?|ftp|file|mailto|tel):)[^:\n]{1,60}):"
    r"\s*(?P<body>.+)$"
)


def _completed(args: list[str], stdout: str = "", stderr: str = "") -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(
        args=args, returncode=0, stdout=stdout, stderr=stderr
    )


def _run(args: list[str], timeout: float = 20.0) -> subprocess.CompletedProcess:
    return subprocess.run(
        args,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _activate_whatsapp() -> tuple[bool, str]:
    script = 'tell application "WhatsApp" to activate'
    try:
        completed = _run(["osascript", "-e", script], timeout=10)
    except Exception as exc:
        return False, f"Could not activate WhatsApp: {exc}"
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip()
        return False, f"WhatsApp could not be activated: {detail or 'unknown error'}"
    # Give the front window a moment to appear before the screenshot.
    time.sleep(1.0)
    return True, ""


def _whatsapp_window_geometry() -> Optional[tuple[int, tuple[int, int, int, int]]]:
    """Return the front WhatsApp window id and {x, y, width, height}, if known."""
    script = """
tell application "System Events"
    tell process "WhatsApp"
        if (count of windows) = 0 then return ""
        set w to front window
        set wid to id of w
        set p to position of w
        set s to size of w
        return ((wid as text) & linefeed & (item 1 of p) & "," & (item 2 of p) & "," & (item 3 of s) & "," & (item 4 of s))
    end tell
end tell
"""
    try:
        completed = _run(["osascript", "-e", script], timeout=8)
    except Exception:
        return None
    if completed.returncode != 0:
        return None
    lines = [line.strip() for line in (completed.stdout or "").splitlines() if line.strip()]
    if len(lines) < 2:
        return None
    try:
        window_id = int(lines[0])
        x, y, width, height = (int(part.strip()) for part in lines[1].split(","))
    except (TypeError, ValueError):
        return None
    if width <= 0 or height <= 0:
        return None
    return window_id, (x, y, width, height)


def _capture_failure(args: list[str], completed: subprocess.CompletedProcess) -> str:
    stderr = (completed.stderr or "").strip()
    detail = f"{' '.join(args)} -> returncode={completed.returncode}"
    detail += f"; stderr={stderr!r}" if stderr else "; stderr=''"
    return detail


def _screen_recording_permission_needed(details: list[str]) -> bool:
    haystack = "\n".join(details).lower()
    return any(
        marker in haystack
        for marker in (
            "screen recording",
            "screen capture",
            "not authorized",
            "permission denied",
            "denied",
        )
    )


def _capture_whatsapp_window(
    target: Optional[str | Path] = None,
) -> Optional[Path]:
    """Capture WhatsApp with window id, region, then full-screen fallbacks.

    macOS may deny window/region capture before granting Screen Recording
    permission.  Try every supported capture mode, and log the exact failure
    of each attempt so the user can tell which one macOS rejected.
    """
    try:
        target_path = (
            Path(target)
            if target
            else _SCREENSHOT_DIR
            / f"whatsapp_shot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        )
        target_path.parent.mkdir(parents=True, exist_ok=True)
    except Exception:
        return None

    attempts: list[list[str]] = []
    geometry = _whatsapp_window_geometry()
    if geometry is not None:
        window_id, (x, y, width, height) = geometry
        attempts.append(
            ["/usr/sbin/screencapture", "-x", "-l", str(window_id), str(target_path)]
        )
        attempts.append(
            [
                "/usr/sbin/screencapture",
                "-x",
                "-R",
                f"{x},{y},{width},{height}",
                str(target_path),
            ]
        )
    attempts.append(["/usr/sbin/screencapture", "-x", str(target_path)])

    failures: list[str] = []
    for args in attempts:
        try:
            completed = _run(args, timeout=20)
        except Exception as exc:
            failures.append(f"{' '.join(args)} -> {exc}")
            continue
        if completed.returncode == 0 and target_path.exists() and target_path.stat().st_size > 0:
            return target_path
        failures.append(_capture_failure(args, completed))

    detail = "\n".join(failures)
    message = f"WhatsApp screenshot capture failed:\n{detail}"
    if _screen_recording_permission_needed(failures):
        message += (
            "\nScreen Recording permission is required: System Settings "
            "> Privacy & Security > Screen Recording, then enable OmniVoice "
            "and relaunch it."
        )
    logger.error("%s", message)
    return None


def _ocr_image_text(image_path: str) -> Optional[str]:
    return wepm_vision.ocr_image_text(image_path)


def ocr_image_text(image_path: str) -> Optional[str]:
    """Public OCR seam (OCRia-nano / macOS Vision fallback)."""
    return _ocr_image_text(image_path)


def _escape_apple(value: str) -> str:
    return str(value).replace("\\", "\\\\").replace('"', '\\"')


def _press_hotkey(key: str, modifiers: Optional[list[str]] = None) -> tuple[bool, str]:
    """Press a key (optionally with modifiers) via System Events."""
    mods = modifiers or []
    using = ""
    if mods:
        parts = []
        for modifier in mods:
            if modifier == "command":
                parts.append("command down")
            elif modifier == "shift":
                parts.append("shift down")
            elif modifier == "option":
                parts.append("option down")
            elif modifier == "control":
                parts.append("control down")
            else:
                parts.append(modifier)
        using = " using " + ", ".join(parts)
    script = f'tell application "System Events" to keystroke "{_escape_apple(key)}"{using}'
    try:
        completed = _run(["osascript", "-e", script], timeout=5.0)
    except Exception as exc:
        return False, str(exc)
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip()
        return False, detail or f"keystroke failed ({completed.returncode})"
    return True, ""


def _type_text(text: str) -> tuple[bool, str]:
    """Type text into the focused field via System Events."""
    clean = " ".join(str(text or "").split())
    if not clean:
        return False, "nothing to type"
    script = f'tell application "System Events" to keystroke "{_escape_apple(clean)}"'
    try:
        completed = _run(["osascript", "-e", script], timeout=5.0)
    except Exception as exc:
        return False, str(exc)
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip()
        return False, detail or f"typing failed ({completed.returncode})"
    return True, ""


def _whatsapp_search_ui(query: str) -> tuple[bool, str]:
    """Open WhatsApp's search field and type `query` (best effort)."""
    activated, activation_error = _activate_whatsapp()
    if not activated:
        return False, activation_error

    ok, message = _press_hotkey("f", ["command"])
    if not ok:
        return False, f"Could not open WhatsApp search: {message}"

    # Cmd+A selects any previous query so typing replaces it.
    _press_hotkey("a", ["command"])
    ok, message = _type_text(query)
    if not ok:
        return False, f"Could not type WhatsApp search: {message}"
    time.sleep(0.6)
    return True, ""


def _search_terms(query: str) -> list[str]:
    """Split a query into meaningful search terms.

    A single keyword (the normal path) is unchanged.  A full phrase such as
    ``"job opening"`` still matches either word instead of requiring the exact
    phrase in the OCR text.
    """
    stopwords = {
        "whatsapp",
        "check",
        "if",
        "any",
        "the",
        "for",
        "in",
        "on",
        "my",
        "is",
        "there",
        "please",
        "important",
        "messages",
        "message",
        "chats",
        "chat",
        "notifications",
        "alerts",
        "search",
        "find",
        "karo",
        "kar",
        "kare",
        "karein",
        "bhejo",
        "bhej",
        "bhejna",
        "dena",
        "denge",
        "dijiye",
        "do",
        "sakta",
        "sakti",
        "sakte",
        "hai",
        "hain",
        "hota",
        "hoti",
    }
    terms = [
        word
        for word in re.findall(r"[a-z0-9]+", str(query).lower())
        if len(word) > 2 and word not in stopwords
    ]
    return terms or [str(query).lower()]


def _parse_search_matches(text: str, query: str) -> list[dict[str, Any]]:
    """Extract lines mentioning `query` with their sender/body."""
    query_lower = str(query or "").strip().lower()
    terms = _search_terms(query)
    matches: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for raw in str(text or "").splitlines():
        line = raw.strip()
        if not line:
            continue
        # The digest's "No urgent items." line is not a search result.
        if re.search(r"\bno\s+urgent\s+items?\b", line, re.IGNORECASE):
            continue
        clean = _TIMESTAMP_PREFIX.sub("", line, count=1).lstrip(":")
        if not clean:
            continue
        if query_lower not in clean.lower() and not any(
            term in clean.lower() for term in terms
        ):
            continue
        sender = "Unknown"
        body = clean
        match = _SENDER_PATTERN.match(clean)
        if match:
            sender = match.group("sender").strip()[:60]
            body = match.group("body").strip()
        if not body:
            continue
        snippet = body if len(body) <= 240 else body[:237] + "..."
        key = (sender.lower(), body.lower())
        if key in seen:
            continue
        seen.add(key)
        matches.append(
            {
                "sender": sender or "Unknown",
                "group": sender or "Unknown",
                "group_name": sender or "Unknown",
                "text": body,
                "message": body,
                "snippet": snippet,
                "raw": line,
            }
        )
    return matches[:20]


def _format_search_matches(
    matches: list[dict[str, Any]], query: str
) -> tuple[str, str]:
    if not matches:
        summary = f"No WhatsApp messages mention {query}."
        spoken = f"I did not find any WhatsApp messages mentioning {query}."
        return summary, spoken

    summary = "\n".join(
        f"{match.get('sender', 'Unknown')}: {match.get('text', '')}"
        for match in matches[:8]
    )
    spoken = "; ".join(
        f"{match.get('sender', 'Unknown')} said {match.get('text', '')}"
        for match in matches[:5]
    )
    return summary, f"{spoken}."


def search_whatsapp_topic(query: str, **kwargs: Any) -> dict[str, Any]:
    """Fast read-only WhatsApp topic search using Cmd+F plus OCR.

    This is intentionally cheaper than the digest: activate WhatsApp, open the
    search field with Cmd+F, type the keyword, OCR the visible window, and
    return only lines mentioning the keyword.  The slow WePM VLM is used only
    when OCR returns nothing, and no LLM summarizer is invoked.
    """
    query = " ".join(str(query or "").split())
    if not query:
        query = " ".join(str(kwargs.pop("keyword", "") or "").split())
    if not query or query.strip().lower() == "whatsapp":
        # Never type the literal app name into WhatsApp's search bar.  A
        # generic "whatsapp" query is a digest/read request instead.
        fallback_kwargs = {}
        for key in ("screenshot_path", "image_path", "screenshot", "llm_url", "timeout"):
            if key in kwargs:
                fallback_kwargs[key] = kwargs.pop(key)
        return check_whatsapp_important(**fallback_kwargs)
    if not query:
        return {
            "ok": False,
            "executed": False,
            "pending": False,
            "blocked": False,
            "requires_confirmation": False,
            "reason": "query_required",
            "message": "A search keyword is required.",
            "summary": "A search keyword is required.",
            "spoken": "A search keyword is required.",
            "matches": [],
            "chats": [],
            "groups": [],
            "snippets": [],
            "query": "",
            "image_path": None,
            "llm": False,
            "source": "error",
            "action_domain": "whatsapp_search",
            "target": "",
        }

    screenshot_path = kwargs.pop("screenshot_path", None) or kwargs.pop("image_path", None)
    ocr_text_override = kwargs.pop("ocr_text", None)

    if ocr_text_override is not None:
        # Test/backoffice seam: let callers supply OCR text without driving UI.
        ui_ok, ui_error = True, ""
        image = (
            Path(screenshot_path)
            if screenshot_path and Path(screenshot_path).exists()
            else None
        )
    else:
        ui_ok, ui_error = _whatsapp_search_ui(query)

        image: Optional[Path] = None
        if screenshot_path:
            candidate = Path(screenshot_path)
            if candidate.exists():
                image = candidate
        if image is None:
            image = _capture_whatsapp_window(screenshot_path)
        if image is None:
            message = "I could not capture the WhatsApp window."
            return {
                "ok": False,
                "executed": False,
                "pending": False,
                "blocked": False,
                "requires_confirmation": False,
                "reason": "screenshot_failed",
                "message": message,
                "summary": message,
                "spoken": message,
                "matches": [],
                "chats": [],
                "groups": [],
                "snippets": [],
                "query": query,
                "image_path": None,
                "llm": False,
                "source": "error",
                "action_domain": "whatsapp_search",
                "target": query,
            }

    ocr_error = ""
    used_vlm = False
    if ocr_text_override is not None:
        ocr_text = str(ocr_text_override)
    else:
        try:
            ocr_text = ocr_image_text(str(image))
        except Exception as exc:
            ocr_text = None
            ocr_error = str(exc)
        else:
            ocr_text = str(ocr_text or "")
        if not ocr_text.strip():
            # OCR is the fast path; use the slow VLM only when it is empty.
            try:
                ocr_text = str(
                    wepm_vision.analyze_image(
                        str(image),
                        (
                            "Extract every WhatsApp chat message that contains the "
                            f"search term '{query}'. Return lines as 'Sender: message'."
                        ),
                    )
                    or ""
                )
                used_vlm = True
            except Exception as exc:
                ocr_error = str(exc)
                ocr_text = ""

    if not ocr_text.strip():
        message = "I could not read any text from the WhatsApp search results."
        return {
            "ok": False,
            "executed": False,
            "pending": False,
            "blocked": False,
            "requires_confirmation": False,
            "reason": "no_ocr",
            "message": message,
            "summary": message,
            "spoken": message,
            "matches": [],
            "chats": [],
            "groups": [],
            "snippets": [],
            "query": query,
            "image_path": str(image),
            "llm": False,
            "source": "error",
            "action_domain": "whatsapp_search",
            "target": query,
            "ocr_error": ocr_error,
            "ui_ok": ui_ok,
            "ui_error": ui_error,
        }

    matches = _parse_search_matches(ocr_text, query)
    summary, spoken = _format_search_matches(matches, query)
    groups = list(dict.fromkeys(match.get("sender", "Unknown") for match in matches))
    snippets = [match.get("snippet", "") for match in matches]
    return {
        "ok": True,
        "executed": True,
        "pending": False,
        "blocked": False,
        "requires_confirmation": False,
        "query": query,
        "keyword": query,
        "summary": summary,
        "spoken": spoken,
        "message": summary,
        "matches": matches,
        "chats": matches,
        "results": matches,
        "groups": groups,
        "snippets": snippets,
        "important": matches,
        "image_path": str(image),
        "ocr_text": ocr_text,
        "ocr_error": ocr_error,
        "llm": False,
        "ocr": True,
        "vlm": used_vlm,
        "ui_ok": ui_ok,
        "ui_error": ui_error,
        "source": "ocr_search",
        "action_domain": "whatsapp_search",
        "target": query,
    }


def _parse_ocr(text: str) -> list[dict[str, Any]]:
    """Turn OCR lines into lightweight chat records.

    OCR does not preserve WhatsApp's sidebar structure, so each non-empty line
    becomes one visible message.  A leading ``Sender:`` is used when present;
    otherwise the line is attributed to Unknown.  This is intentionally a
    best-effort parse: the LLM/heuristic uses the actual text, not invented
    metadata.
    """
    chats: list[dict[str, Any]] = []
    for raw in str(text or "").splitlines():
        line = raw.strip()
        if not line:
            continue
        # OCR often prefixes each row with a time ("10:30 PM Mom: ...").
        # Strip that only for parsing; keep the original for the raw field.
        clean = _TIMESTAMP_PREFIX.sub("", line, count=1).lstrip(":")
        if (
            not clean
            or clean.upper() in {"AM", "PM"}
            or re.fullmatch(r"\d{1,2}:\d{2}\s*(?:AM|PM)?", clean, re.IGNORECASE)
            or clean.lower()
            in {
                "unread",
                "messages",
                "whatsapp",
                "chats",
                "chat",
                "archived",
                "labels",
                "favorites",
            }
        ):
            continue
        sender = "Unknown"
        body = clean
        match = _SENDER_PATTERN.match(clean)
        if match:
            sender = match.group("sender").strip()[:60]
            body = match.group("body").strip()
        if not body:
            continue
        chats.append(
            {
                "sender": sender or "Unknown",
                "text": body,
                "unread": bool(_UNREAD_PATTERN.search(line)),
                "raw": line,
            }
        )
    return chats[:200]


def _is_important(text: str) -> bool:
    lowered = str(text or "").lower()
    return any(pattern in lowered for pattern in _IMPORTANT_PATTERNS)


def _chat_is_important(chat: dict[str, Any]) -> bool:
    return bool(chat.get("unread")) or _is_important(chat.get("text", ""))


def _importance_score(text: str) -> int:
    lowered = str(text or "").lower()
    weights = {
        "urgent": 100,
        "asap": 100,
        "payment": 80,
        "deadline": 80,
        "call": 60,
        "meeting": 40,
        "?": 30,
        "tomorrow": 20,
        "today": 15,
        "unread": 10,
    }
    return sum(weight for pattern, weight in weights.items() if pattern in lowered)


def _ensure_two_sentence_spoken(text: str) -> str:
    cleaned = str(text or "").strip()
    if not cleaned:
        return "I found no important WhatsApp messages. The visible chat list looks quiet."
    parts = [part.strip() for part in re.split(r"(?<=[.!?])\s+", cleaned) if part.strip()]
    if not parts:
        return f"{cleaned} That is the important part."
    if len(parts) == 1:
        return f"{parts[0]} That is the important part."
    return " ".join(parts[:2])


def _heuristic_summary(
    chats: list[dict[str, Any]],
) -> tuple[str, str, list[dict[str, Any]]]:
    important = [chat for chat in chats if _chat_is_important(chat)]
    if not important:
        summary = "No important WhatsApp messages found."
        spoken = (
            "I found no important WhatsApp messages. "
            "The visible chat list looks quiet."
        )
        return summary, spoken, important

    scored = [
        (
            _importance_score(chat.get("text", ""))
            + (20 if chat.get("unread") else 0),
            index,
            chat,
        )
        for index, chat in enumerate(chats)
        if _chat_is_important(chat)
    ]
    prioritized = [
        chat
        for _score, _index, chat in sorted(scored, key=lambda item: (-item[0], item[1]))[:3]
    ]
    summary = "\n".join(
        f"{index}. {chat.get('sender', 'Unknown')}: {chat.get('text', '')}"
        for index, chat in enumerate(prioritized, start=1)
    )
    top = prioritized[:2]
    spoken = (
        f"I found {len(important)} important chat"
        f"{'s' if len(important) != 1 else ''} to review. "
    )
    spoken += "; ".join(
        f"{chat.get('sender', 'Unknown')} said {chat.get('text', '')}"
        for chat in top
    ) + "."
    return summary, spoken, important


def _chat_completion(
    prompt: str, llm_url: str, timeout: float = 8.0
) -> tuple[bool, str]:
    """Call the local OpenAI-compatible endpoint; never raises."""
    payload = {
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.1,
        "max_tokens": 400,
    }
    request = urllib.request.Request(
        llm_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
        message = ((body.get("choices") or [{}])[0].get("message") or {})
        content = message.get("content") or ""
        if isinstance(content, list):
            content = " ".join(
                str(item.get("text", ""))
                for item in content
                if isinstance(item, dict)
            )
        text = str(content).strip()
        return bool(text), text or "empty summary"
    except Exception as exc:
        return False, str(exc)


def _default_llm_url() -> Optional[str]:
    return (
        os.environ.get("OMNIVOICE_LLM_URL")
        or os.environ.get("OMNIVOICE_WEPM_URL")
        or wepm_vision.DEFAULT_WEPM_URL
    ).strip() or None


def _llm_brief_from_text(text: str) -> tuple[str, str]:
    """Accept plain text or a small JSON summary from the local model."""
    stripped = str(text or "").strip()
    if stripped.startswith("{"):
        try:
            data = json.loads(stripped)
        except (TypeError, ValueError):
            data = None
        if isinstance(data, dict):
            summary = str(
                data.get("summary")
                or data.get("text")
                or data.get("brief")
                or ""
            ).strip()
            spoken = str(
                data.get("spoken")
                or data.get("brief_spoken")
                or data.get("speech")
                or ""
            ).strip()
            if summary:
                return summary, _ensure_two_sentence_spoken(spoken or summary)
        # Some models return only the spoken field; reuse it as the summary.
        if isinstance(data, dict):
            spoken = str(
                data.get("spoken")
                or data.get("brief_spoken")
                or data.get("speech")
                or ""
            ).strip()
            if spoken:
                return spoken, _ensure_two_sentence_spoken(spoken)
    return stripped, _ensure_two_sentence_spoken(stripped)


def _llm_summary(
    chats: list[dict[str, Any]],
    llm_url: Optional[str],
    timeout: float = 8.0,
) -> tuple[str, str, bool]:
    listing = "\n".join(
        f"- {chat.get('sender', 'Unknown')}: {chat.get('text', '')}"
        for chat in chats[:200]
    )
    prompt = (
        "You are summarising the visible text from WhatsApp Desktop. "
        "Return a short prioritized list of important/unread chats, then a "
        "two-sentence spoken brief. Use only the text below; do not invent "
        "messages. Focus on deadlines, money/payments, meetings, calls, and "
        "questions.\n\n"
        f"{listing}"
    )
    if not llm_url:
        summary, spoken, _ = _heuristic_summary(chats)
        return summary, spoken, False
    try:
        ok, text = _chat_completion(prompt, llm_url)
    except TypeError:
        try:
            ok, text = _chat_completion(prompt, llm_url, timeout)
        except TypeError:
            ok, text = _chat_completion(prompt, llm_url, timeout=timeout)
    if ok and text and text != "empty summary":
        summary, spoken = _llm_brief_from_text(text)
        return summary, spoken, True
    summary, spoken, _ = _heuristic_summary(chats)
    return summary, spoken, False


def check_whatsapp_important(
    llm_url: Optional[str] = None,
    llm_timeout: float = 8.0,
    screenshot_path: Optional[str | Path] = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Read the visible WhatsApp Desktop window and return a prioritized brief.

    Returns a dict with ``ok``, ``summary``, ``spoken``, ``chats``,
    ``important``, ``image_path``, ``llm`` and ``source``.  On failure it is
    still JSON-friendly and includes a spoken error.
    """
    llm_timeout = float(kwargs.pop("timeout", llm_timeout))
    screenshot_path = kwargs.pop("screenshot", screenshot_path)
    screenshot_path = kwargs.pop("image_path", screenshot_path)
    activated, activation_error = _activate_whatsapp()
    if not activated:
        return {
            "ok": False,
            "executed": False,
            "reason": "whatsapp_not_activated",
            "message": activation_error,
            "spoken": activation_error,
            "summary": activation_error,
            "chats": [],
            "important": [],
            "image_path": None,
            "llm": False,
            "source": "error",
        }

    image = (
        Path(screenshot_path)
        if screenshot_path and Path(screenshot_path).exists()
        else _capture_whatsapp_window(screenshot_path)
    )
    if image is None:
        message = "I could not capture the WhatsApp window."
        return {
            "ok": False,
            "executed": False,
            "reason": "screenshot_failed",
            "message": message,
            "spoken": message,
            "summary": message,
            "chats": [],
            "important": [],
            "image_path": None,
            "llm": False,
            "source": "error",
        }

    try:
        ocr_text = ocr_image_text(str(image))
    except Exception as exc:
        ocr_text = None
        ocr_error = str(exc)
    else:
        ocr_error = ""
    if not ocr_text or not str(ocr_text).strip():
        message = "I could not read any text from the WhatsApp window."
        return {
            "ok": False,
            "executed": False,
            "reason": "no_ocr",
            "message": message,
            "spoken": message,
            "summary": message,
            "chats": [],
            "important": [],
            "image_path": str(image),
            "llm": False,
            "source": "error",
            "ocr_error": ocr_error,
        }

    chats = _parse_ocr(ocr_text) or []
    if llm_url is None:
        url = _default_llm_url()
    else:
        url = str(llm_url).strip() or None
    summary, spoken, used_llm = _llm_summary(chats, url, timeout=llm_timeout)
    important = [chat for chat in chats if _chat_is_important(chat)]
    return {
        "ok": True,
        "executed": True,
        "pending": False,
        "blocked": False,
        "requires_confirmation": False,
        "summary": summary,
        "spoken": spoken,
        "message": summary,
        "chats": chats,
        "important": important,
        "image_path": str(image),
        "ocr_text": str(ocr_text),
        "llm": used_llm,
        "source": "llm" if used_llm else "heuristic",
        "action_domain": "whatsapp_digest",
        "target": "check_whatsapp_important",
    }