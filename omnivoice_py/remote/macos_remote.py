"""macOS backend: System Events UI scripting through `osascript`.

WhatsApp focus/select/header reads use the compiled `bin/ax_whatsapp` helper
when it is present (ApplicationServices AX traversal); AppleScript is the
fallback only when that binary is missing. Everything else goes through
`osascript -e`, so there is no Python binding to install. The first run will
prompt for Automation permission for the terminal you launch from; without it
the adapter returns snapshots with an `error` string instead of raising.

Limitations worth knowing before relying on it: System Events exposes the
front window's buttons and static texts, not the full accessibility tree, so
apps that render custom-drawn controls may expose nothing. Button identity is
the control's name, which means duplicate labels are indistinguishable.
"""

from __future__ import annotations

import os
import re
import subprocess
import time
import urllib.parse
from pathlib import Path
from typing import Optional

from . import browser_dom
from .base import DeviceRemote, UiButton, UiSnapshot

_MAX_BUTTONS = 25
_MAX_TEXTS = 30
WHATSAPP_LAUNCH_PAUSE_SECONDS = 1.5
WHATSAPP_CHAT_PAUSE_SECONDS = 0.8
WHATSAPP_OPEN_CHAT_PAUSE_SECONDS = 0.4
OPEN_APP_PAUSE = 1.0
OPEN_URL_PAUSE = 0.8
ACTION_SETTLE_PAUSE = 0.3

def _app_installed(app_name: str) -> bool:
    '''True if `app_name` exists as a macOS app bundle (Applications or System).'''

    for candidate in f'/Applications/{app_name}.app', f'/System/Applications/{app_name}.app':
        if not os.path.exists(candidate):
            continue
        return True
    return False

def _whatsapp_native_available() -> bool:
    '''True when a native WhatsApp app is installed.

    Checks ``/Applications/WhatsApp.app`` and ``~/Applications/WhatsApp.app``
    (plus the system Applications folder via :func:`_app_installed`) and falls
    back to LaunchServices (``open -Ra "WhatsApp"``) for apps registered
    outside those paths. Callers should prefer the native app and only use the
    web fallback when this returns False.
    '''

    for candidate in '/Applications/WhatsApp.app', os.path.join(os.path.expanduser('~'), 'Applications', 'WhatsApp.app'):
        if not os.path.exists(candidate):
            continue
        return True
    if _app_installed('WhatsApp'):
        return True
    try:
        proc = subprocess.run(['open', '-Ra', 'WhatsApp'], capture_output=True, text=True, timeout=10)
        return proc.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False

_WHATSAPP_UI_SCRIPT = '\ntell application "WhatsApp" to activate\ndelay 2\ntell application "System Events" to tell process "WhatsApp" to set frontmost to true\ndelay 1\ntell application "System Events"\n    tell process "WhatsApp"\n        if (count of windows) is 0 then\n            return "NO_WINDOW"\n        end if\n        set waWindow to front window\n        set all to entire contents of waWindow\n        set n to count of all\n        set output to ""\n        set rowCount to 0\n        repeat with i from 1 to n\n            if rowCount >= 200 then exit repeat\n            set elm to item i of all\n            set roleName to ""\n            set descr to ""\n            set elmName to ""\n            try\n                set roleName to role of elm\n            end try\n            try\n                set descr to description of elm\n            end try\n            try\n                set elmName to name of elm\n            end try\n            if (roleName is "row" or roleName is "list row" or roleName is "cell" or roleName is "button" or roleName is "AXRow" or roleName is "AXListRow" or roleName is "AXCell" or roleName is "AXButton") then\n                set cleanDesc to my cleanText(descr)\n                set cleanName to my cleanText(elmName)\n                if cleanDesc is not "" or cleanName is not "" then\n                    set output to output & "ROW" & linefeed & cleanName & linefeed & cleanDesc & linefeed\n                    set rowCount to rowCount + 1\n                end if\n            end if\n        end repeat\n        if rowCount is 0 then return "NO_ROWS"\n        return output\n    end tell\nend tell\n\non cleanText(t)\n    set t to t as text\n    set AppleScript\'s text item delimiters to {linefeed, tab, return}\n    set parts to text items of t\n    set AppleScript\'s text item delimiters to " "\n    return parts as text\nend cleanText\n'
_WHATSAPP_UI_BLOCKED_MESSAGE = "macOS WhatsApp Desktop doesn't expose chat list text to System Events Accessibility (the labels are hidden), so I can't read chat content directly. I won't switch to WhatsApp Web while WhatsApp Desktop is installed. You can open web.whatsapp.com manually if you want me to read it there."
_UI_TIME_RE = re.compile('(?:\\d{1,2}:\\d{2}(?:\\s?[APap][Mm]?)?|\\b(?:Today|Yesterday|Mon|Tue|Wed|Thu|Fri|Sat|Sun)\\b|\\b\\d{1,2}/\\d{1,2}/\\d{2,4}\\b)\\s*$')
_UI_UNREAD_RE = re.compile('(?:^|\\s)(\\d{1,3})(?:\\s*(?:unread|new))?\\s*$', re.IGNORECASE)
_UI_FORMAT_CHARS = '\u200b\u200c\u200d\u200e\u200f\u061c\u2066\u2067\u2068\u2069'

def _ax_whatsapp_path() -> Optional[str]:
    """Return the compiled ax_whatsapp helper when it is present and executable."""
    here = Path(__file__).resolve()
    candidates = [
        here.parents[2] / "bin" / "ax_whatsapp",
        here.parents[2] / "macos-app" / "bin" / "ax_whatsapp",
        here.parents[1] / "bin" / "ax_whatsapp",
        here.parent / "bin" / "ax_whatsapp",
        Path.cwd() / "bin" / "ax_whatsapp",
    ]
    for candidate in candidates:
        try:
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return str(candidate)
        except OSError:
            continue
    return None


def _run_ax_whatsapp(*args: str, timeout: float = 5.0) -> tuple[bool, str]:
    """Run the compiled AX helper and return (ok, combined output)."""
    helper = _ax_whatsapp_path()
    if not helper:
        return False, "ax_whatsapp helper not found"
    try:
        proc = subprocess.run(
            [helper, *args],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, str(exc)
    output = (proc.stdout or "").strip()
    error = (proc.stderr or "").strip()
    if error:
        output = f"{output}\n{error}" if output else error
    return proc.returncode == 0, output.strip()


def _ax_whatsapp_error(output: str) -> str:
    for line in (output or "").splitlines():
        if line.startswith("ERROR "):
            return line[6:].strip()
    return (output or "").strip() or "ax_whatsapp failed"

def _clean_ui_text(value: object) -> str:
    text = '' if value is None else str(value)
    return ''.join(ch for ch in text if ch not in _UI_FORMAT_CHARS).strip()

_WHATSAPP_UI_BUTTON_LABELS = {'you', 'edit', 'more', 'calls', 'chats', 'group', 'media', 'search', 'archive', 'starred', 'updates', 'collection', 'communities', 'go down', 'meta ai', 'nav bar', 'new chat', 'close button', 'close search', 'list of chats', 'missing value', 'minimize button', 'full screen button'}

def _normalize_axbutton_row(name: str, description: str) -> tuple[str, str, str, int]:
    '''Turn an AXButton row label into (sender, preview, time, unread).'''

    text = _clean_ui_text(description)
    if not text:
        return _clean_ui_text(name), '', '', 0
    unread = 0
    unread_match = re.search('(\\d{1,3})\\s+unread messages?\\b', text, re.IGNORECASE)
    if unread_match:
        unread = int(unread_match.group(1))
        text = text[:unread_match.start()] + text[unread_match.end():]
        text = re.sub('\\s+,', ',', text)
        text = re.sub('\\s+', ' ', text).strip(' ,')
    when = ''
    time_match = _UI_TIME_RE.search(text)
    if time_match:
        when = time_match.group(0).strip()
        text = text[:time_match.start()].strip(' ,')
    lower = text.lower()
    if ' community' in lower:
        idx = lower.find(' community')
        sender = text[:idx].strip(' |')
        preview = text[idx + len(' community'):].strip(' .')
    elif re.fullmatch('\\+?[\\d\\s\\-(),]{7,}', text):
        digits = re.sub('\\D', '', text)
        sender = '+' + digits if text.lstrip().startswith('+') else digits
        preview = ''
    elif ', ' in text and re.search('\\b\\d+\\s+unread\\b', text, re.IGNORECASE):
        sender, preview = text.split(',', 1)
        sender = sender.strip(' |')
        preview = preview.strip()
    else:
        sender = text
        preview = ''
    sender = _clean_ui_text(sender)
    preview = _clean_ui_text(preview).lstrip(' ,.')
    if not sender:
        sender = 'Unknown'
    return sender, preview, when, unread

def _parse_whatsapp_ui_rows(raw: str) -> list[dict[str, object]]:
    '''Parse the ``ROW`` line protocol from _WHATSAPP_UI_SCRIPT.'''

    chats = []
    raw = (raw or '').strip()
    if raw in ('NO_WINDOW', 'NO_ROWS'):
        return chats
    if not raw:
        return chats
    for block in raw.split('ROW')[1:]:
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        if not lines:
            continue
        if len(lines) == 1:
            text = lines[0]
            if ':' in text:
                name, description = text.split(':', 1)
            else:
                name, description = '', text
        else:
            name, description = lines[0], lines[1]
        name = _clean_ui_text(name)
        description = _clean_ui_text(description)
        if name.lower() in ('missing value', '') and description:
            sender, preview, when, unread = _normalize_axbutton_row(name, description)
            if sender.lower() not in _WHATSAPP_UI_BUTTON_LABELS:
                if preview.lower() in _WHATSAPP_UI_BUTTON_LABELS:
                    continue
                chats.append({'sender': sender, 'preview': preview, 'time': when, 'unread_count': unread})
            continue
        when = ''
        match = _UI_TIME_RE.search(description)
        if match:
            when = match.group(0).strip()
            description = description[:match.start()].strip()
        unread = 0
        if not when:
            match = _UI_UNREAD_RE.search(description)
            if match:
                unread = int(match.group(1))
                description = description[:match.start()].strip()
        if name.lower() in _WHATSAPP_UI_BUTTON_LABELS:
            continue
        if not name and not description:
            continue
        chats.append({'sender': name or 'Unknown', 'preview': description, 'time': when, 'unread_count': unread})
        continue
    return chats

_SNAPSHOT_SCRIPT_TEMPLATE = '\nset output to ""\ntell application "System Events"\n    try\n        set appName to name of first process whose frontmost is true\n    on error\n        set appName to ""\n    end try\n    try\n        set winTitle to name of front window\n    on error\n        set winTitle to ""\n    end try\n    set output to "APP" & tab & appName & linefeed & "WIN" & tab & winTitle & linefeed\n    try\n        set buttonNames to name of every button of front window\n        if (count of buttonNames) > {max_buttons} then\n            set buttonNames to items 1 thru {max_buttons} of buttonNames\n        end if\n        repeat with b in buttonNames\n            set output to output & "B" & tab & (b as text) & linefeed\n        end repeat\n    end try\n    try\n        set textValues to value of every static text of front window\n        if (count of textValues) > {max_texts} then\n            set textValues to items 1 thru {max_texts} of textValues\n        end if\n        repeat with t in textValues\n            set output to output & "T" & tab & (t as text) & linefeed\n        end repeat\n    end try\nend tell\nreturn output\n'
_SNAPSHOT_ENRICH_SCRIPT = '\nset output to ""\ntell application "System Events"\n    try\n        set toolbarNames to name of every toolbar item of front window\n        repeat with w in toolbarNames\n            set output to output & "W" & tab & (w as text) & linefeed\n        end repeat\n    end try\n    try\n        set fieldValues to value of every text field of front window\n        repeat with f in fieldValues\n            set output to output & "F" & tab & (f as text) & linefeed\n        end repeat\n    end try\n    try\n        set menuNames to name of every menu bar item of menu bar 1\n        repeat with m in menuNames\n            set output to output & "M" & tab & (m as text) & linefeed\n        end repeat\n    end try\nend tell\nreturn output\n'
_MODIFIER_APPLESCRIPT = {'command': 'command down', 'cmd': 'command down', 'control': 'control down', 'ctrl': 'control down', 'option': 'option down', 'alt': 'option down', 'shift': 'shift down'}
_SPECIAL_KEY_CODES = {'return': 36, 'enter': 36, 'tab': 48, 'escape': 53, 'esc': 53, 'backspace': 51, 'delete': 51, 'space': 49, 'up': 126, 'down': 125, 'left': 123, 'right': 124, 'page_up': 116, 'page_down': 121, 'pagedown': 121, 'home': 115, 'end': 119}

def _snapshot_script(max_items: int=40) -> str:
    return _SNAPSHOT_SCRIPT_TEMPLATE.format(max_buttons=max_items, max_texts=max_items)

def _enrich_snapshot_script() -> str:
    return _SNAPSHOT_ENRICH_SCRIPT

def _escape_apple(value: str) -> str:
    '''Escape a string for interpolation inside an AppleScript string literal.'''

    return value.replace('\\', '\\\\').replace('"', '\\"')

def _run_osascript(script: str, timeout: float=20.0) -> tuple[int, str, str]:
    '''Run AppleScript. Never raises: returns (returncode, stdout, stderr).'''

    try:
        proc = subprocess.run(['osascript', '-e', script], capture_output=True, text=True, timeout=timeout)
        return proc.returncode, proc.stdout, proc.stderr
    except FileNotFoundError:
        return (127, '', 'osascript not found (this adapter targets macOS)')
    except subprocess.TimeoutExpired:
        return (124, '', 'osascript timed out')
    except OSError as exc:
        return 1, '', str(exc)

def _activate_app(app_name: str) -> bool:
    '''Bring `app_name` to the front so the next action lands in its window.'''

    script = f'tell application "{_escape_apple(app_name)}" to activate'
    code, _out, _err = _run_osascript(script, timeout=10.0)
    return code == 0

def _focus_frontmost() -> bool:
    '''Re-assert the frontmost app is frontmost before a hotkey/type.'''

    script = 'tell application "System Events"\n    set frontmost of first process whose frontmost is true to true\nend tell'
    code, _out, _err = _run_osascript(script, timeout=10.0)
    return code == 0

_SIDEBAR_SEARCH_AX_SCRIPT = '\ntell application "WhatsApp" to activate\nset waited to 0\nrepeat while waited < 20\n    tell application "System Events"\n        tell process "WhatsApp"\n            if (count of windows) > 0 then exit repeat\n        end tell\n    end tell\n    delay 0.5\n    set waited to waited + 1\nend repeat\ntell application "System Events"\n    tell process "WhatsApp"\n        if (count of windows) is 0 then return "NO_WINDOW"\n    end tell\nend tell\n\nset passes to 0\nrepeat while passes < 2\n    set passes to passes + 1\n    tell application "System Events"\n        tell process "WhatsApp"\n            set nw to count of windows\n            set bestAll to missing value\n            set bestWin to missing value\n            set bestN to 0\n            repeat with wi from 1 to nw\n                set ww to item wi of windows\n                set n0 to 0\n                try\n                    set all0 to entire contents of ww\n                    set n0 to count of all0\n                end try\n                if n0 > bestN then\n                    set bestN to n0\n                    set bestAll to all0\n                    set bestWin to ww\n                end if\n            end repeat\n            if bestWin is not missing value and bestN > 20 then\n                set w to bestWin\n                set wx to 0\n                set wy to 0\n                set ww2 to 0\n                set wh to 0\n                set haveFrame to false\n                try\n                    set f to get value of attribute "AXFrame" of w\n                    if (count of f) is 4 then\n                        set wx to item 1 of f\n                        set wy to item 2 of f\n                        set ww2 to item 3 of f\n                        set wh to item 4 of f\n                        set haveFrame to true\n                    end if\n                end try\n                if haveFrame is false then\n                    try\n                        set p to (position of w)\n                        set s to (size of w)\n                        if (count of p) is 2 and (count of s) is 2 then\n                            set wx to item 1 of p\n                            set wy to item 2 of p\n                            set ww2 to item 1 of s\n                            set wh to item 2 of s\n                            set haveFrame to true\n                        end if\n                    end try\n                end if\n                if haveFrame then\n                    set all to bestAll\n                    set n to count of all\n                    if n > 300 then set n to 300\n                    set leftLimit to wx + 0.45 * ww2\n                    set topLimit to wy + 0.5 * wh\n                    set sawSearchField to false\n                    set sawSearchFieldFrame to false\n                    -- Pass 1: an AXSearchField with a readable frame inside\n                    -- the sidebar region. Prefer it over any text match.\n                    repeat with i from 1 to n\n                        set e to item i of all\n                        set axSub to ""\n                        try\n                            set axSub to (get value of attribute "AXSubrole" of e) as text\n                        end try\n                        if axSub is "AXSearchField" then\n                            set sawSearchField to true\n                            set p to missing value\n                            set s to missing value\n                            try\n                                set p to (get value of attribute "AXPosition" of e)\n                            end try\n                            try\n                                set s to (get value of attribute "AXSize" of e)\n                            end try\n                            set cx to 0.0\n                            set cy to 0.0\n                            set okFrame to false\n                            try\n                                if (count of p) is 2 and (count of s) is 2 then\n                                    set p1 to item 1 of p\n                                    set p2 to item 2 of p\n                                    set s1 to item 1 of s\n                                    set s2 to item 2 of s\n                                    if (class of p1 is integer or class of p1 is real) and (class of p2 is integer or class of p2 is real) and (class of s1 is integer or class of s1 is real) and (class of s2 is integer or class of s2 is real) then\n                                        set cx to p1 + s1 / 2\n                                        set cy to p2 + s2 / 2\n                                        set sawSearchFieldFrame to true\n                                        if cx >= wx and cx < leftLimit and cy >= wy and cy < topLimit then\n                                            set okFrame to true\n                                        end if\n                                    end if\n                                end if\n                            end try\n                            if okFrame then\n                                click at {cx, cy}\n                                return "FOUND " & (i as text) & " " & (cx as text) & " " & (cy as text)\n                            end if\n                        end if\n                    end repeat\n                    if sawSearchField and sawSearchFieldFrame then\n                        return "OUTSIDE_REGION"\n                    end if\n                    if sawSearchField then\n                        return "NO_FRAME"\n                    end if\n                    -- Pass 2: no AXSearchField at all, so accept an element\n                    -- whose description, title, or placeholder mentions Search.\n                    repeat with i from 1 to n\n                        set e to item i of all\n                        set axSub to ""\n                        try\n                            set axSub to (get value of attribute "AXSubrole" of e) as text\n                        end try\n                        if axSub is not "AXSearchField" then\n                            set axText to ""\n                            try\n                                set axText to (description of e) as text\n                            end try\n                            if axText does not contain "Search" then\n                                try\n                                    set axText to (title of e) as text\n                                end try\n                            end if\n                            if axText does not contain "Search" then\n                                try\n                                    set axText to (get value of attribute "AXPlaceholderValue" of e) as text\n                                end try\n                            end if\n                            if axText contains "Search" then\n                                set p to missing value\n                                set s to missing value\n                                try\n                                    set p to (get value of attribute "AXPosition" of e)\n                                end try\n                                try\n                                    set s to (get value of attribute "AXSize" of e)\n                                end try\n                                set cx to 0.0\n                                set cy to 0.0\n                                set okFrame to false\n                                try\n                                    if (count of p) is 2 and (count of s) is 2 then\n                                        set p1 to item 1 of p\n                                        set p2 to item 2 of p\n                                        set s1 to item 1 of s\n                                        set s2 to item 2 of s\n                                        if (class of p1 is integer or class of p1 is real) and (class of p2 is integer or class of p2 is real) and (class of s1 is integer or class of s1 is real) and (class of s2 is integer or class of s2 is real) then\n                                            set cx to p1 + s1 / 2\n                                            set cy to p2 + s2 / 2\n                                            if cx >= wx and cx < leftLimit and cy >= wy and cy < topLimit then\n                                                set okFrame to true\n                                            end if\n                                        end if\n                                    end if\n                                end try\n                                if okFrame then\n                                    click at {cx, cy}\n                                    return "FOUND " & (i as text) & " " & (cx as text) & " " & (cy as text)\n                                end if\n                            end if\n                        end if\n                    end repeat\n                end if\n            end if\n        end tell\n    end tell\n    if passes < 2 then delay 1.0\nend repeat\nreturn "NOT_FOUND"\n'

_WHATSAPP_SELECT_RESULT_AX_SCRIPT = r"""
tell application "WhatsApp" to activate
set waited to 0
repeat while waited < 20
    tell application "System Events"
        tell process "WhatsApp"
            if (count of windows) > 0 then exit repeat
        end tell
    end tell
    delay 0.5
    set waited to waited + 1
end repeat
tell application "System Events"
    tell process "WhatsApp"
        if (count of windows) is 0 then return "NO_WINDOW"
        set bestWin to missing value
        set bestN to 0
        repeat with w in windows
            try
                set els to entire contents of w
                set n0 to count of els
            end try
            if n0 > bestN then
                set bestN to n0
                set bestWin to w
            end if
        end repeat
        if bestWin is missing value then return "NO_WINDOW"
        set f to get value of attribute "AXFrame" of bestWin
        set wx to item 1 of f
        set wy to item 2 of f
        set ww to item 3 of f
        set wh to item 4 of f
        set all to entire contents of bestWin
        set n to count of all
        if n > 2000 then set n to 2000
        set leftLimit to wx + 0.45 * ww
        set topLimit to wy + 0.5 * wh
        set searchBottom to wy + wh
        set sawSearch to false
        repeat with i from 1 to n
            set e to item i of all
            set sub to ""
            try
                set sub to (get value of attribute "AXSubrole" of e) as text
            end try
            if sub is "AXSearchField" then
                set p to missing value
                set s to missing value
                try
                    set p to (get value of attribute "AXPosition" of e)
                end try
                try
                    set s to (get value of attribute "AXSize" of e)
                end try
                set okFrame to false
                try
                    if (count of p) is 2 and (count of s) is 2 then
                        set p1 to item 1 of p
                        set p2 to item 2 of p
                        set s1 to item 1 of s
                        set s2 to item 2 of s
                        if (class of p1 is integer or class of p1 is real) and (class of p2 is integer or class of p2 is real) and (class of s1 is integer or class of s1 is real) and (class of s2 is integer or class of s2 is real) then
                            set cx to p1 + s1 / 2
                            set cy to p2 + s2 / 2
                            if cx >= wx and cx < leftLimit and cy >= wy and cy < topLimit then
                                set searchBottom to p2 + s2
                                set sawSearch to true
                            end if
                        end if
                    end if
                end try
                if sawSearch then exit repeat
            end if
        end repeat
        if not sawSearch then
            repeat with i from 1 to n
                set e to item i of all
                set sub to ""
                try
                    set sub to (get value of attribute "AXSubrole" of e) as text
                end try
                if sub is not "AXSearchField" then
                    set txt to ""
                    try
                        set txt to (description of e) as text
                    end try
                    if txt does not contain "Search" then
                        try
                            set txt to (title of e) as text
                        end try
                    end if
                    if txt does not contain "Search" then
                        try
                            set txt to (get value of attribute "AXPlaceholderValue" of e) as text
                        end try
                    end if
                    if txt contains "Search" then
                        set p to missing value
                        set s to missing value
                        try
                            set p to (get value of attribute "AXPosition" of e)
                        end try
                        try
                            set s to (get value of attribute "AXSize" of e)
                        end try
                        set okFrame to false
                        try
                            if (count of p) is 2 and (count of s) is 2 then
                                set p1 to item 1 of p
                                set p2 to item 2 of p
                                set s1 to item 1 of s
                                set s2 to item 2 of s
                                if (class of p1 is integer or class of p1 is real) and (class of p2 is integer or class of p2 is real) and (class of s1 is integer or class of s1 is real) and (class of s2 is integer or class of s2 is real) then
                                    set cx to p1 + s1 / 2
                                    set cy to p2 + s2 / 2
                                    if cx >= wx and cx < leftLimit and cy >= wy and cy < topLimit then
                                        set searchBottom to p2 + s2
                                        set sawSearch to true
                                    end if
                                end if
                            end if
                        end try
                        if sawSearch then exit repeat
                    end if
                end if
            end repeat
        end if
        if not sawSearch then return "NO_SEARCH"
        set picked to missing value
        set pickIdx to 0
        set pickCX to 0.0
        set pickCY to 0.0
        set seenIdx to -1
        repeat with linkPass from 1 to 2
            set picked to missing value
            set pickIdx to 0
            set pickCX to 0.0
            set pickCY to 0.0
            repeat with i from 1 to n
                set e to item i of all
                set rRole to ""
                try
                    set rRole to role of e
                end try
                if rRole contains "row" or rRole contains "cell" or rRole contains "button" or rRole contains "group" then
                    set nameTxt to ""
                    set descTxt to ""
                    set valTxt to ""
                    try
                        set nameTxt to (name of e) as text
                    end try
                    try
                        set descTxt to (description of e) as text
                    end try
                    try
                        set valTxt to (get value of attribute "AXValue" of e) as text
                    end try
                    if nameTxt is "missing value" then set nameTxt to ""
                    if descTxt is "missing value" then set descTxt to ""
                    if valTxt is "missing value" then set valTxt to ""
                    set txt to nameTxt & linefeed & descTxt & linefeed & valTxt
                    set match to false
                    ignoring case
                        if txt contains __CONTACT__ then
                            set match to true
                        end if
                    end ignoring
                    if match then
                        set isLink to false
                        ignoring case
                            if txt contains "http" then set isLink to true
                            if txt contains "www." then set isLink to true
                            if txt contains ".com" then set isLink to true
                        end ignoring
                        set isMedia to false
                        ignoring case
                            if txt contains "mp4" then set isMedia to true
                            if txt contains ".mov" then set isMedia to true
                            if txt contains ".jpg" then set isMedia to true
                            if txt contains ".jpeg" then set isMedia to true
                            if txt contains ".png" then set isMedia to true
                            if txt contains ".gif" then set isMedia to true
                            if txt contains ".pdf" then set isMedia to true
                            if txt contains " MB" then set isMedia to true
                            if txt contains "Document" then set isMedia to true
                            if txt contains "Received from" then set isMedia to true
                        end ignoring
                        if (linkPass is 1 and isLink is false and isMedia is false) or (linkPass is 2 and isMedia is false) then
                            set p to missing value
                            set s to missing value
                            try
                                set p to (get value of attribute "AXPosition" of e)
                            end try
                            try
                                set s to (get value of attribute "AXSize" of e)
                            end try
                            set okFrame to false
                            try
                                if (count of p) is 2 and (count of s) is 2 then
                                    set p1 to item 1 of p
                                    set p2 to item 2 of p
                                    set s1 to item 1 of s
                                    set s2 to item 2 of s
                                    if (class of p1 is integer or class of p1 is real) and (class of p2 is integer or class of p2 is real) and (class of s1 is integer or class of s1 is real) and (class of s2 is integer or class of s2 is real) then
                                        set cx to p1 + s1 / 2
                                        set cy to p2 + s2 / 2
                                        if cy >= searchBottom and cy < wy + wh and cx >= wx and cx < wx + ww then
                                            set okFrame to true
                                        end if
                                    end if
                                end if
                            end try
                            if okFrame then
                                set seenIdx to seenIdx + 1
                                if seenIdx is __INDEX__ then
                                    set picked to e
                                    set pickIdx to i
                                    set pickCX to cx
                                    set pickCY to cy
                                    exit repeat
                                end if
                            end if
                        end if
                    end if
                end if
            end repeat
            if picked is not missing value then exit repeat
        end repeat
        if picked is missing value then return "NO_RESULT"
        click at {pickCX, pickCY}
        return "CLICKED " & (pickIdx as text) & " " & (pickCX as text) & " " & (pickCY as text)
    end tell
end tell
"""

_WHATSAPP_REFIND_SELECT_AX_SCRIPT = r"""tell application "System Events" to tell process "WhatsApp"
    if (count of windows) is 0 then return "NO_WINDOW"
    set w to front window
    set f to get value of attribute "AXFrame" of w
    set wx to item 1 of f
    set wy to item 2 of f
    set ww to item 3 of f
    set wh to item 4 of f
    set all to entire contents of w
    set n to count of all
    set hit to missing value
    set hp to missing value
    set hs to missing value
    repeat with i from 1 to n
        set e to item i of all
        set sub to ""
        try
            set sub to (get value of attribute "AXSubrole" of e) as text
        end try
        set ph to ""
        try
            set ph to (get value of attribute "AXPlaceholderValue" of e) as text
        end try
        set nm2 to ""
        try
            set nm2 to (name of e) as text
        end try
        if (sub is "AXSearchField") or (ph contains "Search") or (nm2 contains "Search") then
            try
                set p to (get value of attribute "AXPosition" of e)
                set s to (get value of attribute "AXSize" of e)
                if (count of p) is 2 and (count of s) is 2 then
                    set cx to (item 1 of p) + (item 1 of s) / 2
                    set cy to (item 2 of p) + (item 2 of s) / 2
                    if cx >= wx and cx < wx + ww and cy >= wy and cy < wy + wh then
                        set hit to e
                        set hp to p
                        set hs to s
                        exit repeat
                    end if
                end if
            end try
        end if
    end repeat
    if hit is missing value then return "NO_SEARCH_FIELD"
    click at {((item 1 of hp) + (item 1 of hs) / 2), ((item 2 of hp) + (item 2 of hs) / 2)}
    delay 0.3
    tell application "System Events" to keystroke "a" using command down
    delay 0.3
    tell application "System Events" to keystroke __CONTACT__
    delay 1.0
    return "REFIND_OK"
end tell
"""


_WHATSAPP_ACTIVE_CHAT_TITLE_AX_SCRIPT = r"""tell application "WhatsApp" to activate
set waited to 0
repeat while waited < 20
    tell application "System Events"
        tell process "WhatsApp"
            if (count of windows) > 0 then exit repeat
        end tell
    end tell
    delay 0.5
    set waited to waited + 1
end repeat
tell application "System Events"
    tell process "WhatsApp"
        if (count of windows) is 0 then return "NO_WINDOW"
        set w to front window
        set f to get value of attribute "AXFrame" of w
        set wx to item 1 of f
        set wy to item 2 of f
        set ww to item 3 of f
        set wh to item 4 of f
        set all to entire contents of w
        set n to count of all
        if n > 200 then set n to 200
        set mainLeft to wx + 0.5 * ww
        set topLimit to wy + 0.75 * wh

        

        

        -- Pass 1: the chat header is an AXHeading in the main pane. Take the
        -- topmost qualifying heading within the top 75% (the chat header sits
        -- below 35% on some layouts; date dividers and filter chips are not
        -- chat titles).
        set bestCy to 1e9
        set bestTxt to ""
        repeat with i from 1 to n
            set e to item i of all
            set rRole to ""
            try
                set rRole to role of e
            end try
            if rRole contains "heading" then
                if my frameInMain(e, mainLeft, wx, ww, wy, wh, topLimit) then
                    set cleanTxt to my clean(my getTxt(e))
                    if cleanTxt is not "" and cleanTxt is not "missing value" then
                        set isBad to false
                        ignoring case
                            if cleanTxt is "TODAY" or cleanTxt is "YESTERDAY" or cleanTxt is "Monday" or cleanTxt is "Tuesday" or cleanTxt is "Wednesday" or cleanTxt is "Thursday" or cleanTxt is "Friday" or cleanTxt is "Saturday" or cleanTxt is "Sunday" or cleanTxt is "All" or cleanTxt is "Favorites" or cleanTxt is "Chats" or cleanTxt is "Groups" or cleanTxt is "Unread" or cleanTxt is "Archived" or cleanTxt is "Starred" then set isBad to true
                        end ignoring
                        if not isBad then
                            set p to missing value
                            set s to missing value
                            try
                                tell application "System Events"
                                    set p to (get value of attribute "AXPosition" of e)
                                end tell
                            end try
                            try
                                tell application "System Events"
                                    set s to (get value of attribute "AXSize" of e)
                                end tell
                            end try
                            if (count of p) is 2 and (count of s) is 2 then
                                if (item 2 of p) < bestCy then
                                    set bestCy to (item 2 of p)
                                    set bestTxt to cleanTxt
                                end if
                            end if
                        end if
                    end if
                end if
            end if
        end repeat
        if bestTxt is not "" then return "TITLE " & bestTxt

        -- Pass 3: fall back to the selected sidebar row.
        repeat with i from 1 to n
            set e to item i of all
            set sel to ""
            try
                set sel to (get value of attribute "AXSelected" of e) as text
            end try
            if sel is "true" then
                set cleanTxt to my clean(my getTxt(e))
                if cleanTxt is not "" and cleanTxt is not "missing value" then
                    set isFilter to false
                    ignoring case
                        if cleanTxt is "All" or cleanTxt is "Favorites" or cleanTxt is "Groups" or cleanTxt is "Unread" or cleanTxt is "Archived" or cleanTxt is "Starred" then set isFilter to true
                    end ignoring
                    if cleanTxt contains " of " then set isFilter to true
                    if not isFilter then
                        return "SELECTED " & cleanTxt
                    end if
                end if
            end if
        end repeat
        return "NO_TITLE"
    end tell
end tell


on getTxt(e)
    set txt to ""
    set descTxt to ""
    set valTxt to ""
    try
        set txt to (name of e) as text
    end try
    try
        set descTxt to (description of e) as text
    end try
    try
        tell application "System Events"
            set valTxt to (get value of attribute "AXValue" of e) as text
        end tell
    end try
    if (txt is "") or (txt is "missing value") then
        set txt to descTxt
    end if
    if (txt is "") or (txt is "missing value") then
        set txt to valTxt
    end if
    return txt
end getTxt

on frameInMain(e, mainLeft, wx, ww, wy, wh, topLimit)
    set p to missing value
    set s to missing value
    try
        tell application "System Events"
            set p to (get value of attribute "AXPosition" of e)
        end tell
    end try
    try
        tell application "System Events"
            set s to (get value of attribute "AXSize" of e)
        end tell
    end try
    set okFrame to false
    try
        if (count of p) is 2 and (count of s) is 2 then
            set p1 to item 1 of p
            set p2 to item 2 of p
            set s1 to item 1 of s
            set s2 to item 2 of s
            if (class of p1 is integer or class of p1 is real) and (class of p2 is integer or class of p2 is real) and (class of s1 is integer or class of s1 is real) and (class of s2 is integer or class of s2 is real) then
                set cx to p1 + s1 / 2
                set cy to p2 + s2 / 2
                if cx >= mainLeft and cx < wx + ww and cy >= wy and cy < topLimit then
                    set okFrame to true
                end if
            end if
        end if
    end try
    return okFrame
end frameInMain
on clean(t)
    set t to t as text
    set AppleScript's text item delimiters to {linefeed, tab, return}
    set parts to text items of t
    set AppleScript's text item delimiters to " "
    return parts as text
end clean"""


class MacOsRemote(DeviceRemote):
    """Controls the frontmost app's window via System Events."""

    def get_ui_snapshot(self, max_items: int=40) -> UiSnapshot:
        max_items = max(1, int(max_items))
        code, out, err = _run_osascript(_snapshot_script(max_items))
        if code != 0:
            detail = err.strip() or out.strip() or f'osascript exited {code}'
            return UiSnapshot('', '', [], [], error=detail)
        app_name = ''
        window_title = ''
        buttons = []
        texts = []
        for line in out.splitlines():
            if line.startswith('APP\t'):
                app_name = line[4:]
            elif line.startswith('WIN\t'):
                window_title = line[4:]
            elif line.startswith('B\t'):
                label = line[2:]
                buttons.append(UiButton(id=label, label=label))
            elif line.startswith('T\t'):
                texts.append(line[2:])
        if len(buttons) < 3 or len(texts) < 3:
            code, extra, _err = _run_osascript(_enrich_snapshot_script(), timeout=10.0)
            if code == 0:
                seen_buttons = {button.label for button in buttons}
                seen_texts = set(texts)
                for line in extra.splitlines():
                    if line.startswith(('W\t', 'M\t')):
                        label = line[2:]
                        if label and label not in seen_buttons:
                            buttons.append(UiButton(id=label, label=label))
                            seen_buttons.add(label)
                    elif line.startswith('F\t'):
                        value = line[2:]
                        if value and value not in seen_texts:
                            texts.append(value)
                            seen_texts.add(value)
        buttons = buttons[:max_items]
        texts = texts[:max_items]
        return UiSnapshot(app_name, window_title, buttons, texts)

    def open_app(self, app_name: str) -> tuple[bool, str]:
        if not app_name:
            return (False, 'open_app requires an app name')
        if app_name.strip().lower() == 'whatsapp' and not _whatsapp_native_available():
            return self.open_url('https://web.whatsapp.com')
        try:
            proc = subprocess.run(['open', '-a', app_name], capture_output=True, text=True, timeout=30)
        except FileNotFoundError:
            return (False, 'open command not found')
        except subprocess.TimeoutExpired:
            return (False, 'open timed out')
        if proc.returncode != 0:
            return False, proc.stderr.strip() or f'open failed ({proc.returncode})'
        _activate_app(app_name)
        time.sleep(OPEN_APP_PAUSE)
        return True, f'opened {app_name}'

    def open_url(self, url: str, browser: str='Google Chrome') -> tuple[bool, str]:
        '''Open `url` in `browser`, falling back to the default browser.'''

        if not url:
            return (False, 'open_url requires a URL')
        try:
            proc = subprocess.run(['open', '-a', browser, url], capture_output=True, text=True, timeout=30)
        except FileNotFoundError:
            proc = None
        except subprocess.TimeoutExpired:
            return (False, 'open timed out')
        if proc is not None and proc.returncode == 0:
            _activate_app(browser)
            time.sleep(OPEN_URL_PAUSE)
            return True, f'opened {url} in {browser}'
        try:
            fallback = subprocess.run(['open', url], capture_output=True, text=True, timeout=30)
        except FileNotFoundError:
            return (False, 'open command not found')
        except subprocess.TimeoutExpired:
            return (False, 'open timed out')
        if fallback.returncode == 0:
            time.sleep(OPEN_URL_PAUSE)
            return True, f'opened {url} in default browser'
        detail = ''
        if proc is not None and proc.stderr:
            detail = proc.stderr.strip()
        if not detail and fallback.stderr:
            detail = fallback.stderr.strip()
        return False, detail or 'open failed'

    def verify_button_exists(self, app_name: str, button_label: str) -> bool:
        script = f'\ntell application "System Events"\n    try\n        if exists button "{_escape_apple(button_label)}" of front window then\n            return true\n        end if\n        return false\n    on error\n        return false\n    end try\nend tell\n'
        code, out, _err = _run_osascript(script, timeout=10.0)
        return code == 0 and out.strip().lower() == 'true'

    def _dispatch_click(self, app_name: str, button_label: str) -> tuple[bool, str]:
        script = f'\ntell application "System Events"\n    try\n        set frontmost of process "{_escape_apple(app_name)}" to true\n    end try\nend tell\ntell application "System Events"\n    click button "{_escape_apple(button_label)}" of front window\nend tell\n'
        code, _out, err = _run_osascript(script, timeout=15.0)
        if code != 0:
            return False, err.strip() or f'click failed ({code})'
        return True, f'clicked {button_label}'

    def type_text(self, text: str) -> tuple[bool, str]:
        if not text:
            return (True, 'nothing to type')
        _focus_frontmost()
        time.sleep(ACTION_SETTLE_PAUSE)
        script = f'tell application "System Events" to keystroke "{_escape_apple(text)}"'
        code, _out, err = _run_osascript(script, timeout=15.0)
        if code != 0:
            return False, err.strip() or f'keystroke failed ({code})'
        return True, f'typed {len(text)} chars'

    def press_hotkey(self, key: str, modifiers: list[str] | None=None) -> tuple[bool, str]:
        '''Press a key (optionally with modifiers) via System Events.'''

        name = (key or '').strip()
        if not name:
            return (False, 'press_hotkey requires a key')
        _focus_frontmost()
        time.sleep(ACTION_SETTLE_PAUSE)
        mods = [m for m in modifiers or [] if m]
        using = ''
        if mods:
            parts = [_MODIFIER_APPLESCRIPT.get(m.lower(), f'{m.lower()} down') for m in mods]
            using = ' using {' + ', '.join(parts) + '}'
        code_key = _SPECIAL_KEY_CODES.get(name.lower())
        if code_key is not None:
            action = f'key code {code_key}{using}'
        else:
            action = f'keystroke "{_escape_apple(name)}"{using}'
        script = f'tell application "System Events" to {action}'
        code, _out, err = _run_osascript(script, timeout=15.0)
        if code != 0:
            return False, err.strip() or f'hotkey failed ({code})'
        suffix = f" with {', '.join(mods)}" if mods else ""
        return True, f'pressed {name}{suffix}'

    def close_tab(self) -> tuple[bool, str]:
        """Close the current browser tab with Cmd+W (native, no visual click)."""
        return self.press_hotkey("w", ["command"])

    def release_keys(self) -> tuple[bool, str]:
        """Release any held modifiers so a stuck key cannot corrupt a step."""
        script = (
            'tell application "System Events"\n'
            "  key up command\n"
            "  key up option\n"
            "  key up shift\n"
            "  key up control\n"
            "end tell\n"
        )
        code, _out, err = _run_osascript(script, timeout=5.0)
        if code == 0:
            return True, "released held keys"
        return False, err.strip() or f"release keys failed ({code})"

    def close_all_tabs(self) -> tuple[bool, str]:
        """Close every tab in the frontmost browser natively.

        Try Chrome/Safari/Arc AppleScript first; fall back to Cmd+Shift+W.
        AppleScript stderr is preserved so a failed native close does not look
        like a silent success.
        """
        scripts = {
            "Google Chrome": 'tell application "Google Chrome" to close (every tab of every window)',
            "Safari": 'tell application "Safari" to close (every tab of every window)',
            "Arc": 'tell application "Arc" to close (every tab of every window)',
        }
        errors: list[str] = []
        for app_name, script in scripts.items():
            code, _out, err = _run_osascript(script, timeout=15.0)
            if code == 0:
                return True, f"closed all tabs in {app_name}"
            detail = err.strip() or f"osascript exited {code}"
            errors.append(f"{app_name}: {detail}")

        # Fallback: Cmd+Shift+W closes every tab in the frontmost browser window.
        ok, message = self.press_hotkey("w", ["command", "shift"])
        if ok:
            return True, f"closed all tabs with Cmd+Shift+W ({message})"
        detail = message.strip() or "press_hotkey failed"
        return False, "Could not close browser tabs. " + " | ".join(errors + [detail])

    def close_all_apps(self) -> tuple[bool, str]:
        """Quit non-essential user apps cleanly via System Events.

        Excludes Finder, OmniVoice, Terminal, System Settings, and core UI
        processes.  Apps that do not support AppleScript quit are skipped; a
        hard AppleScript failure returns its stderr.
        """
        script = """
tell application "System Events"
  set appNames to name of every process whose background only is false
  repeat with appName in appNames
    set appName to appName as text
    if appName is not in {"Finder", "OmniVoice", "Terminal", "System Settings", "Dock", "ControlCenter", "SystemUIServer", "WindowServer", "loginwindow"} then
      try
        tell application appName to quit
      on error errMsg
        -- Not every app exposes a quitter; skip it rather than aborting.
      end try
    end if
  end repeat
end tell
"""
        code, _out, err = _run_osascript(script, timeout=30.0)
        if code != 0:
            return False, err.strip() or f"close all apps failed (osascript exited {code})"
        return True, "closed all eligible apps"

    def browser_search(self, query: str, browser: str='Google Chrome') -> tuple[bool, str]:
        '''Search Google in `browser` for `query`.'''

        if not query:
            return (False, 'browser_search requires a query')
        url = 'https://www.google.com/search?q=' + urllib.parse.quote(query, safe='')
        return self.open_url(url, browser)

    def system_control(self, action: str) -> tuple[bool, str]:
        '''Run a macOS utility action (volume/mute/screenshot).'''

        raw = (action or '').strip()
        name = raw.lower()
        if name.startswith(('open_folder:', 'open_folder ')):
            path = raw.split(':', 1)[1] if ':' in raw else raw.split(' ', 1)[1]
            return self._open_path(path, is_file=False)
        if name.startswith(('open_file:', 'open_file ')):
            path = raw.split(':', 1)[1] if ':' in raw else raw.split(' ', 1)[1]
            return self._open_path(path, is_file=True)
        if name == 'dark_mode_toggle':
            return self._toggle_dark_mode()
        if name == 'volume_up':
            script = 'tell application "System Events"\n    set v to output volume of (get volume settings)\n    if v is less than 90 then\n        set volume output volume (v + 10)\n    else\n        set volume output volume 100\n    end if\nend tell'
            return self._osascript_ok(script, 'volume up')
        if name == 'volume_down':
            script = 'tell application "System Events"\n    set v to output volume of (get volume settings)\n    if v is less than 10 then\n        set volume output volume 0\n    else\n        set volume output volume (v - 10)\n    end if\nend tell'
            return self._osascript_ok(script, 'volume down')
        if name == 'mute':
            script = 'tell application "System Events" to set volume 0'
            return self._osascript_ok(script, 'mute')
        if name == 'screenshot':
            path = str(Path.home() / 'Desktop' / 'omnivoice_shot.png')
            try:
                proc = subprocess.run(['screencapture', '-x', path], capture_output=True, text=True, timeout=30)
            except FileNotFoundError:
                return (False, 'screencapture not found')
            except subprocess.TimeoutExpired:
                return (False, 'screenshot timed out')
            if proc.returncode != 0:
                return False, proc.stderr.strip() or 'screenshot failed'
            return True, f'saved {path}'
        if name == 'volume_toggle':
            script = 'tell application "System Events"\n    set v to output volume of (get volume settings)\n    if v is greater than 0 then\n        set volume output volume 0\n    else\n        set volume output volume 50\n    end if\nend tell'
            return self._osascript_ok(script, 'volume toggle')
        return False, f'unknown system_control action: {name}'

    def chrome_js(self, js_code: str) -> tuple[bool, str]:
        """Run JavaScript in the front tab of the front Google Chrome window.

        Used by the `web_click` domain to click a link/button by its visible
        text (System Events cannot see into Chrome's rendered DOM). Returns
        (ok, message); the message carries the JavaScript's result string when
        the page returns one.
        """

        if not js_code or not js_code.strip():
            return (False, 'chrome_js requires JavaScript')
        script = f'tell application "Google Chrome"\ntry\nset jsResult to execute front window\'s active tab javascript "{_escape_apple(js_code)}"\nreturn jsResult\non error errMsg\nreturn "ERROR: " & errMsg\nend try\nend tell\n'
        code, out, err = _run_osascript(script, timeout=20.0)
        if code != 0:
            return False, err.strip() or f'chrome_js failed ({code})'
        result = (out or '').strip()
        if result.startswith('ERROR:'):
            return False, result
        return True, result or 'javascript executed'

    def _focus_sidebar_search_ax(self) -> tuple[bool, str]:
        """Focus the sidebar Search with the compiled helper, else AppleScript.

        The helper is used whenever bin/ax_whatsapp exists; AppleScript is the
        fallback only when the binary is missing. A helper failure is returned
        as-is (no silent fallback) so a broken AX build cannot mask a safety
        abort.
        """
        helper = _ax_whatsapp_path()
        if helper:
            ok, output = _run_ax_whatsapp("focus-search", timeout=5.0)
            if ok:
                first = output.splitlines()[0] if output else ""
                parts = first.split()
                if first.startswith("OK ") and len(parts) >= 4:
                    try:
                        order, x, y = parts[1], float(parts[2]), float(parts[3])
                        return True, (
                            "sidebar Search focused via ax_whatsapp "
                            f"(element {order} at {x:g}, {y:g})"
                        )
                    except ValueError:
                        pass
                return True, f"sidebar Search focused via ax_whatsapp ({first})"
            return False, _ax_whatsapp_error(output)
        return self._focus_sidebar_search_ax_apple()

    def _focus_sidebar_search_ax_apple(self) -> tuple[bool, str]:
        '''Focus the sidebar Search field via Accessibility, or abort.

        The field is located in the Accessibility tree: an element with
        subrole ``AXSearchField`` (or, when no such element exists, one whose
        description, title, or placeholder contains ``"Search"``) whose center
        lies in the left 45% and top half of the frontmost WhatsApp window's
        frame. The click point is computed from that element's own
        ``AXPosition``/``AXSize`` as ``x + width / 2``,
        ``y + height / 2``, so it tracks the window when it is moved or
        resized. No screen coordinates are hardcoded. If the field exists but
        its frame is not reportable, or no usable element is found, this
        returns False so the caller refuses to type into an open chat.
        '''

        code, out, err = _run_osascript(_SIDEBAR_SEARCH_AX_SCRIPT, timeout=75.0)
        if code != 0:
            detail = (err or out).strip() or f'osascript exited {code}'
            return False, f'WhatsApp Accessibility search lookup failed: {detail}'
        text = (out or '').strip()
        first = text.splitlines()[0] if text else ''
        if first.startswith('FOUND '):
            parts = first.split()
            if len(parts) >= 4:
                try:
                    x = float(parts[2])
                    y = float(parts[3])
                except ValueError:
                    return False, f'Could not parse sidebar Search click point: {first}'
                return True, f'sidebar Search focused (element {parts[1]} at {x:g}, {y:g})'
            return (True, 'sidebar Search focused')
        if first.startswith('NO_WINDOW'):
            return (False, 'NO_WINDOW: WhatsApp has no window; refusing to type into the open chat')
        if first.startswith('NO_FRAME'):
            return (False, 'Found the sidebar Search field but could not read its frame; refusing to click a fallback position')
        if first.startswith('OUTSIDE_REGION'):
            return (False, 'Found the sidebar Search field outside the left 45%/top region; refusing to click it')
        if first.startswith('NOT_FOUND'):
            return (False, 'NOT_FOUND: Could not locate the sidebar Search field via Accessibility; refusing to type into the open chat')
        return False, f'Could not focus the sidebar Search field via Accessibility: {first or err.strip()}'


    def _read_active_chat_context(self) -> tuple[bool, str, str]:
        """Read the active chat header/selected row via the helper, else AppleScript."""
        helper = _ax_whatsapp_path()
        if helper:
            ok, output = _run_ax_whatsapp("read-header", timeout=5.0)
            header = ""
            selected = ""
            for line in output.splitlines():
                if line.startswith("TITLE "):
                    header = line[6:].strip()
                elif line.startswith("SELECTED "):
                    selected = line[9:].strip()
            if ok and (header or selected):
                return True, header, selected
            return False, "", _ax_whatsapp_error(output)
        return self._read_active_chat_context_apple()

    def _read_active_chat_context_apple(self) -> tuple[bool, str, str]:
        """Read the open chat header/title and, as a fallback, the selected row.

        Returns ``(ok, header, selected)``. Either string may be empty; the
        caller accepts a match when it contains the intended contact.
        """
        code, out, err = _run_osascript(
            _WHATSAPP_ACTIVE_CHAT_TITLE_AX_SCRIPT, timeout=45.0
        )
        if code != 0:
            detail = (err or out).strip() or f"osascript exited {code}"
            return False, "", detail
        header = ""
        selected = ""
        for line in (out or "").splitlines():
            if line.startswith("TITLE "):
                header = line[6:].strip()
            elif line.startswith("SELECTED "):
                selected = line[9:].strip()
        if not header and not selected:
            return False, "", (out or "").strip() or "NO_TITLE"
        return True, header, selected

    def _select_contact_chat(self, contact: str) -> tuple[bool, str]:
        """Open the chat for contact with the compiled helper, else AppleScript.

        The helper is called after send_whatsapp_mac has typed the contact
        into the sidebar Search and waited for results. If the binary exists
        but cannot select/verify the chat, the caller aborts; AppleScript is
        only used when the binary is missing.
        """
        helper = _ax_whatsapp_path()
        if helper:
            ok, output = _run_ax_whatsapp("select-result", contact, timeout=10.0)
            if ok:
                first = output.splitlines()[0] if output else ""
                return True, f"opened chat for {contact}: {first}"
            return False, f"Refusing to send: active chat did not switch to {contact}"
        return self._select_contact_chat_apple(contact)

    def _select_contact_chat_apple(self, contact: str) -> tuple[bool, str]:
        """Open the chat for `contact` and verify the active chat before sending.

        Tries clicking a matching result row below the sidebar Search field
        (AX click on the row's own frame, no ``Tab`` so focus never jumps into
        the compose box), then falls back to ``Down -> Return`` without
        ``Tab``. If the first pick opened a *different* conversation (e.g. a
        group that merely matches the contact's name), it re-searches and
        clicks the next matching row, re-verifying the active header/selected
        row after each click. Only when the active chat header or selected row
        contains `contact` (case-insensitive) does it return True. Otherwise it
        returns the safety-abort message, so the caller never types the message
        or presses the send Return.
        """
        abort = f"Refusing to send: active chat did not switch to {contact}"
        if not contact:
            return False, abort
        max_attempts = 3

        def run_select(idx: int) -> str:
            script = _WHATSAPP_SELECT_RESULT_AX_SCRIPT.replace(
                "__CONTACT__", '"' + _escape_apple(contact) + '"'
            ).replace("__INDEX__", str(idx))
            _code, out, _err = _run_osascript(script, timeout=45.0)
            text = (out or "").strip()
            return text.splitlines()[0] if text else ""

        def header_matches() -> tuple[bool, str]:
            ok, header, selected = self._read_active_chat_context()
            if ok and contact.lower() in f"{header} {selected}".lower():
                return True, header or selected
            return False, ""

        def down_return() -> tuple[bool, str]:
            # Fallback: Down -> Return without Tab. Tab can move focus into the
            # open chat's compose box, which is the bug we are avoiding.
            self.press_hotkey("down")
            self.press_hotkey("return")
            time.sleep(WHATSAPP_OPEN_CHAT_PAUSE_SECONDS)
            return header_matches()

        def try_idx(idx: int) -> tuple[bool, str]:
            first = run_select(idx)
            if first.startswith("NO_WINDOW"):
                return False, abort
            if not first.startswith("CLICKED"):
                return False, ""  # no row clicked; caller decides fallback
            time.sleep(WHATSAPP_OPEN_CHAT_PAUSE_SECONDS)
            return header_matches()

        # Attempt 0: click the first valid candidate (search results showing).
        first = run_select(0)
        if first.startswith("NO_WINDOW"):
            return False, abort
        if first.startswith("CLICKED"):
            time.sleep(WHATSAPP_OPEN_CHAT_PAUSE_SECONDS)
            ok, info = header_matches()
            if ok:
                return True, f"opened chat for {contact}: {info}"
            # First pick opened a different conversation (e.g. a group that
            # merely matches the name). Re-search and try the next rows.
            for idx in range(1, max_attempts):
                refind = _WHATSAPP_REFIND_SELECT_AX_SCRIPT.replace(
                    "__CONTACT__", '"' + _escape_apple(contact) + '"'
                )
                rcode, rout, _ = _run_osascript(refind, timeout=45.0)
                if rcode != 0 or "NO_SEARCH_FIELD" in (rout or ""):
                    break
                time.sleep(WHATSAPP_OPEN_CHAT_PAUSE_SECONDS)
                ok_idx, info_idx = try_idx(idx)
                if ok_idx:
                    return True, f"opened chat for {contact}: {info_idx}"
            # Every row mismatched -> Down -> Return fallback (no Tab).
            ok, info = down_return()
            if ok:
                return True, f"opened chat for {contact}: {info}"
            return False, abort
        # NO_RESULT / NO_SEARCH: no clickable row -> Down -> Return fallback.
        ok, info = down_return()
        if ok:
            return True, f"opened chat for {contact}: {info}"
        return False, abort

    @staticmethod
    def _is_retryable_focus_failure(message: str) -> bool:
        '''True for the NO_WINDOW/NOT_FOUND outcomes worth one retry.'''

        return message.startswith(('NO_WINDOW', 'NOT_FOUND', 'NO_WHATSAPP_WINDOW'))

    def _activate_whatsapp(self) -> tuple[bool, str]:
        '''Explicitly activate WhatsApp and wait for it to focus/launch.'''

        code, out, err = _run_osascript('tell application "WhatsApp" to activate', timeout=15.0)
        if code != 0:
            detail = (err or out).strip() or f'osascript exited {code}'
            return False, f'Could not activate WhatsApp: {detail}'
        time.sleep(WHATSAPP_LAUNCH_PAUSE_SECONDS)
        return (True, 'WhatsApp activated')

    def send_whatsapp_mac(self, contact: str, message: str) -> tuple[bool, str]:
        '''Open native WhatsApp, search `contact`, and send `message`.

        Flow: open WhatsApp, explicitly activate it and wait 1.5s, locate/click
        the sidebar Search field via Accessibility (retrying once after 1.0s
        if it reports NO_WINDOW/NOT_FOUND), press Cmd+A+Delete to clear any
        old text, type the contact, wait 0.8s, then select the matching chat
        result and verify the active chat header/selected row contains
        `contact` (case-insensitive). Only after that verification does it
        type the message and press Return. If the chat does not switch to
        `contact`, it aborts with ``Refusing to send: active chat did not
        switch to <contact>`` before typing the message. The app only calls
        this after the user confirms, because the `whatsapp_send` intent
        carries ``requires_confirmation = True`` (the confirmation gate lives
        in :mod:`omnivoice_py.app`).
        '''

        if not contact or not message:
            return (False, 'send_whatsapp_mac needs a contact and a message')
        ok, msg = self.open_app('WhatsApp')
        if not ok:
            return False, f'open WhatsApp failed: {msg}'
        ok, msg = self._activate_whatsapp()
        if not ok:
            return False, f'activate WhatsApp failed: {msg}'
        ok, msg = self._focus_sidebar_search_ax()
        if not ok and self._is_retryable_focus_failure(msg):
            time.sleep(1.0)
            ok, msg = self._focus_sidebar_search_ax()
        if not ok:
            return False, f'Refusing to send: {msg}'
        ok, msg = self.press_hotkey('a', ['command'])
        if not ok:
            return False, f'WhatsApp search clear failed: {msg}'
        ok, msg = self.press_hotkey('delete')
        if not ok:
            return False, f'WhatsApp search clear failed: {msg}'
        ok, msg = self.type_text(contact)
        if not ok:
            return False, f'WhatsApp contact type failed: {msg}'
        time.sleep(WHATSAPP_CHAT_PAUSE_SECONDS)
        ok, msg = self._select_contact_chat(contact)
        if not ok:
            return False, msg
        ok, msg = self.type_text(message)
        if not ok:
            return False, f'WhatsApp message type failed: {msg}'
        ok, msg = self.press_hotkey('return')
        if not ok:
            return False, f'WhatsApp send failed: {msg}'
        return True, f'sent message to {contact} on WhatsApp'

    WHATSAPP_WEB_URL = 'https://web.whatsapp.com'
    supports_whatsapp_web = True
    @staticmethod
    def _whatsapp_web_script() -> str:
        '''Focus the existing web.whatsapp.com tab, or open it in Chrome.'''

        url = MacOsRemote.WHATSAPP_WEB_URL
        return f'\ntell application "Google Chrome"\n    activate\n    set found to false\n    repeat with w in windows\n        repeat with t in tabs of w\n            if URL of t starts with "{url}" then\n                set active tab index of w to (index of t)\n                set found to true\n                exit repeat\n            end if\n        end repeat\n        if found then exit repeat\n    end repeat\n    if not found then open location "{url}"\nend tell\n'

    def ensure_whatsapp_web(self) -> tuple[bool, str]:
        '''Open/focus web.whatsapp.com in Google Chrome before DOM work.'''

        code, out, err = _run_osascript(self._whatsapp_web_script(), timeout=15.0)
        if code != 0:
            return False, err.strip() or out.strip() or 'could not open web.whatsapp.com'
        time.sleep(0.5)
        return (True, 'WhatsApp Web is ready')

    def whatsapp_read_unread(self, max_chats: int=15) -> tuple[bool, str]:
        """Read unread chats, preferring WhatsApp Desktop's UI when installed.

        With native WhatsApp present, launch/activate it and read visible chat
        rows through System Events Accessibility. If the app hides those
        labels, return a clear message and do not open WhatsApp Web. Only when
        no native app is installed does this fall back to WhatsApp Web.
        """

        if not _whatsapp_native_available():
            ok, message = self.ensure_whatsapp_web()
            if not ok:
                return False, message
            result = browser_dom.whatsapp_read_unread(remote=self, max_chats=max_chats)
            return result['ok'], result['message']
        ok, msg = self.open_app('WhatsApp')
        if not ok:
            return False, f'Could not open WhatsApp Desktop: {msg}'
        code, out, err = _run_osascript(_WHATSAPP_UI_SCRIPT, timeout=90.0)
        if code != 0:
            detail = err.strip() or out.strip() or f'osascript exited {code}'
            return False, f"Couldn't read WhatsApp Desktop UI: {detail}. macOS may block Accessibility/Automation for this app, and I won't switch to WhatsApp Web while WhatsApp Desktop is installed."
        chats = _parse_whatsapp_ui_rows(out)[:max_chats]
        if not chats:
            return False, _WHATSAPP_UI_BLOCKED_MESSAGE
        summary = browser_dom._summarize_unread(chats, os.environ.get('OMNIVOICE_LLM_URL'))
        return True, summary

    def whatsapp_send(self, contact: str, message: str) -> tuple[bool, str]:
        '''Send via native WhatsApp Desktop when installed, else WhatsApp Web.

        Native path delegates to :meth:`send_whatsapp_mac`, which locates the
        chat via Accessibility (clicking the first result row, falling back to
        Down -> Return *without* Tab), then verifies the active chat header/
        selected row contains the contact before typing the message or sending.
        If the chat does not switch to the contact, it aborts with
        ``Refusing to send: active chat did not switch to <contact>`` instead of
        typing into the wrong chat. The web path uses ``browser_dom.whatsapp_send``.
        '''

        if not contact or not message:
            return (False, 'whatsapp_send needs a contact and a message')
        if _whatsapp_native_available():
            return self.send_whatsapp_mac(contact, message)
        ok, message = self.ensure_whatsapp_web()
        if not ok:
            return False, message
        result = browser_dom.whatsapp_send(contact, message, remote=self)
        return result['ok'], result['message']

    def youtube_search(self, query: str) -> tuple[bool, str]:
        '''Open YouTube search results for `query` in Google Chrome.'''

        if not query or not query.strip():
            return (False, 'youtube_search requires a query')
        url = 'https://www.youtube.com/results?search_query=' + urllib.parse.quote(query.strip(), safe='')
        return self.open_url(url, 'Google Chrome')

    def youtube_search_play(self, query: str) -> tuple[bool, str]:
        '''Backwards-compatible alias for :meth:`youtube_search`.'''

        return self.youtube_search(query)

    def clipboard_set(self, text: str) -> tuple[bool, str]:
        '''Put `text` on the macOS clipboard (pbcopy).'''

        if text is None:
            return (False, 'clipboard_set requires text')
        try:
            proc = subprocess.run(['pbcopy'], input=text, capture_output=True, text=True, timeout=15)
        except FileNotFoundError:
            return (False, 'pbcopy not found')
        except subprocess.TimeoutExpired:
            return (False, 'pbcopy timed out')
        if proc.returncode != 0:
            return False, proc.stderr.strip() or 'pbcopy failed'
        return True, f'copied {len(text)} chars'

    def clipboard_get(self) -> tuple[bool, str]:
        '''Read the macOS clipboard (pbpaste); the clipboard text is the message.'''

        try:
            proc = subprocess.run(['pbpaste'], capture_output=True, text=True, timeout=15)
        except FileNotFoundError:
            return (False, 'pbpaste not found')
        except subprocess.TimeoutExpired:
            return (False, 'pbpaste timed out')
        if proc.returncode != 0:
            return False, proc.stderr.strip() or 'pbpaste failed'
        return True, proc.stdout

    def _toggle_dark_mode(self) -> tuple[bool, str]:
        '''Toggle macOS light/dark appearance via the defaults domain.'''

        try:
            current = subprocess.run(['defaults', 'read', '-g', 'AppleInterfaceStyle'], capture_output=True, text=True, timeout=10)
        except FileNotFoundError:
            return (False, 'defaults not found')
        except subprocess.TimeoutExpired:
            return (False, 'dark mode read timed out')
        style = (current.stdout or '').strip()
        target = 'Light' if style == 'Dark' else 'Dark'
        try:
            proc = subprocess.run(['defaults', 'write', '-g', 'AppleInterfaceStyle', target], capture_output=True, text=True, timeout=10)
            if proc.returncode != 0:
                return False, proc.stderr.strip() or f'defaults write failed ({proc.returncode})'
            subprocess.run(['killall', 'SystemUIServer'], capture_output=True, text=True, timeout=10)
        except FileNotFoundError:
            return (False, 'defaults not found')
        except subprocess.TimeoutExpired:
            return (False, 'dark mode update timed out')
        mode = 'off' if target == 'Light' else 'on'
        return True, f'dark mode {mode} ({target})'

    def _open_path(self, path: str, is_file: bool) -> tuple[bool, str]:
        '''Open a folder in Finder or a file with its default app.'''

        expanded = os.path.expanduser((path or '').strip())
        if not expanded:
            return (False, 'open path requires a location')
        if not os.path.exists(expanded):
            kind = 'file' if is_file else 'folder'
            return False, f'{kind} not found: {expanded}'
        try:
            proc = subprocess.run(['open', expanded], capture_output=True, text=True, timeout=30)
        except FileNotFoundError:
            return (False, 'open command not found')
        except subprocess.TimeoutExpired:
            return (False, 'open timed out')
        if proc.returncode != 0:
            return False, proc.stderr.strip() or f'open failed ({proc.returncode})'
        return True, f'opened {expanded}'

    def _click_element_script(self, label: str) -> str:
        '''AppleScript that clicks a button/menu item/text field by name or description.'''

        target = _escape_apple(label)
        containers = [('buttons', 'front window', 'button'), ('menu items', 'menu bar 1', 'menu item'), ('text fields', 'front window', 'text field'), ('check boxes', 'front window', 'check box'), ('radio buttons', 'front window', 'radio button')]
        blocks = []
        for element_name, container, kind in containers:
            blocks.append(f'\n    try\n        repeat with item in {element_name} of {container}\n            set matched to false\n            try\n                if (name of item) is targetLabel then set matched to true\n            end try\n            if not matched then\n                try\n                    if (description of item) is targetLabel then set matched to true\n                end try\n            end if\n            if matched then\n                click item\n                return "{kind}"\n            end if\n        end repeat\n    end try\n')
        return f'set targetLabel to "{target}"\ntell application "System Events"\n    try\n        set frontmost of first process whose frontmost is true to true\n    end try\nend tell\ntell application "System Events"\n' + ''.join(blocks) + '    return "NOT_FOUND"\nend tell\n'

    def click_element(self, label: str) -> tuple[bool, str]:
        '''Click a button, menu item, text field, check box, or radio button.'''

        label = (label or '').strip()
        if not label:
            return (False, 'click_element requires a label')
        code, out, err = _run_osascript(self._click_element_script(label), timeout=15.0)
        if code != 0:
            return False, err.strip() or out.strip() or f'click_element failed ({code})'
        kind = out.strip()
        if not kind or kind == 'NOT_FOUND':
            return False, f'no button, menu item, or text field matching {label!r} is visible'
        return True, f'clicked {label!r} ({kind})'

    def click_at(self, x: float, y: float) -> tuple[bool, str]:
        '''Click screen coordinates with System Events.'''

        try:
            x = float(x)
            y = float(y)
        except (TypeError, ValueError):
            return False, 'click_at requires numeric x/y coordinates'
        script = (
            'tell application "System Events" to click at '
            f'{{{x:.2f}, {y:.2f}}}'
        )
        code, out, err = _run_osascript(script, timeout=15.0)
        if code != 0:
            return False, err.strip() or out.strip() or f'click_at failed ({code})'
        return True, f'clicked at ({x:.0f}, {y:.0f})'

    def browser_inspect(self) -> tuple[bool, str]:
        '''Title, URL and visible interactive elements for the front Chrome tab.'''

        result = browser_dom.browser_inspect(remote=self)
        return result['ok'], result['message']

    def browser_fill(self, query: str, text: str, submit: bool=False) -> tuple[bool, str]:
        '''Fill a Chrome field and optionally submit the form.'''

        result = browser_dom.browser_fill(query, text, submit=submit, remote=self)
        return result['ok'], result['message']

    def browser_click(self, label_or_selector: str) -> tuple[bool, str]:
        '''Click a Chrome button/link by text, aria-label, or CSS selector.'''

        result = browser_dom.browser_click(label_or_selector, remote=self)
        return result['ok'], result['message']

    def browser_read(self, selector: Optional[str]=None) -> tuple[bool, str]:
        """Read the front Chrome tab's visible text (or a matching element)."""

        result = browser_dom.browser_read(selector=selector, remote=self)
        if result['ok']:
            return True, result['data'].get('text', '')
        return False, result['message']

    def browser_copy(self, selector: Optional[str]=None) -> tuple[bool, str]:
        '''Read the front Chrome tab (or element) and copy it to the clipboard.'''

        result = browser_dom.browser_copy(selector=selector, remote=self)
        return result['ok'], result['message']

    def wait_seconds(self, seconds: float) -> tuple[bool, str]:
        '''Sleep for `seconds`, capped at 15s (keeps multi-step plans bounded).'''

        try:
            value = float(seconds)
        except (TypeError, ValueError):
            return (False, 'wait_seconds requires a number')
        value = max(0.0, min(value, 15.0))
        time.sleep(value)
        return True, f'waited {value:g}s'

    @staticmethod
    def _osascript_ok(script: str, label: str) -> tuple[bool, str]:
        code, _out, err = _run_osascript(script, timeout=15.0)
        if code != 0:
            return False, err.strip() or f'{label} failed ({code})'
        return True, f'{label} ok'


