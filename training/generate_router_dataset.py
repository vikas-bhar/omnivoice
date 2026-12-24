#!/usr/bin/env python3
"""Generate OmniVoice router training/eval JSONL from the live tool registry.

The script imports TOOL_SCHEMAS and validate_plan from
``omnivoice_py.tool_registry`` so the prompts, plans, and validation always use
the tools that are actually registered today.  It writes:

    training/train.jsonl   600-1000 chat-format examples
    training/eval.jsonl    exactly 50 held-out phrases (not in train.jsonl)

Run from the repository root:

    python3 training/generate_router_dataset.py

Every written line is parsed and re-validated before the script exits.
"""

from __future__ import annotations

import json
import sys
from copy import deepcopy
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from omnivoice_py import tool_registry

TRAIN_PATH = ROOT / "training" / "train.jsonl"
EVAL_PATH = ROOT / "training" / "eval.jsonl"

TRAIN_MIN = 1400
TRAIN_MAX = 1800
EVAL_COUNT = 50
TARGET_TRAIN = 1500


# ---------------------------------------------------------------------------
# Prompt built from the live registry
# ---------------------------------------------------------------------------


def build_system_prompt() -> str:
    """Build a compact but complete prompt from TOOL_SCHEMAS."""
    lines = [
        "You are OmniVoice's router. Reply with STRICT JSON only, no markdown or code fences.",
        'Return {"steps": [{"tool": "<tool>", "args": {...}}]} or {"clarify": "..."}.',
        "Use ONLY the live tool names below. Include every required argument and no invented keys.",
        "",
        "Tools:",
    ]
    for name in sorted(tool_registry.TOOL_SCHEMAS):
        spec = tool_registry.TOOL_SCHEMAS[name]
        params = spec.get("parameters", {})
        props = params.get("properties") or {}
        required = params.get("required") or []
        lines.append(f"- {name}: {spec.get('description', '')}")
        if props:
            lines.append("  args: " + json.dumps(props, ensure_ascii=False, separators=(",", ":")))
        if required:
            lines.append("  required: " + json.dumps(required))
        if spec.get("requires_confirmation"):
            lines.append("  requires_confirmation: true")
    lines.extend(
        [
            "",
            "Rules:",
            (
                "- WhatsApp: use whatsapp_search for a specific topic/keyword (job, developer, "
                "update, opening, referral, etc.). Use whatsapp_digest for a generic important/"
                "unread check with no specific topic."
            ),
            (
                "- Emit ordered steps for compound requests. For confirmation-only tools "
                "(close_all_tabs, close_all_apps, whatsapp_send, schedule_meeting, add_schedule, "
                "cancel_schedule), still emit the tool; the app handles confirmation."
            ),
            "- click_ui/ui_click need a human label, not coordinates.",
            (
                "- If the request is truly ambiguous or no live tool fits, return "
                '{"clarify": "a short clarifying question"}. Do not invent a plan.'
            ),
            "",
        ]
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Single-tool cases: (tool, args, realistic phrases)
# ---------------------------------------------------------------------------

TOOL_CASES: list[dict[str, Any]] = [
    {
        "tool": "open_app",
        "args": {"app": "Notes"},
        "phrases": [
            "open notes",
            "karo notes khol do",
            "launch notes",
            "open the notes app",
            "notes kholo",
            "open notes please",
        ],
    },
    {
        "tool": "open_website_in_chrome",
        "args": {"url": "https://x.com"},
        "phrases": [
            "chrome mein x open karo",
            "chrome x open karo",
            "open x in chrome",
            "x kholo chrome mein",
            "open twitter in chrome",
            "chrome mein x kholo",
        ],
    },
    {
        "tool": "close_tab",
        "args": {},
        "phrases": [
            "close current tab",
            "band kar do ye tab",
            "close this tab please",
            "tab band karo",
            "close the active tab",
        ],
    },
    {
        "tool": "close_all_tabs",
        "args": {},
        "phrases": [
            "saare tabs band karo",
            "close all tabs",
            "close every tab",
            "saare tabs band karo please",
            "band karo saare tabs",
            "close all tabs in chrome",
        ],
    },
    {
        "tool": "close_all_apps",
        "args": {},
        "phrases": [
            "band karo saare apps",
            "quit all apps except essentials",
            "close all apps please",
            "band karo sab apps",
            "quit everything non essential",
        ],
    },
    {
        "tool": "play_youtube",
        "args": {"query": "lofi beats"},
        "phrases": [
            "play lofi beats on youtube",
            "youtube pe lofi beats chalao",
            "play kesariya on youtube",
            "youtube pe kesariya chalao",
            "play lofi music on youtube",
        ],
    },
    {
        "tool": "whatsapp_send",
        "args": {"contact": "abhishek", "message": "hey"},
        "phrases": [
            "abhishek ko hey bhejo",
            "send hey to abhishek",
            "whatsapp pe abhishek ko message bhejo",
            "abhishek ko hey message karo",
        ],
    },
    {
        "tool": "whatsapp_digest",
        "args": {},
        "phrases": [
            "tell any important messages in whatsapp",
            "whatsapp mein kuch important aya kya",
            "check important whatsapp messages",
            "any important messages in whatsapp",
            "tell me important whatsapp updates",
            "whatsapp mein important messages batao",
            "any important whatsapp chats",
        ],
    },
    {
        "tool": "whatsapp_search",
        "args": {"query": "job/developer update"},
        "phrases": [
            "check there is any job/developer update in whatsapp",
            "whatsapp mein developer update serch karo",
            "search whatsapp for job update",
            "check whatsapp for developer opening",
            "whatsapp mein job update dhoondo",
            "check developer opening in whatsapp",
            "whatsapp mein job opening dhoondo",
        ],
    },
    {
        "tool": "take_screenshot",
        "args": {"mode": "full"},
        "phrases": [
            "screenshot lo",
            "take a full screenshot",
            "screenshot please",
            "full screenshot lo",
            "take screenshot of screen",
        ],
    },
    {
        "tool": "find_local_images",
        "args": {"query": "cat"},
        "phrases": [
            "find local images of cat",
            "dhoondo images cat",
            "find photos named vacation",
            "search local images for holiday",
            "find image files birthday",
        ],
    },
    {
        "tool": "add_reminder",
        "args": {"title": "Buy milk"},
        "phrases": [
            "remind me kal 3 baje meeting",
            "add reminder buy milk",
            "remind me to call mom",
            "add reminder pay bills tomorrow",
            "set reminder take medicine",
        ],
    },
    {
        "tool": "list_reminders",
        "args": {},
        "phrases": [
            "list my reminders",
            "what reminders do i have",
            "show reminders",
            "list all reminders please",
        ],
    },
    {
        "tool": "schedule_meeting",
        "args": {"title": "Meeting"},
        "phrases": [
            "kal 3 baje meeting",
            "kal 3 baje meeting schedule karo",
            "create meeting tomorrow 10am with team",
            "schedule meeting friday 2pm",
            "book a meeting tomorrow at 9",
            "schedule standup monday 10am",
        ],
    },
    {
        "tool": "list_events",
        "args": {},
        "phrases": [
            "what meetings do i have today",
            "list my calendar events",
            "show today's schedule",
            "what events are coming up",
        ],
    },
    {
        "tool": "add_schedule",
        "args": {
            "action_type": "reminder",
            "message": "check backups",
            "run_at_iso": "2026-12-22T09:00:00+05:30",
        },
        "phrases": [
            "schedule a reminder to check backups every monday",
            "add schedule notify me every friday at 5",
            "create a recurring schedule for backup",
            "set a schedule to water plants daily",
        ],
    },
    {
        "tool": "list_schedules",
        "args": {},
        "phrases": [
            "list my schedules",
            "show all schedules",
            "what schedules are set",
            "list scheduled tasks",
        ],
    },
    {
        "tool": "cancel_schedule",
        "args": {"schedule_id": "monday-backup"},
        "phrases": [
            "cancel the monday backup schedule",
            "cancel my friday reminder schedule",
            "remove the weekly schedule",
            "cancel schedule id daily standup",
        ],
    },
    {
        "tool": "explain_screen",
        "args": {},
        "phrases": [
            "explain what's on my screen",
            "what does this screen show",
            "describe my current screen",
            "explain this window",
        ],
    },
    {
        "tool": "read_region",
        "args": {"region": "screen"},
        "phrases": [
            "read the text in this region",
            "ocr this screenshot",
            "read the visible region",
            "read text from this area",
        ],
    },
    {
        "tool": "fetch_background",
        "args": {"query": "weather today"},
        "phrases": [
            "fetch weather today",
            "research best ai tools",
            "find latest news about tesla",
            "background search weather",
        ],
    },
    {
        "tool": "fetch_background",
        "args": {"query": "weather delhi"},
        "phrases": [
            "delhi weather batao",
            "check wether delhi mein",
            "what is weather in delhi",
            "delhi ka mausam kya hai",
        ],
    },
    {
        "tool": "browser_search",
        "args": {"query": "iphone price"},
        "phrases": [
            "iphone price dekho",
            "iphone ka price kya hai",
            "serch iphone price",
        ],
    },
    {
        "tool": "take_screenshot",
        "args": {"mode": "full"},
        "phrases": [
            "screenshot le kar do",
            "screenshot poora lo",
            "screenshot full lo",
            "le lo screenshot full",
        ],
    },
    {
        "tool": "type_text",
        "args": {"text": "hello"},
        "phrases": [
            "type hello in the chat",
            "type the word hello",
            "type hello please",
        ],
    },
    {
        "tool": "open_url",
        "args": {"url": "https://docs.python.org"},
        "phrases": [
            "open python docs",
            "open docs.python.org in browser",
            "go to python documentation",
        ],
    },
    {
        "tool": "click_ui",
        "args": {"label": "Send"},
        "phrases": [
            "click the send button",
            "click continue please",
            "ui click agree",
            "click the settings button",
        ],
    },
    {
        "tool": "open_url",
        "args": {"url": "https://example.com"},
        "phrases": [
            "open example.com in default browser",
            "open docs.python.org",
            "open github.com in browser",
            "open example dot com",
        ],
    },
    {
        "tool": "browser_search",
        "args": {"query": "best pizza"},
        "phrases": [
            "serch google for best pizza",
            "search web for rainy apps",
            "google search best coffee",
            "browser search python tutorials",
        ],
    },
    {
        "tool": "youtube_search",
        "args": {"query": "lofi beats"},
        "phrases": [
            "youtube search lofi beats",
            "search youtube for python tutorial",
            "youtube search lofi",
            "find youtube videos for study",
        ],
    },
    {
        "tool": "type_text",
        "args": {"text": "hello world"},
        "phrases": [
            "type hello world in the search box",
            "type omnivoice docs into the field",
            "type hello in the chat",
            "type the word hello",
        ],
    },
    {
        "tool": "press_hotkey",
        "args": {"key": "return"},
        "phrases": [
            "press cmd+shift+3",
            "press command space",
            "press ctrl+alt+delete",
            "press return",
        ],
    },
    {
        "tool": "clipboard_set",
        "args": {"text": "hello"},
        "phrases": [
            "copy this text to clipboard: hello",
            "clipboard set remember to buy milk",
            "copy to clipboard hello world",
            "put hello on the clipboard",
        ],
    },
    {
        "tool": "clipboard_get",
        "args": {},
        "phrases": [
            "read clipboard",
            "paste clipboard",
            "what is in clipboard",
            "clipboard get",
        ],
    },
    {
        "tool": "wait_seconds",
        "args": {"seconds": 5},
        "phrases": [
            "wait 5 seconds",
            "wait two seconds",
            "pause for 3 seconds",
            "wait 10 seconds please",
        ],
    },
    {
        "tool": "system_control",
        "args": {"action": "volume_up"},
        "phrases": [
            "volume up",
            "turn on dark mode",
            "open folder downloads",
            "increase brightness",
        ],
    },
    {
        "tool": "ui_snapshot",
        "args": {},
        "phrases": [
            "take an accessibility snapshot",
            "capture ui snapshot",
            "ui snapshot please",
            "take screen snapshot",
        ],
    },
    {
        "tool": "ui_click",
        "args": {"label": "Settings"},
        "phrases": [
            "click the settings button",
            "ui click agree",
            "click the profile icon",
            "ui click close",
        ],
    },
    {
        "tool": "chrome_js",
        "args": {"js": "document.title = 'OmniVoice'"},
        "phrases": [
            "run js in active tab to click #submit",
            "chrome js highlight the title",
            "execute javascript in browser",
            "chrome js set document title",
        ],
    },
    {
        "tool": "browser_inspect",
        "args": {},
        "phrases": [
            "inspect active browser page",
            "browser inspect page",
            "look at the browser page structure",
            "inspect the current tab",
        ],
    },
    {
        "tool": "browser_fill",
        "args": {"query": "search", "text": "omnivoice"},
        "phrases": [
            "fill the search box with omnivoice and submit",
            "browser fill search for omnivoice",
            "fill username field with rajak",
            "browser fill email with test@example.com",
        ],
    },
    {
        "tool": "browser_click",
        "args": {"label_or_selector": "Login"},
        "phrases": [
            "click the login button in browser",
            "browser click submit",
            "click the accept cookies button",
            "browser click sign in",
        ],
    },
    {
        "tool": "browser_read",
        "args": {},
        "phrases": [
            "read the page text from browser",
            "browser read page",
            "read text from the browser tab",
            "browser read selector body",
        ],
    },
    {
        "tool": "browser_copy",
        "args": {},
        "phrases": [
            "copy the page text",
            "browser copy page content",
            "copy text from browser",
            "browser copy selector main",
        ],
    },
    {
        "tool": "whatsapp_read",
        "args": {},
        "phrases": [
            "read whatsapp messages",
            "whatsapp read latest",
            "read my whatsapp chats",
            "whatsapp read recent messages",
            "read latest whatsapp messages",
            "whatsapp ki latest chat padho",
        ],
    },
    {
        "tool": "youtube_play",
        "args": {"query": "lofi beats"},
        "phrases": [
            "youtube play video URL",
            "play youtube video dQw4w9WgXcQ",
            "youtube play lofi beats",
            "play youtube video for study",
        ],
    },
    {
        "tool": "background_research",
        "args": {"query": "vector databases"},
        "phrases": [
            "background research on vector databases",
            "background research best laptops",
            "research ai news in background",
            "background search remote work tools",
        ],
    },
    {
        "tool": "background_read",
        "args": {"query": "https://example.com/article"},
        "phrases": [
            "background read this URL",
            "background read https://example.com/article",
            "read this page in background",
            "background read the docs",
        ],
    },
    {
        "tool": "vision_explain_screen",
        "args": {},
        "phrases": [
            "explain screen with vision",
            "vision explain this screen",
            "use vision to describe screen",
            "explain the screen visually",
        ],
    },
    {
        "tool": "vision_read_screen",
        "args": {"mode": "ocr"},
        "phrases": [
            "read screen with ocr/vision",
            "vision read screen text",
            "use vision to read the screen",
            "ocr the screen with vision",
        ],
    },
    {
        "tool": "vision_locate",
        "args": {"label": "Export"},
        "phrases": [
            "locate the export button on screen",
            "vision locate the settings icon",
            "locate the login button",
            "vision find the share button",
        ],
    },
    {
        "tool": "document_excel",
        "args": {
            "entry": "milk",
            "customer": "ravi",
            "item": "milk",
            "amount": "50",
        },
        "phrases": [
            "add khata entry for ravi milk 50",
            "document excel entry customer ravi item milk amount 50",
        ],
    },
    {
        "tool": "document_excel",
        "args": {
            "entry": "tea",
            "customer": "amit",
            "item": "tea",
            "amount": "120",
        },
        "phrases": [
            "add khata entry for amit tea 120",
            "document excel entry customer amit item tea amount 120",
        ],
    },
    {
        "tool": "document_excel",
        "args": {
            "entry": "paper",
            "customer": "sonu",
            "item": "paper",
            "amount": "30",
        },
        "phrases": [
            "document excel add entry for sonu paper 30",
            "add khata entry for sonu paper 30",
        ],
    },
    {
        "tool": "undo",
        "args": {},
        "phrases": [
            "undo last khata entry",
            "undo the previous entry",
            "reverse last khata",
            "undo khata entry",
        ],
    },
    {
        "tool": "news_brief",
        "args": {},
        "phrases": [
            "read today's news brief",
            "news brief please",
            "read the morning news",
            "what's in today's news brief",
        ],
    },
    {
        "tool": "respond",
        "args": {"text": "A quick joke: why did the voice command cross the road?"},
        "phrases": [
            "tell me a joke",
            "say something nice",
            "respond with a short answer",
            "tell me a fun fact",
        ],
    },
]


# ---------------------------------------------------------------------------
# Multi-step, typo/slip, and clarification cases
# ---------------------------------------------------------------------------

MULTI_STEP_CASES: list[dict[str, Any]] = [
    {
        "steps": [
            {"tool": "open_website_in_chrome", "args": {"url": "https://mail.google.com"}},
            {"tool": "wait_seconds", "args": {"seconds": 1}},
        ],
        "phrases": [
            "open chrome and go to gmail",
            "open chrome aur gmail kholo",
            "open chrome and open gmail",
        ],
    },
    {
        "steps": [
            {"tool": "open_app", "args": {"app": "VN"}},
            {"tool": "open_app", "args": {"app": "Second Project"}},
        ],
        "phrases": [
            "open vn and open second project",
            "launch vn and open the second project",
            "open VN aur second project kholo",
        ],
    },
    {
        "steps": [
            {"tool": "open_app", "args": {"app": "Notes"}},
            {"tool": "add_reminder", "args": {"title": "Buy milk"}},
        ],
        "phrases": [
            "open notes and add reminder buy milk",
            "open notes aur reminder add karo buy milk",
            "open notes then add reminder buy milk",
        ],
    },
    {
        "steps": [
            {"tool": "open_website_in_chrome", "args": {"url": "https://www.youtube.com"}},
            {"tool": "play_youtube", "args": {"query": "lofi beats"}},
        ],
        "phrases": [
            "open youtube and play lofi beats",
            "open youtube aur lofi beats play karo",
            "open youtube then play lofi beats",
        ],
    },
    {
        "steps": [
            {"tool": "open_website_in_chrome", "args": {"url": "https://example.com"}},
            {"tool": "wait_seconds", "args": {"seconds": 2}},
            {"tool": "browser_fill", "args": {"query": "search", "text": "omnivoice docs"}},
            {"tool": "browser_click", "args": {"label_or_selector": "first result"}},
        ],
        "phrases": [
            "open chrome, search omnivoice docs, and click the first result",
            "open chrome aur omnivoice docs search karo pehla result click karo",
            "open example.com then search omnivoice docs and click first result",
        ],
    },
    {
        "steps": [
            {"tool": "open_app", "args": {"app": "Notes"}},
            {"tool": "read_region", "args": {"region": "Notes document"}},
            {"tool": "clipboard_set", "args": {"text": "notes content"}},
        ],
        "phrases": [
            "open notes, read the title, and copy it",
            "open notes aur padho aur copy karo",
            "open notes then read and copy the content",
        ],
    },
    {
        "steps": [
            {"tool": "fetch_background", "args": {"query": "weather delhi"}},
            {"tool": "wait_seconds", "args": {"seconds": 2}},
        ],
        "phrases": [
            "check delhi weather then wait a bit",
            "check wether delhi and pause",
            "delhi weather check then wait",
        ],
    },
    {
        "steps": [
            {"tool": "browser_search", "args": {"query": "iphone price"}},
            {"tool": "wait_seconds", "args": {"seconds": 1}},
        ],
        "phrases": [
            "check iphone price then wait",
            "serch iphone price and pause",
            "iphone price search then wait",
        ],
    },
    {
        "steps": [
            {"tool": "open_url", "args": {"url": "https://docs.python.org"}},
            {"tool": "browser_read", "args": {}},
        ],
        "phrases": [
            "open python docs then read the page",
            "open docs.python.org and read the page",
            "python docs open then browser read",
        ],
    },
]


TYPO_CASES: list[dict[str, Any]] = [
    {
        "tool": "whatsapp_digest",
        "args": {"query": "important"},
        "phrases": [
            "impotant messages in whatsapp",
            "impotant message aaya kya",
            "impotant chats dekho",
        ],
    },
    {
        "tool": "close_all_tabs",
        "args": {},
        "phrases": [
            "close all taps in chrome",
            "saare taps band karo",
            "close all tap band karo",
        ],
    },
    {
        "tool": "fetch_background",
        "args": {"query": "weather today"},
        "phrases": [
            "what's the wether today",
            "check wether it will rain",
            "wether update please",
        ],
    },
    {
        "tool": "browser_search",
        "args": {"query": "iphone price"},
        "phrases": [
            "check prize of iphone",
            "iphone price kya hai",
            "check iphone prize",
        ],
    },
    {
        "tool": "browser_search",
        "args": {"query": "best pizza"},
        "phrases": [
            "serch google for best pizza",
            "serch best pizza near me",
            "serch google pizza",
        ],
    },
    {
        "tool": "whatsapp_search",
        "args": {"query": "developer"},
        "phrases": [
            "any devaloper update in whatsapp",
            "whatsapp mein devaloper update check karo",
            "devaloper job update dhoondo",
        ],
    },
]


CLARIFY_CASES: list[dict[str, Any]] = [
    {
        "clarify": "Which task do you want me to do?",
        "phrases": [
            "do that",
            "do that now",
            "karo usko",
            "us kaam karo",
            "kar do uska",
        ],
    },
    {
        "clarify": "What should I open?",
        "phrases": [
            "open it",
            "open it now",
            "kholo usko",
            "usko kholo",
            "khol do usko",
        ],
    },
    {
        "clarify": "Which app or file do you mean?",
        "phrases": [
            "fix this",
            "fix this now",
            "isko theek karo",
            "fix kar do",
            "sudhar do",
        ],
    },
    {
        "clarify": "What should I do with it?",
        "phrases": [
            "send it",
            "send it now",
            "bhejo usko",
            "mujhe bhejo",
            "usko bhej do",
        ],
    },
    {
        "clarify": "Which task should I check?",
        "phrases": [
            "check that for me",
            "check that now",
            "check kar do",
            "dekh lo",
            "check karo",
        ],
    },
    {
        "clarify": "What should we do next?",
        "phrases": [
            "what about it",
            "what about it now",
            "uske baad kya karun",
            "ab kya karein",
            "phir kya karein",
        ],
    },
    {
        "clarify": "Which task do you mean?",
        "phrases": [
            "do the thing",
            "kar do na",
            "kuch bhi kar do",
            "jo bhi ho",
            "koi kaam kar do",
        ],
    },
    {
        "clarify": "Which app or file are you referring to?",
        "phrases": [
            "which one",
            "kaunsa",
            "kaun sa",
            "kis ka baat",
            "konsa",
        ],
    },
    {
        "clarify": "What should I do with it?",
        "phrases": [
            "make it so",
            "set karo",
            "arrange karo",
            "tay karo",
            "theek kar do",
        ],
    },
    {
        "clarify": "What should I do next?",
        "phrases": [
            "go ahead",
            "aage badho",
            "chalo kar do",
            "proceed karo",
            "aage badh jao",
        ],
    },
    {
        "clarify": "Do you want me to repeat that?",
        "phrases": [
            "do the same",
            "wahi kar do",
            "same karo",
            "poorcha karo",
            "dobara kar do",
        ],
    },
    {
        "clarify": "How should I handle it?",
        "phrases": [
            "handle it",
            "handle kar do",
            "dekh le",
            "sambhal le",
            "process karo",
        ],
    },
    {
        "clarify": "Should I continue?",
        "phrases": [
            "continue",
            "aage aage",
            "lacao",
            "chalo aage",
            "continue karo",
        ],
    },
    {
        "clarify": "What would you like me to report?",
        "phrases": [
            "let me know",
            "batao",
            "bata dena",
            "update dena",
            "jawab do",
        ],
    },
    {
        "clarify": "I need a little more detail.",
        "phrases": [
            "not sure",
            "samajh nahi aaya",
            "confusion hai",
            "clarify karo",
            "batao kya karna hai",
        ],
    },
]


# ---------------------------------------------------------------------------
# Dataset construction / validation
# ---------------------------------------------------------------------------


def _plan_for(tool: str, args: dict[str, Any]) -> dict[str, Any]:
    return {"steps": [{"tool": tool, "args": args}]}


def _example(
    *,
    system: str,
    user_text: str,
    plan: dict[str, Any],
    frontmost_app: str = "Google Chrome",
    open_apps: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "system": system,
        "user": {
            "current_datetime": datetime.now().astimezone().isoformat(timespec="seconds"),
            "frontmost_app": frontmost_app,
            "open_apps": open_apps or ["Google Chrome", "Notes", "WhatsApp"],
            "user_text": user_text,
        },
        "assistant": plan,
    }


def _context_variant(
    example: dict[str, Any],
    index: int,
) -> dict[str, Any]:
    variant = deepcopy(example)
    variant["user"] = {
        "current_datetime": (
            datetime.now().astimezone() + timedelta(seconds=index + 1)
        ).isoformat(timespec="seconds"),
        "frontmost_app": ["Notes", "Mail", "Slack", "Terminal"][index % 4],
        "open_apps": [
            "Google Chrome",
            "Notes",
            "WhatsApp",
            "Mail",
            "Terminal",
        ][: (index % 5) + 2],
        "user_text": example["user"]["user_text"],
    }
    return variant


def build_examples(system: str) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []

    def add(tool: str, args: dict[str, Any], phrases: list[str]) -> None:
        plan = _plan_for(tool, args)
        for phrase in phrases:
            examples.append(_example(system=system, user_text=phrase, plan=plan))

    for item in TOOL_CASES:
        add(item["tool"], item["args"], item["phrases"])

    for item in MULTI_STEP_CASES:
        plan = {"steps": item["steps"]}
        for phrase in item["phrases"]:
            examples.append(_example(system=system, user_text=phrase, plan=plan))

    for item in TYPO_CASES:
        add(item["tool"], item["args"], item["phrases"])

    for item in CLARIFY_CASES:
        for phrase in item["phrases"]:
            examples.append(
                _example(
                    system=system,
                    user_text=phrase,
                    plan={"clarify": item["clarify"]},
                )
            )

    # Add context/paraphrase variants so the dataset is comfortably above 600
    # without changing the tool semantics.  Keep every base utterance first,
    # then append safe politeness/time wrappers and deduplicate by user_text.
    base_examples = list(examples)
    candidates = list(base_examples)
    for seed in base_examples:
        base = seed["user"]["user_text"]
        texts = [base]
        if "clarify" not in seed["assistant"]:
            texts.extend(
                [
                    f"{base} please",
                    f"please {base}",
                    f"{base} now",
                    f"{base} quickly",
                    f"{base} today",
                    f"{base} right now",
                ]
            )
        for text in texts:
            variant = _context_variant(seed, len(candidates))
            variant["user"]["user_text"] = text
            candidates.append(variant)

    seen: set[str] = set()
    merged: list[dict[str, Any]] = []
    for example in candidates:
        text = example["user"]["user_text"]
        if text in seen:
            continue
        seen.add(text)
        merged.append(example)

    examples = merged[:TARGET_TRAIN]
    while len(examples) < TARGET_TRAIN and base_examples:
        examples.append(
            _context_variant(
                base_examples[len(examples) % len(base_examples)],
                len(examples),
            )
        )
    return examples


def _validate_example(
    example: dict[str, Any],
    system: str,
    *,
    require_tool_coverage: set[str] | None = None,
) -> None:
    assert set(example) == {"system", "user", "assistant"}
    assert example["system"] == system
    assert set(example["user"]) == {
        "current_datetime",
        "frontmost_app",
        "open_apps",
        "user_text",
    }
    assert isinstance(example["user"]["current_datetime"], str)
    assert isinstance(example["user"]["frontmost_app"], str)
    assert isinstance(example["user"]["open_apps"], list)
    assert all(isinstance(app, str) for app in example["user"]["open_apps"])
    assert isinstance(example["user"]["user_text"], str)

    assistant = example["assistant"]
    assert isinstance(assistant, dict)
    if "clarify" in assistant:
        assert set(assistant) == {"clarify"}
        assert isinstance(assistant["clarify"], str) and assistant["clarify"]
        return

    assert set(assistant) == {"steps"}
    validated = tool_registry.validate_plan(assistant)
    assert validated["steps"]
    if require_tool_coverage is not None:
        assert {step["tool"] for step in validated["steps"]} <= require_tool_coverage


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                raise AssertionError(f"{path}:{line_number}: blank line")
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise AssertionError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise TypeError(f"{path}:{line_number}: row is not an object")
            rows.append(row)
    return rows


def main() -> int:
    system = build_system_prompt()
    for name, spec in tool_registry.TOOL_SCHEMAS.items():
        assert name in system, f"system prompt missing tool: {name}"
        assert spec.get("description", "") in system, f"system prompt missing description: {name}"
    assert "STRICT JSON only" in system

    # Fail fast if a hardcoded case references a tool that is no longer live.
    all_tools = set(tool_registry.TOOL_SCHEMAS)
    for item in TOOL_CASES + MULTI_STEP_CASES + TYPO_CASES:
        if "tool" in item:
            assert item["tool"] in all_tools, f"unknown tool in cases: {item['tool']}"
        for step in item.get("steps", []):
            assert step["tool"] in all_tools, f"unknown tool in steps: {step['tool']}"

    train = build_examples(system)
    # Eval is a separate, held-out list.  It is checked against train below.
    eval_examples = _build_eval(system)

    train_texts = {example["user"]["user_text"] for example in train}
    assert len(train_texts) == len(train), "train user_text values are not unique"
    for example in eval_examples:
        eval_text = example["user"]["user_text"]
        assert eval_text not in train_texts, f"eval phrase leaked into train: {eval_text!r}"
        assert not any(eval_text in other for other in train_texts), (
            "eval phrase is a substring of a train phrase: "
            f"{eval_text!r}"
        )
    clarify_train = sum("clarify" in row["assistant"] for row in train)
    assert 70 <= clarify_train <= 80, clarify_train

    assert TRAIN_MIN <= len(train) <= TRAIN_MAX, len(train)
    assert len(eval_examples) == EVAL_COUNT, len(eval_examples)
    assert len({row["user"]["user_text"] for row in eval_examples}) == EVAL_COUNT

    train_tools = {
        step["tool"]
        for example in train
        if "steps" in example["assistant"]
        for step in example["assistant"]["steps"]
    }
    eval_tools = {
        step["tool"]
        for example in eval_examples
        if "steps" in example["assistant"]
        for step in example["assistant"]["steps"]
    }
    assert train_tools == all_tools, sorted(all_tools - train_tools)
    assert eval_tools == all_tools, sorted(all_tools - eval_tools)

    # Validate every line before writing; the written files are re-read below.
    for example in train:
        _validate_example(example, system, require_tool_coverage=all_tools)
    for example in eval_examples:
        _validate_example(example, system, require_tool_coverage=all_tools)

    TRAIN_PATH.parent.mkdir(parents=True, exist_ok=True)
    with TRAIN_PATH.open("w", encoding="utf-8") as handle:
        for example in train:
            handle.write(json.dumps(example, ensure_ascii=False, separators=(",", ":")) + "\n")
    with EVAL_PATH.open("w", encoding="utf-8") as handle:
        for example in eval_examples:
            handle.write(json.dumps(example, ensure_ascii=False, separators=(",", ":")) + "\n")

    # Re-read and validate the actual files, not just in-memory rows.
    train_rows = _read_jsonl(TRAIN_PATH)
    eval_rows = _read_jsonl(EVAL_PATH)
    assert len(train_rows) == len(train)
    assert len(eval_rows) == len(eval_examples)
    train_texts = {row["user"]["user_text"] for row in train_rows}
    for row in eval_rows:
        assert row["user"]["user_text"] not in train_texts

    for row in train_rows:
        _validate_example(row, system, require_tool_coverage=all_tools)
    for row in eval_rows:
        _validate_example(row, system, require_tool_coverage=all_tools)

    train_tools = {
        step["tool"]
        for row in train_rows
        if "steps" in row["assistant"]
        for step in row["assistant"]["steps"]
    }
    missing = sorted(all_tools - train_tools)
    assert not missing, f"tools missing from train: {missing}"

    print(f"wrote {len(train_rows)} train examples to {TRAIN_PATH}")
    print(f"wrote {len(eval_rows)} eval examples to {EVAL_PATH}")
    print(f"train tool coverage: {len(train_tools)}/{len(all_tools)}")
    print(f"eval tool coverage: {len(eval_tools)}/{len(all_tools)}")
    print(f"clarify examples: train={sum('clarify' in r['assistant'] for r in train_rows)} "
          f"eval={sum('clarify' in r['assistant'] for r in eval_rows)}")
    print("all lines are valid JSON; all tool plans use live registry tools/args")
    return 0


def _build_eval(system: str) -> list[dict[str, Any]]:
    """50 held-out phrases; each is distinct from every train user_text."""
    cases: list[dict[str, Any]] = [
        {"tool": "whatsapp_digest", "args": {}, "phrase": "tell me anything important in whatsapp"},
        {"tool": "whatsapp_search", "args": {"query": "developer update"}, "phrase": "check if there is any developer update in whatsapp"},
        {"tool": "close_all_tabs", "args": {}, "phrase": "close all taps in the browser"},
        {"tool": "fetch_background", "args": {"query": "weather delhi"}, "phrase": "what is the wether in delhi"},
        {"tool": "browser_search", "args": {"query": "iphone price"}, "phrase": "check prize of latest iphone"},
        {"tool": "press_hotkey", "args": {"key": "return"}, "phrase": "hit the return key"},
        {"tool": "ui_snapshot", "args": {}, "phrase": "take a ui snapshot"},
        {"tool": "whatsapp_read", "args": {}, "phrase": "read my latest whatsapp chats"},
        {"tool": "play_youtube", "args": {"query": "lofi beats"}, "phrase": "youtube pe lofi beats chal do"},
        {"tool": "whatsapp_send", "args": {"contact": "rita", "message": "bye"}, "phrase": "rita ko bye bhejo"},
        {"tool": "take_screenshot", "args": {"mode": "full"}, "phrase": "screenshot le lo"},
        {"tool": "find_local_images", "args": {"query": "birthday"}, "phrase": "dhoondo birthday images"},
        {"tool": "add_reminder", "args": {"title": "Call mom"}, "phrase": "set a reminder to call mom"},
        {"tool": "list_reminders", "args": {}, "phrase": "show my reminders"},
        {"tool": "schedule_meeting", "args": {"title": "Team sync"}, "phrase": "schedule team sync tomorrow 10am"},
        {"tool": "list_events", "args": {}, "phrase": "what is on my calendar today"},
        {"tool": "add_schedule", "args": {"action_type": "reminder", "message": "check backups", "run_at_iso": "2026-12-22T09:00:00+05:30"}, "phrase": "set a schedule to check backups"},
        {"tool": "list_schedules", "args": {}, "phrase": "list all my schedules"},
        {"tool": "cancel_schedule", "args": {"schedule_id": "daily-standup"}, "phrase": "cancel the daily standup schedule"},
        {"tool": "explain_screen", "args": {}, "phrase": "what is shown on this screen"},
        {"tool": "read_region", "args": {"region": "screen"}, "phrase": "read the text in this area"},
        {"tool": "browser_copy", "args": {}, "phrase": "copy the visible page text"},
        {"tool": "click_ui", "args": {"label": "Settings"}, "phrase": "click settings please"},
        {"tool": "open_url", "args": {"url": "https://docs.python.org"}, "phrase": "open the python docs"},
        {"tool": "browser_read", "args": {}, "phrase": "read the text from the browser page"},
        {"tool": "youtube_search", "args": {"query": "python tutorial"}, "phrase": "find youtube python tutorial"},
        {"tool": "type_text", "args": {"text": "hello"}, "phrase": "type hello into the chat"},
        {"tool": "browser_click", "args": {"label_or_selector": "Submit"}, "phrase": "click the browser submit button"},
        {"tool": "clipboard_set", "args": {"text": "hello"}, "phrase": "copy hello to clipboard"},
        {"tool": "clipboard_get", "args": {}, "phrase": "what does the clipboard contain"},
        {"tool": "undo", "args": {}, "phrase": "undo the previous khata entry"},
        {"tool": "system_control", "args": {"action": "volume_up"}, "phrase": "turn the volume up"},
        {"tool": "close_all_apps", "args": {}, "phrase": "quit every app except the essentials"},
        {"tool": "ui_click", "args": {"label": "Approve"}, "phrase": "ui click the approve button"},
        {"tool": "chrome_js", "args": {"js": "document.title = 'OmniVoice'"}, "phrase": "chrome js change the document title"},
        {"tool": "browser_inspect", "args": {}, "phrase": "inspect the current browser page"},
        {"tool": "browser_fill", "args": {"query": "search", "text": "omnivoice"}, "phrase": "fill the omnivoice search field and submit"},
        {"tool": "youtube_play", "args": {"query": "lofi beats"}, "phrase": "play the youtube video lofi beats"},
        {"tool": "background_research", "args": {"query": "vector databases"}, "phrase": "run background research on vector databases"},
        {"tool": "background_read", "args": {"query": "https://example.com/article"}, "phrase": "read this URL in the background"},
        {"tool": "vision_explain_screen", "args": {}, "phrase": "use vision to explain the screen"},
        {"tool": "vision_read_screen", "args": {"mode": "ocr"}, "phrase": "use vision to read the screen text"},
        {"tool": "vision_locate", "args": {"label": "Export"}, "phrase": "find the export button with vision"},
        {"tool": "close_tab", "args": {}, "phrase": "close the current tab please"},
        {"tool": "document_excel", "args": {"entry": "milk", "customer": "ravi", "item": "milk", "amount": "50"}, "phrase": "enter khata data for ravi milk 50"},
        {
            "steps": [
                {"tool": "news_brief", "args": {}},
                {"tool": "respond", "args": {"text": "Here is your news brief."}},
            ],
            "phrase": "read the news brief and tell me a fun fact",
        },
        # Multi-step held-out phrases.
        {
            "steps": [
                {"tool": "open_website_in_chrome", "args": {"url": "https://mail.google.com"}},
                {"tool": "wait_seconds", "args": {"seconds": 1}},
            ],
            "phrase": "open chrome then go to gmail",
        },
        {
            "steps": [
                {"tool": "open_app", "args": {"app": "VN"}},
                {"tool": "open_app", "args": {"app": "Second Project"}},
            ],
            "phrase": "open VN then open the second project",
        },
        # Clarification held-out phrases.
        {"clarify": "Which task do you want me to do?", "phrase": "do that for me"},
        {"clarify": "What should I open?", "phrase": "open that for me"},
    ]
    assert len(cases) == EVAL_COUNT, len(cases)

    examples: list[dict[str, Any]] = []
    for item in cases:
        if "steps" in item:
            plan = {"steps": item["steps"]}
        elif "clarify" in item:
            plan = {"clarify": item["clarify"]}
        else:
            plan = _plan_for(item["tool"], item["args"])
        examples.append(_example(system=system, user_text=item["phrase"], plan=plan))
    return examples


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (AssertionError, TypeError) as exc:
        print(f"validation failed: {exc}", file=sys.stderr)
        raise SystemExit(1)