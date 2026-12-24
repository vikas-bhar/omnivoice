"""Python bridge to the agent brain: Baton parsing + the Part 1 privacy vault.

The Rust core in ``omnivoice-core`` remains the reference implementation. This
module gives the Python app the same behaviour without requiring the compiled
binary: it keeps the Part 1 schema (``privacy_vault``, ``learned_corrections``)
in a local SQLite file and implements the parser, alias resolution and
mid-stream correction rules the Rust side uses.

If a compiled ``omnivoice-core`` binary is available (on PATH or via the
``OMNIVOICE_CORE_BIN`` environment variable) the bridge asks it to parse and
falls back to the Python engine on any failure. The binary speaks a small JSON
protocol: ``<binary> --omnivoice-bridge parse`` with the payload on stdin and
the Baton dict on stdout. Part 1 ships a library, not a CLI, so the Python path
is the default.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import socket
import sqlite3
import subprocess
import time
import urllib.request
from copy import deepcopy
from datetime import date, datetime, timedelta
from datetime import time as dtime
from pathlib import Path
from typing import Any, Optional

from omnivoice_py import tool_registry
from omnivoice_py.learned_shortcuts import LearnedShortcutStore, normalize_command
from omnivoice_py.local_llm import ensure_local_llm, should_manage_local_llm
from omnivoice_py.resource_governor import GOVERNOR, governed_stage

DEFAULT_ALIASES = (
    ("shop gst", "29ABCDE1234F1Z5"),
    ("my upi", "kirana@okaxis"),
    ("shop address", "14 Main Bazaar"),
)
DEFAULT_PLANNER_URL = "http://127.0.0.1:8080/v1/chat/completions"
DEFAULT_PLANNER_MODEL = "llama3"
MODEL_GOVERNOR = GOVERNOR

# Number words, mirroring the Rust normaliser so both engines agree.
ONES = {
    "ek": 1, "do": 2, "teen": 3, "char": 4, "chaar": 4, "paanch": 5,
    "chhe": 6, "chhah": 6, "saat": 7, "sat": 7, "aath": 8, "ath": 8,
    "nau": 9, "nav": 9, "das": 10,
    "gyarah": 11, "gyaar": 11, "baarah": 12, "baar": 12, "terah": 13,
    "chaudah": 14, "pandrah": 15, "solah": 16, "satrah": 17, "atharah": 18,
    "unnees": 19, "unnis": 19,
    "bees": 20, "bis": 20,
    "tiis": 30, "tis": 30,
    "chalees": 40, "pachas": 50, "pichhass": 50,
    "satta": 60, "saatta": 60, "sattaar": 70, "sattawan": 70,
    "asi": 80, "nave": 90,
}

SCALES = {
    "sau": 100,
    "hazaar": 1000,
    "hazara": 1000,
    "lakh": 100000,
    "karor": 10000000,
}

SCALE_ALIASES = {"hazār": 1000, "lākh": 100000}

FILLERS = (
    "haan bhai",
    "haan bhaiya",
    "ek minute",
    "ek min",
    "woh",
    "actually",
    "toh",
)

NUMBER_WORDS = set(ONES) | set(SCALES) | set(SCALE_ALIASES)

VERB_WORDS = (
    "udhaar", "udaar", "khata", "khate", "ledger", "likho", "karo", "karna",
    "de", "do", "batao", "bataiye", "add",
)

CORRECTION_VERBS = ("likho", "kar", "karo", "de", "do", "update", "bada", "chhota", "naya")

# Tokens that make up an ambiguous command: action verbs, pronouns and discourse
# particles, with NO content noun/target ("karo", "do it", "open karo", "batao").
# Any token outside these sets (a real noun, name, or query) means the command
# has a target and is not ambiguous.
_AMBIGUOUS_VERBS = frozenset({
    "karo", "kare", "karna", "kar", "kardo", "batao", "bataiye", "bolo", "bol",
    "de", "do", "dedo", "dido", "open", "kholo", "kholiye", "kholdo", "play",
    "chalo", "bhejo", "bhej", "likho", "likh", "type", "dikhao", "dekho",
    "samjho", "kya", "kuch", "thoda", "thodi", "bahut", "zyada", "kam", "zor",
})
_AMBIGUOUS_PARTICLES = frozenset({
    "it", "us", "them", "usko", "ye", "wo", "woh", "wohi", "is", "isko", "unko",
    "toh", "actually", "haan", "bhai", "bhaiya", "ni", "nahi", "mat", "please",
    "pls", "aur", "ya", "yaani", "matlab", "sir", "boss", "the", "a", "ek",
    "ab", "hi", "ko", "se", "mein", "mujhe", "mere", "mera", "tera", "teri",
})


def _is_ambiguous(text: str) -> bool:
    """True when the utterance is a bare command/filler with no actionable
    target (e.g. "karo", "do it", "open karo", "batao") and so is ambiguous.

    Random tokens that match none of the sets (e.g. "asdf qwer") are not
    ambiguous — they fall through to the normal low-confidence handling.
    """
    tokens = [token for token in re.findall(r"[a-z0-9]+", (text or "").lower()) if token]
    if not tokens:
        return False
    has_verb = False
    for token in tokens:
        if token in _AMBIGUOUS_VERBS:
            has_verb = True
        elif token in _AMBIGUOUS_PARTICLES:
            continue
        else:
            # A content word (noun/name/query) -> the command has a target.
            return False
    return has_verb


_GENERIC_CLARIFY_PHRASES = frozenset({
    "karo",
    "karo na",
    "karo kuch",
    "do it",
    "do that",
    "open karo",
    "batao",
    "batao kya",
    "kholo karo",
    "bhejo",
    "bhej do",
})


def _is_generic_clarify(text: str) -> bool:
    """True for bare filler commands that have no target and no tool to infer.

    Generic requests are exempt from the LLM planner because there is genuinely
    nothing to resolve; everything else still gets the planner fallback.
    """
    tokens = " ".join(re.findall(r"[a-z0-9]+", (text or "").lower()))
    return tokens in _GENERIC_CLARIFY_PHRASES


def _is_reminder_ask_text(text: str) -> bool:
    """True for natural reminder phrasings that the planner should also see."""
    lowered = (text or "").lower()
    return bool(
        re.search(
            r"\b(?:tell me|remind me|yaad dila|yaad dilao|yaad dil dena|"
            r"yaad dilao dena|mujhe yaad)\b.*"
            r"\b(?:next day|tomorrow|kal|after)\b",
            lowered,
        )
    )


def _is_planner_candidate(text: str) -> bool:
    """Commands where the LLM plan is preferred over a narrow regex shim.

    This keeps natural multi-step/reminder phrasing on the validated tool
    planner when an LLM is configured, while still falling back to the shim if
    the model cannot produce a valid plan.
    """
    lowered = _normalise_voice_slip(text or "").lower()
    if _is_multi_clause(lowered) or _is_hinglish_command(lowered):
        return True
    if _is_youtube_play_request(lowered):
        return True
    if re.search(r"\bclose\b.*\btabs?\b", lowered) and re.search(
        r"\b(?:all|saare|every)\b", lowered
    ):
        return True
    return bool(_is_reminder_ask_text(lowered))


def _low_confidence_clarification(text: str) -> dict[str, Any]:
    """A clarification explicitly flagged as blocked by low plan confidence."""
    intent = _clarification_intent(text)
    intent["reason"] = "low_confidence"
    intent["blocked"] = True
    return intent


def _clarification_intent(text: str) -> dict[str, Any]:
    """A clarification prompt for ambiguous/low-clarity commands.

    Returns a Baton-style intent with action_domain ``"clarify"`` and a brief,
    direct question (plus question/needs_clarification flags) so the app/Swift
    UI can highlight it and let the user reply instead of guessing a bogus
    target or firing a voice-retry.
    """
    question = (
        "Kya karna hai? Jaise: 'open Notes', 'ek song play karo', "
        "ya 'abhishek ko hey message bhejo'."
    )
    return {
        "action_domain": "clarify",
        "target": "",
        "parameters": {},
        "confidence": 0.75,
        "requires_confirmation": False,
        "summary": question,
        "question": question,
        "needs_clarification": True,
        "clarification": True,
        "needs_confirmation": True,
        "clarification_reason": "ambiguous",
    }


# Recognised command/action tokens: used to tell a real (if unclear) command
# attempt apart from random garbage in the low-confidence non-plan path.
_COMMAND_HINTS = frozenset({
    "open", "kholo", "khol", "karo", "karna", "kar", "do", "play", "type", "likh",
    "likho", "bhejo", "bhej", "send", "click", "set", "volume", "brightness",
    "wifi", "bluetooth", "timer", "alarm", "khata", "udhaar", "udaar", "ledger",
    "search", "youtube", "chrome", "notes", "music", "whatsapp", "email",
    "message", "file", "folder", "screen", "tab", "reload", "close", "screenshot",
    "translate", "calculate", "turn", "increase", "decrease", "thing",
})


def _looks_like_command_attempt(text: str) -> bool:
    """True when the utterance contains a command/action token (verb or common
    app/entity). Random garbage like "asdf qwer zzzz" has none -> False, so the
    low-confidence path can still block it as a safety net."""
    tokens = set(re.findall(r"[a-z0-9]+", (text or "").lower()))
    return bool(tokens & _COMMAND_HINTS)


def _is_number_word(word: str) -> bool:
    key = word.lower()
    return key.isdigit() or key in NUMBER_WORDS


def _number_value(words: list[str]) -> int:
    """Sum Hinglish number words, honouring sau/hazaar/lakh/karor."""
    total = 0
    current = 0
    for word in words:
        key = word.lower()
        if key.isdigit():
            current += int(key)
        elif key in ONES:
            current += ONES[key]
        elif key in SCALES:
            current *= SCALES[key]
        elif key in SCALE_ALIASES:
            current *= SCALE_ALIASES[key]
        else:
            continue
    return total + current


def _normalise_number_words(text: str) -> str:
    """Replace Hinglish number phrases with digits (char sau bees -> 420)."""
    words = [word for word in re.split(r"\s+", text.strip()) if word]
    output: list[str] = []
    index = 0
    while index < len(words):
        matched = False
        # Longest first: "char sau bees" must beat "char sau" and "char".
        for length in (3, 2, 1):
            chunk = words[index:index + length]
            if len(chunk) < length or not chunk:
                continue
            if not all(_is_number_word(part) for part in chunk):
                continue
            value = _number_value(chunk)
            if value > 0:
                output.append(str(value))
                index += length
                matched = True
                break
        if matched:
            continue
        output.append(words[index])
        index += 1
    return " ".join(output)


def _normalise_hinglish(raw: str) -> str:
    """Strip fillers, then convert number words to digits."""
    words = [word for word in re.split(r"\s+", (raw or "").strip()) if word]
    cleaned: list[str] = []
    index = 0
    while index < len(words):
        lowered = [word.lower() for word in words[index:index + 3]]
        for filler in FILLERS:
            parts = filler.split()
            if lowered[: len(parts)] == parts:
                index += len(parts)
                break
        else:
            cleaned.append(words[index])
            index += 1
    return _normalise_number_words(" ".join(cleaned))


_RESEARCH_FILLER_WORDS = (
    "background",
    "me",
    "mein",
    "ka",
    "ki",
    "ke",
    "kya",
    "ha",
    "hai",
    "haan",
    "summary",
    "summarize",
    "summarise",
    "batao",
    "bataiye",
    "bataye",
    "search",
    "karo",
    "kardo",
    "karna",
)
_MUSIC_CONTEXT_RE = re.compile(
    r"\b(?:song|songs|music|playlist|artist|album|lyrics)\b", re.IGNORECASE
)
_QUOTED_RE = re.compile(r'"[^"\n]*"|\'[^\'\n]*\'|`[^`\n]*`')
_PLACEHOLDER_START = "\ue000"
_PLACEHOLDER_END = "\ue001"


def _stash_quoted(text: str) -> tuple[str, list[str]]:
    """Replace quoted spans with private placeholders so cleanup skips them."""
    quoted: list[str] = []

    def stash(match: re.Match[str]) -> str:
        quoted.append(match.group(0))
        return f"{_PLACEHOLDER_START}{len(quoted) - 1}{_PLACEHOLDER_END}"

    return _QUOTED_RE.sub(stash, text), quoted


def _restore_quoted(text: str, quoted: list[str]) -> str:
    def restore(match: re.Match[str]) -> str:
        index = int(match.group(1))
        return quoted[index] if index < len(quoted) else match.group(0)

    return re.sub(
        re.escape(_PLACEHOLDER_START) + r"(\d+)" + re.escape(_PLACEHOLDER_END),
        restore,
        text,
    )


def _clean_research_query(query: str, *, protect_music: bool = True) -> str:
    """Remove Hinglish/request fillers and fix ``prize`` -> ``price``.

    Quoted spans (and music-related queries) are left alone so song titles and
    quoted phrases are not mangled. Used by both background research and web
    search query construction.
    """
    raw = (query or "").strip()
    if not raw:
        return ""
    protected, quoted = _stash_quoted(raw)
    music = bool(_MUSIC_CONTEXT_RE.search(protected))
    if music and protect_music:
        cleaned = protected
    else:
        words = "|".join(
            re.escape(word) for word in sorted(_RESEARCH_FILLER_WORDS, key=len, reverse=True)
        )
        cleaned = re.sub(rf"\b(?:{words})\b", " ", protected, flags=re.IGNORECASE)
        cleaned = re.sub(r"\bprize\b", "price", cleaned, flags=re.IGNORECASE)
    cleaned = _restore_quoted(cleaned, quoted)
    return re.sub(r"\s+", " ", cleaned).strip(" ?.,;:")


def _replace_impotant(match: re.Match[str]) -> str:
    word = match.group(0)
    if word.isupper():
        return "IMPORTANT"
    if word.istitle():
        return "Important"
    return "important"


_VOICE_SLIP_PATTERNS = (
    (re.compile(r"\bwhat(?:'s| is)?\s+up\b", re.IGNORECASE), "whatsapp"),
    (re.compile(r"\bwhat\s+app\b", re.IGNORECASE), "whatsapp"),
    (re.compile(r"\bwhats\s+app\b", re.IGNORECASE), "whatsapp"),
    (re.compile(r"\byou\s+tube\b", re.IGNORECASE), "youtube"),
    (re.compile(r"\byo\s+tube\b", re.IGNORECASE), "youtube"),
    (re.compile(r"\butube\b", re.IGNORECASE), "youtube"),
    # Voice slips that Whisper frequently produces for short words.
    (re.compile(r"\bimpotant\b", re.IGNORECASE), _replace_impotant),
    # Whisper frequently drops a syllable in short imperative verbs.
    (re.compile(r"\bopn\b", re.IGNORECASE), "open"),
    (re.compile(r"\bply\b", re.IGNORECASE), "play"),
    (re.compile(r"\bserch\b", re.IGNORECASE), "search"),
    (re.compile(r"\bsnd\b", re.IGNORECASE), "send"),
    # These forms are still commands, but keep the existing "khol do" /
    # "bhej do" spellings intact rather than rewriting the auxiliary.
    (re.compile(r"\bkhol\b(?![\s]*(?:do|kar(?:\s*do)?)\b)", re.IGNORECASE), "kholo"),
    (re.compile(r"\bbhej\b(?![\s]*(?:do|na|ke)\b)", re.IGNORECASE), "bhejo"),
)

# "ja ka" is the contact name Jake, but it is also a YouTube filler in
# "chrome ja ka youtube mein ...". Only rewrite it when it is not followed by
# that playback context, so the common filler keeps working.
_JA_KA_PATTERN = re.compile(
    r"\bja\s+ka\b(?!\s+(?:youtube|mein|song|music|video|chrome)\b)",
    re.IGNORECASE,
)

# Fillers that Whisper often inserts between "whatsapp" and the contact name.
# Longer variants must precede their prefixes ("mein" before "me").
_WHATSAPP_LEAD_FILLER_RE = re.compile(
    r"^(?P<whatsapp>whatsapp)\b\s*"
    r"(?:(?:kholo|kholiye|open|lao|chalo|khol\s+do)\b\s*)?"
    r"(?:(?:or|aur|and|then|phir)\b\s*)?"
    r"(?P<fillers>(?:mein|me|pe|par|pa|on|in|to|or|aur)\b\s*)+",
    re.IGNORECASE,
)


def _strip_whatsapp_lead_fillers(text: str) -> str:
    """Drop optional kholo/conjunction and leading prepositions after WhatsApp."""
    return _WHATSAPP_LEAD_FILLER_RE.sub(r"\g<whatsapp> ", text, count=1)


def _normalise_voice_slip(raw: str) -> str:
    """Fix common Whisper Hinglish slips before intent parsing.

    Whisper often splits WhatsApp as "what's up"/"what app", YouTube as
    "you tube", and the contact name Jake as "ja ka". These are cheap,
    deterministic replacements so the fast/shim paths see the intended words.
    """
    text = raw or ""
    for pattern, replacement in _VOICE_SLIP_PATTERNS:
        text = pattern.sub(replacement, text)
    text = re.sub(r"\btaps\b", "tabs", text, flags=re.IGNORECASE)
    # "close/new/switch tap" is singular; "all taps" already became tabs.
    text = re.sub(
        r"\b(close|new|switch|all)\s+tap\b",
        r"\1 tab",
        text,
        flags=re.IGNORECASE,
    )
    text = _JA_KA_PATTERN.sub("jake", text)
    return re.sub(r"\s+", " ", text).strip()


def _numbers(text: str) -> list[str]:
    return re.findall(r"\d+", text or "")


def _first_number(text: str) -> Optional[str]:
    found = _numbers(text)
    return found[0] if found else None


def _contains_any(text: str, needles: tuple[str, ...]) -> bool:
    return any(needle in text for needle in needles)


#: Canonical macOS app names for the Speed-1 "open <known app>" fast path.
_FAST_APPS = {
    "safari": "Safari",
    "chrome": "Google Chrome",
    "google chrome": "Google Chrome",
    "firefox": "Firefox",
    "edge": "Microsoft Edge",
    "microsoft edge": "Microsoft Edge",
    "notes": "Notes",
    "reminders": "Reminders",
    "reminder": "Reminders",
    "mail": "Mail",
    "messages": "Messages",
    "music": "Music",
    "podcasts": "Podcasts",
    "photos": "Photos",
    "calendar": "Calendar",
    "terminal": "Terminal",
    "iterm": "iTerm",
    "system settings": "System Settings",
    "settings": "System Settings",
    "spotlight": "Spotlight",
    "finder": "Finder",
    "files": "Finder",
    "calculator": "Calculator",
    "maps": "Maps",
    "compass": "Compass",
    "whatsapp": "WhatsApp",
    "slack": "Slack",
    "discord": "Discord",
    "spotify": "Spotify",
    "vlc": "VLC",
    "visual studio code": "Visual Studio Code",
    "code": "Visual Studio Code",
    "xcode": "Xcode",
    "launchpad": "Launchpad",
    "siri": "Siri",
}


_WHATSAPP_TOPIC_SPECIFIC_RE = re.compile(
    r"\b(?:job|jobs|hiring|intern|interns|internship|internships|role|roles|opening|openings|"
    r"developer|developers|referral|referrals|update|updates)\b",
    re.IGNORECASE,
)
_WHATSAPP_TOPIC_GENERIC_RE = re.compile(
    r"\b(?:search|find|check\s+if|any)\b",
    re.IGNORECASE,
)
_WHATSAPP_SEND_RE = re.compile(
    r"\b(?:bhejo|bhej\s*do|bhejna|send\s*(?:karo|kar\s*do|na)|send|bolo)\b",
    re.IGNORECASE,
)


def _whatsapp_topic_search_query(normalised: str, lowered: str) -> Optional[str]:
    """Return a WhatsApp search keyword when the query names a topic/marker.

    A specific topic wins over generic search words.  If only a generic marker
    (``search``/``find``/``check if``/``any``) is present, search WhatsApp
    itself rather than silently returning the unread digest.
    """
    if not re.search(r"\bwhatsapp\b", lowered):
        return None
    if _WHATSAPP_SEND_RE.search(lowered):
        return None
    specific = list(_WHATSAPP_TOPIC_SPECIFIC_RE.finditer(lowered))
    if specific:
        return specific[0].group(0)
    if _WHATSAPP_TOPIC_GENERIC_RE.search(lowered):
        return "whatsapp"
    return None


def _whatsapp_digest_phrase(normalised: str, lowered: str) -> Optional[str]:
    """Return a reason when this is a general/unread/important WhatsApp read.

    These phrases must never be treated as a topic search merely because they
    contain ``any``/``check``/``messages``.  A specific topic such as
    ``job``/``hiring`` still wins elsewhere in the parser.
    """
    if not re.search(r"\bwhatsapp\b", lowered):
        return None
    if re.search(r"\b(?:any|some|tell|show)\s+important\b", lowered):
        return "important"
    if re.search(r"\banything\s+important\b", lowered):
        return "important"
    if re.search(
        r"\bimportant\s+(?:messages?|msgs?|chats?|notifications?|alerts?|conversations?)\b",
        lowered,
    ):
        return "important"
    if re.search(r"\bunread\b", lowered):
        return "unread"
    if re.search(r"\bkuch\s+important\b", lowered):
        return "important"
    if re.search(r"\btell\s+any\b", lowered) and re.search(r"\bimportant\b", lowered):
        return "important"
    return None


class BrainBridge:
    """Parses a spoken/written command into a Baton-compatible dict."""

    def __init__(
        self,
        data_dir: Path,
        binary: Optional[str] = None,
        db_name: str = "omnivoice_memory.db",
        use_rust: bool = True,
        llm_url: Optional[str] = None,
        remote: Optional[Any] = None,
        planner_url: Optional[str] = None,
        planner_api_key: Optional[str] = None,
        planner_model: Optional[str] = None,
        shortcuts: Optional[LearnedShortcutStore] = None,
    ):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.data_dir / db_name
        self.cli_path = self._resolve_cli(binary)
        self.use_rust = use_rust
        self.llm_url = (llm_url or os.environ.get("OMNIVOICE_LLM_URL") or "").strip() or None
        self.remote = remote
        # Planner endpoint is intentionally separate from the speech/LLM URL:
        # it is text-only and may be pointed at any OpenAI-compatible server.
        self.planner_url = (
            planner_url
            or os.environ.get("OMNIVOICE_PLANNER_URL")
            or self.llm_url
            or DEFAULT_PLANNER_URL
        ).strip()
        self.planner_api_key = (
            planner_api_key
            or os.environ.get("OMNIVOICE_PLANNER_API_KEY")
            or ""
        ).strip()
        self.planner_model = (
            planner_model
            or os.environ.get("OMNIVOICE_PLANNER_MODEL")
            or os.environ.get("OMNIVOICE_LLM_MODEL")
            or DEFAULT_PLANNER_MODEL
        ).strip()
        # True when the user/app explicitly opted into the planner override or
        # supplied an LLM endpoint.  With neither, keep the deterministic speed
        # paths rather than launching a local server for every bare command.
        self.planner_override = bool(
            planner_url
            or os.environ.get("OMNIVOICE_PLANNER_URL")
            or self.llm_url
        )
        self.planner_explicit = bool(
            planner_url
            or os.environ.get("OMNIVOICE_PLANNER_URL")
        )
        self.shortcuts = shortcuts or LearnedShortcutStore(
            self.data_dir / "learned_shortcuts.json"
        )
        self.last_command = ""
        self._planner_last_command = ""
        self._default_planner_checked = False
        self._default_planner_available = False
        self.last_backend = "python"
        self._init_db()

    # ---------------------------------------------------------------- storage

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS privacy_vault ("
                "alias TEXT PRIMARY KEY, real_value TEXT NOT NULL)"
            )
            conn.execute(
                "CREATE TABLE IF NOT EXISTS learned_corrections ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "utterance TEXT NOT NULL, "
                "corrected_json TEXT NOT NULL, "
                "created_at INTEGER NOT NULL)"
            )
            for alias, value in DEFAULT_ALIASES:
                conn.execute(
                    "INSERT OR IGNORE INTO privacy_vault (alias, real_value) VALUES (?, ?)",
                    (alias, value),
                )
            conn.commit()

    @staticmethod
    def _resolve_cli(binary: Optional[str]) -> Optional[str]:
        """Locate the compiled CLI, or return None to use the Python engine."""
        candidates: list[str] = []
        if binary:
            candidates.append(binary)
        env = os.environ.get("OMNIVOICE_CORE_CLI")
        if env:
            candidates.append(env)
        repo_root = Path(__file__).resolve().parent.parent
        candidates.extend(
            [
                repo_root / "omnivoice-core" / "target" / "release" / "omnivoice_cli",
                repo_root / "omnivoice-core" / "target" / "release" / "omnivoice_cli.exe",
                repo_root / "omnivoice-core" / "target" / "debug" / "omnivoice_cli",
            ]
        )
        on_path = shutil.which("omnivoice_cli")
        if on_path:
            candidates.append(on_path)
        for candidate in candidates:
            if candidate and (Path(candidate).is_file() or shutil.which(candidate)):
                return str(candidate)
        return None

    # ------------------------------------------------------------------ vault

    def _load_aliases(self) -> list[tuple[str, str]]:
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute("SELECT alias, real_value FROM privacy_vault").fetchall()
        return sorted(
            ((str(alias), str(value)) for alias, value in rows),
            key=lambda row: len(row[0]),
            reverse=True,
        )

    def resolve_aliases(self, text: str) -> tuple[str, list[str]]:
        """Replace vault aliases with their real values; return (text, matched)."""
        if not text:
            return "", []
        aliases = self._load_aliases()
        resolved = text
        matched: list[str] = []
        for alias, value in aliases:
            if any(alias.lower() == item.lower() for item in matched):
                continue
            pattern = re.compile(
                r"(?<![A-Za-z0-9])" + re.escape(alias) + r"(?![A-Za-z0-9])",
                re.IGNORECASE,
            )
            if pattern.search(resolved):
                resolved = pattern.sub(value, resolved)
                matched.append(alias)
        return resolved, matched

    # ------------------------------------------------------------------- parse

    def parse_command(
        self,
        raw_text: str,
        visible_buttons: Optional[list[str]] = None,
        area_name: str = "Jammu",
    ) -> dict[str, Any]:
        """Turn a command into a Baton-compatible dict.

        Routes through the compiled ``omnivoice_cli`` when it is available and
        falls back to the built-in Python engine.
        """
        original_text = raw_text or ""
        raw_text = _normalise_voice_slip(raw_text or "")
        # Learned shortcuts are exact, normalized matches and run before any
        # LLM/planner work.  The app also checks its cache before parsing; this
        # keeps direct BrainBridge/test use equally fast.
        self._planner_last_command = self.last_command
        self.last_command = original_text
        shortcut = self.shortcuts.lookup(normalize_command(original_text))
        if shortcut is not None:
            intent = shortcut.get("intent") or shortcut.get("action_specs")
            if isinstance(intent, dict):
                intent = dict(intent)
                intent["learned_shortcut"] = True
                self.last_backend = "learned-shortcut"
                return intent
            if isinstance(intent, list) and intent:
                first = dict(intent[0])
                first["learned_shortcut"] = True
                self.last_backend = "learned-shortcut"
                return first
        shim = self._pre_parse(raw_text, visible_buttons)
        multi = _is_multi_clause(raw_text or "")
        # A partial single-step shim must not win for multi-clause input when
        # the LLM is available — let it build the full ordered plan. Likewise a
        # low-confidence/unknown rule match defers to the LLM instead of being
        # returned as a confident single step.
        hinglish = _is_hinglish_command(raw_text or "")
        play_request = _is_youtube_play_request(raw_text or "")
        planning = multi or hinglish or play_request
        # A strong deterministic WhatsApp send wins over a generic LLM plan;
        # otherwise the planner is allowed to handle the utterance.
        if (
            shim is not None
            and shim.get("action_domain") == "whatsapp_send"
            and float(shim.get("confidence", 1.0)) >= 0.80
            and not os.environ.get("OMNIVOICE_PLANNER_URL")
        ):
            self.last_backend = "python-shim"
            return shim
        planner: Optional[dict[str, Any]] = None
        if self._should_planner_first(raw_text, shim, planning, visible_buttons):
            planner = self._tool_planner(original_text, visible_buttons, area_name)
            if planner is not None:
                self.last_backend = (
                    "llm" if planner.get("legacy_plan") else "tool_planner"
                )
                return planner
        # Ambiguous / low-clarity (a command verb or filler with no actionable
        # target, e.g. "karo", "do it", "open karo"): ask a clarification
        # question instead of guessing a bogus target or voice-retrying. Fast
        # path — no LLM, no Rust, no bogus "respond" fallback.
        if _is_ambiguous(raw_text) and not planning:
            self.last_backend = "clarify"
            return _clarification_intent(raw_text)
        # Speed-1: instant OS/direct commands never reach llama-server (or the
        # Rust CLI). They are deterministic and should stay under ~100ms.
        if not planning and not (
            self.llm_url and _is_planner_candidate(raw_text)
        ):
            fast = self._fast_path_intent(raw_text)
            if fast is not None:
                self.last_backend = "fast"
                return fast
        use_shim = shim is not None and not (
            self.llm_url and (planning or _is_planner_candidate(raw_text))
        )
        if use_shim and self.llm_url and _is_weak_rule(shim):
            use_shim = False
        if use_shim:
            self.last_backend = "python-shim"
            return shim
        # Optional local-LLM front-end. A timeout, connection error, or
        # unparseable reply yields None. When the command already matches a
        # deterministic handler, prefer it: the compiled CLI's default (a low
        # confidence "respond") otherwise surfaces as a spurious voice-retry.
        if self.llm_url:
            # (a) Clear, simple commands the deterministic engine handles well
            # (and that need no multi-step planning) run on the fast local path:
            # skip the LLM rather than planning needlessly. Ambiguous (handled
            # above), planning (multi/hinglish/play), commands with visible UI
            # buttons (the LLM prompt must include them) and deterministic-
            # unhandled clear commands still fall through to the LLM below.
            if not planning and shim is None and not visible_buttons:
                det = self._parse_python(raw_text, visible_buttons, area_name)
                if (
                    det is not None
                    and not det.get("steps")
                    and det.get("action_domain") != "respond"
                    and float(det.get("confidence", 0.0)) >= 0.80
                ):
                    self.last_backend = "python"
                    return det
            # A deterministic WhatsApp send beats an LLM plan that only opens
            # apps/types text; if the model does propose a real whatsapp_send
            # plan, accept it.  This keeps "whatsapp or ..." routing stable while
            # still allowing the planner to handle modern WhatsApp phrasings.
            if (
                shim is not None
                and shim.get("action_domain") == "whatsapp_send"
                and not _is_weak_rule(shim)
            ):
                whatsapp_planner = self._tool_planner(
                    original_text, visible_buttons, area_name
                )
                if whatsapp_planner is not None and any(
                    step.get("action_domain") == "whatsapp_send"
                    for step in whatsapp_planner.get("steps") or []
                ):
                    self.last_backend = (
                        "llm"
                        if whatsapp_planner.get("legacy_plan")
                        else "tool_planner"
                    )
                    return whatsapp_planner
                self.last_backend = "python-shim"
                return shim
            # Playback requests are model-shaped even when a regex shim exists;
            # route them to the LLM first so an LLM URL is always honored.
            if play_request:
                legacy = self._llm_intent(original_text, visible_buttons, area_name)
                if legacy is not None and not _is_weak_rule(legacy):
                    self.last_backend = "llm"
                    return legacy
            # Tool-calling planner: validate every tool/arg before execution.
            planner = self._tool_planner(original_text, visible_buttons, area_name)
            if planner is not None:
                self.last_backend = (
                    "llm" if planner.get("legacy_plan") else "tool_planner"
                )
                return planner
            intent = self._llm_intent(raw_text, visible_buttons, area_name)
            if intent is not None:
                # The LLM planner can only emit its 12 primitives (no
                # send_whatsapp), so for a command that deterministically is a
                # WhatsApp send its plan would open/type instead of messaging.
                # Trust the deterministic handler in that case — and also when
                # the LLM's send is wrong or low-confidence. Only a correct,
                # confident send overrides the deterministic handler.
                if (
                    shim is not None
                    and shim.get("action_domain") == "whatsapp_send"
                    and not _is_weak_rule(shim)
                    and not (
                        _intent_is_matching_whatsapp_send(intent, shim)
                        and not _is_weak_rule(intent)
                    )
                ):
                    self.last_backend = "python-shim"
                    return shim
                self.last_backend = "llm"
                return intent
            # LLM failed / timed out / unparseable -> deterministic shim (if
            # strong), not the Rust default respond / voice-retry.
            if shim is not None and not _is_weak_rule(shim):
                self.last_backend = "python-shim"
                return shim
            if (
                self.llm_url
                and not planning
                and shim is None
                and planner is None
                and intent is None
            ):
                # The model answered but no validated tool fit, or the LLM is
                # unavailable and there is no deterministic handler.  Clarify
                # rather than executing a guessed/respond fallback.
                self.last_backend = "clarify"
                return _clarification_intent(raw_text)
        if self.use_rust and self.cli_path:
            intent = self._parse_with_cli(raw_text, visible_buttons, area_name)
            if intent is not None:
                self.last_backend = "rust"
                return intent
        self.last_backend = "python"
        return self._parse_python(raw_text, visible_buttons)

    def _local_planner_listening(self) -> bool:
        """Whether the default local :8080 endpoint is currently listening.

        This keeps the deterministic fast paths fast when no planner/LLM is
        configured, while still making the documented :8080 default active when
        the user has started the local planner.
        """
        if self._default_planner_checked:
            return self._default_planner_available
        self._default_planner_checked = True
        try:
            with socket.create_connection(("127.0.0.1", 8080), timeout=0.25):
                self._default_planner_available = True
        except OSError:
            self._default_planner_available = False
        return self._default_planner_available

    def _should_planner_first(
        self,
        raw_text: str,
        shim: Optional[dict[str, Any]],
        planning: bool,
        visible_buttons: Optional[list[str]],
    ) -> bool:
        """Use the planner for ambiguous/free-form commands when configured."""
        if not self.planner_explicit:
            if self.llm_url:
                return False
            return self._local_planner_listening()
        if (
            planning
            and shim is not None
            and shim.get("action_domain") == "whatsapp_send"
            and float(shim.get("confidence", 1.0)) >= 0.80
        ):
            # Deterministic WhatsApp send should beat a generic LLM plan even
            # for a multi-clause "whatsapp or ..." utterance.
            return False
        if os.environ.get("OMNIVOICE_PLANNER_URL"):
            return True
        if not self.llm_url:
            return True
        if planning or _is_ambiguous(raw_text):
            return True
        return bool(shim is None or _is_weak_rule(shim) or visible_buttons)

    def _pre_parse(
        self,
        raw_text: str,
        visible_buttons: Optional[list[str]],
    ) -> Optional[dict[str, Any]]:
        """Phrases the Rust brain does not model yet.

        The core has no ``type_text`` domain and no open-and-type delegation,
        so those two phrases stay on the Python engine; everything else is
        routed to the compiled CLI.
        """
        del visible_buttons
        text = (raw_text or "").strip()
        match = re.match(r"^(?:type|likh|likhun)\s+(.+)$", text, flags=re.IGNORECASE)
        if match:
            payload = match.group(1).strip()
            return self._intent("type_text", "input", {"text": payload}, 0.75, f"Type: {payload}")
        match = re.match(
            r"^(?:open|kholo|kholiye|khol do)\s+(?P<app>.+?)\s+(?:and|aur)\s+"
            r"(?:type|likh)\s+(?P<prompt>.+)$",
            text,
            flags=re.IGNORECASE,
        )
        if match:
            app = _app_target(match.group("app"))
            if app:
                return self._intent(
                    "open_app",
                    app,
                    {"app": app, "prompt": match.group("prompt").strip()},
                    0.8,
                    f"Open {app} and type the request",
                )
        # Domains the Rust brain does not model yet (multi-step, browser
        # search, URL opening, system control) stay on the Python engine so
        # they bypass the compiled CLI and the vault is resolved first.
        resolved, _matched = self.resolve_aliases(text)
        normalised = _normalise_hinglish(resolved)
        intent = self._parse_new_domains(normalised, normalised.lower())
        if intent is not None:
            return intent
        return None

    def _fast_path_intent(self, raw_text: str) -> Optional[dict[str, Any]]:
        """Map an instant OS/direct command to a Baton intent (no LLM/CLI).

        Covers volume up/down, mute, screenshot, dark mode, clipboard_get and
        ``open <known_app>``. Returns None when the utterance is not one of
        these so the normal shim/LLM/CLI pipeline still handles it.
        """
        text = _normalise_hinglish(_normalise_voice_slip(raw_text or ""))
        lowered = text.lower()
        if not text:
            return None
        reminder_ask = _parse_reminder_ask(self, text, lowered)
        if reminder_ask is not None:
            return reminder_ask
        whatsapp_digest = self._parse_whatsapp_digest(text, lowered)
        if whatsapp_digest is not None:
            return whatsapp_digest
        scheduler = self._parse_scheduler(text, lowered)
        if scheduler is not None:
            return scheduler
        productivity = self._parse_productivity(text, lowered)
        if productivity is not None:
            return productivity
        if re.search(r"\b(?:volume|awaaz|sound)\b", lowered) and re.search(
            r"\b(?:up|zyada|badh|increase)\b", lowered
        ):
            return self._intent(
                "system_control", "volume_up", {"action": "volume_up"}, 0.97, "Volume up"
            )
        if re.search(r"\b(?:volume|awaaz|sound)\b", lowered) and re.search(
            r"\b(?:down|kam|ghata|decrease)\b", lowered
        ):
            return self._intent(
                "system_control", "volume_down", {"action": "volume_down"}, 0.97, "Volume down"
            )
        if re.search(r"\b(?:mute|muut|silence)\b", lowered) and not re.search(
            r"\bunmute\b", lowered
        ):
            return self._intent(
                "system_control", "mute", {"action": "mute"}, 0.97, "Mute"
            )
        if re.search(r"\bscreenshot\b|\bscreen\s+shot\b", lowered):
            return self._intent(
                "system_control", "screenshot", {"action": "screenshot"}, 0.97, "Screenshot"
            )
        if re.search(r"\bdark\s+mode\b", lowered):
            return self._intent(
                "system_control",
                "dark_mode_toggle",
                {"action": "dark_mode_toggle"},
                0.97,
                "Toggle dark mode",
            )
        if re.fullmatch(
            r"(?:clipboard|clipboard\s+get|show\s+clipboard|copy\s+board)\s*",
            lowered,
        ):
            return self._intent("clipboard_get", "", {}, 0.97, "Clipboard contents")
        match = re.match(
            r"^(?:open|kholo|kholiye|khol\s*do|lao|chalo)\s+(?P<app>.+?)\s*$",
            text,
            flags=re.IGNORECASE,
        )
        if match:
            app_key = re.sub(
                r"\s+app$", "", match.group("app").strip(), flags=re.IGNORECASE
            ).lower()
            app = _FAST_APPS.get(app_key)
            if app:
                return self._intent("open_app", app, {"app": app}, 0.97, f"Open {app}")
        return None

    def _parse_python(
        self,
        raw_text: str,
        visible_buttons: Optional[list[str]] = None,
        area_name: str = "Jammu",
    ) -> dict[str, Any]:
        """Pure-Python engine; also the fallback when the CLI is missing."""
        del area_name
        text, _resolved = self.resolve_aliases(
            _normalise_voice_slip(raw_text or "")
        )
        normalised = _normalise_hinglish(text)
        lowered = normalised.lower()
        buttons = [str(button) for button in (visible_buttons or []) if button]

        vision = self._parse_vision(normalised)
        if vision is not None:
            return vision

        if _contains_any(lowered, ("undo", "peechla", "cancel", "wapas kar")) and not re.search(
            r"\b(?:cancel|delete|remove)\b.*\bschedule\b", lowered
        ):
            return self._intent("undo", "last_action", {}, 0.95, "Undo the last entry")

        if _contains_any(lowered, ("news", "khabar", "briefing", "aaj ki khabar")):
            return self._intent(
                "news_brief",
                "top_stories",
                {"topic": "top"},
                0.9,
                "Read today's news briefing",
            )

        if _contains_any(lowered, ("udhaar", "udaar", "khata", "khate", "ledger", "credited")):
            return self._intent(
                "document_excel",
                "khata",
                self._khata_params(normalised),
                0.9,
                self._khata_summary(normalised),
                requires_confirmation=True,
            )

        if _contains_any(lowered, ("pdf", "document", "dokh")):
            return self._intent(
                "document_pdf",
                "document",
                {"document": normalised},
                0.8,
                "Read the document",
                requires_confirmation=True,
            )

        if _contains_any(
            lowered,
            ("kya likha", "samjhao", "samajhao", "samjha", "samajha", "explain", "matlab", "kya hai ye"),
        ):
            return self._intent(
                "explain_screen",
                "screen",
                {"text": normalised},
                0.85,
                "Explain the current screen",
            )

        # New domains that must beat the generic click / open_app fallbacks.
        for intent in (
            self._web_click_intent(normalised),
            self._whatsapp_intent(normalised),
            self._youtube_intent(normalised),
        ):
            if intent is not None:
                return intent

        for label in sorted(buttons, key=len, reverse=True):
            if label and label.lower() in lowered:
                return self._intent(
                    "remote_click",
                    label,
                    {"button_id": label, "button_label": label},
                    0.9,
                    f"Click {label}",
                    requires_confirmation=True,
                )

        if _contains_any(lowered, ("click", "tap", "dabao", "press")):
            return self._intent(
                "remote_click",
                "ui_element",
                {"selector": normalised, "button_label": ""},
                0.7,
                "Click the on-screen element",
                requires_confirmation=True,
            )

        # Multi-step and browser/URL/system domains the Rust brain does not
        # model yet; handled on the already alias-resolved text.
        intent = self._parse_new_domains(normalised, lowered)
        if intent is not None:
            return intent

        if _contains_any(lowered, ("kholo", "kholiye", "khol do", "open", "lao", "chalo", "shuru")):
            delegated = re.match(
                r"^(?P<app>.+?)\s+(?:aur|and|or)\s+(?:type|likh)\s+(?P<prompt>.+)$",
                normalised,
                flags=re.IGNORECASE,
            )
            if delegated:
                app_name = _app_target(delegated.group("app"))
                if app_name:
                    return self._intent(
                        "open_app",
                        app_name,
                        {"app": app_name, "prompt": delegated.group("prompt").strip()},
                        0.8,
                        f"Open {app_name} and type the request",
                    )
            else:
                target = _app_target(normalised)
                if target:
                    return self._intent("open_app", target, {"app": target}, 0.8, f"Open {target}")
            # No valid app target (e.g. only fillers) -> fall through to respond.

        if re.match(r"^(type|likh|likhun)\b", lowered):
            payload = normalised.split(" ", 1)[1] if " " in normalised else ""
            return self._intent("type_text", "input", {"text": payload}, 0.75, f"Type: {payload}")

        return self._intent(
            "respond",
            "reply",
            {"text": normalised},
            0.25,
            f'"{normalised}" - I did not understand that',
        )

    @staticmethod
    def _extract_url(text: str) -> Optional[str]:
        """Extract the first http(s)/www URL from text, or None."""
        match = re.search(r"https?://[^\s\"'<>]+", text or "", flags=re.IGNORECASE)
        if match:
            return match.group(0).rstrip(").,;")
        match = re.search(r"\b(?:www\.)[^\s\"'<>]+", text or "", flags=re.IGNORECASE)
        if match:
            return "http://" + match.group(0).rstrip(").,;")
        return None

    def _background_research_intent(self, normalised: str, lowered: str) -> Optional[dict[str, Any]]:
        """'background mein <topic> search karke summarize karo' -> background_research."""
        if not re.search(r"\bbackground\b", lowered):
            return None
        if not re.search(r"\b(search|summar|summary|karke|kar ke|karna)\b", lowered):
            return None
        match = re.search(
            r"background(?:\s+mein)?\s+(?P<q>.+?)\s+(?:search|summar|summary|karke|kar ke)\b",
            normalised,
            flags=re.IGNORECASE,
        )
        if match:
            query = match.group("q")
        else:
            query = re.sub(r"^\s*background(?:\s+mein)?\s*", "", normalised, flags=re.IGNORECASE)
            query = re.sub(
                r"\b(?:search|summarize|summary|karke|kar ke|karo|kar do)\b.*$",
                "",
                query,
                flags=re.IGNORECASE,
            ).strip()
        query = _clean_research_query(query.strip(" ?.,;"))
        if not query:
            return None
        return self._intent(
            "background_research",
            query,
            {"query": query, "mode": "background"},
            0.9,
            f"Search and summarise '{query}' in the background",
        )

    def _fetch_background_intent(
        self, normalised: str, lowered: str
    ) -> Optional[dict[str, Any]]:
        """'background tell wether' -> fetch_background.

        Explicit search/summarise/read commands keep the more specific
        background_research/background_read handlers.
        """
        if not re.match(r"^background\s+", normalised, flags=re.IGNORECASE):
            return None
        if re.search(
            r"\b(?:search|summar|summary|karke|kar ke|karna|read|padho|padhna)\b",
            lowered,
        ):
            return None
        match = re.match(
            r"^background\s+(?P<rest>.+)$", normalised, flags=re.IGNORECASE
        )
        if not match:
            return None
        rest = match.group("rest").strip()
        if re.search(r"\btell\b", rest, flags=re.IGNORECASE):
            rest = re.sub(
                r"^(?:tell|say)\b[\s,:;-]*", "", rest, flags=re.IGNORECASE
            )
            rest = re.sub(r"^(?:me|us)\b[\s,:;-]*", "", rest, flags=re.IGNORECASE)
            rest = re.sub(r"^the\b[\s,:;-]*", "", rest, flags=re.IGNORECASE)
        rest = re.sub(r"\bwether\b", "weather", rest, flags=re.IGNORECASE)
        query = _clean_research_query(rest)
        if not query:
            return None
        return self._intent(
            "fetch_background",
            query,
            {"query": query, "mode": "background"},
            0.9,
            f"Fetch background info for '{query}'",
        )

    def _background_read_intent(self, normalised: str, lowered: str) -> Optional[dict[str, Any]]:
        """'<url> read karo' / 'read <url> in background' -> background_read."""
        url = self._extract_url(normalised)
        if not url:
            return None
        has_background = bool(re.search(r"\bbackground\b", lowered))
        has_read_karo = bool(
            re.search(
                r"\b(?:read|padho|padhna)\b[^.]{0,40}\b(?:karo|kar do|karein|karke)\b",
                lowered,
            )
        )
        if not (has_background or has_read_karo):
            return None
        return self._intent(
            "background_read",
            url,
            {"url": url, "mode": "background"},
            0.9,
            f"Read {url} in the background",
        )

    def _parse_vision(self, normalised: str) -> Optional[dict[str, Any]]:
        """Parse on-screen vision commands that need the WePM model."""
        lowered = normalised.lower().strip()
        compact = lowered.strip("?.,!")
        if compact in {
            "what is in screen",
            "whats in screen",
            "what is on screen",
            "explain screen",
            "what's in screen",
            "what is in the screen",
            "whats in the screen",
            "what is on the screen",
            "explain the screen",
        }:
            return self._intent(
                "explain_screen",
                "screen",
                {"text": normalised},
                0.9,
                "Explain the current screen",
            )

        match = re.match(
            r"^locate\s+(?P<target>.+?)\s+on\s+screen\s*$",
            normalised,
            flags=re.IGNORECASE,
        )
        if match:
            target = match.group("target").strip(" ?.,")
            if target:
                return self._intent(
                    "vision_locate",
                    target,
                    {"target_label": target},
                    0.92,
                    f"Locate {target} on screen",
                )

        if re.fullmatch(
            r"(?:explain\s+(?:this\s+)?(?:the\s+)?screen)"
            r"|screen\s+dekho(?:\s+(?:karo|kar\s*do))?",
            lowered,
        ):
            return self._intent(
                "vision_explain_screen",
                "screen",
                {"mode": "explain"},
                0.92,
                "Explain the current screen",
            )

        match = re.match(
            r"^read +(?P<section>.+?) +on +screen *$",
            normalised,
            flags=re.IGNORECASE,
        )
        if match:
            section = match.group("section").strip(" ?.,")
            if section:
                return self._intent(
                    "vision_read_region",
                    section,
                    {"target_label": section, "mode": "region"},
                    0.9,
                    f"Read {section} on screen",
                )

        match = re.match(
            r"^(?P<section>.+?) +padho(?: +(?:karo|kar do))?$",
            normalised,
            flags=re.IGNORECASE,
        )
        if match:
            section = match.group("section").strip(" ?.,")
            if section and section.lower() not in {"screen", "screenshot", "image"}:
                return self._intent(
                    "vision_read_region",
                    section,
                    {"target_label": section, "mode": "region"},
                    0.9,
                    f"Read {section} on screen",
                )

        match = re.match(
            r"^(?:image|screenshot|screen)\s+"
            r"(?:read|padho|parho)(?:\s+(?:karo|kar\s*do))?"
            r"(?:\s+(?P<path>\S+))?$",
            normalised,
            flags=re.IGNORECASE,
        )
        if match:
            image_path = (match.group("path") or "").strip()
            return self._intent(
                "vision_read_screen",
                image_path or "screen",
                {"mode": "ocr", "image_path": image_path},
                0.92,
                "Read text from the screen or image",
            )
        return None

    def _parse_productivity(
        self, normalised: str, lowered: str
    ) -> Optional[dict[str, Any]]:
        """Parse screenshot/image/Reminders/Calendar commands."""
        reminder_ask = _parse_reminder_ask(self, normalised, lowered)
        if reminder_ask is not None:
            return reminder_ask
        # Screenshots must win over the generic system_control "screenshot"
        # fast path so the new tool handler gets the file path and spoken ack.
        if re.search(
            r"\b(?:take\s+(?:a\s+)?screenshot|screenshot\s+(?:lo|karo|kar\s*do|le|do)\b"
            r"|full\s+screenshot|window\s+screenshot)\b",
            lowered,
        ):
            mode = "window" if re.search(r"\bwindow\b", lowered) else "full"
            return self._intent(
                "productivity",
                "take_screenshot",
                {"tool": "take_screenshot", "mode": mode},
                0.97,
                "Take screenshot",
            )

        find_match = re.match(
            r"^(?:find|search)\s+(?:local\s+)?"
            r"(?:image|images|screenshot|screenshots)\b\s*(?P<query>.*)$",
            normalised,
            flags=re.IGNORECASE,
        )
        if find_match is not None:
            raw_query = find_match.group("query").strip()
            if raw_query:
                query = raw_query
                query = re.sub(
                    r"^of\s+",
                    "",
                    query,
                    flags=re.IGNORECASE,
                ).strip()
            else:
                query = (
                    "screenshots"
                    if "screenshot" in normalised.lower()
                    else "images"
                )
            query = re.sub(
                r"\s+(?:karo|kar\s*do|karna|karke)\s*$",
                "",
                query,
                flags=re.IGNORECASE,
            )
            query = re.sub(
                r"\b(?:open|kholo|kholiye|khol\s*do|dikhao|dikhayein)\b",
                " ",
                query,
                flags=re.IGNORECASE,
            )
            query = re.sub(r"\s+", " ", query).strip(" ?.,;:")
            if not query:
                query = (
                    "screenshots"
                    if "screenshot" in normalised.lower()
                    else "images"
                )
            open_flag = bool(
                re.search(
                    r"\b(?:open|kholo|kholiye|khol\s*do|dikhao|dikhayein)\b",
                    normalised,
                    flags=re.IGNORECASE,
                )
            )
            return self._intent(
                "productivity",
                "find_local_images",
                {
                    "tool": "find_local_images",
                    "query": query,
                    "limit": "5",
                    "open": "true" if open_flag else "false",
                    "allow_web": "true",
                },
                0.93,
                f"Find local images for {query}",
            )

        reminder_match = re.match(
            r"^(?:add\s+(?:task|reminder)|remind\s+me|task\s+add\s+(?:karo|kar\s*do|do))\s+"
            r"(?P<title>.+)$",
            normalised,
            flags=re.IGNORECASE,
        )
        if reminder_match is not None:
            title = reminder_match.group("title").strip()
            title = re.sub(
                r"^(?:about|regarding|ke liye)\s+", "", title, flags=re.IGNORECASE
            ).strip()
            if title:
                return self._intent(
                    "productivity",
                    "add_reminder",
                    {"tool": "add_reminder", "title": title},
                    0.94,
                    f"Add reminder: {title}",
                )

        if re.match(
            r"^(?:list|show)\s+(?:all\s+)?(?:tasks?|reminders?)\s*$",
            lowered,
        ) or lowered in {"tasks", "reminders"}:
            return self._intent(
                "productivity",
                "list_reminders",
                {"tool": "list_reminders"},
                0.95,
                "List reminders",
            )

        schedule_match = re.match(
            r"^(?:schedule|book|add)\s+(?:a\s+)?meeting\s+"
            r"(?P<title>.+?)\s+(?P<day>tomorrow|today|kal|aje)\s+"
            r"(?:at|ko|around)?\s*(?P<time>.+)$",
            normalised,
            flags=re.IGNORECASE,
        )
        if schedule_match is None:
            # Hinglish: "kal 3 baje meeting project review" / "kal 3 baje
            # meeting schedule karo project review".
            schedule_match = re.match(
                r"^(?P<day>kal|aje|today|tomorrow)\s+"
                r"(?P<time>\d{1,2}(?::\d{2})?\s*(?:am|pm|baje|clock)?)\s+"
                r"(?:baje\s+)?(?:meeting\s+)?(?:schedule\s+)?"
                r"(?:karo|kar\s*do)?\s*(?:meeting\s+)?(?P<title>.+)$",
                normalised,
                flags=re.IGNORECASE,
            )
        if schedule_match is not None:
            title = schedule_match.group("title").strip()
            title = re.sub(
                r"^(?:a\s+)?meeting\s+", "", title, flags=re.IGNORECASE
            ).strip()
            if not title:
                title = "Meeting"
            clock = self._parse_clock_time(schedule_match.group("time"))
            if clock is None:
                return None
            day = schedule_match.group("day").lower()
            if day in {"tomorrow", "kal"}:
                day_date = date.today() + timedelta(days=1)
            else:
                day_date = date.today()
            start = datetime.combine(day_date, dtime(*clock))
            return self._intent(
                "productivity",
                "schedule_meeting",
                {
                    "tool": "schedule_meeting",
                    "title": title,
                    "start_iso": start.isoformat(),
                    "duration_min": "30",
                },
                0.95,
                f"Schedule meeting {title} on {day} at {schedule_match.group('time')}",
                requires_confirmation=True,
            )

        if (
            re.search(r"\b(?:tomorrow|kal)\b", lowered)
            and re.search(r"\b(?:meetings?|events?)\b", lowered)
            and not re.search(r"\b(?:schedule|book|add)\b", lowered)
        ):
            return self._intent(
                "productivity",
                "list_events",
                {"tool": "list_events", "day": "tomorrow"},
                0.95,
                "List tomorrow's meetings",
            )
        if re.match(
            r"^(?:list|show|kaun\s+se|kya)\s+(?:all\s+)?(?:meetings?|events?)\b",
            lowered,
        ):
            day = "tomorrow" if re.search(r"\b(?:tomorrow|kal)\b", lowered) else "today"
            return self._intent(
                "productivity",
                "list_events",
                {"tool": "list_events", "day": day},
                0.95,
                f"List {day} meetings",
            )
        return None

    @staticmethod
    def _parse_clock_time(value: str) -> Optional[tuple[int, int]]:
        """Parse '3 pm', '15:30', '3:30pm' into (hour, minute)."""
        match = re.search(
            r"\b(\d{1,2})(?::(\d{2}))?\s*(a\.?m\.?|p\.?m\.?)?\b",
            value or "",
            flags=re.IGNORECASE,
        )
        if not match:
            return None
        hour = int(match.group(1))
        minute = int(match.group(2) or 0)
        suffix = (match.group(3) or "").lower().replace(".", "")
        if suffix == "am":
            hour = 0 if hour == 12 else hour
        elif suffix == "pm":
            hour = 12 if hour == 12 else hour + 12
        elif hour <= 12 and hour != 0:
            # Bare '3' is treated as 3 pm for scheduling; 24-hour input like
            # 15:30 is already unambiguous.
            hour += 12
        if not (0 <= hour <= 23 and 0 <= minute <= 59):
            return None
        return hour, minute

    def _parse_whatsapp_digest(
        self, normalised: str, lowered: str
    ) -> Optional[dict[str, Any]]:
        """'check whatsapp' / 'whatsapp mein kuch important aya kya'."""
        if not re.search(r"\bwhatsapp\b", lowered):
            return None
        # General/unread/important reads must win over the generic topic search
        # even when the utterance contains "any" or "messages".
        if _whatsapp_digest_phrase(normalised, lowered) is not None:
            return self._intent(
                "whatsapp_digest",
                "check_whatsapp_important",
                {"tool": "check_whatsapp_important"},
                0.97,
                "Check important WhatsApp chats",
            )
        # Topic/search queries must never be silently downgraded to a digest.
        search_intent = self._whatsapp_search_intent(normalised, lowered)
        if search_intent is not None:
            return search_intent
        check_whatsapp_pattern = (
            r"\bcheck\s+(?:my\s+)?whatsapp\b"
            r"(?!\s+(?:for\s+)?(?:any\s+)?(?:messages?|msgs?|"
            r"chats?|notifications?|alerts?)\b)"
        )
        patterns = (
            check_whatsapp_pattern,
            r"\banything\s+important\s+(?:on|in)\s+whatsapp\b",
            r"\bwhatsapp\s+mein\s+kuch\s+important\b",
            r"\bwhatsapp\s+pe\s+kuch\s+important\b",
            r"\bwhatsapp\s+mein\s+important\b",
            r"\bwhatsapp\s+pe\s+important\b",
            r"\bimportant\s+(?:on|in)\s+whatsapp\b",
        )
        if not any(re.search(pattern, lowered) for pattern in patterns):
            return None
        return self._intent(
            "whatsapp_digest",
            "check_whatsapp_important",
            {"tool": "check_whatsapp_important"},
            0.97,
            "Check important WhatsApp chats",
        )

    def _parse_schedule_when(self, value: str) -> Optional[datetime]:
        """Parse a schedule time such as 'tomorrow at 5 pm' or 'tomorrow'."""
        text = (value or "").strip()
        if not text:
            return None
        lowered = text.lower()
        day = date.today()
        date_text: Optional[str] = None

        iso_match = re.search(
            r"\b(\d{4})[-/](\d{1,2})[-/](\d{1,2})(?!\d)", text
        )
        if iso_match:
            date_text = iso_match.group(0)
            try:
                day = date(
                    int(iso_match.group(1)),
                    int(iso_match.group(2)),
                    int(iso_match.group(3)),
                )
            except ValueError:
                day = date.today()
        else:
            slash_match = re.search(
                r"\b(\d{1,2})[/-](\d{1,2})[/-](\d{4})(?![-\/\d])", text
            )
            if slash_match:
                date_text = slash_match.group(0)
                first, second, year = (
                    int(slash_match.group(1)),
                    int(slash_match.group(2)),
                    int(slash_match.group(3)),
                )
                try:
                    # Prefer DD/MM/YYYY (the user's locale), but resolve
                    # unambiguous MM/DD input when the second part is >12.
                    if second > 12:
                        day = date(year, first, second)
                    else:
                        day = date(year, second, first)
                except ValueError:
                    day = date.today()

        if date_text:
            text = text.replace(date_text, " ", 1)
            # ISO timestamps use a T between date and time; let the clock
            # parser see "17:00:00" rather than "T17:00:00".
            text = re.sub(r"\s*T(?=\d)", " ", text, count=1)
        elif re.search(r"\b(?:tomorrow|kal)\b", lowered):
            day = date.today() + timedelta(days=1)
        elif re.search(r"\b(?:today|aje)\b", lowered):
            day = date.today()

        # Strip the day/date words before asking for a clock time.
        clock_text = re.sub(
            r"\b(?:tomorrow|today|aje|kal)\b", " ", text, flags=re.IGNORECASE
        )
        clock = self._parse_clock_time(clock_text)
        if clock is None:
            # A bare day/default is 09:00; a bare time without a day is today.
            clock = (9, 0)
        return datetime.combine(day, dtime(*clock))

    def _split_upload_request(self, rest: str) -> tuple[str, str]:
        """Split '<path> [on] <when>' without eating 'on' into the path."""
        text = rest.strip()
        day_match = re.search(
            r"\b(?:tomorrow|today|aje|kal)\b", text, flags=re.IGNORECASE
        )
        date_match = re.search(
            r"\b(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}(?![-\/\d])|"
            r"\d{1,2}[/-]\d{1,2}[/-]\d{4}(?![-\/\d]))",
            text,
        )
        time_match = re.search(
            r"\b(\d{1,2}(?::\d{2})?\s*(?:am|pm|baje)\b|\b\d{1,2}:\d{2}\b)",
            text,
            flags=re.IGNORECASE,
        )
        markers: list[tuple[int, int]] = []
        if day_match is not None:
            markers.append((day_match.start(), day_match.end()))
        if date_match is not None:
            markers.append((date_match.start(), date_match.end()))
        if time_match is not None:
            markers.append((time_match.start(), time_match.end()))
        if markers:
            first = min(markers)[0]
            path = text[:first].strip()
            # Drop a leading preposition attached to the path ("/clip at 5").
            path = re.sub(r"\s+(?:at|on|for)$", "", path, flags=re.IGNORECASE)
            return path, text[first:].strip()
        return "", ""

    def _parse_scheduler(
        self, normalised: str, lowered: str
    ) -> Optional[dict[str, Any]]:
        """Parse list/cancel schedules and upload/reminder scheduling."""
        if re.match(
            r"^(?:list|show|kaun\s+se|kya)\s+(?:my\s+)?(?:all\s+)?schedules?\s*$",
            lowered,
        ) or re.search(
            r"\b(?:list|show)\s+(?:my\s+)?(?:all\s+)?schedules?\b",
            lowered,
        ) or re.search(r"\bsab\s+schedules?\b", lowered):
            return self._intent(
                "scheduler",
                "list_schedules",
                {"tool": "list_schedules"},
                0.96,
                "List schedules",
            )

        cancel = re.match(
            r"^(?:cancel|delete|remove)\s+(?:the\s+)?(?:my\s+)?schedule\s+"
            r"(?P<id>.+)$",
            normalised,
            flags=re.IGNORECASE,
        )
        if cancel is None:
            cancel = re.match(
                r"^(?:cancel|delete|remove)\s+(?P<id>[A-Za-z0-9_-]{6,})$",
                normalised,
                flags=re.IGNORECASE,
            )
        if cancel is not None:
            schedule_id = cancel.group("id").strip(" ?.,;:")
            return self._intent(
                "scheduler",
                "cancel_schedule",
                {"tool": "cancel_schedule", "schedule_id": schedule_id},
                0.96,
                f"Cancel schedule {schedule_id}",
                requires_confirmation=True,
            )

        upload = re.match(
            r"^(?:schedule|remind|set)\s+(?:a\s+|the\s+)?(?:upload|video)\s+"
            r"(?P<rest>.+)$",
            normalised,
            flags=re.IGNORECASE,
        )
        if upload is not None:
            path, when_text = self._split_upload_request(upload.group("rest"))
            when = self._parse_schedule_when(when_text)
            if not path or when is None:
                return None
            return self._intent(
                "scheduler",
                "add_schedule",
                {
                    "tool": "add_schedule",
                    "run_at_iso": when.isoformat(timespec="seconds"),
                    "action_type": "prepare_upload",
                    "payload": {
                        "url": "https://studio.youtube.com/upload",
                        "video_path": path,
                    },
                },
                0.96,
                f"Prepare upload for {path} at {when:%Y-%m-%d %H:%M}",
                requires_confirmation=True,
            )

        reminder_to = re.match(
            r"^(?:schedule|remind|set)\s+(?:a\s+|the\s+)?reminder\s+to\s+"
            r"(?P<message>.+?)(?:\s+(?:at|on)\s+(?P<when>.+))?$",
            normalised,
            flags=re.IGNORECASE,
        )
        reminder = reminder_to
        if reminder is None:
            reminder = re.match(
                r"^(?:schedule|remind|set)\s+(?:a\s+|the\s+)?reminder\s+"
                r"(?P<message>.+?)(?:\s+(?:at|on)\s+(?P<when>.+))?$",
                normalised,
                flags=re.IGNORECASE,
            )
        if reminder is None:
            reminder_me = re.match(
                r"^(?:remind|set)\s+me\s+to\s+"
                r"(?P<message>.+?)(?:\s+(?:at|on)\s+(?P<when>.+))?$",
                normalised,
                flags=re.IGNORECASE,
            )
            if reminder_me is not None:
                reminder = reminder_me
        if reminder is None:
            reminder_plain = re.match(
                r"^remind\s+me\s+"
                r"(?P<message>.+?)(?:\s+(?:at|on)\s+(?P<when>.+))?$",
                normalised,
                flags=re.IGNORECASE,
            )
            if reminder_plain is not None:
                plain_message = reminder_plain.group("message").strip()
                if not re.match(r"^(?:to|at|on)\b", plain_message, flags=re.IGNORECASE):
                    reminder = reminder_plain

        if reminder is not None:
            message = reminder.group("message").strip(" ?.,;:")
            when_text = (reminder.group("when") or "").strip()
            # "call mom tomorrow at 5 pm" should put "tomorrow" in the time,
            # not leave it dangling in the message.
            day_tail = re.search(
                r"\b(?:tomorrow|today|aje|kal|\d{4}[-/]\d{1,2}[-/]\d{1,2})\s*$",
                message,
                flags=re.IGNORECASE,
            )
            if day_tail is not None:
                when_text = f"{day_tail.group(0)} {when_text}"
                message = message[: day_tail.start()].strip(" ?.,;:")
            if not when_text:
                # A bare reminder defaults to tomorrow at 09:00.
                when_text = "tomorrow"
            when = self._parse_schedule_when(when_text)
            if not message or when is None:
                return None
            return self._intent(
                "scheduler",
                "add_schedule",
                {
                    "tool": "add_schedule",
                    "run_at_iso": when.isoformat(timespec="seconds"),
                    "action_type": "reminder",
                    "payload": {"message": message},
                },
                0.95,
                f"Reminder: {message} at {when:%Y-%m-%d %H:%M}",
                requires_confirmation=True,
            )
        return None

    def _close_all_apps_intent(
        self, normalised: str, lowered: str
    ) -> Optional[dict[str, Any]]:
        """Quit every non-essential user app; never a visual click."""
        closes_all_apps = bool(
            re.search(
                r"\bclose\s+(?:all|every)\s+(?:apps?|applications?)\b",
                lowered,
            )
            or re.search(
                r"\bsaare\s+(?:apps?|applications?)\b.*\bband\b",
                lowered,
            )
            or re.search(
                r"\bband\b.*\bsaare\s+(?:apps?|applications?)\b",
                lowered,
            )
        )
        if closes_all_apps:
            return self._intent(
                "close_all_apps",
                "all",
                {"tool": "close_all_apps", "browser": "auto"},
                0.95,
                "Close all apps",
                requires_confirmation=True,
            )
        return None

    def _tab_close_intent(self, normalised: str, lowered: str) -> Optional[dict[str, Any]]:
        """Native browser tab close; never a visual button click."""
        closes_all = bool(
            re.search(
                r"\bclose\s+(?:all|every)\s+(?:browser\s+)?(?:tabs?|windows?)\b",
                lowered,
            )
            or re.search(
                r"\bclose\s+(?:browser\s+)?(?:all|every)\s+(?:tabs?|windows?)\b",
                lowered,
            )
            or re.search(r"\bsaare\s+(?:browser\s+)?tabs?\b.*\bband\b", lowered)
            or re.search(r"\bband\b.*\bsaare\s+(?:browser\s+)?tabs?\b", lowered)
        )
        if closes_all:
            return self._intent(
                "close_all_tabs",
                "all",
                {"tool": "close_all_tabs", "browser": "auto"},
                0.95,
                "Close all browser tabs",
                requires_confirmation=True,
            )
        closes_one = bool(
            re.match(
                r"^close\s+(?:this\s+)?(?:current\s+|active\s+)?(?:tab|tabs?)\b",
                lowered,
            )
            or re.search(
                r"\b(?:close|band)\b.*\b(?:current|active)\s+(?:browser\s+)?tabs?\b",
                lowered,
            )
        )
        if closes_one:
            return self._intent(
                "close_tab",
                "current",
                {"tool": "close_tab", "browser": "auto"},
                0.95,
                "Close current browser tab",
            )
        return None

    def _parse_new_domains(self, normalised: str, lowered: str) -> Optional[dict[str, Any]]:
        """Parse the new browser/URL/system/multi-step domains.

        Returns a Baton-compatible intent (possibly with a ``steps`` list for
        compound commands) or None when the utterance is not one of them.
        """
        chrome_site = _chrome_open_intent(normalised)
        if chrome_site is not None:
            return chrome_site

        tab_close = self._tab_close_intent(normalised, lowered)
        if tab_close is not None:
            return tab_close
        close_apps = self._close_all_apps_intent(normalised, lowered)
        if close_apps is not None:
            return close_apps
        reminder_ask = _parse_reminder_ask(self, normalised, lowered)
        if reminder_ask is not None:
            return reminder_ask
        whatsapp_digest = self._parse_whatsapp_digest(normalised, lowered)
        if whatsapp_digest is not None:
            return whatsapp_digest
        scheduler = self._parse_scheduler(normalised, lowered)
        if scheduler is not None:
            return scheduler
        productivity = self._parse_productivity(normalised, lowered)
        if productivity is not None:
            return productivity

        vision = self._parse_vision(normalised)
        if vision is not None:
            return vision

        # Compound: "<app> kholo aur <text> likho" -> open then type.
        match = re.match(
            r"^(?P<app>.+?)\s+(?:kholo|kholiye|khol do)\s+(?:aur|or)\s+"
            r"(?P<text>.+?)\s+(?:likho|likhun|likhi)\s*$",
            normalised,
            flags=re.IGNORECASE,
        )
        if match:
            app = _app_target(match.group("app"))
            if app:
                payload = match.group("text").strip()
                return {
                    "action_domain": "multi_step",
                    "target": app,
                    "parameters": {},
                    "steps": [
                        {"action_domain": "open_app", "target": app, "parameters": {"app": app}},
                        {"action_domain": "type_text", "target": payload, "parameters": {"text": payload}},
                    ],
                    "confidence": 0.85,
                    "requires_confirmation": False,
                    "summary": f"Open {app} and type {payload}",
                }

        # Compound: "<app> kholo aur <query> search karo" -> open then search.
        match = re.match(
            r"^(?P<app>.+?)\s+(?:kholo|kholiye|khol do)\s+(?:aur|or)\s+"
            r"(?P<query>.+?)\s+search\s+(?:karo|kar do|karna|karke)\s*$",
            normalised,
            flags=re.IGNORECASE,
        )
        if match:
            app = _app_target(match.group("app"))
            if app:
                query = match.group("query").strip()
                browser = _browser_for_app(app)
                return {
                    "action_domain": "multi_step",
                    "target": app,
                    "parameters": {},
                    "steps": [
                        {"action_domain": "open_app", "target": app, "parameters": {"app": app}},
                        {"action_domain": "browser_search", "target": query, "parameters": {"query": query, "browser": browser}},
                    ],
                    "confidence": 0.85,
                    "requires_confirmation": False,
                    "summary": f"Open {app} and search for {query}",
                }

        # Generic compound: split on and/then/aur/phir into ordered steps.
        # The narrower app+type and app+search patterns above stay first so
        # their specialized summaries/parameters still win.
        parts = _split_compound_parts(normalised)
        if len(parts) >= 2:
            steps = []
            for part in parts:
                step = _parse_compound_step(part)
                if step is None:
                    steps = []
                    break
                steps.append(step)
            if steps:
                return {
                    "action_domain": "multi_step",
                    "target": str(steps[0].get("target") or ""),
                    "parameters": {},
                    "steps": steps,
                    "confidence": 0.86,
                    "requires_confirmation": False,
                    "summary": " and ".join(
                        str(step.get("target") or "") for step in steps
                    ),
                }

        # Single: WhatsApp read/search, WhatsApp send, YouTube play, and in-page web
        # clicks. Topic queries must win over the generic unread read/digest.
        whatsapp_search = self._whatsapp_search_intent(normalised)
        if whatsapp_search is not None:
            return whatsapp_search
        whatsapp_read = self._whatsapp_read_intent(normalised)
        if whatsapp_read is not None:
            return whatsapp_read
        whatsapp_first = self._whatsapp_send_first_intent(normalised)
        if whatsapp_first is not None:
            return whatsapp_first
        whatsapp = self._whatsapp_intent(normalised)
        if whatsapp is not None:
            return whatsapp
        youtube = self._youtube_intent(normalised)
        if youtube is not None:
            return youtube
        # Browser/UI clicks must win over the generic web_click/remote_click
        # fallbacks so the label reaches the right backend.
        browser_click = self._browser_click_intent(normalised)
        if browser_click is not None:
            return browser_click
        ui_click = self._ui_click_intent(normalised)
        if ui_click is not None:
            return ui_click
        web_click = self._web_click_intent(normalised)
        if web_click is not None:
            return web_click
        # Background read/research (Obscura headless) wins over the Chrome
        # browser_read/search paths when a background cue is present.
        fetch_background = self._fetch_background_intent(normalised, lowered)
        if fetch_background is not None:
            return fetch_background
        background_research = self._background_research_intent(normalised, lowered)
        if background_research is not None:
            return background_research
        background_read = self._background_read_intent(normalised, lowered)
        if background_read is not None:
            return background_read

        browser_inspect = self._browser_inspect_intent(normalised)
        if browser_inspect is not None:
            return browser_inspect
        browser_fill = self._browser_fill_intent(normalised)
        if browser_fill is not None:
            return browser_fill
        browser_read = self._browser_read_intent(normalised)
        if browser_read is not None:
            return browser_read

        # Single: browser search.
        extracted = _extract_browser_search(normalised)
        if extracted:
            query, browser = extracted
            return self._intent(
                "browser_search",
                query,
                {"query": query, "browser": browser},
                0.9,
                f"Search {browser} for {query}",
            )

        # Single: open a known site in a named browser, optionally prompting it.
        chrome_site_intent = _chrome_open_intent(normalised)
        if chrome_site_intent is not None:
            return chrome_site_intent

        site_intent = _open_site_shortcut_intent(normalised)
        if site_intent is not None:
            return site_intent

        # Single: open a URL/site.
        url = _open_url_target(normalised)
        if url:
            return self._intent("open_url", url, {"url": url}, 0.85, f"Open {url}")

        # Single: system control.
        action = _system_control_action(normalised)
        if action:
            return self._intent(
                "system_control",
                action,
                {"action": action},
                0.9,
                action.replace("_", " "),
            )
        return None

    # ------------------------------------------------------- new domains (3)
    def _ui_click_intent(self, normalised: str) -> Optional[dict[str, Any]]:
        """'click Rename on screen' / 'click the Save menu item' -> ui_click."""
        lowered = normalised.lower()
        if not re.search(r"\b(?:click|tap|dabao|press)\b", lowered):
            return None
        if not re.search(
            r"\b(?:menu|menu item|text field|element|on screen|in the app|app)\b",
            lowered,
        ):
            return None
        label = re.sub(
            r"(?i)^(?:click|tap|dabao|press)\s+(?:the\s+)?", "", normalised
        ).strip()
        label = re.sub(
            r"(?i)\s+(?:button|element|control|menu item|text field)"
            r"\s*(?:on screen|in the app|of the app)?\s*$",
            "",
            label,
        )
        label = label.strip(" ,.;:-")
        if not label or re.search(r"\b(?:click|tap|dabao|press)\b", label.lower()):
            return None
        return self._intent(
            "ui_click",
            label,
            {"label": label, "button_label": label},
            0.9,
            f"Click {label}",
        )

    def _browser_click_intent(self, normalised: str) -> Optional[dict[str, Any]]:
        """'click Submit on the page' -> browser_click (Chrome DOM)."""
        lowered = normalised.lower()
        if not re.search(r"\b(?:click|tap|dabao|press)\b", lowered):
            return None
        if not re.search(
            r"\b(?:browser|chrome|website|web\s+site|internet)\b",
            lowered,
        ):
            return None
        text = re.sub(
            r"(?i)^(?:page|website|web\s+site|site|chrome|browser)"
            r"\s+(?:pe|par|mein|on)?\s*",
            "",
            normalised,
        )
        text = re.sub(
            r"(?i)\s+(?:click|dabao|tap|press)"
            r"\s*(?:karo|kar\s*do|karna|karke|kr\s*do)?\s*$",
            "",
            text,
        )
        text = re.sub(
            r"(?i)^(?:click|tap|dabao|press)\s+(?:the\s+)?", "", text
        )
        text = text.strip(" ,.;:-")
        if not text or re.search(r"\b(?:click|tap|dabao|press)\b", text.lower()):
            return None
        return self._intent(
            "browser_click",
            text,
            {"label_or_selector": text, "selector": text},
            0.9,
            f"Click {text} in the browser",
        )

    def _browser_inspect_intent(self, normalised: str) -> Optional[dict[str, Any]]:
        """'inspect the page' / 'what's on this page' -> browser_inspect."""
        lowered = normalised.lower()
        pattern = (
            r"\b(?:inspect|what(?:'s| is) (?:on|in) (?:the )?(?:page|browser|website)"
            r"|list(?:ing)? (?:the )?(?:buttons|elements|links|fields)"
            r" (?:on|in) (?:the )?(?:page|browser)"
            r"|page (?:elements|controls|buttons))\b"
        )
        if not re.search(pattern, lowered):
            return None
        if re.search(r"\b(?:screen|desktop|app|menu|menubar)\b", lowered) and not re.search(
            r"\b(?:page|website|browser|chrome)\b", lowered
        ):
            return self._intent("ui_snapshot", "", {}, 0.9, "Inspect the current screen")
        return self._intent("browser_inspect", "", {}, 0.9, "Inspect the active browser tab")

    def _browser_fill_intent(self, normalised: str) -> Optional[dict[str, Any]]:
        """'fill the search box with hello' -> browser_fill."""
        match = re.match(
            r"^fill\s+(?P<field>.+?)\s+with\s+(?P<value>.+)$",
            normalised,
            flags=re.IGNORECASE,
        )
        if not match:
            match = re.match(
                r"^set\s+(?P<field>.+?)\s+to\s+(?P<value>.+)$",
                normalised,
                flags=re.IGNORECASE,
            )
        if not match:
            match = re.match(
                r"^type\s+(?P<value>.+?)\s+(?:in|into)\s+(?P<field>.+)$",
                normalised,
                flags=re.IGNORECASE,
            )
        if not match:
            match = re.match(
                r"^fill\s+(?P<field>.+?)\s+mein\s+(?P<value>.+)$",
                normalised,
                flags=re.IGNORECASE,
            )
        if not match:
            return None
        field = re.sub(
            r"(?i)\s+(?:box|field|input)\s*$", "", match.group("field")
        ).strip()
        value = re.sub(
            r"(?i)\s+(?:karo|kar\s*do|please|era)\s*$", "", match.group("value")
        ).strip()
        if not field or not value:
            return None
        return self._intent(
            "browser_fill",
            field,
            {"query": field, "text": value},
            0.9,
            f"Fill {field} with {value}",
        )

    def _browser_read_intent(self, normalised: str) -> Optional[dict[str, Any]]:
        """'read the page' / 'copy the page text' -> browser_read/browser_copy."""
        lowered = normalised.lower()
        if not re.search(r"\b(?:read|extract|get|see|check|copy)\b", lowered):
            return None
        if not re.search(
            r"\b(?:page|website|site|content|text|screen)\b", lowered
        ):
            return None
        if "copy" in lowered:
            return self._intent("browser_copy", "", {}, 0.9, "Copy the page text")
        return self._intent("browser_read", "", {}, 0.9, "Read the page text")

    def _whatsapp_search_intent(
        self, normalised: str, lowered: Optional[str] = None
    ) -> Optional[dict[str, Any]]:
        lowered = (lowered or normalised).lower()
        query = _whatsapp_topic_search_query(normalised, lowered)
        if query is None:
            return None
        return self._intent(
            "whatsapp_search",
            query,
            {"tool": "whatsapp_search", "query": query},
            0.95,
            f"Search WhatsApp for {query}",
        )

    def _whatsapp_read_intent(self, normalised: str) -> Optional[dict[str, Any]]:
        """'check my whatsapp messages' / 'kisi ne message kiya kya' -> whatsapp_read."""
        lowered = normalised.lower()
        if not re.search(r"\b(?:whatsapp|wa)\b|\bkisi\s+ne\b|\bkoi\b", lowered):
            return None
        # Send phrasings must never be mistaken for reads.
        if re.search(
            r"\b(?:bhejo|bhej\s*do|bhejna|send\s*(?:karo|kar\s*do|na)|send|bolo|karo|kar\s*do)\b",
            lowered,
        ):
            return None
        search_intent = self._whatsapp_search_intent(normalised, lowered)
        if search_intent is not None:
            return search_intent
        if re.search(r"\bwhatsapp\b|\bwa\b", lowered) and re.search(
            r"\b(?:check|read|see|any|new|koi|message|messages|aaya|aya|aate|hai|hua|huaa|notice|alert|unread)\b",
            lowered,
        ):
            return self._intent("whatsapp_read", "", {}, 0.9, "Check unread WhatsApp messages")
        # Hinglish "kisi ne message kiya kya" / "koi message aaya kya".
        if re.search(r"\b(?:kisi\s+ne|koi)\b", lowered) and re.search(
            r"\b(?:message|msg)\b", lowered
        ) and re.search(
            r"\b(?:kiya|aya|aaya|hua|huaa|hai|athaya|kar\s*diya)\b",
            lowered,
        ):
            return self._intent("whatsapp_read", "", {}, 0.9, "Check unread WhatsApp messages")
        return None

    def _whatsapp_intent(self, normalised: str) -> Optional[dict[str, Any]]:
        """'Ramesh ko WhatsApp pe hello bhejo' -> whatsapp_send (needs confirmation)."""
        normalised = _strip_whatsapp_lead_fillers(normalised)
        if re.match(r"^(?:send\s+)?whatsapp\b", normalised, flags=re.IGNORECASE):
            # Leading-whatsapp forms are handled by the first-intent parser.
            return self._whatsapp_send_first_intent(normalised)
        match = re.match(
            r"^(?P<contact>.+?)\s+(?:ko\s+)?whatsapp\s+(?:pe|par|mein|on)?\s*(?P<rest>.+)$",
            normalised,
            flags=re.IGNORECASE,
        )
        if not match:
            return None
        contact = match.group("contact").strip()
        rest = match.group("rest").strip()
        rest = re.sub(
            r"(?i)\s+(?:message\s+)?(?:bhejo|bhej\s*do|bhejna|send\s*karo|send|kar\s*do|karo|bhej\s*ke)\s*$",
            "",
            rest,
        ).strip()
        if not contact or not rest:
            return None
        return self._intent(
            "whatsapp_send",
            contact,
            {"contact": contact, "message": rest},
            0.9,
            f"Send WhatsApp to {contact}: {rest}",
            requires_confirmation=True,
        )

    #: Short messages that are safe to treat as the message when "ko" is omitted.
    _WHATSAPP_COMMON_MESSAGES = frozenset(
        {
            "hey",
            "hi",
            "hello",
            "hii",
            "helo",
            "hola",
            "yo",
            "hey there",
            "hi there",
            "hello there",
            "good morning",
            "good afternoon",
            "good evening",
            "good night",
            "how are you",
        "hows you",
        "hows things",
        "how are things",
        "whats up",
        "what's up",
        "hello world",
        "thank you",
            "thanks",
            "thank u",
            "thx",
            "ok",
            "okay",
            "k",
            "sure",
            "yes",
            "no",
            "bye",
            "goodbye",
            "see you",
            "see you later",
            "meet you",
            "let me know",
            "call me",
            "ring me",
            "message me",
            "please call me",
            "lunch",
            "dinner",
            "coffee",
            "kya haal hai",
            "kaise ho",
            "main theek hoon",
            "milte hain",
            "baad mein",
        }
    )

    #: First words that strongly suggest a message rather than a name.
    _WHATSAPP_MESSAGE_ACTIONS = frozenset(
        {
            "call",
            "ring",
            "message",
            "send",
            "meet",
            "come",
            "go",
            "reach",
            "ask",
            "tell",
            "check",
            "reply",
            "confirm",
            "share",
            "book",
            "order",
            "pay",
            "review",
            "read",
            "write",
            "type",
            "open",
            "close",
            "start",
            "stop",
            "lunch",
            "dinner",
            "coffee",
            "walk",
            "drive",
            "back",
            "later",
            "tomorrow",
            "today",
            "now",
            "quickly",
            "slowly",
            "please",
            "kindly",
            "let",
            "see",
            "talk",
            "chat",
            "text",
        }
    )


    def _whatsapp_split_no_ko(self, body: str) -> Optional[tuple[str, str]]:
        """Split ``<contact> <message>`` when ``ko`` is omitted."""
        words = body.split()
        if len(words) < 2:
            return None
        best: Optional[tuple[int, str, str]] = None
        for message_len in range(1, min(4, len(words) - 1) + 1):
            message_words = words[-message_len:]
            contact_words = words[:-message_len]
            if not contact_words or not message_words:
                continue
            if contact_words[-1].lower() in {"to", "par", "pe"}:
                continue
            contact = " ".join(contact_words)
            message = " ".join(message_words)
            lowered = message.lower()
            score = 0
            if lowered in self._WHATSAPP_COMMON_MESSAGES:
                score += 12
            if lowered.split()[0] in self._WHATSAPP_MESSAGE_ACTIONS:
                score += 7
            if len(message_words) <= 2:
                score += 2
            if len(contact_words) >= 2:
                score += 2
            if message_len == 1:
                score += 1
            if best is None or score > best[0]:
                best = (score, contact, message)
        return None if best is None else (best[1], best[2])


    def _whatsapp_send_first_intent(self, normalised: str) -> Optional[dict[str, Any]]:
        """'whatsapp or abhishek ko hey message bhejo' -> whatsapp_send.

        Whisper often renders ``aur`` as ``or``, and the platform can lead the
        sentence: ``whatsapp [kholo] [or/aur/and/then/phir] <contact> ko
        <message> [message] <send-verb>``.  The trailing optional "message" is
        part of the verb phrase ("send message"), not the payload.  Fillers
        immediately after "whatsapp" ("mein", "pe", "on", ...) are stripped so
        they cannot leak into the contact name.  ``ko`` is optional:
        ``whatsapp vikas bharadwaj hey message karo`` also works.
        """
        normalised = _strip_whatsapp_lead_fillers(normalised)
        match = re.match(
            r"^(?:send\s+)?whatsapp\b\s*"
            r"(?:(?:kholo|kholiye|open|lao|chalo|khol\s+do)\b\s*)?"
            r"(?:or|aur|and|then|phir\b\s*)?"
            r"(?P<contact>.+?)\s+ko\s+"
            r"(?P<message>.+?)\s+"
            r"(?:(?P<msgprefix>message)\s+)?"
            r"(?P<verb>bhejo|bhej\s*do|bhejna|bhej\s*ke|send\s*karo|send|bolo|karo|de|kar\s*do)\s*$",
            normalised,
            flags=re.IGNORECASE,
        )
        if match:
            contact = match.group("contact").strip()
            message = match.group("message").strip()
            if contact and message:
                return self._intent(
                    "whatsapp_send",
                    contact,
                    {"contact": contact, "message": message},
                    0.9,
                    f"Send WhatsApp to {contact}: {message}",
                    requires_confirmation=True,
                )

        if not re.match(r"^(?:send\s+)?whatsapp\b", normalised, flags=re.IGNORECASE):
            return None

        # Without "ko": the contact and message share one space-delimited body,
        # so use common short messages to find the boundary.  This avoids
        # guessing for ordinary names/messages while keeping multi-word
        # contacts ("vikas bharadwaj") intact.
        suffix = re.search(
            r"\s+(?:(?P<msgprefix>message)\s+)?"
            r"(?P<verb>bhejo|bhej\s*do|bhejna|bhej\s*ke|send\s*karo|send|"
            r"bolo|karo|de|kar\s*do)\s*$",
            normalised,
            flags=re.IGNORECASE,
        )
        if suffix is not None:
            body = normalised[: suffix.start()].strip()
            body = re.sub(
                r"(?i)^(?:send\s+)?whatsapp\b\s*",
                "",
                body,
            )
            body = re.sub(
                r"(?i)^(?:kholo|kholiye|open|lao|chalo|khol\s+do)\b\s*",
                "",
                body,
            )
            body = re.sub(
                r"(?i)^(?:or|aur|and|then|phir)\b\s*",
                "",
                body,
            )
            split = self._whatsapp_split_no_ko(body)
            if split is not None:
                contact, message = split
                return self._intent(
                    "whatsapp_send",
                    contact,
                    {"contact": contact, "message": message},
                    0.9,
                    f"Send WhatsApp to {contact}: {message}",
                    requires_confirmation=True,
                )
        return None

    def _youtube_intent(self, normalised: str) -> Optional[dict[str, Any]]:
        """YouTube play command.

        Returns a clean ``youtube_play`` single step for the short form
        (``YouTube pe Arijit Singh chalao``) or a search+wait+click multi-step
        for natural Hinglish/colloquial commands (``bhai chrome ja ka youtube
        mein kesariya song play karo``) that actually opens the first result.
        """
        lowered = normalised.lower()
        if "youtube" not in lowered:
            return None
        if not re.search(
            r"\b(?:chalao|bajao|chal\s*do|play|karo|chala|chala\s*do|shuru|khole)\b",
            lowered,
        ):
            return None
        # Drop the YouTube/Chrome context and every spoken filler so the query
        # is clean: "bhai chrome ja ka youtube mein kesariya song play karo"
        # -> "kesariya song".
        text = _strip_hinglish_fillers(normalised, apps=True)
        if not text:
            return None
        # Emit the play plan (search -> wait -> click first video) for ANY
        # YouTube play request, clean or Hinglish.
        return _youtube_play_multistep(text)

    def _web_click_intent(self, normalised: str) -> Optional[dict[str, Any]]:
        """'page pe Login click karo' -> web_click (Chrome JS click by text)."""
        lowered = normalised.lower()
        if not re.search(
            r"\b(?:page|website|web\s+site|site|chrome|browser)\b", lowered
        ):
            return None
        if not re.search(r"\b(?:click|dabao|tap|kharab|press)\b", lowered):
            return None
        text = re.sub(
            r"(?i)^(?:page|website|web\s+site|site|chrome|browser)\s+(?:pe|par|mein|on)?\s*",
            "",
            normalised,
        ).strip()
        text = re.sub(
            r"(?i)\s+(?:click|dabao|tap|kharab|press)\s*(?:karo|kar\s*do|karna|karke|kr\s*do)?\s*$",
            "",
            text,
        ).strip()
        text = re.sub(r"(?i)^(?:click|dabao|tap)\s+", "", text).strip()
        text = text.strip(" ,.;:-")
        if not text or re.search(r"\b(?:click|dabao|tap|karo)\b", text.lower()):
            return None
        return self._intent(
            "web_click",
            text,
            {"button_label": text, "text": text},
            0.85,
            f"Click '{text}' on the page",
        )

    @governed_stage("brain")
    def _parse_with_cli(
        self,
        raw_text: str,
        visible_buttons: Optional[list[str]],
        area_name: str,
    ) -> Optional[dict[str, Any]]:
        """Ask the compiled CLI to parse; return None if it cannot answer."""
        del area_name  # the Rust parser is intent-driven, not area-aware
        buttons = [str(button) for button in (visible_buttons or []) if button]
        payload = json.dumps(
            [
                {"id": button, "label": button, "clickable": True, "editable": False}
                for button in buttons
            ]
        )
        command = [
            self.cli_path,
            "--db",
            str(self.db_path),
            "--parse",
            raw_text or "",
            "--buttons",
            payload,
        ]
        try:
            result = subprocess.run(command, capture_output=True, text=True, timeout=15)
        except (OSError, subprocess.SubprocessError):
            return None
        if result.returncode != 0:
            return None
        try:
            data = json.loads(result.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError):
            return None
        if not isinstance(data, dict):
            return None
        return self._baton_to_intent(data, raw_text or "")

    def _baton_to_intent(
        self,
        baton: dict[str, Any],
        original_text: str,
    ) -> Optional[dict[str, Any]]:
        """Flatten the core's Baton (one step) into the app's intent dict."""
        del original_text  # kept for symmetry with the Python engine's signature
        steps = baton.get("steps") or []
        if not steps:
            return None
        return self._normalize_step(steps[0])

    def _llm_step_to_baton(self, step: dict[str, Any]) -> dict[str, Any]:
        """Convert the LLM's {action,target,text} step into the internal shape."""
        action = str(step.get("action") or step.get("domain") or "")
        target = str(step.get("target") or "")
        text = "" if step.get("text") is None else str(step.get("text"))
        confidence = float(step.get("confidence", 0.85))
        confirm = bool(step.get("requires_confirmation", False))

        def out(domain: str, t: str, params: dict[str, str]) -> dict[str, Any]:
            return {
                "action_domain": domain,
                "target": t,
                "parameters": params,
                "confidence": confidence,
                "requires_confirmation": confirm,
            }

        if action == "type_text":
            value = text or target
            return out("type_text", value, {"text": value})
        if action == "open_app":
            app = target or text
            return out("open_app", app, {"app": app})
        if action == "open_url":
            url = target or text
            return out("open_url", url, {"url": url, "browser": str(step.get("browser") or "Google Chrome")})
        if action == "browser_search":
            query = target or text
            return out("browser_search", query, {"query": query, "browser": str(step.get("browser") or "Google Chrome")})
        if action == "youtube_search":
            query = target or text
            return out("youtube_search", query, {"query": query})
        if action == "press_hotkey":
            key = str(step.get("key") or target)
            mods = step.get("modifiers") or []
            if isinstance(mods, str):
                mods = [mods]
            return out("press_hotkey", key, {"key": key, "modifiers": list(mods)})
        if action == "clipboard_set":
            value = text or target
            return out("clipboard_set", value, {"text": value})
        if action == "clipboard_get":
            return out("clipboard_get", "", {})
        if action == "chrome_js":
            js = text or target
            return out("chrome_js", js, {"js": js})
        if action == "wait_seconds":
            secs = text or target
            return out("wait_seconds", secs, {"seconds": secs})
        if action == "system_control":
            act = target or text
            return out("system_control", act, {"action": act})
        if action == "ui_snapshot":
            return out("ui_snapshot", "", {})
        if action == "ui_click":
            label = target or text
            return out(
                "ui_click", label, {"label": label, "button_label": label}
            )
        if action == "browser_inspect":
            return out("browser_inspect", "", {})
        if action == "browser_fill":
            query = target or text
            value = text or target
            submit = bool(step.get("submit", False))
            return out(
                "browser_fill",
                query,
                {"query": query, "text": value, "submit": str(submit).lower()},
            )
        if action == "browser_click":
            selector = target or text
            return out(
                "browser_click",
                selector,
                {"label_or_selector": selector, "selector": selector},
            )
        if action == "browser_read":
            selector = target or text
            return out("browser_read", selector, {"selector": selector})
        if action == "browser_copy":
            selector = target or text
            return out("browser_copy", selector, {"selector": selector})
        if action == "whatsapp_read":
            return out("whatsapp_read", "", {})
        if action == "whatsapp_send":
            contact = target or text
            message = text or target
            return {
                "action_domain": "whatsapp_send",
                "target": contact,
                "parameters": {"contact": contact, "message": message},
                "confidence": confidence,
                "requires_confirmation": True,
            }
        # Unknown action: keep the text/target, minimal params.
        params = {"text": text} if text else {}
        return out(action or "respond", target or text, params)

    def _normalize_step(self, step: dict[str, Any]) -> dict[str, Any]:
        """Normalize one baton step into the app's intent field dict."""
        if "action_domain" not in step and "action" in step:
            step = self._llm_step_to_baton(step)
        domain = str(step.get("action_domain", "respond"))
        parameters = {
            str(key): str(value) for key, value in (step.get("parameters") or {}).items()
        }
        if domain == "document_excel" and "entry" in parameters and "item" not in parameters:
            enriched = self._khata_params(parameters["entry"])
            parameters.setdefault("customer", enriched.get("customer", ""))
            parameters.setdefault("item", enriched.get("item") or "khata entry")
            parameters.setdefault("amount", enriched.get("amount", ""))

        if domain == "document_excel":
            summary = (
                f"Add {parameters.get('amount') or 'an entry'} rupees to khata for "
                f"{parameters.get('customer') or 'a customer'}: "
                f"{parameters.get('item') or 'khata entry'}"
            )
        elif domain == "undo":
            summary = "Undo the last entry"
        elif domain == "news_brief":
            summary = "Read today's news briefing"
        elif domain == "explain_screen":
            summary = "Explain the current screen"
        elif domain == "open_app":
            summary = f"Open {step.get('target', '')}"
        elif domain == "remote_click":
            summary = f"Click {parameters.get('button_label') or step.get('target', '')}"
        elif domain == "type_text":
            summary = f"Type: {parameters.get('text', '')}"
        elif domain == "ui_snapshot":
            summary = "Inspect the current screen"
        elif domain == "ui_click":
            summary = f"Click {parameters.get('label') or step.get('target', '')}"
        elif domain == "browser_inspect":
            summary = "Inspect the active browser tab"
        elif domain == "browser_fill":
            summary = (
                f"Fill {parameters.get('query') or step.get('target', '')} "
                f"with {parameters.get('text', '')}"
            )
        elif domain == "browser_click":
            summary = (
                f"Click {parameters.get('label_or_selector') or parameters.get('selector') or step.get('target', '')} "
                "in the browser"
            )
        elif domain == "browser_read":
            summary = "Read the page text"
        elif domain == "browser_copy":
            summary = "Copy the page text"
        elif domain == "whatsapp_read":
            summary = "Check unread WhatsApp messages"
        elif domain == "whatsapp_send":
            summary = f"Send WhatsApp to {parameters.get('contact') or step.get('target', '')}"
        elif domain == "document_pdf":
            summary = "Read the document"
        else:
            summary = str(parameters.get("text") or f"{domain}: {step.get('target', '')}")

        intent: dict[str, Any] = {
            "action_domain": domain,
            "target": str(step.get("target", "reply")),
            "parameters": parameters,
            "confidence": float(step.get("confidence", 0.85)),
            "requires_confirmation": bool(step.get("requires_confirmation", False)),
            "summary": summary,
        }
        if domain == "respond":
            # The core's fallback carries its default confidence; the app
            # contract is that unrecognised input is low-confidence, so map the
            # fallback into the blocked band instead of letting a no-op clear
            # the 0.70 gate.
            intent["confidence"] = min(intent["confidence"], 0.25)
        return intent

    def _steps_to_intent(
        self,
        steps: list[dict[str, Any]],
        original_text: str,
    ) -> Optional[dict[str, Any]]:
        """Build a multi-step intent preserving EVERY step (for _execute_steps)."""
        normalized = [self._normalize_step(s) for s in steps if isinstance(s, dict)]
        if not normalized:
            return None
        intent = dict(normalized[0])
        intent["steps"] = normalized
        intent["original"] = original_text
        intent["summary"] = " \u2192 ".join(str(s.get("summary") or "") for s in normalized)
        confidences = [float(s.get("confidence", 0.85)) for s in normalized]
        intent["confidence"] = max(0.0, min(confidences))
        intent["requires_confirmation"] = any(
            bool(s.get("requires_confirmation")) for s in normalized
        )
        return intent

    # -------------------------------------------------------------- optional LLM

    def resolve(
        self,
        raw_text: str,
        visible_buttons: Optional[list[str]] = None,
        area_name: str = "Jammu",
    ) -> dict[str, Any]:
        """Public alias used by callers/tests: parse through the full resolver."""
        return self.parse_command(raw_text, visible_buttons, area_name)

    def _tab_remote(self) -> Optional[Any]:
        if self.remote is not None:
            return self.remote
        try:
            from omnivoice_py.remote.macos_remote import MacOsRemote
        except Exception:
            return None
        return MacOsRemote()

    def _close_tab_via_remote(
        self, method_name: str, hotkey: str, modifiers: list[str]
    ) -> tuple[bool, str]:
        remote = self._tab_remote()
        if remote is None:
            return False, "browser tab close is unavailable"

        result = None
        method = getattr(remote, method_name, None)
        if callable(method):
            try:
                result = method()
            except Exception:
                result = None

        if result is None:
            press = getattr(remote, "press_hotkey", None)
            if callable(press):
                try:
                    result = press(hotkey, modifiers)
                except Exception:
                    result = (False, "press_hotkey failed")
        else:
            press = getattr(remote, "press_hotkey", None)
            if callable(press):
                native_ok = bool(result[0]) if isinstance(result, tuple) else bool(result)
                if not native_ok:
                    try:
                        result = press(hotkey, modifiers)
                    except Exception:
                        result = (False, "press_hotkey failed")

        if isinstance(result, tuple):
            return bool(result[0]), str(result[1] if len(result) > 1 else "")
        return bool(result), "closed"

    def close_tab(self) -> tuple[bool, str]:
        """Close the frontmost browser tab natively (Cmd+W)."""
        return self._close_tab_via_remote("close_tab", "w", ["command"])

    def close_all_tabs(self) -> tuple[bool, str]:
        """Close every tab in the frontmost browser natively.

        Uses AppleScript for Chrome/Safari/Arc when possible, then Cmd+Shift+W.
        This is side-effecting; the app should require confirmation first.
        """
        return self._close_tab_via_remote(
            "close_all_tabs", "w", ["command", "shift"]
        )

    # -------------------------------------------------------------- optional LLM

    @governed_stage("brain")
    def _legacy_plan_to_tool_plan(
        self, data: dict[str, Any]
    ) -> Optional[dict[str, Any]]:
        """Convert the old {"steps":[{"action":...}]} LLM shape to Tool Registry steps.

        The model may still emit legacy action names.  Accepting them here keeps
        the old prompts/responses working, but every converted step is validated
        against the same registry before execution.
        """
        from omnivoice_py import tool_registry

        if not isinstance(data, dict):
            return None
        steps = data.get("steps")
        if not isinstance(steps, list) or not steps:
            return None

        action_to_tool = {
            action: tool for tool, action in tool_registry.TOOL_TO_ACTION.items()
        }
        converted: list[dict[str, Any]] = []
        for raw in steps:
            if not isinstance(raw, dict):
                return None
            args = dict(raw.get("args") or raw.get("parameters") or {})
            target = str(raw.get("target") or "")
            text = str(raw.get("text") or "")
            if "tool" in raw and raw.get("tool") in tool_registry.TOOL_TO_ACTION:
                tool = str(raw["tool"])
                args = dict(raw.get("args") or raw.get("parameters") or {})
            else:
                action = str(
                    raw.get("action")
                    or raw.get("action_domain")
                    or raw.get("tool")
                    or ""
                )
                tool = action_to_tool.get(action)
                if tool is None:
                    return None
                self._fill_legacy_tool_args(tool, args, target, text)
            converted.append(
                {
                    "tool": tool,
                    "args": args,
                    "requires_confirmation": bool(
                        raw.get("requires_confirmation", False)
                    ),
                    "confidence": float(raw.get("confidence", 0.85)),
                }
            )
        return {"steps": converted}

    def _fill_legacy_tool_args(
        self,
        tool: str,
        args: dict[str, Any],
        target: str,
        text: str,
    ) -> None:
        """Fill target/text into the first arg slot an old action used."""
        if tool == "open_app":
            args.setdefault("app", target)
        elif tool in ("open_url", "open_website_in_chrome"):
            args.setdefault("url", target)
        elif tool in ("browser_search", "youtube_search", "play_youtube"):
            args.setdefault("query", target or text)
        elif tool == "type_text":
            args.setdefault("text", text or target)
        elif tool == "press_hotkey":
            args.setdefault("key", target)
            args.setdefault("modifiers", text or args.get("modifiers") or [])
        elif tool == "clipboard_set":
            args.setdefault("text", text or target)
        elif tool == "chrome_js":
            args.setdefault("js", text or target)
        elif tool == "wait_seconds":
            args.setdefault("seconds", target)
        elif tool == "system_control":
            args.setdefault("action", target)
        elif tool == "ui_click" or tool == "click_ui":
            args.setdefault("label", target)
        elif tool == "browser_fill":
            args.setdefault("query", target)
            args.setdefault("text", text)
        elif tool == "browser_click":
            args.setdefault("label_or_selector", target or args.get("selector"))
        elif tool in ("browser_read", "browser_copy"):
            selector = target or args.get("selector")
            if selector:
                args["selector"] = selector
            else:
                args.pop("selector", None)
        elif tool == "whatsapp_send":
            args.setdefault("contact", target)
            args.setdefault("text", text)
        elif tool in ("whatsapp_search", "whatsapp_read", "whatsapp_digest"):
            args.setdefault("query", target or text)

    @governed_stage("brain")
    def _planner_frontmost_app(self) -> str:
        try:
            snapshot = self.remote.get_ui_snapshot()
        except Exception:
            return ""
        return str(getattr(snapshot, "app_name", "") or "")

    def _planner_open_apps(self) -> list[str]:
        remote = self.remote
        for attr in ("open_apps", "get_open_apps", "running_apps"):
            value = getattr(remote, attr, None)
            if callable(value):
                try:
                    value = value()
                except Exception as exc:
                    if os.environ.get("OMNIVOICE_DEBUG_PLANNER"):
                        print(f"planner open_apps failed: {exc}")
                    continue
            if isinstance(value, list):
                return [str(item) for item in value if str(item).strip()]
        # macOS fallback: local AppleScript, no UI/automation capture.
        try:
            completed = subprocess.run(
                [
                    "osascript",
                    "-e",
                    (
                        'tell application "System Events" to get name of every process '
                        "whose background only is false"
                    ),
                ],
                capture_output=True,
                text=True,
                timeout=2,
                check=False,
            )
        except Exception:
            return []
        if completed.returncode != 0:
            return []
        return [
            line.strip()
            for line in (completed.stdout or "").splitlines()
            if line.strip()
        ]

    def _planner_context(
        self,
        raw_text: str,
        visible_buttons: Optional[list[str]],
        area_name: str,
    ) -> dict[str, Any]:
        """Compact text-only context for the planner.

        No screenshots, audio, or other binary media are included.
        """
        buttons = sorted(
            {
                str(button).strip()
                for button in (visible_buttons or [])
                if str(button).strip()
            },
            key=len,
            reverse=True,
        )[:64]
        return {
            "current_datetime": datetime.now().astimezone().isoformat(timespec="seconds"),
            "frontmost_app": self._planner_frontmost_app(),
            "open_apps": self._planner_open_apps(),
            "last_command": self._planner_last_command,
            "user_text": raw_text,
            "text": raw_text,
            "command": raw_text,
            "area": area_name,
            "visible_buttons": buttons,
            "tool_registry_schemas": tool_registry.TOOL_SCHEMAS,
            "tools": tool_registry.TOOL_SCHEMAS,
            "tool_registry_prompt": tool_registry.build_registry_prompt(),
        }

    def _tool_planner(
        self,
        raw_text: str,
        visible_buttons: Optional[list[str]],
        area_name: str,
    ) -> Optional[dict[str, Any]]:
        """Ask the planner for a validated Tool Registry plan.

        The planner receives text-only context (time, frontmost app, open apps,
        last command, user text, and the Tool Registry schemas).  A malformed or
        unsupported plan is rejected before it can reach the app.
        """
        if not self.planner_url:
            return None
        if should_manage_local_llm(self.planner_url):
            try:
                ensure_local_llm(self.planner_url)
            except Exception:
                return None
        context = self._planner_context(raw_text, visible_buttons, area_name)
        chain = os.environ.get("OMNIVOICE_PLANNER_CHAIN", "").strip()
        if chain:
            # Ordered failover chain (gemini,openai,custom,webhook,mcp,local).
            # The provider sends compact tool schemas, text-only context, and
            # logs the final result/fallback in the command bucket.
            provider_context = {
                key: value
                for key, value in context.items()
                if key
                not in {
                    "tool_registry_schemas",
                    "tools",
                    "tool_registry_prompt",
                }
            }
            try:
                from omnivoice_py.planner_provider import plan_with_failover

                result = plan_with_failover(
                    chain,
                    raw_text,
                    provider_context,
                    tool_registry.TOOL_SCHEMAS,
                    data_dir=getattr(self, "data_dir", None),
                    timeout=15.0,
                )
                if not result.get("ok"):
                    return None
                data = result.get("plan") or {}
                try:
                    plan = tool_registry.validate_plan(data)
                except tool_registry.ToolValidationError:
                    converted = self._legacy_plan_to_tool_plan(data)
                    if converted is None:
                        return None
                    plan = tool_registry.validate_plan(converted)
                if any(
                    float(step.get("confidence", 0.92)) < 0.70
                    for step in plan.get("steps") or []
                ):
                    self.last_backend = "clarify"
                    return _low_confidence_clarification(raw_text)
                return self._intent_from_tool_plan(plan, raw_text)
            except Exception:
                return None
        buttons = sorted(
            {
                str(button).strip()
                for button in (visible_buttons or [])
                if str(button).strip()
            },
            key=len,
            reverse=True,
        )[:64]
        corrections = self.recent_corrections(limit=10)
        lines = [
            tool_registry.build_registry_prompt(),
            "",
            "Planner context (JSON, text-only):",
            json.dumps(
                context,
                ensure_ascii=False,
                separators=(",", ":"),
                default=str,
            ),
            "",
            f"Command: {raw_text}",
            f"Area: {area_name}",
            "",
            "Available buttons:",
        ]
        lines.extend(f"- {button}" for button in buttons) if buttons else lines.append("- (none)")
        lines.append("")
        lines.append("Learned corrections (utterance -> corrected JSON):")
        if corrections:
            lines.extend(f"- {utterance} -> {corrected}" for utterance, corrected in corrections)
        else:
            lines.append("- (none)")
        lines.append("")
        lines.append(
            "Return the smallest ordered plan that fulfills the command. "
            "For close_all_tabs and other confirmation tools, still return them; "
            "the app will ask for confirmation."
        )
        body = json.dumps(
            {
                "model": self.planner_model,
                "messages": [{"role": "user", "content": "\n".join(lines)}],
                "context": context,
                "temperature": 0,
                "max_tokens": 1600,
            }
        ).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        if self.planner_api_key:
            headers["Authorization"] = f"Bearer {self.planner_api_key}"
        request = urllib.request.Request(
            self.planner_url,
            data=body,
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=15) as response:
                payload = json.loads(response.read().decode("utf-8"))
            data = self._extract_llm_json(payload)
            legacy_direct = False
            if (
                isinstance(data, dict)
                and "steps" not in data
                and ("action_domain" in data or "action" in data)
            ):
                # Some callers return a single Baton intent instead of a
                # {"steps":[...]} plan.  Wrap it as one legacy step so it can
                # still be validated through the same registry.
                data = {
                    "steps": [
                        {
                            "action": data.get("action_domain")
                            or data.get("action"),
                            "target": data.get("target") or "",
                            "text": data.get("summary") or "",
                            "args": data.get("parameters") or {},
                            "requires_confirmation": bool(
                                data.get("requires_confirmation", False)
                            ),
                            "confidence": float(data.get("confidence", 0.92)),
                        }
                    ]
                }
                legacy_direct = True
            legacy_plan = False
            try:
                plan = tool_registry.validate_plan(data)
            except tool_registry.ToolValidationError:
                # Accept the legacy action shape only if every step maps to a
                # real tool; never accept an unknown tool or invalid args.
                converted = self._legacy_plan_to_tool_plan(data)
                if converted is None:
                    return None
                plan = tool_registry.validate_plan(converted)
                legacy_plan = True
            legacy_plan = legacy_plan or legacy_direct
            if any(
                float(step.get("confidence", 0.92)) < 0.70
                for step in plan.get("steps") or []
            ):
                # One unreliable step would block the whole plan; ask instead
                # of executing a partially trustworthy multi-action command.
                self.last_backend = "clarify"
                return _low_confidence_clarification(raw_text)
            intent = self._intent_from_tool_plan(plan, raw_text)
            if legacy_plan:
                intent["legacy_plan"] = True
            return intent
        except Exception:
            return None

    def _intent_from_tool_plan(
        self,
        plan: dict[str, Any],
        original_text: str,
    ) -> dict[str, Any]:
        """Convert validated Tool Registry steps into Baton app steps."""
        steps: list[dict[str, Any]] = []
        requires_confirmation = False
        for index, item in enumerate(plan.get("steps") or [], 1):
            tool = str(item.get("tool") or "")
            args = dict(item.get("args") or {})
            action = tool_registry.TOOL_TO_ACTION.get(tool, tool)
            parameters = dict(args)
            # Normalise a few action-specific shapes into app parameters.
            if tool == "open_website_in_chrome":
                parameters.setdefault("browser", "Google Chrome")
            if tool == "read_region":
                parameters.setdefault("image_path", parameters.get("image_path") or "")
                parameters.setdefault("prompt", parameters.get("prompt") or "")
            if tool == "whatsapp_search":
                parameters.setdefault("query", parameters.get("query") or "")
            if tool == "vision_locate":
                parameters.setdefault("label", parameters.get("label") or parameters.get("target") or "")
            target = (
                parameters.get("app")
                or parameters.get("url")
                or parameters.get("query")
                or parameters.get("label")
                or parameters.get("contact")
                or parameters.get("action")
                or parameters.get("key")
                or ""
            )
            step = {
                "action_domain": action,
                "target": str(target),
                "parameters": parameters,
                "confidence": float(item.get("confidence", 0.92)),
            }
            if item.get("requires_confirmation"):
                step["requires_confirmation"] = True
                requires_confirmation = True
            steps.append(step)
        if not steps:
            return None  # type: ignore[return-value]
        min_confidence = min(float(step["confidence"]) for step in steps)
        if min_confidence < 0.70:
            # A low-confidence step blocks the whole plan; the app must not
            # execute an unreliable multi-action sequence.
            return _low_confidence_clarification(original_text)
        if len(steps) == 1:
            step = steps[0]
            return {
                "action_domain": step["action_domain"],
                "target": step.get("target", ""),
                "parameters": step.get("parameters") or {},
                "confidence": min_confidence,
                "requires_confirmation": bool(step.get("requires_confirmation", False)),
                "summary": step.get("summary") or f"Plan: {original_text}",
                "planner": "tool_registry",
                "steps": [step],
            }
        return {
            "action_domain": "multi_step",
            "target": str(steps[0].get("target") or ""),
            "parameters": {},
            "steps": steps,
            "confidence": min_confidence,
            "requires_confirmation": requires_confirmation,
            "summary": f"Plan: {original_text}",
            "planner": "tool_registry",
        }

    @governed_stage("brain")
    def _llm_intent(
        self,
        raw_text: str,
        visible_buttons: Optional[list[str]],
        area_name: str,
    ) -> Optional[dict[str, Any]]:
        """Ask llama-server for an ordered plan; return None on any failure.

        The model must reply with one JSON object of the form
        ``{"intent": "multi_step", "steps": [{"action","target","text"}]}``
        using only the macOS-remote action names. The whole call is best-effort:
        a timeout, refused connection, non-200 reply or malformed JSON all
        return None so the caller falls through to the compiled CLI and then
        the Python engine. Buttons are de-duplicated/capped; learned corrections
        come from the same SQLite table the Rust CLI uses. Markdown fences and
        surrounding prose are stripped before parsing so local models never fail
        to parse.
        """
        if should_manage_local_llm(self.llm_url):
            try:
                ensure_local_llm(self.llm_url)
            except Exception:
                return None
        buttons = sorted(
            {
                str(button).strip()
                for button in (visible_buttons or [])
                if str(button).strip()
            },
            key=len,
            reverse=True,
        )[:64]
        corrections = self.recent_corrections(limit=10)

        example_one = {
            "intent": "multi_step",
            "steps": [
                {"action": "open_url", "target": "https://www.youtube.com", "text": ""},
                {"action": "wait_seconds", "target": "2", "text": ""},
                {"action": "type_text", "target": "", "text": "lo-fi study beats"},
                {"action": "press_hotkey", "target": "return", "text": ""},
            ],
        }
        example_two = {
            "intent": "multi_step",
            "steps": [
                {"action": "open_url", "target": "https://www.example.com", "text": ""},
                {"action": "wait_seconds", "target": "2", "text": ""},
                {"action": "type_text", "target": "", "text": "Best AI video prompt"},
                {"action": "press_hotkey", "target": "return", "text": ""},
                {"action": "clipboard_set", "target": "", "text": "Best AI video prompt"},
                {"action": "open_url", "target": "https://www.instagram.com", "text": ""},
            ],
        }
        example_three = {
            "intent": "multi_step",
            "steps": [
                {"action": "open_url", "target": "https://www.example.com", "text": ""},
                {"action": "wait_seconds", "target": "2", "text": ""},
                {"action": "chrome_js", "target": "", "text": "document.querySelector('button').click()"},
                {"action": "type_text", "target": "", "text": "hello"},
                {"action": "press_hotkey", "target": "return", "text": ""},
            ],
        }
        example_four = {
            "intent": "multi_step",
            "steps": [
                {"action": "open_url", "target": "https://www.example.com", "text": ""},
                {"action": "wait_seconds", "target": "1", "text": ""},
                {"action": "browser_read", "target": "", "text": ""},
                {"action": "clipboard_set", "target": "", "text": "{{last_read}}"},
            ],
        }
        example_five = {
            "intent": "multi_step",
            "steps": [
                {"action": "whatsapp_send", "target": "abhishek", "text": "hey"},
            ],
        }

        lines = [
            "You are a command planner for a local Mac voice assistant.",
            "Plan the request as an ordered list of steps. Reply with ONE JSON object only,",
            "no prose, no markdown fences, and no extra keys; strictly this shape:",
            '  {"intent": "multi_step", "steps": [{"action": "...", "target": "...", "text": "..."}]}',
            "Use ONLY these actions (macOS remote primitives): open_app, open_url,",
            "  browser_search, youtube_search, type_text, press_hotkey, clipboard_set,",
            "  clipboard_get, chrome_js, wait_seconds, system_control, ui_snapshot,",
            "  ui_click, browser_inspect, browser_fill, browser_click, browser_read,",
            "  browser_copy.",
            "  whatsapp_read, whatsapp_send.",
            "To PLAY a song/video on YouTube: youtube_search(query), wait_seconds(2),",
            "  chrome_js(\"document.querySelector('ytd-video-renderer a#video-title')?.click()\").",
            "How to fill each step:",
            "  open_app {target: app name}",
            "  open_url {target: full url, optional text: browser}",
            "  browser_search {target: query, optional text: browser}",
            "  youtube_search {target: query}",
            "  type_text {text: what to type}  (target may duplicate the text)",
            "  press_hotkey {target: key, optional text: modifiers as a list}",
            "  clipboard_set {text: what to copy}",
            "  clipboard_get {}",
            "  chrome_js {text: JavaScript to run in the active Chrome tab}",
            "  wait_seconds {target: seconds}",
            "  system_control {target: action, e.g. volume_up / volume_down / mute / screenshot / dark_mode_toggle / open_folder:<path> / open_file:<path>}",
            "  ui_snapshot {}",
            "  ui_click {target: on-screen button/menu/text-field label}",
            "  browser_inspect {}",
            "  browser_fill {target: field placeholder/aria-label/name/id/CSS selector, text: value, optional submit: true}",
            "  browser_click {target: visible text / aria-label / CSS selector}",
            "  browser_read {target: optional CSS selector}",
            "  browser_copy {target: optional CSS selector}",
            "  whatsapp_read {}",
            "  whatsapp_send {target: contact, text: message}  (requires confirmation)",
            "'target' holds the primary value (app name / URL / query / key / seconds / action).",
            "'text' holds free text to type, copy, or JavaScript (type_text / clipboard_set / chrome_js).",
            "Order the steps left-to-right; insert wait_seconds between opening, typing and clicking.",
            "Speed-3: a later step may use the literal {{last_read}} in text/target to",
            "  feed the previous browser_read/get_ui_snapshot output into clipboard_set,",
            "  type_text, or browser_fill.",
            "Keep the plan minimal and ordered; never invent actions outside the list.",
            "",
            f"Command: {raw_text}",
            f"Area: {area_name}",
            "",
            "Available buttons:",
        ]
        if buttons:
            lines.extend(f"- {button}" for button in buttons)
        else:
            lines.append("- (none)")
        lines.append("")
        lines.append("Learned corrections (utterance -> corrected JSON):")
        if corrections:
            lines.extend(f"- {utterance} -> {corrected}" for utterance, corrected in corrections)
        else:
            lines.append("- (none)")
        lines.append("")
        lines.append("Example 1 (open a site, wait, type a query, press Enter):")
        lines.append(json.dumps(example_one, separators=(",", ":")))
        lines.append("")
        lines.append("Example 2 (open a page, wait, type a prompt, press Enter, copy it, then open another URL):")
        lines.append(json.dumps(example_two, separators=(",", ":")))
        lines.append("")
        lines.append("Example 3 (open a page, wait, click a button with chrome_js, then type and Enter):")
        lines.append(json.dumps(example_three, separators=(",", ":")))
        lines.append("")
        lines.append("Example 4 (read the page text, then copy it to the clipboard):")
        lines.append(json.dumps(example_four, separators=(",", ":")))
        lines.append("")
        lines.append("Example 5 (send a WhatsApp message: 'whatsapp or abhishek ko hey message bhejo' -> whatsapp_send to abhishek 'hey'):")
        lines.append(json.dumps(example_five, separators=(",", ":")))

        body = json.dumps(
            {
                "model": "llama3",
                "messages": [{"role": "user", "content": "\n".join(lines)}],
                "temperature": 0,
                "max_tokens": 1200,
            }
        ).encode("utf-8")
        request = urllib.request.Request(
            self.llm_url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
            method="POST",
        )

        try:
            # 15s budget: enough for a slow local model to answer a multi-app
            # plan, while still failing over to the Python engine.
            with urllib.request.urlopen(request, timeout=15) as response:
                payload = json.loads(response.read().decode("utf-8"))
            return self._intent_from_llm(
                self._extract_llm_json(payload), raw_text
            )
        except Exception:
            return None

    @staticmethod
    def _extract_llm_json(payload: Any) -> Any:
        """Pull the model's JSON out of a chat-completions response."""
        if isinstance(payload, dict) and "choices" in payload:
            choices = payload.get("choices") or []
            if not choices:
                return None
            message = choices[0].get("message") or {}
            content = message.get("content")
            if content is None:
                content = choices[0].get("text")
            if isinstance(content, str):
                return BrainBridge._parse_json_text(content)
            return content
        if isinstance(payload, str):
            return BrainBridge._parse_json_text(payload)
        return payload

    @staticmethod
    def _parse_json_text(text: str) -> Any:
        """Parse a model reply, tolerating ```/~~~ fences, prose around the
        JSON, and braces inside string literals (Qwen2.5-3B and similar)."""
        cleaned = (text or "").strip()
        # Take the content of the first fenced code block, if any.
        fenced = re.search(r"```[a-zA-Z]*\s*\n?(.*?)```", cleaned, re.DOTALL)
        if fenced is None:
            fenced = re.search(r"~~~[a-zA-Z]*\s*\n?(.*?)~~~", cleaned, re.DOTALL)
        if fenced is not None:
            cleaned = fenced.group(1).strip()
        try:
            return json.loads(cleaned)
        except ValueError:
            pass
        # Fall back to the first balanced {...} or [...] value, string-aware so
        # braces inside JS/string literals don't break the match.
        return BrainBridge._extract_balanced_json(cleaned)

    @staticmethod
    def _extract_balanced_json(text: str) -> Any:
        """Extract the first balanced {...} or [...] value, ignoring braces
        that appear inside string literals."""
        opener = closer = start = None
        for index, char in enumerate(text):
            if char in "{[":
                start, opener = index, char
                closer = "}" if char == "{" else "]"
                break
        if start is None:
            return None
        depth = 0
        in_string = False
        escaped = False
        for index in range(start, len(text)):
            char = text[index]
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char == opener:
                depth += 1
            elif char == closer:
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:index + 1])
                    except ValueError:
                        return None
        return None

    def _intent_from_llm(
        self,
        payload: Any,
        original_text: str,
    ) -> Optional[dict[str, Any]]:
        data = payload
        if isinstance(data, dict) and isinstance(data.get("intent"), dict):
            data = data["intent"]
        if isinstance(data, dict) and isinstance(data.get("baton"), dict):
            steps = data["baton"].get("steps") or []
            if steps:
                return self._steps_to_intent(steps, original_text)
        if (
            isinstance(data, dict)
            and isinstance(data.get("steps"), list)
            and data["steps"]
        ):
            return self._steps_to_intent(data["steps"], original_text)

        if not isinstance(data, dict):
            return None

        # New LLM single-step shape: {"action","target","text"} (no action_domain).
        if "action_domain" not in data and ("action" in data or "target" in data or "text" in data):
            data = self._llm_step_to_baton(data)
        domain = data.get("action_domain") or data.get("domain") or data.get("type")
        if not domain:
            return None

        raw_parameters = data.get("parameters") or {}
        if not isinstance(raw_parameters, dict):
            raw_parameters = {}
        parameters = {str(key): str(value) for key, value in raw_parameters.items()}

        target = (
            data.get("target")
            or parameters.get("target")
            or parameters.get("app")
            or "reply"
        )

        try:
            confidence = float(data.get("confidence", 0.7))
        except (TypeError, ValueError):
            confidence = 0.7
        confidence = max(0.0, min(1.0, confidence))

        intent: dict[str, Any] = {
            "action_domain": str(domain),
            "target": str(target),
            "parameters": parameters,
            "confidence": confidence,
            "requires_confirmation": bool(data.get("requires_confirmation", False)),
            "summary": str(data.get("summary") or f"{domain}: {target}"),
        }
        if intent["action_domain"] == "respond":
            intent["confidence"] = min(intent["confidence"], 0.25)
        return intent

    @staticmethod
    def _intent_to_baton(intent: dict[str, Any], original_text: str) -> dict[str, Any]:
        parameters = {
            str(key): str(value)
            for key, value in (intent.get("parameters") or {}).items()
        }
        return {
            "version": 1,
            "goal": str(
                intent.get("summary")
                or parameters.get("entry")
                or original_text
                or ""
            ),
            "constraints": [],
            "steps": [
                {
                    "id": "s1",
                    "action_domain": str(intent.get("action_domain", "respond")),
                    "target": str(intent.get("target", "reply")),
                    "parameters": parameters,
                    "confidence": float(intent.get("confidence", 0.7)),
                    "requires_confirmation": bool(intent.get("requires_confirmation", False)),
                }
            ],
            "written_by": "omnivoice-py",
            "token_budget": 1024,
        }

    def _correct_with_cli(
        self,
        original_text: str,
        intent: dict[str, Any],
        correction_text: str,
    ) -> Optional[dict[str, Any]]:
        """Apply a correction with the compiled CLI; None on any failure."""
        baton = self._intent_to_baton(intent, original_text)
        command = [
            self.cli_path,
            "--db",
            str(self.db_path),
            "--correct",
            original_text,
            "--baton",
            json.dumps(baton),
            "--fix",
            correction_text,
        ]
        try:
            result = subprocess.run(command, capture_output=True, text=True, timeout=15)
        except (OSError, subprocess.SubprocessError):
            return None
        if result.returncode != 0:
            return None
        try:
            data = json.loads(result.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError):
            return None
        if not isinstance(data, dict):
            return None
        updated = self._baton_to_intent(data, original_text)
        if updated is None:
            return None
        updated["corrected"] = (
            updated.get("parameters") != intent.get("parameters")
            or updated.get("target") != intent.get("target")
            or updated.get("summary") != intent.get("summary")
        )
        return updated

    @staticmethod
    def _intent(
        action_domain: str,
        target: str,
        parameters: dict[str, str],
        confidence: float,
        summary: str,
        requires_confirmation: bool = False,
    ) -> dict[str, Any]:
        return {
            "action_domain": action_domain,
            "target": target,
            "parameters": parameters,
            "confidence": float(confidence),
            "requires_confirmation": bool(requires_confirmation),
            "summary": summary,
        }

    @staticmethod
    def _khata_params(text: str) -> dict[str, str]:
        amount = _first_number(text)
        cleaned = text
        if amount:
            cleaned = cleaned.replace(amount, "", 1)
        customer = _customer_from(cleaned)
        item = _item_from(cleaned, amount)
        parameters = {"entry": text, "customer": customer, "item": item}
        if amount is not None:
            parameters["amount"] = amount
        return parameters

    @staticmethod
    def _khata_summary(text: str) -> str:
        params = BrainBridge._khata_params(text)
        amount = params.get("amount", "an entry")
        customer = params.get("customer") or "a customer"
        item = params.get("item") or "khata entry"
        return f"Add {amount} rupees to khata for {customer}: {item}"

    # ------------------------------------------------------------- correction

    def apply_correction(
        self,
        original_text: str,
        intent: dict[str, Any],
        correction_text: str,
    ) -> dict[str, Any]:
        """Apply a mid-stream edit (e.g. "420 nahi, 450 likho") and persist it."""
        if self.use_rust and self.cli_path:
            updated = self._correct_with_cli(original_text, intent, correction_text)
            if updated is not None:
                return updated
        return self._apply_correction_python(original_text, intent, correction_text)

    def _apply_correction_python(
        self,
        original_text: str,
        intent: dict[str, Any],
        correction_text: str,
    ) -> dict[str, Any]:
        """Pure-Python correction; also the fallback when the CLI is missing."""
        updated = deepcopy(intent)
        new_values = _numbers(correction_text)
        original_values = _numbers(original_text or "")
        new_value = new_values[-1] if new_values else None
        old_value = None

        if new_value is not None:
            candidates = [value for value in reversed(new_values) if value != new_value]
            candidates += [value for value in reversed(original_values) if value != new_value]
            for candidate in candidates:
                if self._intent_has_number(intent, candidate):
                    old_value = candidate
                    break

        if old_value is not None and old_value != new_value:
            for key, value in list(updated.get("parameters", {}).items()):
                updated["parameters"][key] = _replace_number(str(value), old_value, new_value)
            updated["target"] = _replace_number(str(updated.get("target", "")), old_value, new_value)
            updated["summary"] = _replace_number(str(updated.get("summary", "")), old_value, new_value)
            updated["corrected"] = True

        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT INTO learned_corrections (utterance, corrected_json, created_at) "
                "VALUES (?, ?, ?)",
                (
                    correction_text,
                    json.dumps(updated, ensure_ascii=False, default=str),
                    int(time.time()),
                ),
            )
            conn.commit()
        return updated

    @staticmethod
    def _intent_has_number(intent: dict[str, Any], number: str) -> bool:
        haystack = json.dumps(intent, ensure_ascii=False, default=str)
        return re.search(r"(?<!\d)" + re.escape(number) + r"(?!\d)", haystack) is not None

    # ------------------------------------------------------------ persistence

    def save_correction(self, utterance: str, corrected_json: str) -> int:
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(
                "INSERT INTO learned_corrections (utterance, corrected_json, created_at) "
                "VALUES (?, ?, ?)",
                (utterance, corrected_json, int(time.time())),
            )
            conn.commit()
            return int(cursor.lastrowid or 0)

    def recent_corrections(self, limit: int = 10) -> list[tuple[str, str]]:
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                "SELECT utterance, corrected_json FROM learned_corrections "
                "ORDER BY id DESC LIMIT ?",
                (max(0, int(limit)),),
            ).fetchall()
        return [(str(utterance), str(corrected)) for utterance, corrected in rows]


def _customer_from(text: str) -> str:
    match = re.search(
        r"^(?P<who>.+?)\s+(?:ka|ke|ki)\s+(?:udhaar|udaar|khata|ledger)",
        text,
        re.IGNORECASE,
    )
    return match.group("who").strip() if match else ""


def _item_from(text: str, amount: Optional[str]) -> str:
    cleaned = text
    if amount:
        cleaned = cleaned.replace(amount, "", 1)
    cleaned = re.sub(
        r"\b(?:udhaar|udaar|khata|khate|ledger|likho|karo|karna|de|do|batao|bataiye|add|ka|ke|ki)\b",
        " ",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,.;:-")
    return cleaned or "khata entry"


def _replace_number(text: str, old: str, new: str) -> str:
    if not old or old == new:
        return text
    return re.sub(r"(?<!\d)" + re.escape(old) + r"(?!\d)", new, text)


#: Openers and filler verbs/particles that never belong in an app name.
_APP_OPENER_RE = r"(?:kholo|kholiye|khol\s+do|open|lao|chalo|shuru)"
_APP_FILLER_WORDS = (
    "kholo", "kholiye", "khol", "open", "lao", "chalo", "shuru",
    "karo", "kar", "karna", "karke", "ja", "jaa", "jaka", "ka",
    "mein", "pe", "par", "se", "play", "baja", "bajao", "bhai",
    "bhaiya", "yaar", "chal", "do",
)
_APP_FILLER_RE = r"\b(?:" + "|".join(_APP_FILLER_WORDS) + r")\b"


_ACTION_WORD_RE = re.compile(
    r"\b(?:ko|message|messages|msg|bhejo|bolo|send|likho|likh|type|search|play|or|aur|call|dial|txt|text)\b"
)


def _app_target(text: str) -> str:
    # An action phrase (not an app) must never become the open_app target.
    if _ACTION_WORD_RE.search(text or ""):
        return ""
    cleaned = (text or "").strip()
    # Both "open notes app" and "notes app kholo" carry the opener at the
    # edge, so strip it from either end before dropping the " app" tail.
    cleaned = re.sub(rf"^{_APP_OPENER_RE}\s+", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(rf"\s+{_APP_OPENER_RE}\s*$", "", cleaned, flags=re.IGNORECASE)
    # Drop a standalone "app"/"application" tail. The whitespace before the
    # group is required so the "App" in "WhatsApp" is not truncated to "Whats".
    cleaned = re.sub(r"\s+(?:app|application)\s*$", "", cleaned, flags=re.IGNORECASE)
    # Drop filler verbs/particles so they never become the app target.
    cleaned = re.sub(_APP_FILLER_RE, " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,.;:-")
    return cleaned.lower()


#: Separators for spoken/written compound commands.  "aur"/"phir" are the
#: Hinglish equivalents; all are word-bounded so they do not split inside app
#: or title names.
_COMPOUND_SEPARATOR_RE = re.compile(r"\s+(?:and|then|aur|phir)\s+", re.IGNORECASE)
_COMPOUND_OPENER_RE = re.compile(
    r"^(?:open|kholo|kholiye|khol\s+do|launch|start)\s+", re.IGNORECASE
)
_COMPOUND_CLICK_RE = re.compile(
    r"^(?:click|tap|select|dabao|press)\s+", re.IGNORECASE
)
#: Objects that are usually UI items inside an already-open app, not apps to
#: launch.  Ordinal + object ("second project") is the strongest signal.
_UI_OBJECT_RE = re.compile(
    r"\b(?:project|file|document|note|card|item|window|tab|folder|email|"
    r"message|chat|image|photo|video|link|button|menu|row|entry|record|"
    r"page|screen)\b",
    re.IGNORECASE,
)
_UI_ORDINAL_RE = re.compile(
    r"\b(?:first|second|third|fourth|last|next|previous|new|current)\b",
    re.IGNORECASE,
)


def _split_compound_parts(text: str) -> list[str]:
    """Split a compound command on and/then/aur/phir into action parts."""
    return [
        part.strip(" ?.,;:")
        for part in _COMPOUND_SEPARATOR_RE.split(text or "")
        if part.strip(" ?.,;:")
    ]


def _looks_like_ui_target(text: str, app_target: str) -> bool:
    """True when "open X" should click a UI item rather than launch an app."""
    target = (app_target or "").strip().lower()
    if not target:
        return False
    if _FAST_APPS.get(target):
        return False
    # "second project", "new file", "next tab", etc. are in-app items.
    if _UI_ORDINAL_RE.search(target) and _UI_OBJECT_RE.search(target):
        return True
    # A bare object phrase is also a UI target ("open project", "click file").
    return bool(_UI_OBJECT_RE.search(target))


def _parse_compound_step(part: str) -> Optional[dict[str, Any]]:
    """Parse one part of a compound command into a Baton step."""
    text = (part or "").strip(" ?.,;:")
    if not text:
        return None

    opener = _COMPOUND_OPENER_RE.match(text)
    if opener is not None:
        app = _app_target(text)
        if not app:
            return None
        canonical = _FAST_APPS.get(app)
        if canonical is not None:
            return {
                "action_domain": "open_app",
                "target": canonical,
                "parameters": {"app": canonical},
            }
        if _looks_like_ui_target(text, app):
            label = text[opener.end() :].strip(" ?.,;:")
            if not label:
                return None
            return {
                "action_domain": "open_item",
                "target": label,
                "parameters": {"label": label, "button_label": label},
            }
        # Unknown app aliases ("vn") still go to open_app; the remote can
        # resolve them, and this is safer than clicking an arbitrary UI item.
        return {
            "action_domain": "open_app",
            "target": app,
            "parameters": {"app": app},
        }

    click = _COMPOUND_CLICK_RE.match(text)
    if click is not None:
        label = text[click.end() :].strip()
        label = re.sub(r"^(?:the\s+)", "", label, flags=re.IGNORECASE)
        label = re.sub(
            r"\s+(?:on\s+screen|in\s+the\s+app|of\s+the\s+app)?\s*$",
            "",
            label,
            flags=re.IGNORECASE,
        ).strip(" ?.,;:")
        if not label:
            return None
        return {
            "action_domain": "click_ui",
            "target": label,
            "parameters": {"label": label, "button_label": label},
        }
    return None


def _parse_reminder_ask(
    bridge, normalised: str, lowered: str
) -> Optional[dict[str, Any]]:
    """Parse "tell/remind me tomorrow ..." and Hinglish "yaad dilao ...".

    This intentionally runs before the scheduler parser so these natural
    reminder phrases land in Apple Reminders with an explicit due date/time,
    while "remind me to <task> tomorrow" keeps its existing scheduler path.
    """
    text = (normalised or "").strip()
    if not text:
        return None

    day: Optional[str] = None
    rest = ""
    tell_match = re.match(
        r"^(?:tell|ask)\s+me\s+(?P<day>next\s+day|tomorrow|kal)\b(?P<rest>.*)$",
        text,
        flags=re.IGNORECASE,
    )
    remind_match = re.match(
        r"^remind\s+me\s+(?P<day>next\s+day|tomorrow|kal)\b(?P<rest>.*)$",
        text,
        flags=re.IGNORECASE,
    )
    hinglish_match = re.match(
        r"^(?P<day>kal|aje)\b(?P<rest>.*)$", text, flags=re.IGNORECASE
    )
    yaad_match = re.match(
        r"^yaad\s+dilao\b(?P<rest>.*)$", text, flags=re.IGNORECASE
    )
    if tell_match is not None:
        day = tell_match.group("day").lower()
        rest = tell_match.group("rest").strip()
    elif remind_match is not None:
        day = remind_match.group("day").lower()
        rest = remind_match.group("rest").strip()
    elif hinglish_match is not None:
        day = hinglish_match.group("day").lower()
        rest = hinglish_match.group("rest").strip()
    elif yaad_match is not None:
        day = "today"
        rest = yaad_match.group("rest").strip()
    else:
        return None

    # Remove leading filler/verb wrappers: "that", "to", "mujhe", "yaad
    # dila dena", "bata dena", etc.  Keep "to do ..." intact.
    rest = re.sub(
        r"^(?:to|that)(?:\s*/\s*(?:to|that))?\b", "", rest, flags=re.IGNORECASE
    ).strip()
    rest = re.sub(r"^(?:mujhe|mere\s+liye|ko)\b", "", rest, flags=re.IGNORECASE).strip()
    rest = re.sub(
        r"^(?:tell\s+me|remind\s+me|reminder\s+for|yaad\s+dila\s+dena|"
        r"yaad\s+dilao|bata\s+dena|batao)\b",
        "",
        rest,
        flags=re.IGNORECASE,
    ).strip()

    # Optional time before the title: "tomorrow at 5 pm learn..." /
    # "tomorrow 5 baje ...".  Bare numbers are ambiguous with titles, so only
    # accept an explicit am/pm, baje/clock, HH:MM, or at/ko form.
    time_match = re.match(
        r"^(?:(?:at|ko|around)\s+)?"
        r"(?P<time>\d{1,2}(?::\d{2})?\s*(?:a\.?m\.?|p\.?m\.?|baje|clock)?)"
        r"(?:\s+(?P<tail>.+))?$",
        rest,
        flags=re.IGNORECASE,
    )
    clock: Optional[tuple[int, int]] = None
    if time_match is not None:
        token = time_match.group("time") or ""
        explicit_time = (
            bool(re.search(r"\b(?:am|pm|baje|clock)\b", token, re.IGNORECASE))
            or ":" in token
            or bool(re.match(r"^(?:at|ko|around)\b", rest, re.IGNORECASE))
        )
        if explicit_time:
            parsed = bridge._parse_clock_time(token)
            if parsed is not None:
                clock = parsed
                rest = (time_match.group("tail") or "").strip()

    title = re.sub(r"\s+", " ", rest).strip(" ?.,;:")
    if not title:
        return None
    # Strip a trailing command particle so "remind me tomorrow call mom karo"
    # still stores the task, not "karo".
    title = re.sub(
        r"\s+(?:karo|kar\s*do|karna|karke|kr\s*do)\s*$",
        "",
        title,
        flags=re.IGNORECASE,
    ).strip(" ?.,;:")
    if not title:
        return None

    day_key = day.lower()
    if day_key in {"tomorrow", "kal", "next day"}:
        due_date = date.today() + timedelta(days=1)
    else:
        due_date = date.today()
    if clock is None:
        clock = (9, 0)
    due_at = datetime.combine(due_date, dtime(*clock)).isoformat(timespec="seconds")
    return bridge._intent(
        "productivity",
        "add_reminder",
        {
            "tool": "add_reminder",
            "title": title,
            "due_date": due_date.isoformat(),
            "due_iso": due_at,
            "due_at": due_at,
            "time": f"{clock[0]:02d}:{clock[1]:02d}",
            "date": due_date.isoformat(),
        },
        0.95,
        f"Reminder: {title} on {due_date:%Y-%m-%d} at {clock[0]:02d}:{clock[1]:02d}",
    )


#: Known short site names resolved by ``_open_url_target``.
_KNOWN_SITES = {
    "youtube": "https://www.youtube.com",
    "google": "https://www.google.com",
    "gmail": "https://mail.google.com",
    "gemini": "https://gemini.google.com",
    "github": "https://github.com",
    "chatgpt": "https://chatgpt.com",
    "claude": "https://claude.ai",
    "maps": "https://maps.google.com",
    "linkedin": "https://www.linkedin.com",
    "twitter": "https://twitter.com",
    "x": "https://x.com",
    "instagram": "https://www.instagram.com",
}

_OPEN_SITE_RE = re.compile(r"\b(chatgpt|claude|gemini|github|gmail)\b", re.IGNORECASE)
_OPEN_BROWSERS = (
    ("chrome", "Google Chrome"),
    ("safari", "Safari"),
    ("firefox", "Firefox"),
    ("edge", "Microsoft Edge"),
)
_OPEN_ACTION_RE = re.compile(
    r"\b(?:open|kholo|kholiye|khol\s+do|launch|lao|chalo)\b",
    re.IGNORECASE,
)
_OPEN_PROMPT_MARKER_RE = re.compile(
    r"\b(?:ask|prompt|type|say|tell|write|message)\b",
    re.IGNORECASE,
)

#: Short site aliases used by Chrome-open commands.  Keep the host forms
#: explicit so "twitter" and "x" both open X, while unknown single words fall
#: back to https://<site>.com.
_CHROME_SITE_ALIASES = {
    "x": "https://x.com",
    "twitter": "https://x.com",
    "chatgpt": "https://chatgpt.com",
    "youtube": "https://youtube.com",
    "gmail": "https://mail.google.com",
    "github": "https://github.com",
    "instagram": "https://instagram.com",
    "linkedin": "https://linkedin.com",
    # Preserved aliases for existing shortcuts.
    "claude": "https://claude.ai",
    "gemini": "https://gemini.google.com",
    "google": "https://www.google.com",
    "maps": "https://maps.google.com",
}
_CHROME_SITE_STOPWORDS = {
    "a",
    "an",
    "app",
    "application",
    "browser",
    "default",
    "me",
    "my",
    "page",
    "site",
    "the",
    "this",
    "that",
    "tab",
    "website",
}
_CHROME_OPEN_RE = re.compile(
    r"^(?:(?P<chrome_lead>chrome\s+(?:(?:mein|pe|in)\s+)?)"
    r"|(?P<open_lead>open\s+|kholo\s+|khol\s+do\s+))"
    r"(?P<site>[a-z0-9][a-z0-9.-]*)(?P<rest>.*)$",
    re.IGNORECASE,
)


def _chrome_site_url(site: str) -> str:
    key = site.strip().lower().strip(" .")
    if key in _CHROME_SITE_ALIASES:
        return _CHROME_SITE_ALIASES[key]
    if key.startswith(("http://", "https://")):
        return key
    if re.match(r"^[\w.-]+\.[a-z]{2,}(?:/.*)?$", key, re.IGNORECASE):
        return "https://" + key
    return f"https://{key}.com"


def _chrome_prompt_from_tail(tail: str) -> str:
    tail = re.sub(
        r"(?i)\s+(?:and\s+)?(?:send|message|bhejo|bhej\s*do|bhej\s*ke|"
        r"karo|kar\s*do|please|era)\s*$",
        "",
        tail,
    )
    tail = re.sub(
        r"(?i)\s+(?:to|on|in|for)\s+(?:the\s+)?"
        r"(?:chatgpt|claude|gemini|github|gmail|youtube|x|twitter|instagram|linkedin)"
        r"\b.*$",
        "",
        tail,
    )
    tail = re.sub(r"^(?:\s*(?:to|the|me)\s*)+", "", tail).strip(" ,.;:-")
    if tail.lower() in {
        "",
        "karo",
        "kar do",
        "karna",
        "please",
        "era",
        "bhejo",
        "bhej do",
    }:
        return ""
    return tail


def _chrome_open_intent(normalised: str) -> Optional[dict[str, Any]]:
    """Route Chrome site-open phrases to ``open_website_in_chrome``.

    Handles "chrome mein <site> open karo", "chrome <site> open karo", and
    "open <site> in chrome" with one alias/fallback map.
    """
    lowered = normalised.lower()
    if not re.search(r"\bchrome\b", lowered):
        return None
    if not re.search(
        r"\b(?:open|khol(?:e|i)?\s*(?:do)?|launch|chalo)\b", lowered
    ):
        return None
    match = _CHROME_OPEN_RE.match(normalised.strip())
    if match is None:
        return None
    site = match.group("site")
    if site.lower() in _CHROME_SITE_STOPWORDS:
        return None
    url = _chrome_site_url(site)

    prompt = ""
    after_site = normalised[match.end("site") :]
    marker = _OPEN_PROMPT_MARKER_RE.search(after_site)
    if marker is not None:
        prompt = _chrome_prompt_from_tail(after_site[marker.end() :])

    params: dict[str, Any] = {"url": url, "browser": "Google Chrome"}
    if prompt:
        params["prompt"] = prompt
    return BrainBridge._intent(
        "open_website_in_chrome",
        url,
        params,
        0.9,
        f"Open {url} in Google Chrome",
    )


def _open_site_shortcut(normalised: str) -> Optional[tuple[str, str, str]]:
    """Resolve ``<site> in chrome ...`` / ``chrome <site> open karo``.

    Returns ``(url, browser, prompt)`` or None.  The prompt is the optional
    trailing instruction after ``ask``/``prompt``/``type``/..., so
    ``open chatgpt in chrome ask hey to chatgpt`` prompts ChatGPT with ``hey``.
    """
    if not _OPEN_ACTION_RE.search(normalised):
        return None
    site_match = _OPEN_SITE_RE.search(normalised)
    if site_match is None:
        return None
    url = _KNOWN_SITES.get(site_match.group(1).lower())
    if url is None:
        return None

    browser = "Google Chrome"
    for name, label in _OPEN_BROWSERS:
        if re.search(rf"\b{re.escape(name)}\b", normalised, re.IGNORECASE):
            browser = label
            break

    prompt = ""
    after_site = normalised[site_match.end() :]
    marker = _OPEN_PROMPT_MARKER_RE.search(after_site)
    if marker is not None:
        tail = after_site[marker.end() :]
        tail = re.sub(
            r"(?i)\s+(?:and\s+)?(?:send|message|bhejo|bhej\s*do|bhej\s*ke|"
            r"karo|kar\s*do|please|era)\s*$",
            "",
            tail,
        )
        tail = re.sub(
            r"(?i)\s+(?:to|on|in|for)\s+(?:the\s+)?"
            r"(?:chatgpt|claude|gemini|github|gmail)\b.*$",
            "",
            tail,
        )
        tail = re.sub(
            r"^(?:\s*(?:to|the|me)\s*)+",
            "",
            tail,
        ).strip(" ,.;:-")
        if tail:
            prompt = tail
    return url, browser, prompt


def _open_site_shortcut_intent(normalised: str) -> Optional[dict[str, Any]]:
    """Open a known website in a named browser, optionally with a prompt."""
    resolved = _open_site_shortcut(normalised)
    if resolved is None:
        return None
    url, browser, prompt = resolved
    params: dict[str, Any] = {"url": url, "browser": browser}
    if prompt:
        params["prompt"] = prompt
    return BrainBridge._intent(
        "open_url",
        url,
        params,
        0.9,
        f"Open {url} in {browser}",
    )


def _extract_browser_search(normalised: str) -> Optional[tuple[str, str]]:
    """Return (query, browser) for a `search karo` utterance, else None."""
    lowered = normalised.lower()
    if "search" not in lowered:
        return None
    browser = "Google Chrome"
    for name, label in (
        ("chrome", "Google Chrome"),
        ("safari", "Safari"),
        ("firefox", "Firefox"),
    ):
        if name in lowered:
            browser = label
            break
    text = re.sub(
        r"(?i)^search\s+(?:for\s+)?",
        "",
        normalised,
    )
    text = re.sub(
        r"(?i)\s*(?:search karain|search karke|search kar do|search karna|search karo|search)\s*$",
        "",
        text,
    ).strip()
    text = re.sub(
        r"(?i)^(?:(?:google\s+chrome|chrome|safari|firefox|browser|google)\b\s*)?"
        r"(?:mein|pe|in|par)\b\s*",
        "",
        text,
    ).strip()
    query = _clean_research_query(_strip_hinglish_fillers(text, apps=False))
    if not query:
        return None
    return query, browser


def _open_url_target(normalised: str) -> Optional[str]:
    """Return a URL for `<site> kholo/open` style commands, else None."""
    lowered = normalised.lower()
    if not re.search(r"\b(?:kholo|kholiye|khol do|open|lao|chalo)\b", lowered):
        return None
    target = re.sub(
        r"^(?:kholo|kholiye|khol do|open|lao|chalo)\s+",
        "",
        normalised,
        flags=re.IGNORECASE,
    )
    target = re.sub(
        r"\s+(?:kholo|kholiye|khol do|open|lao|chalo)\s*$",
        "",
        target,
        flags=re.IGNORECASE,
    )
    target = re.sub(r"\s*(?:app|application)\s*$", "", target, flags=re.IGNORECASE).strip()
    if not target:
        return None
    if "://" in target:
        return target
    if re.match(r"^[\w.-]+\.[a-z]{2,}(?:/.*)?$", target, re.IGNORECASE):
        return "https://" + target
    site_match = _OPEN_SITE_RE.search(target)
    if site_match is not None:
        remainder = re.sub(
            rf"\b{re.escape(site_match.group(1))}\b", "", target, flags=re.IGNORECASE
        )
        remainder = re.sub(
            r"\b(?:in|on|pe|par|mein|open|kholo|kholiye|khol\s+do|launch|lao|chalo)\b",
            "",
            remainder,
            flags=re.IGNORECASE,
        )
        for name, _label in _OPEN_BROWSERS:
            remainder = re.sub(
                rf"\b{re.escape(name)}\b", "", remainder, flags=re.IGNORECASE
            )
        if not remainder.strip():
            return _KNOWN_SITES.get(site_match.group(1).lower())
    return _KNOWN_SITES.get(target.lower())


def _system_control_action(normalised: str) -> Optional[str]:
    """Map a volume/mute/screenshot utterance to a system_control action."""
    lowered = normalised.lower()
    if "screenshot" in lowered or "screen shot" in lowered:
        return "screenshot"
    if "mute" in lowered or "muut" in lowered:
        return "mute"
    if "volume" in lowered or "awaaz" in lowered or "sound" in lowered:
        if "kam" in lowered or "down" in lowered:
            return "volume_down"
        if "zyada" in lowered or "up" in lowered or "badh" in lowered:
            return "volume_up"
    if "dark mode" in lowered or "light mode" in lowered:
        return "dark_mode_toggle"
    folder_match = re.match(
        r"^(?:(?:open|kholo|khol do)\s+)?(folder|file)\s+"
        r"(?P<path>.+?)\s*(?:karo|kar\s*do|please|era)?\s*$",
        normalised,
        flags=re.IGNORECASE,
    )
    if folder_match:
        kind = (
            "open_folder"
            if folder_match.group(1).lower() == "folder"
            else "open_file"
        )
        return f"{kind}:{folder_match.group('path').strip()}"
    if "kam karo" in lowered or "kam karao" in lowered:
        return "volume_down"
    return None


_ACTION_VERBS = (
    "open", "kholo", "khol", "kholiye", "type", "likh", "likhun",
    "search", "click", "dabao", "tap", "press", "paste", "copy", "cut",
    "wait", "screenshot", "volume", "mute",
)


def _is_weak_rule(intent: dict[str, Any]) -> bool:
    """True for a low-confidence/unknown single-step rule match the LLM should
    be preferred over. A real multi-step plan is never 'weak' here."""
    if not isinstance(intent, dict):
        return False
    if intent.get("steps"):
        return False  # a full plan is not a partial single-step
    try:
        confidence = float(intent.get("confidence", 0.0))
    except (TypeError, ValueError):
        confidence = 0.0
    return intent.get("action_domain") == "respond" or confidence < 0.7


def _intent_is_matching_whatsapp_send(intent: dict[str, Any], shim: dict[str, Any]) -> bool:
    """True if the LLM intent is a WhatsApp send matching the deterministic
    shim's contact/message (flat, or a plan step). The LLM planner's action
    list does not include send_whatsapp, so this is False for its normal plans."""

    def _send_params(node):
        if not isinstance(node, dict):
            return None
        if node.get("action_domain") == "whatsapp_send" or node.get("action") in (
            "send_whatsapp",
            "whatsapp_send",
        ):
            params = node.get("parameters") or {}
            return (str(params.get("contact", "")), str(params.get("message", "")))
        return None

    shim_params = _send_params(shim)
    direct = _send_params(intent)
    if direct is not None:
        return direct == shim_params
    steps = intent.get("steps")
    if isinstance(steps, list):
        for step in steps:
            params = _send_params(step)
            if params is not None:
                return params == shim_params
    return False


#: Spoken-command fillers that never belong in an extracted query.
_FILLER_PATTERNS = (
    r"\b(?:bhai|bhaiya|yaar)\b",
    r"\bja\s+ka\b",
    r"\bjaka\b",
    r"\b(?:play\s+karo|bajao|bajao\s+karo|chalao|chal\s*do|chala\s*do|search\s+karo|kar\s*do|karna\s*ka|karo)\b",
    r"\b(?:mein|par|pe)\b",
)


def _strip_hinglish_fillers(text: str, apps: bool = False) -> str:
    """Remove spoken-command fillers so an extracted query is clean.

    With ``apps=True`` the YouTube/Chrome context words are dropped too (they
    are the target app, not part of the query).
    """
    out = text or ""
    for pattern in _FILLER_PATTERNS:
        out = re.sub(pattern, " ", out, flags=re.IGNORECASE)
    if apps:
        out = re.sub(r"\b(?:google\s+chrome|chrome|youtube)\b", " ", out, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", out).strip(" ,.;:-")


def _is_hinglish_command(text: str) -> bool:
    """True for natural Hinglish / colloquial play-search commands.

    Deliberately excludes the clean ``YouTube pe <song> chalao`` form so the
    simple single-step youtube_play rule still matches it (existing tests).
    """
    if not text or not text.strip():
        return False
    lowered = text.lower()
    if re.search(r"\b(?:bhai|bhaiya|yaar|ja\s+ka|jaka)\b", lowered):
        return True
    if re.search(r"\b(?:bajao|play\s+karo|search\s+karo|chal\s*do|chala\s*do)\b", lowered) and re.search(
        r"\b(?:youtube|chrome|song|music|video)\b", lowered
    ):
        return True
    return bool(
        re.search(r"\b(?:youtube|chrome)\s+(?:mein|par)\b", lowered)
        and re.search(r"\b(?:play|bajao|chalao|search|karo)\b", lowered)
    )


def _is_youtube_play_request(text: str) -> bool:
    """True for any play-a-thing-on-YouTube request (clean, English, or Hinglish).

    Used to route YouTube play to the LLM (when configured) instead of the
    naive shim, so it isn't swallowed as a plain query.
    """
    if not text or not text.strip():
        return False
    lowered = text.lower()
    if "youtube" not in lowered:
        return False
    return bool(
        re.search(
            r"\b(?:chalao|bajao|chal\s*do|play|karo|chala|chala\s*do|shuru|khole)\b",
            lowered,
        )
    )


def _youtube_play_multistep(query: str) -> dict[str, Any]:
    """A play plan: search YouTube, wait, then click the first video result."""
    click_js = "document.querySelector('ytd-video-renderer a#video-title')?.click()"
    return {
        "action_domain": "multi_step",
        "target": query,
        "parameters": {},
        "steps": [
            {
                "action_domain": "youtube_search",
                "target": query,
                "parameters": {"query": query},
                "confidence": 0.9,
                "requires_confirmation": False,
            },
            {
                "action_domain": "wait_seconds",
                "target": "2",
                "parameters": {"seconds": 2},
                "confidence": 0.9,
                "requires_confirmation": False,
            },
            {
                "action_domain": "chrome_js",
                "target": "",
                "parameters": {"js": click_js},
                "confidence": 0.9,
                "requires_confirmation": False,
            },
        ],
        "confidence": 0.9,
        "requires_confirmation": False,
        "summary": f"Play '{query}' on YouTube",
    }


def _is_multi_clause(text: str) -> bool:
    """True when a command chains multiple actions (and/aur/then/phir/commas
    or two or more distinct action verbs), so the LLM should build the plan
    instead of a partial single-step rule match."""
    if not text or not text.strip():
        return False
    lowered = text.lower()
    if re.search(r"\b(?:and|aur|or|then|phir|lekin|bas)\b", lowered):
        return True
    if "," in text and len([p for p in text.split(",") if p.strip()]) > 1:
        return True
    verbs = {v for v in _ACTION_VERBS if re.search(r"\b" + re.escape(v) + r"\b", lowered)}
    return len(verbs) >= 2


def _browser_for_app(app: str) -> str:
    lowered = (app or "").lower()
    if "safari" in lowered:
        return "Safari"
    if "firefox" in lowered:
        return "Firefox"
    return "Google Chrome"
