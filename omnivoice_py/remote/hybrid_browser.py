"""Obscura + Chrome hybrid web engine.

Background read/research runs headless through the ``obscura`` CLI (no browser
window, no logged-in session touched). Logged-in / media / interactive tasks
(YouTube playback, WhatsApp, forms that need a real session) stay on the Chrome
DOM driver (``browser_dom``) or native apps.

Obscura is auto-detected from ``$OMNIVOICE_OBSCURA_BIN``, ``~/.local/bin/obscura``,
then PATH. When it is missing, or the task needs a live session, callers fall
back to Chrome (``route`` reports which backend to use).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import urllib.parse
import urllib.request
from typing import Any, Optional

from omnivoice_py.resource_governor import GOVERNOR, governed_stage

from .browser_dom import _chat_completion

DEFAULT_OBSCURA_PATH = os.path.expanduser("~/.local/bin/obscura")
MODEL_GOVERNOR = GOVERNOR
_BING_SEARCH = "https://www.bing.com/search?q="
_BRAVE_SEARCH = "https://search.brave.com/search?q="
_DDG_IA_URL = "https://api.duckduckgo.com/?"
_WIKIPEDIA_SUMMARY_URL = "https://en.wikipedia.org/api/rest_v1/page/summary/"
_CAPTCHA_PHRASES = (
    "prove human",
    "prove you are human",
    "duck symbol",
    "captcha",
    "unusual traffic",
    "verify you are human",
)

# Tasks that need a real logged-in session, media playback, or interactive
# input must not be routed to headless Obscura.
_CHROME_ONLY_HINTS = (
    "youtube",
    "youtu.be",
    "whatsapp",
    "web.whatsapp",
    "instagram",
    "facebook",
    "login",
    "sign in",
    "signin",
    "logged in",
    "play",
    "video",
    "movie",
    "interactive",
    "form",
    "checkout",
    "bank",
    "netbanking",
    "gpay",
    "phone pe",
)


def find_obscura() -> Optional[str]:
    """Return the Obscura executable path, or None when it is not installed."""
    candidates: list[str] = []
    env = os.environ.get("OMNIVOICE_OBSCURA_BIN")
    if env:
        candidates.append(env)
    candidates.append(DEFAULT_OBSCURA_PATH)
    on_path = shutil.which("obscura")
    if on_path:
        candidates.append(on_path)
    for candidate in candidates:
        if not candidate:
            continue
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
        resolved = shutil.which(candidate)
        if resolved:
            return resolved
    return None


def needs_chrome(task: str) -> bool:
    """True when a task needs a live session/media/interactive Chrome/native use."""
    lowered = (task or "").lower()
    return any(hint in lowered for hint in _CHROME_ONLY_HINTS)


def resolve_target(url_or_query: str) -> tuple[str, bool]:
    """Return (value, is_query).

    For a URL the value is the URL; for a search query it is the raw query
    (fetch_background builds a source-specific URL, so DuckDuckGo HTML is not
    the default search target).
    """
    text = (url_or_query or "").strip()
    if not text:
        return "", False
    if text.startswith(("http://", "https://")):
        return text, False
    return text, True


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
    quoted phrases are not mangled.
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


def route(task: str) -> dict[str, str]:
    """Choose the backend: chrome (live session/media/interactive) vs obscura (background)."""
    if needs_chrome(task):
        return {"backend": "chrome", "reason": "needs a live session/media/interactive page"}
    return {"backend": "obscura", "reason": "background read/research"}


def _parse_bullets(summary: str) -> list[str]:
    bullets: list[str] = []
    seen: set[str] = set()
    for raw in re.split(r"[\n\r]+", summary or ""):
        line = re.sub(r"^(?:\d+[.)]|[-*•])\s*", "", raw.strip()).strip()
        if len(line) < 12:
            continue
        key = line.lower()
        if key in seen:
            continue
        seen.add(key)
        bullets.append(line)
        if len(bullets) >= 5:
            break
    return bullets


def _extractive_bullets(text: str, limit: int = 5) -> list[str]:
    sentences = [
        s.strip()
        for s in re.split(r"(?<=[.!?])\s+", (text or "").strip())
        if len(s.strip()) >= 40
    ]
    sentences.sort(key=lambda s: len(s), reverse=True)
    bullets = sentences[:limit]
    if len(bullets) < 3:
        for line in (l.strip() for l in (text or "").splitlines()):
            cleaned = re.sub(r"^\s*[-*•]\s*", "", line)
            if len(cleaned) >= 40 and cleaned not in bullets:
                bullets.append(cleaned)
            if len(bullets) >= limit:
                break
    return bullets[:limit] if bullets else [(text or "")[:300]]


def looks_like_captcha(text: str) -> bool:
    """Return True when text looks like a CAPTCHA/bot-challenge page."""
    lowered = (text or "").lower()
    return any(phrase in lowered for phrase in _CAPTCHA_PHRASES)


_NAV_LABELS = frozenset({
    "results", "result", "search", "sign in", "sign up", "log in", "log out",
    "open in new tab", "all images", "images", "image", "videos", "video",
    "news", "maps", "shopping", "flights", "finance", "books", "ads", "ad",
    "advertisements", "advertisement", "sponsored", "related searches",
    "people also ask", "recent searches", "trending searches", "discussions",
    "copilots", "filter", "filters", "tools", "more", "show more", "web results",
    "all results", "about", "privacy", "terms", "settings", "feedback", "help",
    "corporate", "about google", "about bing", "about brave", "privacy policy",
    "terms of use", "send feedback", "how search works", "advertising",
    "business", "press", "copyright", "contact", "careers", "partners",
    "mobile", "view all", "all", "any", "none", "clear", "close", "back",
    "next", "previous", "page", "pages", "destination", "loading", "searching",
    "no results", "did you mean", "showing results", "sign in to continue",
    "create account", "log in to continue",
})


def _is_search_boilerplate_line(line: str) -> bool:
    """Return True for search-page navigation/result-count/menu lines."""
    stripped = line.strip()
    if not stripped:
        return True
    compact = re.sub(r"\s+", " ", stripped).lower().strip(" .,:;!?|")
    if not compact:
        return True
    if compact in _NAV_LABELS:
        return True
    if re.fullmatch(r"(?:about\s)?[\d,.ximv]+\s+(?:search\s+)?results?", compact):
        return True
    if re.match(r"^results?\s+for\s+", compact):
        return True
    if "open in new tab" in compact:
        return True
    if compact in {
        "sign in",
        "sign up",
        "log in",
        "log out",
        "create account",
        "sign in to continue",
        "log in to continue",
    }:
        return True
    if compact.startswith(("sign in", "log in")) and len(compact) <= 60:
        return True
    if not re.search(r"\d|[$€£]", compact):
        parts = [part for part in re.split(r"\s+", compact) if part]
        if len(parts) >= 2 and all(part in _NAV_LABELS for part in parts):
            return True
    return False


def _strip_search_boilerplate(text: str) -> str:
    """Remove search-page UI lines while preserving factual snippets."""
    kept = [
        line.strip()
        for line in (text or "").splitlines()
        if not _is_search_boilerplate_line(line)
    ]
    return "\n".join(kept).strip()


_TAIL_FRAGMENTS = frozenset({
    "see more", "read more", "learn more", "click here", "show more",
    "continue reading", "product details", "specification", "apply", "buy now",
})


def _is_source_noise_line(line: str) -> bool:
    """Drop breadcrumb URLs, bare domains, and other source chrome."""
    stripped = line.strip()
    if not stripped:
        return True
    lowered = stripped.lower()
    if "›" in stripped or (">" in stripped and "http" in lowered):
        return True
    if re.match(r"^https?://\S+", lowered):
        return True
    return bool(
        re.fullmatch(
            r"(?:https?://)?(?:www\.)?[a-z0-9](?:[a-z0-9-]*[a-z0-9])?"
            r"(?:\.[a-z0-9-]+)+(?:/[^\s]*)?",
            lowered,
        )
    )


def _clean_bullet(bullet: str) -> str:
    """Strip bullets/numbers, breadcrumbs, and trailing ellipsis fragments."""
    text = (bullet or "").strip()
    text = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", text)
    text = re.sub(r"^https?://\S+\s*(?:›|>)\s*", "", text, flags=re.IGNORECASE)
    if re.search(r"(?:\.{3,}|…)\s*$", text):
        before = re.sub(r"\s*(?:\.{3,}|…)\s*$", "", text).strip()
        if len(before) < 40 or before.lower() in _TAIL_FRAGMENTS:
            return ""
        text = before
    text = re.sub(r"\s+", " ", text).strip(" .,:;")
    if not re.search(r"[A-Za-z0-9]", text):
        return ""
    return text


def _strip_source_noise(text: str) -> str:
    """Remove search UI, breadcrumbs, domains, and ellipsis fragments."""
    kept: list[str] = []
    for line in (text or "").splitlines():
        if _is_search_boilerplate_line(line) or _is_source_noise_line(line):
            continue
        cleaned = _clean_bullet(line)
        if cleaned:
            kept.append(cleaned)
    return "\n".join(kept).strip()


def _bullet_score(bullet: str) -> tuple[int, int]:
    return (1 if re.search(r"\d|[$₹€£]", bullet) else 0, len(bullet))


def _clean_summary_item(bullet: str) -> str:
    item = _clean_bullet(bullet)
    if not item:
        return ""
    if _is_search_boilerplate_line(item) or _is_source_noise_line(item):
        return ""
    return item


def clean_summary_bullets(
    bullets: Any, text: str = "", limit: int = 5
) -> list[str]:
    """Return 3-5 formatted, human-readable bullets (or as many as exist)."""
    if bullets is None:
        raw: list[str] = []
    elif isinstance(bullets, str):
        raw = [bullets]
    else:
        raw = [str(bullet) for bullet in bullets]
    cleaned_text = _strip_source_noise(text)
    cleaned: list[str] = []
    seen: set[str] = set()
    for bullet in raw:
        item = _clean_summary_item(bullet)
        if item and item.lower() not in seen:
            seen.add(item.lower())
            cleaned.append(item)
    if len(cleaned) < 3:
        for bullet in _extractive_bullets(cleaned_text, limit=limit):
            item = _clean_summary_item(bullet)
            if item and item.lower() not in seen:
                seen.add(item.lower())
                cleaned.append(item)
            if len(cleaned) >= 3:
                break
    if len(cleaned) > limit:
        cleaned = sorted(cleaned, key=_bullet_score, reverse=True)[:limit]
    return [f"• {item}" for item in cleaned[:limit]]


def summarize_bullets(text: str, llm_url: Optional[str]) -> list[str]:
    """Return 3-5 formatted bullets: via the LLM (Qwen2.5-3B endpoint) when configured.

    Search-page boilerplate, breadcrumb URLs, bare domains, and trailing
    ellipsis fragments are stripped before the text is sliced/sent. CAPTCHA/
    bot-challenge pages are never sent to the LLM; return an empty list so the
    caller can fall back to another source or report the block.
    """
    if looks_like_captcha(text):
        return []
    text = _strip_source_noise(text)
    if not text:
        return []
    if llm_url:
        prompt = (
            "Summarise the following web page/search text for a voice assistant. "
            "Ignore search-page navigation, menus, buttons, result counts, ads, "
            "and boilerplate such as 'results', 'sign in', 'open in new tab', "
            "and 'all images videos news'. Extract only concrete facts: entities, "
            "dates, numbers, prices, currencies, ratings, and other key details. "
            "Return exactly 3-5 short bullet points, one line each, no numbering "
            "or markdown bullets. Do not invent details and do not repeat "
            "navigation text.\n\n"
            + text[:12000]
        )
        ok, summary = _chat_completion(prompt, llm_url, timeout=20.0)
        if ok and summary and summary != "empty summary":
            bullets = _parse_bullets(summary)
            if bullets:
                return clean_summary_bullets(bullets, text)
    return clean_summary_bullets(_extractive_bullets(text), text)


def _fetch_json(url: str, timeout: float) -> Any:
    request = urllib.request.Request(url, headers={"User-Agent": "OmniVoice/1.0"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        raw = response.read()
    return json.loads(raw.decode("utf-8", "replace"))


def _fetch_obscura(obscura: str, target: str, timeout: float) -> tuple[str, str]:
    """Run Obscura and return (stdout, stderr); stderr is set on failure."""
    cmd = [obscura, "--stealth", "fetch", target, "--dump", "text"]
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout, check=False
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return "", str(exc)
    stdout = (proc.stdout or "").strip()
    stderr = (proc.stderr or "").strip()
    if proc.returncode != 0:
        return "", stderr or f"Obscura fetch failed ({proc.returncode})"
    return stdout, stderr


def _fetch_ddg_ia(
    query: str, timeout: float
) -> tuple[Optional[str], str, str]:
    """Fetch the DuckDuckGo Instant Answer API; return (text, url, error)."""
    url = (
        _DDG_IA_URL
        + "q="
        + urllib.parse.quote_plus(query)
        + "&format=json&no_html=1"
    )
    try:
        payload = _fetch_json(url, timeout)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return None, url, f"DDG IA request failed: {exc}"
    if not isinstance(payload, dict):
        return None, url, "unexpected DDG IA response"

    parts: list[str] = []
    for key in ("AbstractText", "Abstract", "Answer"):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            parts.append(value.strip())
    related = payload.get("RelatedTopics")
    if isinstance(related, list):
        for item in related:
            if isinstance(item, str) and item.strip():
                parts.append(item.strip())
            elif isinstance(item, dict):
                text = item.get("Text")
                if isinstance(text, str) and text.strip():
                    parts.append(text.strip())
    text = " ".join(parts).strip() if parts else None
    if not text:
        return None, url, "empty answer"
    if looks_like_captcha(text):
        return None, url, "captcha"
    return text, url, ""


def _fetch_wikipedia_summary(
    query: str, timeout: float
) -> tuple[Optional[str], str, str]:
    """Fetch a Wikipedia REST page summary; return (text, page_url, error)."""
    title = (query or "").strip()
    slug = urllib.parse.quote(title.replace(" ", "_"), safe="")
    api_url = _WIKIPEDIA_SUMMARY_URL + slug
    page_url = f"https://en.wikipedia.org/wiki/{slug}"
    try:
        payload = _fetch_json(api_url, timeout)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return None, page_url, f"Wikipedia request failed: {exc}"
    if not isinstance(payload, dict):
        return None, page_url, "unexpected Wikipedia response"

    extract = payload.get("extract")
    if not isinstance(extract, str) or not extract.strip():
        extract = payload.get("description")
    if not isinstance(extract, str) or not extract.strip():
        return None, page_url, "empty answer"

    page = page_url
    content_urls = payload.get("content_urls")
    if isinstance(content_urls, dict):
        desktop = content_urls.get("desktop")
        if isinstance(desktop, dict) and isinstance(desktop.get("page"), str):
            page = desktop["page"]
    if looks_like_captcha(extract):
        return None, page, "captcha"
    return extract.strip(), page, ""


def _fail(message: str) -> dict[str, Any]:
    return {
        "ok": False,
        "message": message,
        "text": "",
        "bullets": [],
        "backend": "none",
        "mode": "background",
        "url": "",
        "query": False,
    }


def _success(
    text: str,
    url: str,
    backend: str,
    is_query: bool,
    llm_url: Optional[str],
) -> dict[str, Any]:
    if looks_like_captcha(text):
        return _fail("Page returned a CAPTCHA/bot challenge; refusing to summarize it")
    cleaned = _strip_source_noise(text)
    if not cleaned:
        return _fail("No usable content after removing search-page boilerplate")
    bullets = summarize_bullets(cleaned, llm_url)
    if not bullets:
        return _fail("Could not extract any summary from the page")
    kind = "search" if is_query else "page"
    return {
        "ok": True,
        "message": f"Background {kind} summarised ({len(bullets)} bullets)",
        "text": cleaned,
        "bullets": bullets,
        "backend": backend,
        "mode": "background",
        "url": url,
        "query": is_query,
    }


@governed_stage("hands")
def fetch_background(
    url_or_query: str,
    llm_url: Optional[str] = None,
    timeout: float = 45.0,
) -> dict[str, Any]:
    """Fetch a URL/query headless and summarise it in 3-5 bullets.

    Direct URLs go to Obscura. Search queries try Bing and then Brave via
    Obscura, then DuckDuckGo Instant Answer JSON, then the Wikipedia REST
    page summary. CAPTCHA/bot-challenge pages are never fed to the LLM and
    are skipped in favour of the next source; if every source is challenged,
    the call fails with a CAPTCHA error.

    Never raises and never opens a Chrome window. Returns a dict with ok,
    message, text, bullets, backend, mode ("background"), url and query.
    """
    llm_url = (llm_url or os.environ.get("OMNIVOICE_LLM_URL") or "").strip() or None
    target, is_query = resolve_target(url_or_query)
    if not target:
        return _fail("fetch_background needs a URL or a search query")
    query = _clean_research_query(target) if is_query else target
    if not query:
        return _fail("search query is empty after cleaning fillers")

    obscura = find_obscura()

    if not is_query:
        if not obscura:
            return _fail(
                "Obscura not found (install it or set OMNIVOICE_OBSCURA_BIN); "
                "use Chrome/native for logged-in or media tasks instead"
            )
        text, error = _fetch_obscura(obscura, target, timeout)
        if not text:
            return _fail(f"Obscura fetch failed: {error or 'no text'}")
        if looks_like_captcha(text):
            return _fail(
                "Page returned a CAPTCHA/bot challenge; refusing to summarize it"
            )
        return _success(text, target, "obscura", is_query, llm_url)

    errors: list[str] = []
    saw_captcha = False

    if obscura:
        for backend, base in (("bing", _BING_SEARCH), ("brave", _BRAVE_SEARCH)):
            url = base + urllib.parse.quote_plus(query)
            text, error = _fetch_obscura(obscura, url, timeout)
            if text and not looks_like_captcha(text):
                return _success(text, url, backend, is_query, llm_url)
            if text and looks_like_captcha(text):
                saw_captcha = True
            errors.append(f"{backend}: {error or 'empty or CAPTCHA'}")

    text, url, error = _fetch_ddg_ia(query, timeout)
    if text and not (error and "captcha" in error.lower()):
        return _success(text, url, "duck_duckgo_ia", is_query, llm_url)
    if error and "captcha" in error.lower():
        saw_captcha = True
    errors.append(f"duck_duckgo_ia: {error or 'empty'}")

    text, url, error = _fetch_wikipedia_summary(query, timeout)
    if text and not (error and "captcha" in error.lower()):
        return _success(text, url, "wikipedia", is_query, llm_url)
    if error and "captcha" in error.lower():
        saw_captcha = True
    errors.append(f"wikipedia: {error or 'empty'}")

    if saw_captcha:
        return _fail(
            "All sources returned a CAPTCHA/bot challenge; refusing to summarize it"
        )
    return _fail(
        "Could not fetch a usable summary from Bing/Brave, DuckDuckGo IA, "
        "or Wikipedia: " + "; ".join(errors)
    )