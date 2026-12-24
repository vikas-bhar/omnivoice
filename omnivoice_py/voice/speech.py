"""Helpers that turn formatted agent output into natural spoken text.

The UI keeps the full formatted text (``display``/``message``); TTS gets a
short, plain-language version with markdown, URLs and bullets removed.
"""

from __future__ import annotations

import re

# A markdown link/image keeps its label but drops the destination.
_MARKDOWN_LINK_RE = re.compile(r"!?(?:\[([^\]]*)\]\([^)]*\))")
# Bare http(s)/www URLs, including trailing punctuation is intentionally
# left for the whitespace cleanup below.
_URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_HEADING_RE = re.compile(r"^\s*#{1,6}\s*")
_BULLET_RE = re.compile(r"^\s*(?:[-*•▪◦–—]\s*)+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_MAX_SPOKEN_SENTENCES = 2


def prepare_for_speech(text: str) -> str:
    """Return a concise, markdown-free version of ``text`` for speech.

    Markdown links are reduced to their label, URLs are removed, headings and
    bullets are flattened, and multi-sentence text is capped at two sentences
    so a long summary does not turn into a wall of text. The caller keeps the
    original formatted string for the UI; this function only affects audio.
    """
    if not text or not text.strip():
        return ""

    # Links first so their visible labels survive URL removal.
    text = _MARKDOWN_LINK_RE.sub(r"\1", text)
    text = _URL_RE.sub(" ", text)
    # Inline/code formatting and heading markers are not spoken.
    text = text.replace("`", "").replace("**", "").replace("*", "").replace("#", "")

    lines: list[str] = []
    for raw_line in text.splitlines():
        line = _HEADING_RE.sub("", raw_line)
        line = _BULLET_RE.sub("", line)
        line = line.strip()
        if line:
            lines.append(line)

    # Join wrapped lines and normalise spacing/punctuation before sentence
    # splitting so bullets and hard wraps do not create fragments.
    speech = re.sub(r"\s+", " ", " ".join(lines)).strip()
    speech = re.sub(r"\s+([,.;:!?])", r"\1", speech)

    sentences = [part.strip() for part in _SENTENCE_SPLIT_RE.split(speech) if part.strip()]
    if not sentences:
        return ""
    return " ".join(sentences[:_MAX_SPOKEN_SENTENCES])