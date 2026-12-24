"""LiteParse wrapper for OCRia-nano text extraction.

``liteparse`` is an optional dependency: the rest of OmniVoice keeps working
when it is not installed. ``read_region`` falls back to WePM vision when this
returns None.
"""

from __future__ import annotations

from typing import Optional


def extract_text(path: str) -> Optional[str]:
    """Extract text from ``path`` with OCRia-nano, or None if unavailable.

    The LiteParse call is intentionally lazy so importing OmniVoice does not
    require the optional OCR dependency.
    """
    try:
        from liteparse import LiteParse
    except Exception:
        return None

    try:
        parser = LiteParse(
            ocr_backend="ocria-nano",
            output_format="markdown",
        )
        result = parser.parse(path)
        return getattr(result, "text", None)
    except Exception:
        return None