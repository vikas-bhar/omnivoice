"""On-screen vision integrations."""

from . import ocria_ocr
from .ocria_ocr import extract_text
from .wepm_vision import (
    WePMError,
    analyze_image,
    capture_screen,
    ensure_wepm,
    locate_on_screen,
    read_region,
)

__all__ = [
    "WePMError",
    "analyze_image",
    "capture_screen",
    "ensure_wepm",
    "extract_text",
    "locate_on_screen",
    "ocria_ocr",
    "read_region",
]