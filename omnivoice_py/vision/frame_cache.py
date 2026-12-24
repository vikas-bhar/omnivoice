"""Changed-frame capture for vision/OCR requests.

Adapted from the idea in Freefall's capture gate: reduce to a stable gray
thumbnail, compare mean absolute difference, and send only frames that changed
enough (or that are due for a heartbeat so a stale view is never used).

The helper intentionally accepts numpy arrays (and Pillow images when Pillow is
installed) so it works in headless tests and in the model-less paths.  A
skipped frame costs zero VLM/token work; a kept frame is encoded once.
"""

from __future__ import annotations

import io
import struct
import zlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import Optional

import numpy as np

try:  # Pillow is optional here; numpy is enough for the gate itself.
    from PIL import Image  # type: ignore
except Exception:  # pragma: no cover - headless/minimal environments
    Image = None  # type: ignore

THUMB = (96, 60)
DEFAULT_THRESHOLD = 1.5
DEFAULT_HEARTBEAT_S = 2.0


def _resize_gray(gray: np.ndarray, max_w: int = THUMB[0], max_h: int = THUMB[1]) -> np.ndarray:
    """Block-reduce a grayscale float array without resizing dependencies."""
    if gray.ndim != 2:
        raise ValueError("expected a 2-D grayscale array")
    height, width = gray.shape
    if width <= max_w and height <= max_h:
        return gray
    scale = min(max_w / float(width), max_h / float(height))
    out_w = max(1, round(width * scale))
    out_h = max(1, round(height * scale))
    rows = np.linspace(0, height, out_h + 1, dtype=int)
    cols = np.linspace(0, width, out_w + 1, dtype=int)
    output = np.empty((out_h, out_w), dtype=np.float32)
    for y in range(out_h):
        for x in range(out_w):
            block = gray[rows[y] : rows[y + 1], cols[x] : cols[x + 1]]
            output[y, x] = float(block.mean()) if block.size else 0.0
    return output


def _to_gray(image: object) -> np.ndarray:
    if Image is not None and isinstance(image, Image.Image):
        array = np.asarray(image.convert("RGB"))
    elif isinstance(image, np.ndarray):
        array = image
    else:
        raise TypeError("frame_cache expects a numpy array or Pillow image")
    if array.ndim == 2:
        return _resize_gray(array.astype(np.float32))
    if array.ndim == 3:
        if array.shape[2] == 4:
            array = array[..., :3]
        if array.shape[2] == 3:
            return _resize_gray(array.astype(np.float32).mean(axis=2))
    raise ValueError("expected a grayscale or RGB image")


def _png_bytes(image: object) -> bytes:
    """Encode a grayscale/RGB array (or Pillow image) as PNG without Pillow."""
    if Image is not None and isinstance(image, Image.Image):
        array = np.asarray(image.convert("RGB"))
    elif isinstance(image, np.ndarray):
        array = image
    else:
        raise TypeError("cannot encode this frame type")
    if array.ndim == 2:
        array = np.dstack([array, array, array])
    if array.ndim == 3 and array.shape[2] == 4:
        array = array[..., :3]
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError("expected RGB image")
    array = np.clip(array, 0, 255).astype(np.uint8)
    height, width, _ = array.shape

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    raw = b"".join(b"\x00" + array[y].tobytes() for y in range(height))
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw, 9))
        + chunk(b"IEND", b"")
    )


def encode_jpeg(image: object, quality: int = 70) -> bytes:
    """Encode a frame for sending.

    Uses Pillow's JPEG encoder when available; otherwise returns PNG bytes so
    the gate still works in minimal environments.  The decision does not care
    about the container.
    """
    if Image is not None and isinstance(image, Image.Image):
        if image.mode != "RGB":
            image = image.convert("RGB")
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=quality, optimize=False)
        return buffer.getvalue()
    return _png_bytes(image)


def thumbnail(image: object) -> np.ndarray:
    return _to_gray(image)


def diff_score(previous: object | None, current: object) -> float:
    """Mean absolute difference of two gray thumbnails, 0..255. None -> 255."""
    if previous is None:
        return 255.0
    current_gray = _to_gray(current)
    if isinstance(previous, np.ndarray):
        previous_gray = previous
    else:
        previous_gray = _to_gray(previous)
    # Align tiny size differences by cropping to the smaller shape.
    height = min(previous_gray.shape[0], current_gray.shape[0])
    width = min(previous_gray.shape[1], current_gray.shape[1])
    if height == 0 or width == 0:
        return 255.0
    return float(
        np.abs(previous_gray[:height, :width] - current_gray[:height, :width]).mean()
    )


@dataclass
class FrameDecision:
    keep: bool
    changed: bool
    diff: float
    jpeg: Optional[bytes] = None
    reason: str = ""

    @property
    def sent(self) -> bool:
        return self.keep and self.jpeg is not None


class FrameCache:
    """Keep a thumbnail and only emit encoded frames for changed/heartbeat frames.

    Usage::

        cache = FrameCache()
        decision = cache.check(np.asarray(screenshot), t=time.monotonic())
        if decision.keep:
            send(decision.jpeg)

    ``check`` updates the last kept thumbnail when it keeps.  A frame older
    than ``heartbeat_s`` is kept even when visually unchanged, so a long-running
    vision loop cannot keep reasoning from a frozen screen.
    """

    def __init__(
        self,
        threshold: float = DEFAULT_THRESHOLD,
        heartbeat_s: float = DEFAULT_HEARTBEAT_S,
        max_edge: int = 1280,
        quality: int = 70,
    ) -> None:
        self.threshold = float(threshold)
        self.heartbeat_s = float(heartbeat_s)
        self.max_edge = int(max_edge)
        self.quality = int(quality)
        self._last_thumb: Optional[np.ndarray] = None
        self._last_kept_t: Optional[float] = None
        self.kept = 0
        self.skipped = 0

    def check(self, image: object, t: Optional[float] = None) -> FrameDecision:
        """Return a decision for *image* and update the kept-frame state."""
        if image is None:
            return FrameDecision(False, False, 255.0, None, "no image")
        thumb = _to_gray(image)
        score = diff_score(self._last_thumb, thumb)
        changed = score >= self.threshold
        heartbeat = self._last_kept_t is None or (
            t is not None and (t - self._last_kept_t) >= self.heartbeat_s
        )
        keep = changed or heartbeat
        if not keep:
            self.skipped += 1
            return FrameDecision(False, False, score, None, "unchanged")
        self._last_thumb = thumb
        self._last_kept_t = t
        self.kept += 1
        return FrameDecision(
            True,
            changed,
            score,
            encode_jpeg(image, self.quality),
            "changed" if changed else "heartbeat",
        )

    def check_capture(
        self,
        capture: Callable[[], object],
        t: Optional[float] = None,
    ) -> Optional[FrameDecision]:
        """Capture, decide, and return only kept decisions."""
        image = capture()
        decision = self.check(image, t=t)
        return decision if decision.keep else None

    def reset(self) -> None:
        self._last_thumb = None
        self._last_kept_t = None