"""Changed-frame gate tests."""

from __future__ import annotations

import numpy as np

from omnivoice_py.vision.frame_cache import FrameCache


def _solid(value: int) -> np.ndarray:
    return np.full((200, 320, 3), value, dtype=np.uint8)


def test_frame_cache_skips_unchanged_frame_until_heartbeat():
    cache = FrameCache(threshold=1.5, heartbeat_s=2.0)

    first = cache.check(_solid(20), t=0.0)
    assert first.keep is True
    assert first.changed is True
    assert first.jpeg is not None

    second = cache.check(_solid(20), t=1.0)
    assert second.keep is False
    assert second.changed is False
    assert second.jpeg is None
    assert cache.skipped == 1

    heartbeat = cache.check(_solid(20), t=3.0)
    assert heartbeat.keep is True
    assert heartbeat.changed is False
    assert heartbeat.jpeg is not None


def test_frame_cache_sends_changed_frame():
    cache = FrameCache()

    assert cache.check(_solid(20), t=0.0).keep is True
    changed = cache.check(_solid(240), t=1.0)

    assert changed.keep is True
    assert changed.changed is True
    assert changed.diff > 100
    assert changed.jpeg is not None


def test_frame_cache_capture_helper_only_encodes_kept_frames():
    cache = FrameCache()
    captures = {"count": 0}

    def capture():
        captures["count"] += 1
        return _solid(20)

    assert cache.check_capture(capture, t=0.0) is not None
    assert cache.check_capture(capture, t=1.0) is None
    assert captures["count"] == 2
    assert cache.skipped == 1