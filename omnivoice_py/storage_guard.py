"""Storage guard for transient TTS/screenshot files and bucket rotation.

OmniVoice creates short-lived WAVs (Kokoro), crops/screenshots (WePM), and a
JSONL command bucket.  This module keeps those from accumulating silently:
temporary files with OmniVoice-specific prefixes are removed after use/at
shutdown, and the bucket is capped at both size and row count.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

TEMP_PREFIXES = (
    "omnivoice-",
    "omnivoice_",
    "omnivoice-kokoro-",
    "omnivoice-wepm-",
    "omnivoice-screenshot-",
)
TEMP_SUFFIXES = (".wav", ".png", ".jpg", ".jpeg", ".mp3", ".m4a")


def _is_temp_file(path: Path) -> bool:
    try:
        name = path.name
    except OSError:
        return False
    return path.is_file() and name.startswith(TEMP_PREFIXES) and name.lower().endswith(TEMP_SUFFIXES)


def cleanup_temp_files(
    temp_dir: str | os.PathLike[str] | None = None,
    *,
    max_age_seconds: int = 0,
) -> int:
    """Remove OmniVoice temp WAV/screenshot files.

    ``max_age_seconds=0`` removes all matching files (the normal post-use path).
    A positive age only removes files older than that many seconds, which is
    useful at startup without deleting a file that is currently being written.
    Returns the number removed.
    """
    root = Path(temp_dir or os.environ.get("OMNIVOICE_TEMP_DIR") or os.environ.get("TMPDIR") or "/tmp").expanduser()
    if not root.is_dir():
        return 0
    cutoff = time.time() - float(max_age_seconds)
    removed = 0
    for path in root.iterdir():
        try:
            if not _is_temp_file(path):
                continue
            if max_age_seconds > 0 and path.stat().st_mtime > cutoff:
                continue
            path.unlink()
            removed += 1
        except OSError:
            # A file can be locked/vanishing; never let cleanup crash the app.
            continue
    return removed


cleanup_temps = cleanup_temp_files


def enforce_bucket_cap(
    path: str | os.PathLike[str],
    *,
    max_bytes: int = 5 * 1024 * 1024,
    max_rows: int = 10_000,
) -> int:
    """Drop oldest bucket rows when either cap is exceeded; returns kept count."""
    from omnivoice_py.command_bucket import CommandBucket

    bucket = CommandBucket(Path(path).parent, max_bytes=max_bytes, max_rows=max_rows)
    # Point the bucket at the exact path by temporarily using its parent path
    # name if needed; CommandBucket hard-codes command_bucket.jsonl, so this
    # helper expects that canonical filename.
    if Path(path).name != "command_bucket.jsonl":
        raise ValueError("enforce_bucket_cap expects command_bucket.jsonl")
    bucket.prune()
    return len(bucket.entries())


def storage_report(temp_dir: str | os.PathLike[str] | None = None) -> dict[str, int]:
    """Return counts/sizes for transient OmniVoice files and the command bucket."""
    root = Path(temp_dir or os.environ.get("OMNIVOICE_TEMP_DIR") or os.environ.get("TMPDIR") or "/tmp").expanduser()
    temp_files = [p for p in root.iterdir() if _is_temp_file(p)] if root.is_dir() else []
    bucket = Path(os.environ.get("OMNIVOICE_DATA_DIR") or Path.home() / "Library" / "Application Support" / "OmniVoice") / "command_bucket.jsonl"
    return {
        "temp_files": len(temp_files),
        "temp_bytes": sum(p.stat().st_size for p in temp_files if p.is_file()),
        "command_bucket_bytes": bucket.stat().st_size if bucket.is_file() else 0,
    }