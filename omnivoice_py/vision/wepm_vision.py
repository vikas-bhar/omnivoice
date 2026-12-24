"""On-screen vision through the WePocket/WePM llama-server.

The model is OpenAI-compatible at ``/v1/chat/completions``.  It is launched on
demand (port 8081) and reaped after 60s with no vision request so it does not
hold RAM indefinitely.
"""

from __future__ import annotations

import base64
import contextlib
import json
import mimetypes
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from functools import wraps
from pathlib import Path
from typing import Any, Optional

from omnivoice_py.resource_governor import GOVERNOR

MODEL_GOVERNOR = GOVERNOR

from . import ocria_ocr

DEFAULT_WEPM_URL = "http://127.0.0.1:8081/v1/chat/completions"
DEFAULT_WEPM_HEALTH_URL = "http://127.0.0.1:8081/health"
DEFAULT_WEPM_BIN = (
    "/Users/rakesh/.hermes/tools/llamacpp-metal-11671-darwin-arm64/llama-server"
)
DEFAULT_WEPM_MODEL = "tencent/WePocketModel1.0-2B-GGUF"
DEFAULT_IDLE_SECONDS = 60.0
DEFAULT_LAUNCH_TIMEOUT_SECONDS = 120.0
DEFAULT_REQUEST_TIMEOUT_SECONDS = 180.0
DEFAULT_SCREENSHOT_TIMEOUT_SECONDS = 30.0

_WEP_PROCESS: Any = None
_WEP_MANAGED = False
_WEP_LAST_ACTIVITY: Optional[float] = None
_WEP_MMPROJ_PATH: Optional[str] = None
_WEP_LOCK = threading.RLock()


class WePMError(RuntimeError):
    """Raised when the screen capture or WePM vision request fails."""


def _governed_eyes(function):
    """Run a vision stage while holding the single heavy ``eyes`` slot."""

    @wraps(function)
    def wrapper(*args, **kwargs):
        with GOVERNOR.acquire("eyes"):
            return function(*args, **kwargs)

    return wrapper


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, "") or default)
    except ValueError:
        return default


def _endpoint() -> str:
    return os.environ.get("OMNIVOICE_WEPM_URL", DEFAULT_WEPM_URL).strip()


def _health_url() -> str:
    override = os.environ.get("OMNIVOICE_WEPM_HEALTH_URL", "").strip()
    if override:
        return override
    parsed = urllib.parse.urlparse(_endpoint())
    if parsed.scheme and parsed.netloc:
        return f"{parsed.scheme}://{parsed.netloc}/health"
    return DEFAULT_WEPM_HEALTH_URL


def _model() -> str:
    return os.environ.get("OMNIVOICE_WEPM_MODEL", DEFAULT_WEPM_MODEL).strip()


def _idle_timeout() -> float:
    if os.environ.get("OMNIVOICE_WEPM_IDLE_SEC"):
        name = "OMNIVOICE_WEPM_IDLE_SEC"
    elif os.environ.get("OMNIVOICE_WEPM_IDLE_SECONDS"):
        name = "OMNIVOICE_WEPM_IDLE_SECONDS"
    else:
        return DEFAULT_IDLE_SECONDS
    return max(0.0, _env_float(name, DEFAULT_IDLE_SECONDS))


def _launch_timeout() -> float:
    return max(1.0, _env_float("OMNIVOICE_WEPM_LAUNCH_TIMEOUT_SECONDS", DEFAULT_LAUNCH_TIMEOUT_SECONDS))


def _request_timeout() -> float:
    return max(1.0, _env_float("OMNIVOICE_WEPM_REQUEST_TIMEOUT_SECONDS", DEFAULT_REQUEST_TIMEOUT_SECONDS))


def _health(timeout: float = 1.5) -> bool:
    request = urllib.request.Request(
        _health_url(),
        headers={"Accept": "application/json"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return 200 <= int(getattr(response, "status", 200)) < 300
    except Exception:
        return False


def _stop_process(process: Any) -> None:
    try:
        process.terminate()
        process.wait(timeout=3.0)
    except Exception:
        with contextlib.suppress(Exception):
            process.kill()
            process.wait(timeout=2.0)


def _terminate_wepm() -> None:
    """Stop a WePM process this module launched, if any."""
    global _WEP_PROCESS, _WEP_MANAGED, _WEP_LAST_ACTIVITY
    with _WEP_LOCK:
        process = _WEP_PROCESS
        _WEP_PROCESS = None
        _WEP_MANAGED = False
        _WEP_LAST_ACTIVITY = None
    if process is not None:
        _stop_process(process)


def _maybe_terminate_idle() -> None:
    """Reap a managed WePM server that has been idle for the timeout."""
    global _WEP_PROCESS, _WEP_MANAGED, _WEP_LAST_ACTIVITY
    with _WEP_LOCK:
        if not _WEP_MANAGED or _WEP_PROCESS is None:
            return
        if _WEP_LAST_ACTIVITY is None:
            return
        if time.monotonic() - _WEP_LAST_ACTIVITY < _idle_timeout():
            return
        process = _WEP_PROCESS
        _WEP_PROCESS = None
        _WEP_MANAGED = False
        _WEP_LAST_ACTIVITY = None
    _stop_process(process)


def shutdown() -> None:
    """Terminate the managed WePM server and clear its idle state."""
    _terminate_wepm()


def _hf_hub_cache() -> Path:
    raw = os.environ.get("HF_HUB_CACHE", "").strip()
    if raw:
        return Path(raw).expanduser()
    raw = os.environ.get("HF_HOME", "").strip()
    if raw:
        return Path(raw).expanduser() / "hub"
    return Path.home() / ".cache/huggingface/hub"


def _cached_mmproj() -> Optional[Path]:
    cache = _hf_hub_cache()
    repos = (
        "mradermacher/WePocketModel1.0-2B-GGUF",
        "tencent/WePocketModel1.0-2B-GGUF",
    )
    for repo in repos:
        root = cache / f"models--{repo.replace('/', '--')}"
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.suffix.lower() != ".gguf":
                continue
            name = path.name.lower()
            if "mmproj" not in name:
                continue
            try:
                if path.stat().st_size >= 100 * 1024 * 1024:
                    return path
            except OSError:
                continue
    return None


def _hf_download(repo: str, filename: str, dest: Path) -> bool:
    hf = shutil.which("hf")
    if not hf:
        return False
    try:
        completed = subprocess.run(
            [hf, "download", repo, filename, "--local-dir", str(dest.parent)],
            capture_output=True,
            text=True,
            timeout=1800,
        )
        return (
            completed.returncode == 0
            and dest.is_file()
            and dest.stat().st_size >= 100 * 1024 * 1024
        )
    except Exception:
        return False


def _download_hf_file(repo: str, filename: str, dest: Path) -> bool:
    if _hf_download(repo, filename, dest):
        return True

    url = f"https://huggingface.co/{repo}/resolve/main/{filename}"
    tmp = dest.with_name(f".{filename}.part")
    try:
        with urllib.request.urlopen(url, timeout=120) as response, open(
            tmp, "wb"
        ) as handle:
            shutil.copyfileobj(response, handle, length=1024 * 1024)
        if tmp.stat().st_size >= 100 * 1024 * 1024:
            os.replace(tmp, dest)
            return True
    except Exception:
        return False
    finally:
        try:
            tmp.unlink()
        except OSError:
            pass
    return False


def _download_mmproj() -> Path:
    local_dir = Path.home() / ".cache/omnivoice/wepm"
    local_dir.mkdir(parents=True, exist_ok=True)
    candidates = (
        (
            "mradermacher/WePocketModel1.0-2B-GGUF",
            "WePocketModel1.0-2B.mmproj-Q8_0.gguf",
        ),
        (
            "mradermacher/WePocketModel1.0-2B-GGUF",
            "WePocketModel1.0-2B.mmproj-f16.gguf",
        ),
    )
    for repo, filename in candidates:
        dest = local_dir / filename
        if dest.is_file() and dest.stat().st_size >= 100 * 1024 * 1024:
            return dest
        if _download_hf_file(repo, filename, dest):
            return dest
    raise WePMError("Could not find or download a WePocket mmproj")


def _resolve_mmproj() -> str:
    global _WEP_MMPROJ_PATH
    override = os.environ.get("OMNIVOICE_WEPM_MMPROJ", "").strip()
    if override:
        path = Path(override).expanduser()
        if not path.is_file():
            raise WePMError(f"WePM mmproj not found: {path}")
        return str(path)
    if _WEP_MMPROJ_PATH and Path(_WEP_MMPROJ_PATH).is_file():
        return _WEP_MMPROJ_PATH
    cached = _cached_mmproj()
    if cached is not None:
        _WEP_MMPROJ_PATH = str(cached)
        return _WEP_MMPROJ_PATH
    try:
        downloaded = _download_mmproj()
    except Exception as exc:
        raise WePMError(f"Could not locate/download WePM mmproj: {exc}") from exc
    _WEP_MMPROJ_PATH = str(downloaded)
    return _WEP_MMPROJ_PATH


def _launch_wepm_locked() -> Any:
    global _WEP_PROCESS, _WEP_MANAGED, _WEP_LAST_ACTIVITY
    binary = os.environ.get("OMNIVOICE_WEPM_BIN", DEFAULT_WEPM_BIN).strip()
    if not binary or not Path(binary).is_file():
        raise WePMError(f"WePM llama-server not found: {binary}")

    mmproj = _resolve_mmproj()
    command = [
        binary,
        "-hf",
        _model(),
        "--mmproj",
        mmproj,
        "--port",
        "8081",
        "-np",
        "1",
        "-c",
        "8192",
    ]
    log_path = os.path.expanduser(
        os.environ.get("OMNIVOICE_WEPM_LOG", "~/omnivoice-wepm.log")
    )
    log_dir = os.path.dirname(log_path)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)

    # If a previous managed process somehow survived, replace it.
    if _WEP_PROCESS is not None and _WEP_PROCESS.poll() is None:
        _terminate_wepm()

    try:
        with open(log_path, "ab", buffering=0) as log_handle:
            process = subprocess.Popen(
                command,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                close_fds=True,
            )
    except Exception as exc:
        raise WePMError(f"Could not launch WePM: {exc}") from exc

    deadline = time.monotonic() + _launch_timeout()
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise WePMError(
                f"WePM exited during launch (code {process.returncode}); see {log_path}"
            )
        if _health(timeout=1.0):
            _WEP_PROCESS = process
            _WEP_MANAGED = True
            _WEP_LAST_ACTIVITY = time.monotonic()
            return process
        time.sleep(0.25)

    _terminate_wepm()
    raise WePMError(f"WePM did not become healthy at {_health_url()}; see {log_path}")


def ensure_wepm() -> None:
    """Ensure the WePM endpoint is healthy, launching it if necessary."""
    global _WEP_LAST_ACTIVITY
    _maybe_terminate_idle()
    with _WEP_LOCK:
        if _health(timeout=1.0):
            if _WEP_MANAGED:
                _WEP_LAST_ACTIVITY = time.monotonic()
            return
        if _WEP_PROCESS is not None and _WEP_PROCESS.poll() is None:
            _terminate_wepm()
        _launch_wepm_locked()


def _extract_content(payload: dict[str, Any]) -> str:
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise WePMError("WePM response has no choices")
    first = choices[0] or {}
    message = first.get("message") or {}
    content = message.get("content")
    if content is None:
        content = first.get("text")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and part.get("type") == "text":
                parts.append(str(part.get("text") or ""))
        return "".join(parts).strip()
    raise WePMError("WePM response has no text content")


def _chat_completion(payload: dict[str, Any]) -> str:
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        _endpoint(),
        data=body,
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=_request_timeout()) as response:
            raw = response.read()
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:1200]
        raise WePMError(f"WePM HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise WePMError(f"WePM request failed: {exc.reason}") from exc
    except Exception as exc:
        raise WePMError(f"WePM request failed: {exc}") from exc
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise WePMError("WePM returned invalid JSON") from exc
    if not isinstance(parsed, dict):
        raise WePMError("WePM returned an unexpected response")
    return _extract_content(parsed)


def _mime_for(path: str) -> str:
    guessed, _ = mimetypes.guess_type(path)
    return guessed or "image/png"


@_governed_eyes
def analyze_image(image_path: str, prompt: str) -> str:
    """Ask WePM about an image (OCR, description, or a visual question)."""
    global _WEP_LAST_ACTIVITY
    if not image_path:
        raise WePMError("image_path is required")
    if not os.path.isfile(image_path):
        raise WePMError(f"Image not found: {image_path}")
    prompt = (prompt or "").strip() or "Describe this image in detail."
    with open(image_path, "rb") as handle:
        encoded = base64.b64encode(handle.read()).decode("ascii")
    mime = _mime_for(image_path)
    payload = {
        "model": _model(),
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a vision assistant. Answer the user's question about "
                    "the image accurately. For OCR requests, transcribe all visible "
                    "text; for descriptions, describe the visible contents."
                ),
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{mime};base64,{encoded}"},
                    },
                ],
            },
        ],
        "temperature": 0.2,
        "max_tokens": 2000,
    }
    ensure_wepm()
    try:
        text = _chat_completion(payload)
    finally:
        if _WEP_MANAGED:
            _WEP_LAST_ACTIVITY = time.monotonic()
    if not text:
        raise WePMError("WePM returned an empty response")
    return text


def capture_screen(path: Optional[str] = None) -> str:
    """Capture a silent screenshot and return its path."""
    if path is None:
        path = os.path.join(
            tempfile.gettempdir(),
            f"omnivoice-screen-{os.getpid()}-{int(time.time() * 1000)}.png",
        )
    path = os.path.abspath(os.path.expanduser(path))
    try:
        completed = subprocess.run(
            ["screencapture", "-x", path],
            capture_output=True,
            text=True,
            timeout=DEFAULT_SCREENSHOT_TIMEOUT_SECONDS,
        )
    except FileNotFoundError as exc:
        raise WePMError("screencapture not found") from exc
    except subprocess.TimeoutExpired as exc:
        raise WePMError("screencapture timed out") from exc
    if completed.returncode != 0:
        raise WePMError(completed.stderr.strip() or f"screencapture failed ({completed.returncode})")
    return path


def _parse_locate(raw: str, target_label: str) -> dict[str, Any]:
    text = (raw or "").strip()
    data: Optional[dict[str, Any]] = None
    candidate = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE).strip()
    try:
        parsed = json.loads(candidate)
    except Exception:
        parsed = None
    if isinstance(parsed, dict):
        data = parsed
    if data is None:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                parsed = json.loads(match.group(0))
            except Exception:
                parsed = None
            if isinstance(parsed, dict):
                data = parsed

    found: Optional[bool] = None
    x = y = width = height = None
    if isinstance(data, dict):
        raw_found = data.get("found")
        if isinstance(raw_found, bool):
            found = raw_found
        elif isinstance(raw_found, str):
            found = raw_found.strip().lower() in {"true", "yes", "1"}
        elif raw_found is not None:
            found = bool(raw_found)
        box = data.get("bbox") or data.get("box") or {}
        if isinstance(box, dict):
            x = _optional_float(box.get("x", box.get("left")))
            y = _optional_float(box.get("y", box.get("top")))
            width = _optional_float(box.get("width", box.get("w")))
            height = _optional_float(box.get("height", box.get("h")))
        elif isinstance(box, list) and len(box) >= 4:
            x, y, width, height = (
                _optional_float(box[0]),
                _optional_float(box[1]),
                _optional_float(box[2]),
                _optional_float(box[3]),
            )
        if x is None:
            x = _optional_float(data.get("x"))
        if y is None:
            y = _optional_float(data.get("y"))
        if width is None:
            width = _optional_float(data.get("width"))
        if height is None:
            height = _optional_float(data.get("height"))
    else:
        match = re.search(r'"found"\s*:\s*(true|false)', text, re.IGNORECASE)
        if match:
            found = match.group(1).lower() == "true"

    return {
        "found": found,
        "x": x,
        "y": y,
        "width": width,
        "height": height,
        "label": target_label,
    }


def _box_from_values(
    x: Any, y: Any, width: Any, height: Any
) -> Optional[list[float]]:
    values = [_optional_float(x), _optional_float(y), _optional_float(width), _optional_float(height)]
    if any(value is None for value in values):
        return None
    return [float(values[0]), float(values[1]), float(values[2]), float(values[3])]


def _box_from_mapping(mapping: dict[str, Any]) -> Optional[list[float]]:
    x = mapping.get("x", mapping.get("x0", mapping.get("left")))
    y = mapping.get("y", mapping.get("y0", mapping.get("top")))
    right = mapping.get("x1", mapping.get("right"))
    bottom = mapping.get("y1", mapping.get("bottom"))
    width = mapping.get("width", mapping.get("w"))
    height = mapping.get("height", mapping.get("h"))
    if right is not None and x is not None:
        width = right - x
    if bottom is not None and y is not None:
        height = bottom - y
    return _box_from_values(x, y, width, height)


def _box_from_location(location: Any) -> Optional[list[float]]:
    """Normalize a locate result to the [x, y, width, height] overlay box."""
    if isinstance(location, dict):
        x = location.get("x", location.get("x0", location.get("left")))
        y = location.get("y", location.get("y0", location.get("top")))
        right = location.get("x1", location.get("right"))
        bottom = location.get("y1", location.get("bottom"))
        width = location.get("width")
        height = location.get("height")
        if right is not None and x is not None:
            width = right - x
        if bottom is not None and y is not None:
            height = bottom - y
        box = location.get("bbox")
        if box is None:
            box = location.get("box")
        if isinstance(box, dict):
            box_x = box.get("x", box.get("x0", box.get("left")))
            box_y = box.get("y", box.get("y0", box.get("top")))
            box_width = box.get("width", box.get("w"))
            box_height = box.get("height", box.get("h"))
            box_right = box.get("x1", box.get("right"))
            box_bottom = box.get("y1", box.get("bottom"))
            if box_right is not None and box_x is not None:
                box_width = box_right - box_x
            if box_bottom is not None and box_y is not None:
                box_height = box_bottom - box_y
            box_result = _box_from_values(box_x, box_y, box_width, box_height)
            if box_result is not None:
                return box_result
        if isinstance(box, (list, tuple)) and len(box) >= 4:
            return _box_from_values(box[0], box[1], box[2] - box[0], box[3] - box[1])
        existing = location.get("highlight_box") or location.get("box")
        if isinstance(existing, dict):
            return _box_from_mapping(existing)
        if isinstance(existing, (list, tuple)) and len(existing) == 4:
            return [float(v) for v in existing[:4]]
        return _box_from_values(x, y, width, height)
    if isinstance(location, (list, tuple)) and len(location) >= 4:
        return _box_from_values(location[0], location[1], location[2] - location[0], location[3] - location[1])
    return None


def highlight_box_from_result(result: dict[str, Any]) -> Optional[list[float]]:
    """Return a normalized highlight box when a locate result has one."""
    found = result.get("found", True)
    if isinstance(found, str):
        found = found.strip().lower() in {"true", "yes", "1"}
    if not found:
        return None
    box = _box_from_location(result)
    if box is not None and box[2] > 0 and box[3] > 0:
        return box
    return None


class RegionText(str):
    """String OCR result that also exposes the source highlight box.

    Existing callers treat ``read_region`` as a string; keeping that contract
    means the box can be attached without changing every call site.  Mapping
   -style access is provided for JSON-oriented callers/tests.
    """

    def __new__(
        cls, value: str, highlight_box: Optional[list[float]] = None
    ):
        obj = super().__new__(cls, value)
        obj.highlight_box = highlight_box
        return obj

    def __getitem__(self, key: Any) -> Any:
        if key in ("highlight_box", "box"):
            return self.highlight_box
        if key in ("text", "content", "output"):
            return str(self)
        return super().__getitem__(key)

    def get(self, key: str, default: Any = None) -> Any:
        if key in ("highlight_box", "box"):
            return self.highlight_box
        if key in ("text", "content", "output"):
            return str(self)
        return default

    def __contains__(self, key: Any) -> bool:
        if key in ("highlight_box", "box"):
            return self.highlight_box is not None
        if key in ("text", "content", "output"):
            return True
        return super().__contains__(key)

    def keys(self) -> tuple[str, ...]:
        return ("text", "highlight_box") if self.highlight_box is not None else ("text",)

    def items(self) -> list[tuple[str, Any]]:
        values: list[tuple[str, Any]] = [("text", str(self))]
        if self.highlight_box is not None:
            values.append(("highlight_box", self.highlight_box))
        return values

    def values(self) -> list[Any]:
        return [value for _, value in self.items()]

    def to_dict(self) -> dict[str, Any]:
        return dict(self.items())

    @property
    def text(self) -> str:
        return str(self)

    @property
    def box(self) -> Optional[list[float]]:
        return self.highlight_box


def _optional_float(value: Any) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


_OCR_REGION_PROMPT = (
    "Transcribe all visible text in this cropped region exactly, in reading "
    "order. If there is no text, reply exactly: No text found."
)

_VISION_OCR_SCRIPT = r"""
import CoreGraphics
import CoreImage
import Foundation
import Vision

let args = CommandLine.arguments
guard args.count >= 2 else {
    FileHandle.standardError.write(Data("missing image\n".utf8))
    exit(2)
}

let url = URL(fileURLWithPath: args[1])
guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
      let image = CGImageSourceCreateImageAtIndex(source, 0, nil)
else {
    FileHandle.standardError.write(Data("could not read image\n".utf8))
    exit(3)
}

let request = VNRecognizeTextRequest()
request.recognitionLevel = .accurate
request.usesLanguageCorrection = true

let handler = VNImageRequestHandler(ciImage: CIImage(cgImage: image))
do {
    try handler.perform([request])
    let text = (request.results ?? [])
        .compactMap { result in
            result.topCandidates(1).first?.string
        }
        .joined(separator: "\n")
    print(text)
} catch {
    FileHandle.standardError.write(Data("Vision failed: \(error)\n".utf8))
    exit(4)
}
"""


def _macos_vision_ocr(image_path: str) -> Optional[str]:
    """OCR an image with Apple Vision via a short Swift helper."""
    if sys.platform != "darwin":
        return None
    swift = shutil.which("swift")
    if not swift:
        return None
    with tempfile.NamedTemporaryFile("w", suffix=".swift", delete=False) as handle:
        script_path = handle.name
        handle.write(_VISION_OCR_SCRIPT)
    try:
        completed = subprocess.run(
            [swift, script_path, image_path],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if completed.returncode != 0:
            return None
        text = completed.stdout.strip()
        return text or None
    except Exception:
        return None
    finally:
        try:
            os.unlink(script_path)
        except OSError:
            pass


def ocr_image_text(image_path: str) -> Optional[str]:
    """Return OCR text from OCRia-nano, falling back to macOS Vision."""
    try:
        text = ocria_ocr.extract_text(image_path)
    except Exception:
        text = None
    if text and text.strip():
        return text
    return _macos_vision_ocr(image_path)


@_governed_eyes
def _read_region_impl(target: str, image_path: Optional[str] = None) -> Optional[str]:
    """Locate ``target`` and OCR its screen region with OCRia-nano or Vision.

    Returns the extracted text, the WePM fallback text when OCR is
    unavailable/fails, or None when the target cannot be located or OCR
    returns nothing. ``image_path`` can be supplied to analyse an existing
    screenshot instead of capturing a fresh one.
    """
    label = (target or "").strip()
    if not label:
        raise WePMError("target is required")
    if image_path is None:
        image_path = capture_screen()

    try:
        location = locate_on_screen(label)
    except Exception:
        return None

    if isinstance(location, dict):
        found = location.get("found", True)
        if isinstance(found, str):
            found = found.strip().lower() in {"true", "yes", "1"}
        if not found:
            return None
        x = location.get("x", location.get("x0", location.get("left")))
        y = location.get("y", location.get("y0", location.get("top")))
        right = location.get("x1", location.get("right"))
        bottom = location.get("y1", location.get("bottom"))
        width = location.get("width")
        height = location.get("height")
        if right is not None and bottom is not None and x is not None and y is not None:
            width = right - x
            height = bottom - y
        if None in (x, y, width, height):
            box = location.get("bbox")
            if box is None:
                box = location.get("box")
            if isinstance(box, dict):
                x = box.get("x", box.get("x0", box.get("left")))
                y = box.get("y", box.get("y0", box.get("top")))
                width = box.get("width", box.get("w"))
                height = box.get("height", box.get("h"))
                right = box.get("x1", box.get("right"))
                bottom = box.get("y1", box.get("bottom"))
                if (
                    right is not None
                    and bottom is not None
                    and x is not None
                    and y is not None
                ):
                    width = right - x
                    height = bottom - y
            elif isinstance(box, (list, tuple)) and len(box) >= 4:
                x, y, width, height = box[0], box[1], box[2] - box[0], box[3] - box[1]
        if None in (x, y, width, height):
            existing = location.get("highlight_box") or location.get("box")
            if isinstance(existing, dict):
                box = _box_from_mapping(existing)
                if box is not None:
                    x, y, width, height = box
            elif isinstance(existing, (list, tuple)) and len(existing) >= 4:
                x, y, width, height = existing[0], existing[1], existing[2], existing[3]
    elif isinstance(location, (tuple, list)) and len(location) >= 4:
        x, y, right, bottom = location[:4]
        width = right - x
        height = bottom - y
    else:
        return None

    highlight_box = _box_from_location(location)
    if highlight_box is None and isinstance(location, dict):
        existing = location.get("highlight_box") or location.get("box")
        if isinstance(existing, (list, tuple)) and len(existing) == 4:
            highlight_box = [float(v) for v in existing[:4]]
    if None in (x, y, width, height):
        return None
    try:
        left = max(0, int(x))
        top = max(0, int(y))
        right = left + max(0, int(width))
        bottom = top + max(0, int(height))
    except (TypeError, ValueError, OverflowError):
        return None
    if right <= left or bottom <= top:
        return None

    try:
        from PIL import Image
    except Exception:
        return None

    crop_path: Optional[str] = None
    try:
        with Image.open(image_path) as image:
            image_width, image_height = image.size
            right = min(right, int(image_width))
            bottom = min(bottom, int(image_height))
            if right <= left or bottom <= top:
                return None
            crop = image.crop((left, top, right, bottom))
            handle, crop_path = tempfile.mkstemp(suffix=".png")
            os.close(handle)
        crop.save(crop_path)
        text = ocr_image_text(crop_path)
        if text and text.strip():
            return RegionText(text, highlight_box)
        try:
            fallback = analyze_image(crop_path, _OCR_REGION_PROMPT) or None
        except TypeError:
            # Keep the fallback usable with a one-argument client stub.
            fallback = analyze_image(crop_path) or None
        return RegionText(fallback, highlight_box) if fallback else None
    except Exception:
        return None
    finally:
        if crop_path:
            try:
                os.unlink(crop_path)
            except OSError:
                pass


@_governed_eyes
def _locate_on_screen_impl(target_label: str) -> dict[str, Any]:
    """Capture the screen and ask WePM to locate a label/element."""
    label = (target_label or "").strip()
    if not label:
        raise WePMError("target_label is required")
    image_path = capture_screen()
    label_json = json.dumps(label)
    prompt = (
        f"Locate {label_json} on this screen capture. Return ONLY strict JSON with "
        "keys: found (boolean), label (string), x, y, width, height (pixels, "
        "top-left origin). If it is not visible or unclear, return "
        '{"found": false, "label": ' + label_json + ', "x": null, "y": null, '
        '"width": null, "height": null}. Do not guess.'
    )
    raw = analyze_image(image_path, prompt)
    result = {"ok": True, "target": label, "image_path": image_path, "text": raw}
    result.update(_parse_locate(raw, label))
    box = highlight_box_from_result(result)
    if box is not None:
        result["highlight_box"] = box
    return result

def read_region(target: str, image_path: Optional[str] = None) -> Optional[str]:
    """Public wrapper that deletes a screenshot this function captured."""
    owned = image_path is None
    if owned:
        image_path = capture_screen()
    try:
        return _read_region_impl(target, image_path)
    finally:
        if owned and image_path:
            try:
                os.unlink(image_path)
            except OSError:
                pass


def locate_on_screen(target_label: str) -> dict[str, Any]:
    """Public wrapper that deletes the screen capture after locating."""
    image_path = capture_screen()
    try:
        return _locate_on_screen_impl(target_label)
    finally:
        try:
            os.unlink(image_path)
        except OSError:
            pass
