"""Tests for the on-demand WePM vision bridge (all HTTP/process mocked)."""

import base64
import json
import subprocess
import sys
import time
import types
from pathlib import Path
from unittest import mock

import pytest

from omnivoice_py.vision import wepm_vision


@pytest.fixture(autouse=True)
def _reset_wepm_state():
    wepm_vision._WEP_PROCESS = None
    wepm_vision._WEP_MANAGED = False
    wepm_vision._WEP_LAST_ACTIVITY = None
    wepm_vision._WEP_MMPROJ_PATH = None
    yield
    wepm_vision._WEP_PROCESS = None
    wepm_vision._WEP_MANAGED = False
    wepm_vision._WEP_LAST_ACTIVITY = None
    wepm_vision._WEP_MMPROJ_PATH = None


def test_ocr_image_text_prefers_ocria(monkeypatch, tmp_path):
    image = tmp_path / "region.png"
    image.write_bytes(b"not-a-real-image")
    calls = []
    monkeypatch.setattr(
        wepm_vision.ocria_ocr,
        "extract_text",
        lambda path: "OCRia text",
    )
    monkeypatch.setattr(
        wepm_vision,
        "_macos_vision_ocr",
        lambda path: calls.append(path) or "Vision text",
    )

    assert wepm_vision.ocr_image_text(str(image)) == "OCRia text"
    assert calls == []


def test_ocr_image_text_falls_back_to_vision(monkeypatch, tmp_path):
    image = tmp_path / "region.png"
    image.write_bytes(b"not-a-real-image")
    monkeypatch.setattr(
        wepm_vision.ocria_ocr,
        "extract_text",
        lambda path: None,
    )
    monkeypatch.setattr(
        wepm_vision,
        "_macos_vision_ocr",
        lambda path: "Vision text",
    )

    assert wepm_vision.ocr_image_text(str(image)) == "Vision text"


class _FakeCrop:
    def __init__(self, box):
        self.box = box

    def save(self, path):
        Path(path).write_text("crop-image")


class _FakeImage:
    def __init__(self, path, size=(1000, 800)):
        self.path = path
        self.size = size

    @staticmethod
    def open(path):
        return _FakeImage(path)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        return False

    def crop(self, box):
        return _FakeCrop(box)


@pytest.fixture
def fake_pil(monkeypatch):
    pil = types.ModuleType("PIL")
    image_module = types.ModuleType("PIL.Image")
    image_module.Image = _FakeImage
    pil.Image = _FakeImage
    monkeypatch.setitem(sys.modules, "PIL", pil)
    monkeypatch.setitem(sys.modules, "PIL.Image", image_module)
    return _FakeImage


class _FakeResponse:
    def __init__(self, payload):
        self._payload = json.dumps(payload).encode("utf-8")
        self.status = 200

    def read(self):
        return self._payload

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_capture_screen_uses_silent_screencapture(tmp_path):
    target = tmp_path / "screen.png"
    completed = subprocess.CompletedProcess(
        ["screencapture"], 0, "", ""
    )
    with mock.patch.object(
        wepm_vision.subprocess, "run", return_value=completed
    ) as run:
        path = wepm_vision.capture_screen(str(target))

    assert path == str(target)
    args, kwargs = run.call_args
    assert args[0] == ["screencapture", "-x", str(target)]
    assert kwargs["capture_output"] is True
    assert kwargs["text"] is True
    assert kwargs["timeout"] == wepm_vision.DEFAULT_SCREENSHOT_TIMEOUT_SECONDS


def test_capture_screen_propagates_failure(tmp_path):
    target = tmp_path / "screen.png"
    completed = subprocess.CompletedProcess(
        ["screencapture"], 1, "", "screen capture denied"
    )
    with mock.patch.object(wepm_vision.subprocess, "run", return_value=completed), pytest.raises(
        wepm_vision.WePMError, match="screen capture denied"
    ):
        wepm_vision.capture_screen(str(target))


def test_analyze_image_sends_base64_image_and_prompt(tmp_path, monkeypatch):
    monkeypatch.delenv("OMNIVOICE_WEPM_URL", raising=False)
    image = tmp_path / "note.png"
    image.write_bytes(b"\x89PNG\r\n\x1a\nfake-image")
    captured = {}

    def fake_urlopen(request, timeout=None):
        captured["url"] = request.full_url
        captured["body"] = json.loads(request.data.decode("utf-8"))
        return _FakeResponse(
            {"choices": [{"message": {"content": "Line one\nLine two"}}]}
        )

    with mock.patch.object(wepm_vision, "ensure_wepm", return_value=None), mock.patch(
        "urllib.request.urlopen", side_effect=fake_urlopen
    ):
        text = wepm_vision.analyze_image(str(image), "Transcribe this screen")

    assert text == "Line one\nLine two"
    assert captured["url"] == wepm_vision._endpoint()
    body = captured["body"]
    assert body["model"] == wepm_vision._model()
    assert body["max_tokens"] == 2000
    user = body["messages"][1]
    assert user["content"][0] == {
        "type": "text",
        "text": "Transcribe this screen",
    }
    image_part = user["content"][1]
    assert image_part["type"] == "image_url"
    expected = base64.b64encode(image.read_bytes()).decode("ascii")
    assert image_part["image_url"]["url"] == (
        f"data:image/png;base64,{expected}"
    )


def test_locate_on_screen_parses_coordinates(tmp_path):
    image = tmp_path / "screen.png"
    image.write_bytes(b"png")
    captured = {}

    def fake_analyze(path, prompt):
        captured["path"] = path
        captured["prompt"] = prompt
        return (
            '{"found": true, "x": 10, "y": 20, "width": 30, '
            '"height": 40, "label": "Settings"}'
        )

    with mock.patch.object(
        wepm_vision, "capture_screen", return_value=str(image)
    ), mock.patch.object(wepm_vision, "analyze_image", side_effect=fake_analyze):
        result = wepm_vision.locate_on_screen("Settings")

    assert result["ok"] is True
    assert result["found"] is True
    assert (result["x"], result["y"], result["width"], result["height"]) == (
        10.0,
        20.0,
        30.0,
        40.0,
    )
    assert result["image_path"] == str(image)
    assert "Settings" in captured["prompt"]
    assert "strict JSON" in captured["prompt"]


def test_locate_on_screen_extracts_json_from_prose(tmp_path):
    image = tmp_path / "screen.png"
    image.write_bytes(b"png")
    with mock.patch.object(
        wepm_vision, "capture_screen", return_value=str(image)
    ), mock.patch.object(
        wepm_vision,
        "analyze_image",
        return_value='I can see it: {"found": true, "x": 5, "y": 6}',
    ):
        result = wepm_vision.locate_on_screen("Search")

    assert result["found"] is True
    assert result["x"] == 5.0
    assert result["y"] == 6.0


def test_locate_on_screen_accepts_bbox_shapes(tmp_path):
    image = tmp_path / "screen.png"
    image.write_bytes(b"png")

    def analyze(path, prompt):
        return '{"found": true, "bbox": {"left": 3, "top": 4, "w": 5, "h": 6}}'

    with mock.patch.object(
        wepm_vision, "capture_screen", return_value=str(image)
    ), mock.patch.object(wepm_vision, "analyze_image", side_effect=analyze):
        dict_box = wepm_vision.locate_on_screen("Settings")

    assert (dict_box["x"], dict_box["y"], dict_box["width"], dict_box["height"]) == (
        3.0,
        4.0,
        5.0,
        6.0,
    )
    assert dict_box["highlight_box"] == [3.0, 4.0, 5.0, 6.0]

    def analyze_list(path, prompt):
        return '{"found": true, "bbox": [7, 8, 9, 10]}'

    with mock.patch.object(
        wepm_vision, "capture_screen", return_value=str(image)
    ), mock.patch.object(wepm_vision, "analyze_image", side_effect=analyze_list):
        list_box = wepm_vision.locate_on_screen("Settings")

    assert (list_box["x"], list_box["y"], list_box["width"], list_box["height"]) == (
        7.0,
        8.0,
        9.0,
        10.0,
    )
    assert list_box["highlight_box"] == [7.0, 8.0, 9.0, 10.0]


def test_locate_on_screen_includes_highlight_box(tmp_path):
    image = tmp_path / "screen.png"
    image.write_bytes(b"png")

    def fake_analyze(path, prompt):
        return '{"found": true, "x": 10, "y": 20, "width": 30, "height": 40}'

    with mock.patch.object(
        wepm_vision, "capture_screen", return_value=str(image)
    ), mock.patch.object(wepm_vision, "analyze_image", side_effect=fake_analyze):
        result = wepm_vision.locate_on_screen("Settings")

    assert result["highlight_box"] == [10.0, 20.0, 30.0, 40.0]


def test_locate_on_screen_without_box_when_not_found(tmp_path):
    image = tmp_path / "screen.png"
    image.write_bytes(b"png")

    def fake_analyze(path, prompt):
        return '{"found": false, "x": null, "y": null, "width": null, "height": null}'

    with mock.patch.object(
        wepm_vision, "capture_screen", return_value=str(image)
    ), mock.patch.object(wepm_vision, "analyze_image", side_effect=fake_analyze):
        result = wepm_vision.locate_on_screen("Missing")

    assert "highlight_box" not in result


def test_read_region_attaches_highlight_box(tmp_path, fake_pil):
    image = tmp_path / "screen.png"
    image.write_bytes(b"fake-png")

    with mock.patch.object(
        wepm_vision,
        "locate_on_screen",
        return_value={
            "found": True,
            "x": 10,
            "y": 20,
            "width": 30,
            "height": 40,
        },
    ), mock.patch.object(
        wepm_vision.ocria_ocr, "extract_text", return_value="Balance: 500"
    ):
        text = wepm_vision.read_region("Balance", str(image))

    assert text == "Balance: 500"
    assert text["highlight_box"] == [10.0, 20.0, 30.0, 40.0]
    assert text.highlight_box == [10.0, 20.0, 30.0, 40.0]
    assert text["text"] == "Balance: 500"
    assert dict(text) == {
        "text": "Balance: 500",
        "highlight_box": [10.0, 20.0, 30.0, 40.0],
    }


def test_read_region_uses_box_when_coordinates_only_in_box(tmp_path, fake_pil):
    image = tmp_path / "screen.png"
    image.write_bytes(b"fake-png")

    with mock.patch.object(
        wepm_vision,
        "locate_on_screen",
        return_value={
            "found": True,
            "highlight_box": [10.0, 20.0, 30.0, 40.0],
        },
    ), mock.patch.object(
        wepm_vision.ocria_ocr, "extract_text", return_value="Balance: 500"
    ):
        text = wepm_vision.read_region("Balance", str(image))

    assert text == "Balance: 500"
    assert text["highlight_box"] == [10.0, 20.0, 30.0, 40.0]


def test_read_region_uses_highlight_box_mapping(tmp_path, fake_pil):
    image = tmp_path / "screen.png"
    image.write_bytes(b"fake-png")

    with mock.patch.object(
        wepm_vision,
        "locate_on_screen",
        return_value={
            "found": True,
            "highlight_box": {"x": 10, "y": 20, "width": 30, "height": 40},
        },
    ), mock.patch.object(
        wepm_vision.ocria_ocr, "extract_text", return_value="Balance: 500"
    ):
        text = wepm_vision.read_region("Balance", str(image))

    assert text == "Balance: 500"
    assert text["highlight_box"] == [10.0, 20.0, 30.0, 40.0]


def test_ensure_wepm_launches_on_demand_and_reaps_after_idle(
    tmp_path, monkeypatch
):
    binary = tmp_path / "llama-server"
    binary.write_text("#!/bin/sh\n")
    mmproj = tmp_path / "WePocketModel1.0-2B.mmproj-Q8_0.gguf"
    mmproj.write_text("mmproj")
    monkeypatch.setattr(wepm_vision, "_resolve_mmproj", lambda: str(mmproj))

    class FakeProcess:
        def __init__(self):
            self.returncode = None
            self.terminated = False

        def poll(self):
            return None

        def terminate(self):
            self.terminated = True

        def wait(self, timeout=None):
            return 0

    process = FakeProcess()
    launches = []

    def fake_popen(command, **kwargs):
        launches.append(command)
        return process

    health = iter([False, True])
    monkeypatch.setenv("OMNIVOICE_WEPM_BIN", str(binary))
    monkeypatch.setenv("OMNIVOICE_WEPM_IDLE_SECONDS", "120")
    with mock.patch.object(
        wepm_vision, "_health", lambda timeout=1.0: next(health)
    ), mock.patch.object(
        wepm_vision.subprocess, "Popen", side_effect=fake_popen
    ), mock.patch.object(
        wepm_vision.time, "sleep", lambda seconds: None
    ):
        wepm_vision.ensure_wepm()

    assert wepm_vision._WEP_MANAGED is True
    assert wepm_vision._WEP_PROCESS is process
    assert len(launches) == 1
    command = launches[0]
    assert command[0] == str(binary)
    assert command[1:3] == ["-hf", wepm_vision._model()]
    assert command[3:5] == ["--mmproj", str(mmproj)]
    assert command[5:9] == ["--port", "8081", "-np", "1"]
    assert command[9:] == ["-c", "8192"]

    wepm_vision._WEP_LAST_ACTIVITY = time.monotonic() - 121
    wepm_vision._maybe_terminate_idle()
    assert process.terminated is True
    assert wepm_vision._WEP_PROCESS is None
    assert wepm_vision._WEP_MANAGED is False


def test_endpoint_uses_env_and_health_derives_host(monkeypatch):
    monkeypatch.setenv(
        "OMNIVOICE_WEPM_URL",
        "http://127.0.0.1:9090/v1/chat/completions",
    )
    assert wepm_vision._endpoint() == "http://127.0.0.1:9090/v1/chat/completions"
    assert wepm_vision._health_url() == "http://127.0.0.1:9090/health"


def test_ensure_wepm_does_not_launch_when_healthy(monkeypatch):
    monkeypatch.setenv("OMNIVOICE_WEPM_BIN", "/tmp/does-not-need-to-exist")
    with mock.patch.object(
        wepm_vision, "_health", lambda timeout=1.0: True
    ), mock.patch.object(
        wepm_vision.subprocess,
        "Popen",
        side_effect=AssertionError("must not launch a healthy server"),
    ):
        wepm_vision.ensure_wepm()

    assert wepm_vision._WEP_MANAGED is False