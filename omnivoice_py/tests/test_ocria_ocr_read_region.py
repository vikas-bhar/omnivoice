"""Tests for OCRia-nano extraction and WePM region OCR (all external deps mocked)."""

import os
import sys
import types
from pathlib import Path
from unittest import mock

import pytest

from omnivoice_py.vision import ocria_ocr, wepm_vision


class _FakeCrop:
    last_box = None

    def __init__(self, box):
        _FakeCrop.last_box = box
        self.saved_to = None

    def save(self, path):
        self.saved_to = path
        Path(path).write_text("crop-image")


class _FakeImage:
    last_open = None

    def __init__(self, path, size=(1000, 800)):
        self.path = path
        self.size = size
        _FakeImage.last_open = path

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
    _FakeCrop.last_box = None
    return _FakeImage


@pytest.fixture(autouse=True)
def _reset_governor():
    from omnivoice_py.resource_governor import GOVERNOR

    if GOVERNOR.active_stage is not None:
        GOVERNOR.release(GOVERNOR.active_stage)
    yield
    if GOVERNOR.active_stage is not None:
        GOVERNOR.release(GOVERNOR.active_stage)


def test_ocria_extract_text_uses_ocria_nano(monkeypatch):
    captured = {}

    class Result:
        text = "balance is 500"

    class Parser:
        def __init__(self, **kwargs):
            captured["kwargs"] = kwargs

        def parse(self, path):
            captured["path"] = path
            return Result()

    module = types.ModuleType("liteparse")
    module.LiteParse = Parser
    monkeypatch.setitem(sys.modules, "liteparse", module)

    assert ocria_ocr.extract_text("/tmp/receipt.png") == "balance is 500"
    assert captured["kwargs"] == {
        "ocr_backend": "ocria-nano",
        "output_format": "markdown",
    }
    assert captured["path"] == "/tmp/receipt.png"


def test_ocria_extract_text_returns_none_without_liteparse(monkeypatch):
    monkeypatch.setitem(sys.modules, "liteparse", None)
    assert ocria_ocr.extract_text("/tmp/receipt.png") is None


def test_ocria_extract_text_returns_none_on_parse_failure(monkeypatch):
    class Parser:
        def __init__(self, **kwargs):
            pass

        def parse(self, path):
            raise RuntimeError("OCR backend failed")

    module = types.ModuleType("liteparse")
    module.LiteParse = Parser
    monkeypatch.setitem(sys.modules, "liteparse", module)
    assert ocria_ocr.extract_text("/tmp/receipt.png") is None


def test_read_region_ocr_crop_and_cleanup(tmp_path, fake_pil):
    image = tmp_path / "screen.png"
    image.write_bytes(b"fake-png")
    captured = {}

    def fake_extract(path):
        captured["ocr_path"] = path
        return "Balance: 500"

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
    ) as locate, mock.patch.object(
        wepm_vision.ocria_ocr, "extract_text", side_effect=fake_extract
    ) as extract, mock.patch.object(
        wepm_vision, "capture_screen"
    ) as capture:
        text = wepm_vision.read_region("Balance", str(image))

    assert text == "Balance: 500"
    locate.assert_called_once_with("Balance")
    capture.assert_not_called()
    assert _FakeCrop.last_box == (10, 20, 40, 60)
    assert extract.call_args.args[0] == captured["ocr_path"]
    assert captured["ocr_path"].endswith(".png")
    assert not os.path.exists(captured["ocr_path"])


def test_read_region_falls_back_to_wepm_on_crop(tmp_path, fake_pil):
    image = tmp_path / "screen.png"
    image.write_bytes(b"fake-png")
    captured = {}

    def fake_analyze(path, prompt):
        captured["path"] = path
        captured["prompt"] = prompt
        return "Fallback text"

    with mock.patch.object(
        wepm_vision,
        "locate_on_screen",
        return_value={"found": True, "x": 1, "y": 2, "width": 3, "height": 4},
    ), mock.patch.object(
        wepm_vision.ocria_ocr, "extract_text", return_value=None
    ), mock.patch.object(
        wepm_vision, "analyze_image", side_effect=fake_analyze
    ) as analyze:
        text = wepm_vision.read_region("Balance", str(image))

    assert text == "Fallback text"
    assert captured["prompt"].startswith("Transcribe all visible text")
    assert analyze.call_args.args[0] == captured["path"]
    assert not os.path.exists(captured["path"])


def test_read_region_falls_back_to_wepm_when_liteparse_missing(tmp_path, fake_pil, monkeypatch):
    image = tmp_path / "screen.png"
    image.write_bytes(b"fake-png")
    monkeypatch.setitem(sys.modules, "liteparse", None)

    with mock.patch.object(
        wepm_vision,
        "locate_on_screen",
        return_value={"found": True, "x": 4, "y": 5, "width": 6, "height": 7},
    ), mock.patch.object(
        wepm_vision, "analyze_image", return_value="LiteParse unavailable fallback"
    ) as analyze:
        text = wepm_vision.read_region("Balance", str(image))

    assert text == "LiteParse unavailable fallback"
    assert analyze.call_count == 1


def test_read_region_accepts_x0_y0_x1_y1(tmp_path, fake_pil):
    image = tmp_path / "screen.png"
    image.write_bytes(b"fake-png")
    with mock.patch.object(
        wepm_vision,
        "locate_on_screen",
        return_value={"found": True, "x0": 2, "y0": 3, "x1": 22, "y1": 43},
    ), mock.patch.object(
        wepm_vision.ocria_ocr, "extract_text", return_value="Cropped"
    ):
        assert wepm_vision.read_region("Balance", str(image)) == "Cropped"
    assert _FakeCrop.last_box == (2, 3, 22, 43)


def test_read_region_returns_none_when_not_found(tmp_path, fake_pil):
    image = tmp_path / "screen.png"
    image.write_bytes(b"fake-png")
    with mock.patch.object(
        wepm_vision,
        "locate_on_screen",
        return_value={"found": False},
    ), mock.patch.object(
        wepm_vision.ocria_ocr, "extract_text", side_effect=AssertionError("should not OCR")
    ) as extract:
        assert wepm_vision.read_region("Missing", str(image)) is None
    extract.assert_not_called()


def test_read_region_captures_screen_when_no_image(tmp_path, fake_pil):
    image = tmp_path / "screen.png"
    image.write_bytes(b"fake-png")
    with mock.patch.object(
        wepm_vision, "capture_screen", return_value=str(image)
    ) as capture, mock.patch.object(
        wepm_vision,
        "locate_on_screen",
        return_value={"found": True, "x": 0, "y": 0, "width": 5, "height": 6},
    ), mock.patch.object(
        wepm_vision.ocria_ocr, "extract_text", return_value="Captured"
    ):
        assert wepm_vision.read_region("Balance") == "Captured"
    capture.assert_called_once_with()