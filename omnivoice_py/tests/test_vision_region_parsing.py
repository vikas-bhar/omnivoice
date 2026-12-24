"""Command-parsing coverage for on-screen region reads."""

from pathlib import Path

from omnivoice_py.brain_bridge import BrainBridge


def test_parse_read_region_on_screen(tmp_path: Path):
    bridge = BrainBridge(tmp_path, use_rust=False)
    intent = bridge.parse_command("read balance on screen")
    assert intent["action_domain"] == "vision_read_region"
    assert intent["parameters"]["target_label"] == "balance"
    assert intent["parameters"]["mode"] == "region"


def test_parse_section_padho(tmp_path: Path):
    bridge = BrainBridge(tmp_path, use_rust=False)
    intent = bridge.parse_command("balance padho")
    assert intent["action_domain"] == "vision_read_region"
    assert intent["parameters"]["target_label"] == "balance"