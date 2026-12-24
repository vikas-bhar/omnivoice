"""Tests for spoken-text preparation and expanded Whisper slip handling."""

import json
from io import StringIO

from omnivoice_py.app import OmniVoiceApp, _stdio_payload, run_stdio_json
from omnivoice_py.brain_bridge import BrainBridge, _normalise_voice_slip
from omnivoice_py.voice import prepare_for_speech


def test_prepare_for_speech_strips_markdown_urls_and_bullets():
    text = (
        "## Meeting notes\n"
        "- **Discuss** the `roadmap` https://example.com/plan\n"
        "- Follow up tomorrow"
    )
    assert prepare_for_speech(text) == "Meeting notes Discuss the roadmap Follow up tomorrow"


def test_prepare_for_speech_keeps_markdown_link_labels():
    assert (
        prepare_for_speech("See [the plan](https://example.com/plan) for details.")
        == "See the plan for details."
    )


def test_prepare_for_speech_limits_to_two_sentences():
    assert (
        prepare_for_speech("First fact. Second fact. Third fact.")
        == "First fact. Second fact."
    )


def test_prepare_for_speech_preserves_plain_text_and_is_idempotent():
    text = "Hello there. How are you?"
    prepared = prepare_for_speech(text)
    assert prepared == text
    assert prepare_for_speech(prepared) == prepared


def test_prepare_for_speech_handles_empty_input():
    assert prepare_for_speech("") == ""
    assert prepare_for_speech("   \n ") == ""


def test_voice_slip_expands_command_tokens():
    assert _normalise_voice_slip("opn chrome") == "open chrome"
    assert _normalise_voice_slip("ply youtube mein kal song play karo") == (
        "play youtube mein kal song play karo"
    )
    assert _normalise_voice_slip("serch notes") == "search notes"
    assert _normalise_voice_slip("snd whatsapp or abhishek ko hello bhejo") == (
        "send whatsapp or abhishek ko hello bhejo"
    )
    assert _normalise_voice_slip("whats app abhishek ko hello bhejo") == (
        "whatsapp abhishek ko hello bhejo"
    )
    assert _normalise_voice_slip("yo tube mein kal song play karo") == (
        "youtube mein kal song play karo"
    )
    assert _normalise_voice_slip("utube mein kal song play karo") == (
        "youtube mein kal song play karo"
    )
    # Auxiliary forms must not be rewritten into invalid commands.
    assert _normalise_voice_slip("khol do") == "khol do"
    assert _normalise_voice_slip("bhej do") == "bhej do"
    assert _normalise_voice_slip("khol chrome") == "kholo chrome"


def test_voice_slip_expansions_route_to_commands(tmp_path):
    brain = BrainBridge(tmp_path, use_rust=False)

    open_intent = brain.parse_command("opn chrome", [])
    assert open_intent["action_domain"] == "open_app"
    assert open_intent["target"] == "Google Chrome"

    search_intent = brain.parse_command("serch notes", [])
    assert search_intent["action_domain"] == "browser_search"
    assert search_intent["target"] == "notes"

    send_intent = brain.parse_command("snd whatsapp or abhishek ko hello bhejo", [])
    assert send_intent["action_domain"] == "whatsapp_send"
    assert send_intent["target"] == "abhishek"
    assert send_intent["parameters"]["message"] == "hello"


def test_result_adds_display_and_spoken():
    app = object.__new__(OmniVoiceApp)
    result = app._result(
        ok=True,
        message="**Bold** line\nSecond line",
        data={},
    )
    assert result["display"] == "**Bold** line\nSecond line"
    assert result["spoken"] == "Bold line Second line"


def test_stdio_payload_includes_display_and_spoken():
    payload = _stdio_payload(
        {
            "ok": True,
            "executed": True,
            "pending": False,
            "blocked": False,
            "cancelled": False,
            "action_domain": "respond",
            "target": "reply",
            "parameters": {},
            "confidence": 0.9,
            "requires_confirmation": False,
            "summary": "**Bold** line\nSecond line",
            "message": "**Bold** line\nSecond line",
            "data": {},
        }
    )
    assert payload["display"] == "**Bold** line\nSecond line"
    assert payload["spoken"] == "Bold line Second line"


def test_run_stdio_json_emits_display_and_spoken():
    class FakeApp:
        def handle_turn(self, text):
            return {
                "ok": True,
                "executed": True,
                "pending": False,
                "blocked": False,
                "cancelled": False,
                "action_domain": "respond",
                "target": "reply",
                "parameters": {},
                "confidence": 0.9,
                "requires_confirmation": False,
                "summary": "**Bold** line\nSecond line",
                "message": "**Bold** line\nSecond line",
                "data": {},
            }

    output = StringIO()
    run_stdio_json(FakeApp(), reader=StringIO("hello\n"), writer=output)
    payload = json.loads(output.getvalue().splitlines()[0])
    assert payload["display"] == "**Bold** line\nSecond line"
    assert payload["spoken"] == "Bold line Second line"