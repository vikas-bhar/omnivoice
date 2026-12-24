"""Tests for the hybrid Obscura/Chrome engine, the device map, and the WhatsApp
chat-header guard.

Everything is mocked: no real Obscura/Chrome/LLM/network/desktop is touched.
The WhatsApp header-guard tests drive the real ``MacOsRemote.send_whatsapp_mac``
with the real ``_select_contact_chat``/``_read_active_chat_context`` and only
fake the osascript output and the input primitives.
"""

from __future__ import annotations

from pathlib import Path
from unittest import mock

from omnivoice_py import device_map
from omnivoice_py.brain_bridge import (
    BrainBridge,
    _clean_research_query,
    _extract_browser_search,
)
from omnivoice_py.remote import hybrid_browser, macos_remote

# ---------------------------------------------------------------------------
# hybrid_browser: Obscura detection + background fetch/summarise
# ---------------------------------------------------------------------------

def _fake_obscura(monkeypatch, stdout, returncode=0, stderr=""):
    monkeypatch.setattr(hybrid_browser, "find_obscura", lambda: "/usr/local/bin/obscura")
    captured = {}

    def fake_run(cmd, **kwargs):
        captured["cmd"] = list(cmd)
        return mock.Mock(returncode=returncode, stdout=stdout, stderr=stderr)

    monkeypatch.setattr(hybrid_browser.subprocess, "run", fake_run)
    return captured


def _source_unavailable(*args, **kwargs):
    raise AssertionError("source should not be used")


def test_looks_like_captcha_detects_requested_phrases():
    for phrase in (
        "prove human",
        "prove you are human",
        "duck symbol",
        "captcha",
        "unusual traffic",
        "verify you are human",
    ):
        assert hybrid_browser.looks_like_captcha(f"Please {phrase} to continue") is True, phrase
    assert hybrid_browser.looks_like_captcha(
        "The quick brown fox jumps over the lazy dog."
    ) is False


def test_summarize_bullets_never_calls_llm_on_captcha(monkeypatch):
    calls = []

    def fake_completion(prompt, url, timeout=15.0):
        calls.append(prompt)
        return True, "should not be used"

    monkeypatch.setattr(hybrid_browser, "_chat_completion", fake_completion)
    assert hybrid_browser.summarize_bullets("Please prove you are human.", "http://llm/v1") == []
    assert calls == []


def test_summarize_bullets_strips_search_ui_before_llm(monkeypatch):
    prompts = []

    def fake_completion(prompt, url, timeout=15.0):
        prompts.append(prompt)
        return True, "- iPhone 16 starts at $799.\n- Battery lasts 24 hours."

    monkeypatch.setattr(hybrid_browser, "_chat_completion", fake_completion)
    text = (
        "Results\nSign in\nOpen in new tab\nAll Images Videos News\n"
        "About 1,234 results\n"
        "iPhone 16 starts at $799 in the United States.\n"
        "The battery lasts up to 24 hours of mixed use."
    )

    bullets = hybrid_browser.summarize_bullets(text, "http://llm/v1")

    assert prompts
    data = prompts[0].split("\n\n", 1)[1]
    assert "$799" in data and "24 hours" in data
    lowered = data.lower()
    for boilerplate in (
        "sign in",
        "open in new tab",
        "all images videos news",
        "1,234 results",
    ):
        assert boilerplate not in lowered
    assert any("$799" in bullet for bullet in bullets)
    assert any("24 hours" in bullet for bullet in bullets)


def test_clean_summary_bullets_strips_breadcrumbs_domains_and_ellipsis():
    text = (
        "https://www.example.com › Shopping › Phones\n"
        "91mobiles.com\n"
        "Results\n"
        "iPhone 17 (256GB): ₹82,900 on BigBasket\n"
        "The A18 chip handles AI tasks efficiently.\n"
        "Battery up to 24 hours of mixed use.\n"
        "See more...\n"
        "..."
    )
    bullets = [
        "https://www.example.com › Shopping › Phones",
        "91mobiles.com",
        "Results",
        "iPhone 17 (256GB): ₹82,900 on BigBasket",
        "The A18 chip handles AI tasks efficiently.",
        "Battery up to 24 hours of mixed use.",
        "See more...",
        "...",
    ]

    cleaned = hybrid_browser.clean_summary_bullets(bullets, text)

    assert 3 <= len(cleaned) <= 5
    assert all(bullet.startswith("• ") for bullet in cleaned)
    assert any("₹82,900" in bullet and "BigBasket" in bullet for bullet in cleaned)
    assert not any(
        "91mobiles.com" in bullet or "example.com" in bullet for bullet in cleaned
    )
    assert not any(bullet.strip("• ").lower() == "results" for bullet in cleaned)
    assert not any(bullet.rstrip().endswith("...") for bullet in cleaned)


def test_summarize_bullets_returns_clean_three_to_five_with_noise():
    text = (
        "https://example.com › Phones\n"
        "91mobiles.com\n"
        "Results\n"
        "iPhone 17 (256GB): ₹82,900 on BigBasket\n"
        "The A18 chip handles AI tasks efficiently.\n"
        "The battery lasts up to 24 hours of mixed use.\n"
        "See more...\n"
        "..."
    )

    bullets = hybrid_browser.summarize_bullets(text, None)

    assert 3 <= len(bullets) <= 5
    assert any("₹82,900" in bullet and "BigBasket" in bullet for bullet in bullets)
    assert not any("91mobiles.com" in bullet or "example.com" in bullet for bullet in bullets)
    assert not any(bullet.rstrip().endswith("...") for bullet in bullets)


def test_fetch_background_tries_bing_first(monkeypatch):
    captured = {}

    def fake_obscura(obscura, target, timeout):
        captured["target"] = target
        return "Bing result text with enough words to summarize a real page.", ""

    monkeypatch.setattr(hybrid_browser, "find_obscura", lambda: "/usr/local/bin/obscura")
    monkeypatch.setattr(hybrid_browser, "_fetch_obscura", fake_obscura)
    monkeypatch.setattr(hybrid_browser, "_fetch_ddg_ia", _source_unavailable)
    monkeypatch.setattr(hybrid_browser, "_fetch_wikipedia_summary", _source_unavailable)

    result = hybrid_browser.fetch_background("hybrid browser test")

    assert result["ok"] is True
    assert result["backend"] == "bing"
    assert captured["target"].startswith("https://www.bing.com/search?q=")
    assert result["url"] == captured["target"]
    assert result["bullets"]


def test_fetch_background_cleans_hinglish_query(monkeypatch):
    captured = {}

    def fake_obscura(obscura, target, timeout):
        captured["target"] = target
        return "Bing result text with enough words to summarize a real page.", ""

    monkeypatch.setattr(hybrid_browser, "find_obscura", lambda: "/usr/local/bin/obscura")
    monkeypatch.setattr(hybrid_browser, "_fetch_obscura", fake_obscura)
    monkeypatch.setattr(hybrid_browser, "_fetch_ddg_ia", _source_unavailable)
    monkeypatch.setattr(hybrid_browser, "_fetch_wikipedia_summary", _source_unavailable)

    result = hybrid_browser.fetch_background("background me iphone ka prize ka summary")

    assert result["ok"] is True
    assert "q=iphone+price" in captured["target"]
    assert captured["target"].endswith("q=iphone+price")


def test_fetch_background_falls_back_to_brave_when_bing_is_captcha(monkeypatch):
    def fake_obscura(obscura, target, timeout):
        if "bing.com" in target:
            return "Please prove you are human", "captcha"
        return "Brave result text with enough words to summarize a real page.", ""

    monkeypatch.setattr(hybrid_browser, "find_obscura", lambda: "/usr/local/bin/obscura")
    monkeypatch.setattr(hybrid_browser, "_fetch_obscura", fake_obscura)
    monkeypatch.setattr(hybrid_browser, "_fetch_ddg_ia", _source_unavailable)
    monkeypatch.setattr(hybrid_browser, "_fetch_wikipedia_summary", _source_unavailable)

    result = hybrid_browser.fetch_background("fallback query")

    assert result["ok"] is True
    assert result["backend"] == "brave"
    assert result["url"].startswith("https://search.brave.com/search?q=")
    assert "Brave result text" in result["text"]


def test_fetch_background_falls_back_to_ddg_ia_when_search_engines_are_captcha(monkeypatch):
    def fake_obscura(obscura, target, timeout):
        return "Please verify you are human", "captcha"

    def fake_ddg(query, timeout):
        return (
            "DuckDuckGo instant answer text with enough words.",
            "https://api.duckduckgo.com/?q=test&format=json&no_html=1",
            "",
        )

    monkeypatch.setattr(hybrid_browser, "find_obscura", lambda: "/usr/local/bin/obscura")
    monkeypatch.setattr(hybrid_browser, "_fetch_obscura", fake_obscura)
    monkeypatch.setattr(hybrid_browser, "_fetch_ddg_ia", fake_ddg)
    monkeypatch.setattr(hybrid_browser, "_fetch_wikipedia_summary", _source_unavailable)

    result = hybrid_browser.fetch_background("ia query")

    assert result["ok"] is True
    assert result["backend"] == "duck_duckgo_ia"
    assert result["url"].startswith("https://api.duckduckgo.com/?")
    assert "DuckDuckGo instant answer" in result["text"]


def test_fetch_background_falls_back_to_wikipedia_when_search_and_ia_fail(monkeypatch):
    def fake_obscura(obscura, target, timeout):
        return "Unusual traffic from your network", "captcha"

    def fake_ddg(query, timeout):
        return None, "", "empty answer"

    def fake_wikipedia(query, timeout):
        return (
            "Wikipedia extract text with enough words.",
            "https://en.wikipedia.org/wiki/Test_page",
            "",
        )

    monkeypatch.setattr(hybrid_browser, "find_obscura", lambda: "/usr/local/bin/obscura")
    monkeypatch.setattr(hybrid_browser, "_fetch_obscura", fake_obscura)
    monkeypatch.setattr(hybrid_browser, "_fetch_ddg_ia", fake_ddg)
    monkeypatch.setattr(hybrid_browser, "_fetch_wikipedia_summary", fake_wikipedia)

    result = hybrid_browser.fetch_background("wikipedia query")

    assert result["ok"] is True
    assert result["backend"] == "wikipedia"
    assert result["url"].startswith("https://en.wikipedia.org/")
    assert "Wikipedia extract text" in result["text"]


def test_fetch_background_refuses_all_captcha_sources_without_llm(monkeypatch):
    llm_prompts = []

    def fake_completion(prompt, url, timeout=15.0):
        llm_prompts.append(prompt)
        return True, "- should not be used\n- second line"

    def captcha(obscura, target, timeout):
        return "Please prove you are human", "captcha"

    def captcha_json(query, timeout):
        return "Please verify you are human", "https://example.com", "captcha"

    def captcha_wiki(query, timeout):
        return "Unusual traffic", "https://example.com", "captcha"

    monkeypatch.setattr(hybrid_browser, "find_obscura", lambda: "/usr/local/bin/obscura")
    monkeypatch.setattr(hybrid_browser, "_fetch_obscura", captcha)
    monkeypatch.setattr(hybrid_browser, "_fetch_ddg_ia", captcha_json)
    monkeypatch.setattr(hybrid_browser, "_fetch_wikipedia_summary", captcha_wiki)
    monkeypatch.setattr(hybrid_browser, "_chat_completion", fake_completion)

    result = hybrid_browser.fetch_background("captcha query", llm_url="http://llm/v1")

    assert result["ok"] is False
    assert "captcha" in result["message"].lower()
    assert llm_prompts == []


def test_fetch_background_direct_captcha_does_not_call_llm(monkeypatch):
    prompts = []

    def fake_completion(prompt, url, timeout=15.0):
        prompts.append(prompt)
        return True, "- should not be used"

    monkeypatch.setattr(hybrid_browser, "find_obscura", lambda: "/usr/local/bin/obscura")
    monkeypatch.setattr(
        hybrid_browser,
        "_fetch_obscura",
        lambda obscura, target, timeout: ("Please prove you are human", ""),
    )
    monkeypatch.setattr(hybrid_browser, "_chat_completion", fake_completion)

    result = hybrid_browser.fetch_background(
        "https://example.com/captcha", llm_url="http://llm/v1"
    )

    assert result["ok"] is False
    assert "captcha" in result["message"].lower()
    assert prompts == []


def test_fetch_background_wikipedia_for_price_query(monkeypatch):
    def fake_obscura(obscura, target, timeout):
        return "Please prove you are human", "captcha"

    def fake_ddg(query, timeout):
        return None, "", "empty answer"

    def fake_wikipedia(query, timeout):
        return (
            "The iPhone 16 starts at $799 in the United States.",
            "https://en.wikipedia.org/wiki/IPhone_16",
            "",
        )

    monkeypatch.setattr(hybrid_browser, "find_obscura", lambda: "/usr/local/bin/obscura")
    monkeypatch.setattr(hybrid_browser, "_fetch_obscura", fake_obscura)
    monkeypatch.setattr(hybrid_browser, "_fetch_ddg_ia", fake_ddg)
    monkeypatch.setattr(hybrid_browser, "_fetch_wikipedia_summary", fake_wikipedia)

    result = hybrid_browser.fetch_background("iphone 16 price")

    assert result["ok"] is True
    assert result["backend"] == "wikipedia"
    assert result["url"] == "https://en.wikipedia.org/wiki/IPhone_16"
    assert "$799" in result["text"]
    assert result["bullets"]


def test_fetch_background_ddg_ia_for_news_query(monkeypatch):
    def fake_obscura(obscura, target, timeout):
        return "Unusual traffic from your network", "captcha"

    def fake_ddg(query, timeout):
        return (
            "Markets opened higher after the central bank held interest rates steady.",
            "https://api.duckduckgo.com/?q=market+news&format=json&no_html=1",
            "",
        )

    def fake_wikipedia(query, timeout):
        return None, "", "empty answer"

    monkeypatch.setattr(hybrid_browser, "find_obscura", lambda: "/usr/local/bin/obscura")
    monkeypatch.setattr(hybrid_browser, "_fetch_obscura", fake_obscura)
    monkeypatch.setattr(hybrid_browser, "_fetch_ddg_ia", fake_ddg)
    monkeypatch.setattr(hybrid_browser, "_fetch_wikipedia_summary", fake_wikipedia)

    result = hybrid_browser.fetch_background("market news today")

    assert result["ok"] is True
    assert result["backend"] == "duck_duckgo_ia"
    assert result["url"].startswith("https://api.duckduckgo.com/?")
    assert "Markets opened higher" in result["text"]
    assert result["bullets"]


def test_fetch_background_uses_direct_sources_without_obscura(monkeypatch):
    def fake_ddg(query, timeout):
        return (
            "Direct DuckDuckGo answer text with enough words.",
            "https://api.duckduckgo.com/?q=test&format=json&no_html=1",
            "",
        )

    monkeypatch.setattr(hybrid_browser, "find_obscura", lambda: None)
    monkeypatch.setattr(hybrid_browser, "_fetch_obscura", _source_unavailable)
    monkeypatch.setattr(hybrid_browser, "_fetch_ddg_ia", fake_ddg)
    monkeypatch.setattr(hybrid_browser, "_fetch_wikipedia_summary", _source_unavailable)

    result = hybrid_browser.fetch_background("direct query")

    assert result["ok"] is True
    assert result["backend"] == "duck_duckgo_ia"
    assert "Direct DuckDuckGo answer" in result["text"]


def test_fetch_background_sends_only_fallback_text_to_llm(monkeypatch):
    prompts = []

    def fake_completion(prompt, url, timeout=15.0):
        prompts.append(prompt)
        return True, "- Brave summary bullet point.\n- Another brave bullet point."

    def fake_obscura(obscura, target, timeout):
        if "bing.com" in target:
            return "Please prove you are human", "captcha"
        return "Brave real content with enough words.", ""

    monkeypatch.setattr(hybrid_browser, "find_obscura", lambda: "/usr/local/bin/obscura")
    monkeypatch.setattr(hybrid_browser, "_fetch_obscura", fake_obscura)
    monkeypatch.setattr(hybrid_browser, "_fetch_ddg_ia", _source_unavailable)
    monkeypatch.setattr(hybrid_browser, "_fetch_wikipedia_summary", _source_unavailable)
    monkeypatch.setattr(hybrid_browser, "_chat_completion", fake_completion)

    result = hybrid_browser.fetch_background("llm query", llm_url="http://llm/v1")

    assert result["ok"] is True
    assert prompts
    assert "Brave real content" in prompts[0]
    assert "prove you are human" not in prompts[0].lower()


def test_fetch_background_strips_search_ui_keeps_price(monkeypatch):
    text = (
        "Results\nSign in\nOpen in new tab\nAll Images Videos News\n"
        "About 1,234 results\n"
        "iPhone 16 starts at $799 in the United States.\n"
        "The battery lasts up to 24 hours of mixed use."
    )
    monkeypatch.setattr(hybrid_browser, "find_obscura", lambda: "/usr/local/bin/obscura")
    monkeypatch.setattr(
        hybrid_browser, "_fetch_obscura", lambda obscura, target, timeout: (text, "")
    )

    result = hybrid_browser.fetch_background("iphone 16 price")

    assert result["ok"] is True
    assert result["backend"] == "bing"
    assert "$799" in result["text"]
    assert "24 hours" in result["text"]
    lowered = result["text"].lower()
    for boilerplate in (
        "sign in",
        "open in new tab",
        "all images videos news",
        "1,234 results",
    ):
        assert boilerplate not in lowered
    assert any("$799" in bullet for bullet in result["bullets"])
    assert any("24 hours" in bullet for bullet in result["bullets"])


def test_fetch_ddg_ia_extracts_abstract_answer_and_related_topics(monkeypatch):
    payload = {
        "AbstractText": "Abstract answer text.",
        "Answer": "Direct answer text.",
        "RelatedTopics": [{"Text": "Related topic text."}, "skip me"],
    }
    urls = []

    def fake_fetch_json(url, timeout):
        urls.append(url)
        return payload

    monkeypatch.setattr(hybrid_browser, "_fetch_json", fake_fetch_json)

    text, url, error = hybrid_browser._fetch_ddg_ia("what is X", 5)

    assert error == ""
    assert url.startswith("https://api.duckduckgo.com/?")
    assert urls[0].startswith("https://api.duckduckgo.com/?q=")
    assert "format=json" in urls[0] and "no_html=1" in urls[0]
    assert "Abstract answer text." in text
    assert "Direct answer text." in text
    assert "Related topic text." in text


def test_fetch_wikipedia_summary_extracts_page(monkeypatch):
    payload = {
        "extract": "Wikipedia extract text with enough words.",
        "content_urls": {"desktop": {"page": "https://en.wikipedia.org/wiki/Test"}},
    }
    urls = []

    def fake_fetch_json(url, timeout):
        urls.append(url)
        return payload

    monkeypatch.setattr(hybrid_browser, "_fetch_json", fake_fetch_json)

    text, url, error = hybrid_browser._fetch_wikipedia_summary("Test", 5)

    assert error == ""
    assert url == "https://en.wikipedia.org/wiki/Test"
    assert urls[0].startswith("https://en.wikipedia.org/api/rest_v1/page/summary/")
    assert "Test" in urls[0]
    assert "Wikipedia extract text" in text


def test_source_helpers_reject_captcha_content(monkeypatch):
    monkeypatch.setattr(
        hybrid_browser,
        "_fetch_json",
        lambda url, timeout: {"AbstractText": "Please prove you are human"},
    )
    text, _url, error = hybrid_browser._fetch_ddg_ia("q", 5)
    assert text is None
    assert "captcha" in error.lower()

    monkeypatch.setattr(
        hybrid_browser,
        "_fetch_json",
        lambda url, timeout: {
            "extract": "Please verify you are human",
            "content_urls": {"desktop": {"page": "https://en.wikipedia.org/wiki/X"}},
        },
    )
    text, _url, error = hybrid_browser._fetch_wikipedia_summary("X", 5)
    assert text is None
    assert "captcha" in error.lower()


def test_find_obscura_env_var(monkeypatch, tmp_path):
    fake = tmp_path / "obscura"
    fake.write_text("#!/bin/sh\n")
    fake.chmod(0o755)
    monkeypatch.setenv("OMNIVOICE_OBSCURA_BIN", str(fake))
    monkeypatch.setattr(hybrid_browser.shutil, "which", lambda _name: None)
    assert hybrid_browser.find_obscura() == str(fake)


def test_find_obscura_default_path(monkeypatch, tmp_path):
    fake = tmp_path / "obscura"
    fake.write_text("#!/bin/sh\n")
    fake.chmod(0o755)
    monkeypatch.delenv("OMNIVOICE_OBSCURA_BIN", raising=False)
    monkeypatch.setattr(hybrid_browser, "DEFAULT_OBSCURA_PATH", str(fake))
    monkeypatch.setattr(hybrid_browser.shutil, "which", lambda _name: None)
    assert hybrid_browser.find_obscura() == str(fake)


def test_find_obscura_path_then_none(monkeypatch):
    monkeypatch.delenv("OMNIVOICE_OBSCURA_BIN", raising=False)
    monkeypatch.setattr(hybrid_browser, "DEFAULT_OBSCURA_PATH", "/nonexistent/obscura")
    monkeypatch.setattr(hybrid_browser.shutil, "which", lambda _name: "/usr/local/bin/obscura")
    assert hybrid_browser.find_obscura() == "/usr/local/bin/obscura"
    monkeypatch.setattr(hybrid_browser.shutil, "which", lambda _name: None)
    assert hybrid_browser.find_obscura() is None


def test_fetch_background_query_fetches_bing(monkeypatch):
    captured = _fake_obscura(monkeypatch, "alpha beta gamma")
    result = hybrid_browser.fetch_background("hybrid browser test")
    assert result["ok"] is True
    assert result["query"] is True
    assert result["backend"] == "bing"
    assert result["mode"] == "background"
    cmd = captured["cmd"]
    assert cmd[0] == "/usr/local/bin/obscura"
    assert "--stealth" in cmd and "fetch" in cmd and "--dump" in cmd
    assert cmd[-1] == "text"
    assert cmd[3] == "https://www.bing.com/search?q=hybrid+browser+test"
    assert result["bullets"]


def test_fetch_background_url_is_not_a_query(monkeypatch):
    captured = _fake_obscura(monkeypatch, "page text")
    result = hybrid_browser.fetch_background("https://example.com/a")
    assert result["ok"] is True
    assert result["query"] is False
    assert captured["cmd"][3] == "https://example.com/a"
    assert captured["cmd"][-1] == "text"


def test_fetch_background_uses_llm_and_caps_at_five(monkeypatch):
    _fake_obscura(monkeypatch, "x" * 500)
    summary = (
        "- first bullet point about the topic\n"
        "- second bullet point about the topic\n"
        "- third bullet point about the topic\n"
        "- fourth bullet point about the topic\n"
        "- fifth bullet point about the topic\n"
        "- sixth bullet point about the topic"
    )
    monkeypatch.setattr(
        hybrid_browser,
        "_chat_completion",
        lambda prompt, url, timeout=15.0: (True, summary),
    )
    result = hybrid_browser.fetch_background("q", llm_url="http://llm/v1")
    assert result["ok"] is True
    assert len(result["bullets"]) == 5


def test_fetch_background_without_llm_uses_extractive(monkeypatch):
    text = (
        "This is a substantive sentence about the topic with plenty of words. "
        "Another sentence adds more detail about the subject matter here. "
        "A third sentence provides additional useful information about it. "
        "A fourth sentence with further details and context for the reader. "
        "A fifth sentence wraps up the key points nicely."
    )
    _fake_obscura(monkeypatch, text)
    result = hybrid_browser.fetch_background("q")
    assert result["ok"] is True
    assert 1 <= len(result["bullets"]) <= 5


def test_fetch_background_without_obscura_reports_source_failure(monkeypatch):
    monkeypatch.setattr(hybrid_browser, "find_obscura", lambda: None)
    monkeypatch.setattr(
        hybrid_browser,
        "_fetch_ddg_ia",
        lambda query, timeout: (None, "", "unavailable"),
    )
    monkeypatch.setattr(
        hybrid_browser,
        "_fetch_wikipedia_summary",
        lambda query, timeout: (None, "", "unavailable"),
    )
    result = hybrid_browser.fetch_background("q")
    assert result["ok"] is False
    assert "Could not fetch" in result["message"]
    assert "duck_duckgo_ia" in result["message"]


def test_fetch_background_propagates_obscura_failure(monkeypatch):
    _fake_obscura(monkeypatch, "", returncode=1, stderr="blocked by bot protection")
    result = hybrid_browser.fetch_background("https://example.com")
    assert result["ok"] is False
    assert "blocked" in result["message"].lower()


def test_routing_prefers_chrome_for_media_login_interactive():
    for task in (
        "play youtube video",
        "open whatsapp",
        "login to my bank",
        "fill the checkout form",
        "watch a movie",
    ):
        assert hybrid_browser.needs_chrome(task) is True
        assert hybrid_browser.route(task)["backend"] == "chrome"


def test_routing_uses_obscura_for_background_read():
    assert hybrid_browser.needs_chrome("summarise this article in the background") is False
    assert hybrid_browser.route("background search kittens")["backend"] == "obscura"


# ---------------------------------------------------------------------------
# device_map: entries, modes, aliases, execution
# ---------------------------------------------------------------------------

def test_device_map_has_required_apps_and_controls():
    for app in ("chrome", "notes", "finder", "whatsapp", "system settings", "terminal", "music"):
        entry = device_map.resolve(app)
        assert entry is not None, app
        assert entry["kind"] == "app"
    for control in ("volume", "mute", "dark_mode", "screenshot", "clipboard", "open_folder"):
        entry = device_map.resolve(control)
        assert entry is not None, control
        assert entry["kind"] == "control"


def test_background_controls_avoid_activation_apps_foreground():
    for control in ("volume", "mute", "dark_mode", "screenshot", "clipboard"):
        assert device_map.resolve(control)["mode"] == "background"
        assert device_map.is_background(control) is True
    for app in ("chrome", "music", "terminal"):
        assert device_map.resolve(app)["mode"] == "foreground"
        assert device_map.is_background(app) is False


def test_resolve_aliases_and_action_keys():
    assert device_map.resolve("google chrome")["label"] == "Google Chrome"
    assert device_map.resolve("dark mode")["action"] == "dark_mode_toggle"
    assert device_map.resolve("volume_up")["action"] == "volume_up"
    assert device_map.resolve("unknown thing") is None


def test_execute_background_control_uses_system_control_no_activate():
    calls = []

    class FakeRemote:
        def system_control(self, action):
            calls.append(("system_control", action))
            return True, "ok"

    ok, _ = device_map.execute("volume_up", FakeRemote())
    assert ok is True
    assert calls == [("system_control", "volume_up")]
    assert not any(c[0] == "open_app" for c in calls)


def test_execute_app_uses_open_app():
    calls = []

    class FakeRemote:
        def open_app(self, name):
            calls.append(("open_app", name))
            return True, "opened"

    ok, _ = device_map.execute("chrome", FakeRemote())
    assert ok is True
    assert calls == [("open_app", "Google Chrome")]


def test_execute_clipboard_reads_clipboard():
    class FakeRemote:
        def clipboard_get(self):
            return True, "clipboard text"

    ok, message = device_map.execute("clipboard", FakeRemote())
    assert ok is True and "clipboard text" in message


def test_execute_unknown_device_returns_error():
    ok, message = device_map.execute("not a real device", object())
    assert ok is False and "Unknown" in message


# ---------------------------------------------------------------------------
# WhatsApp: real send_whatsapp_mac header guard (no Tab, no send on mismatch)
# ---------------------------------------------------------------------------

def _run_send_whatsapp_mac(monkeypatch, header_title):
    remote = macos_remote.MacOsRemote()
    monkeypatch.setattr(macos_remote, "_ax_whatsapp_path", lambda: None)
    calls = []
    header_script = macos_remote._WHATSAPP_ACTIVE_CHAT_TITLE_AX_SCRIPT

    def rec_run(script, timeout=20.0):
        if script == header_script:
            return 0, f"TITLE {header_title}\nSELECTED All\n", ""
        return 0, "CLICKED 101 250.0 454.0", ""

    def rec_open(app):
        calls.append(("open_app", app))
        return True, f"opened {app}"

    def rec_activate():
        calls.append(("activate",))
        return True, "activated"

    def rec_focus():
        calls.append(("focus",))
        return True, "focused"

    def rec_hotkey(key, mods=None):
        calls.append(("press_hotkey", key, mods))
        return True, "ok"

    def rec_type(text):
        calls.append(("type_text", text))
        return True, "typed"

    monkeypatch.setattr(macos_remote, "_run_osascript", rec_run)
    monkeypatch.setattr(macos_remote.time, "sleep", lambda _s: None)
    with mock.patch.object(remote, "open_app", side_effect=rec_open), mock.patch.object(
        remote, "_activate_whatsapp", side_effect=rec_activate
    ), mock.patch.object(remote, "_focus_sidebar_search_ax", side_effect=rec_focus), mock.patch.object(
        remote, "press_hotkey", side_effect=rec_hotkey
    ), mock.patch.object(remote, "type_text", side_effect=rec_type):
        ok, message = remote.send_whatsapp_mac("Asha", "hello")
    return ok, message, calls


def test_send_whatsapp_mac_aborts_before_typing_when_header_mismatch(monkeypatch):
    ok, message, calls = _run_send_whatsapp_mac(monkeypatch, "THE COMMON TABLE")
    assert ok is False
    assert message == "Refusing to send: active chat did not switch to Asha"
    assert ("type_text", "Asha") in calls  # contact typed to search
    assert ("type_text", "hello") not in calls  # message never typed -> not sent


def test_send_whatsapp_mac_sends_when_header_matches(monkeypatch):
    ok, _message, calls = _run_send_whatsapp_mac(monkeypatch, "Asha Group")
    assert ok is True
    assert ("type_text", "hello") in calls
    assert ("press_hotkey", "return", None) in calls  # send Return only after match


def test_brain_bridge_parses_background_research(tmp_path):
    bridge = BrainBridge(Path(tmp_path), use_rust=False)
    intent = bridge.parse_command("background mein iphone price karke summarize karo")
    assert intent is not None
    assert intent.get("action_domain") == "background_research"
    assert "iphone" in intent["parameters"]["query"].lower()


def test_brain_bridge_background_research_cleans_filler_and_prize(tmp_path):
    bridge = BrainBridge(Path(tmp_path), use_rust=False)
    intent = bridge.parse_command("background me iphone ka prize ka summary")
    assert intent is not None
    assert intent.get("action_domain") == "background_research"
    assert intent["parameters"]["query"] == "iphone price"
    assert intent["target"] == "iphone price"


def test_brain_bridge_routes_screen_questions_to_explain_screen(tmp_path):
    bridge = BrainBridge(Path(tmp_path), use_rust=False)
    for text in (
        "what is in screen",
        "whats in screen",
        "what is on screen",
        "explain screen",
    ):
        intent = bridge.parse_command(text)
        assert intent is not None
        assert intent["action_domain"] == "explain_screen", text
        assert intent["parameters"]["text"] == text, text


def test_brain_bridge_background_tell_weather_routes_fetch_background(tmp_path):
    bridge = BrainBridge(Path(tmp_path), use_rust=False)
    cases = {
        "background tell wether": "weather",
        "background tell me the weather": "weather",
        "background weather": "weather",
    }
    for text, expected_query in cases.items():
        intent = bridge.parse_command(text)
        assert intent is not None, text
        assert intent["action_domain"] == "fetch_background", text
        assert intent["parameters"]["query"] == expected_query, text


def test_brain_bridge_browser_search_cleans_filler_and_prize(tmp_path):
    bridge = BrainBridge(Path(tmp_path), use_rust=False)
    intent = bridge.parse_command("search me iphone ka prize ka summary")
    assert intent is not None
    assert intent.get("action_domain") == "browser_search"
    assert intent["parameters"]["query"] == "iphone price"


def test_clean_research_query_exact_background_example():
    assert _clean_research_query("background me iphone ka prize ka summary") == (
        "iphone price"
    )


def test_clean_research_query_preserves_quoted_and_music_titles():
    assert _clean_research_query('"me ka summary" iphone prize') == (
        '"me ka summary" iphone price'
    )
    assert _clean_research_query("me ka summary song") == "me ka summary song"


def test_extract_browser_search_cleans_filler_and_prize():
    assert _extract_browser_search("search me iphone ka prize ka summary") == (
        "iphone price",
        "Google Chrome",
    )


def test_brain_bridge_parses_background_read(tmp_path):
    bridge = BrainBridge(Path(tmp_path), use_rust=False)
    intent = bridge.parse_command("https://example.com/a read karo")
    assert intent is not None
    assert intent.get("action_domain") == "background_read"
    assert intent["parameters"]["url"] == "https://example.com/a"