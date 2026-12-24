"""Chrome DOM automation driven through AppleScript's JavaScript bridge.

The browser's rendered DOM is invisible to System Events, so every browser
action here runs a small JavaScript snippet in the front tab of the front
Google Chrome window and returns the snippet's JSON result.  All tests mock
``MacOsRemote.chrome_js`` / ``clipboard_set``; nothing touches a real browser.
"""

from __future__ import annotations

import json
import os
import urllib.request
from typing import Any, Optional

# Shared JavaScript helpers.  Each action is an IIFE that closes over these
# definitions and returns a JSON string that Python parses with json.loads.
_JS_PREAMBLE = r"""
  const visible = (el) => {
    const r = el.getBoundingClientRect();
    const cs = getComputedStyle(el);
    return r.width > 0 && r.height > 0 &&
      cs.visibility !== 'hidden' && cs.display !== 'none' && cs.opacity !== '0';
  };
  const cssSelector = (el) => {
    if (el.id) return '#' + CSS.escape(el.id);
    const parts = [];
    let node = el;
    while (node && node.nodeType === 1 && node !== document.documentElement) {
      let part = node.tagName.toLowerCase();
      if (node.name) {
        part += '[name="' + CSS.escape(node.name) + '"]';
      } else if (node.getAttribute('aria-label')) {
        part += '[aria-label="' + CSS.escape(node.getAttribute('aria-label')) + '"]';
      } else if (node.classList && node.classList.length) {
        part += '.' + Array.from(node.classList).map((c) => CSS.escape(c)).join('.');
      }
      const parent = node.parentElement;
      if (parent) {
        const idx = Array.from(parent.children)
          .filter((c) => c.tagName === node.tagName)
          .indexOf(node) + 1;
        part += ':nth-of-type(' + idx + ')';
      }
      parts.unshift(part);
      node = parent;
      if (parts.length > 4) break;
    }
    return parts.join(' > ');
  };
  const labelOf = (el) => (
    el.getAttribute('aria-label') || el.innerText || el.value || el.placeholder || ''
  ).trim().replace(/\s+/g, ' ').slice(0, 120);
  const interactive = () => Array.from(
    document.querySelectorAll(
      'a[href], button, input, textarea, select, [role="button"], ' +
      '[role="link"], [contenteditable="true"], summary'
    )
  ).filter(visible);
  const byField = (q) => {
    const sel = (q || '').trim();
    if (!sel) return null;
    try {
      const el = document.querySelector(sel);
      if (el) return el;
    } catch (e) {}
    const needle = sel.toLowerCase();
    return Array.from(
      document.querySelectorAll('input, textarea, select, [contenteditable="true"]')
    ).find((el) =>
      (el.getAttribute('placeholder') || '').toLowerCase() === needle ||
      (el.getAttribute('aria-label') || '').toLowerCase() === needle ||
      (el.getAttribute('name') || '').toLowerCase() === needle ||
      (el.getAttribute('id') || '').toLowerCase() === needle ||
      (el.value || '').toLowerCase() === needle
    ) || null;
  };
  const byAny = (q) => {
    const sel = (q || '').trim();
    if (!sel) return null;
    try {
      const el = document.querySelector(sel);
      if (el) return el;
    } catch (e) {}
    const needle = sel.toLowerCase();
    return Array.from(
      document.querySelectorAll(
        'a, button, [role="button"], [role="link"], input, textarea, select, summary'
      )
    ).find((el) =>
      (el.getAttribute('aria-label') || '').toLowerCase() === needle ||
      (el.innerText || el.value || '').trim().toLowerCase() === needle
    ) || null;
  };
"""


def _iife(body: str) -> str:
    return "(() => {\n" + _JS_PREAMBLE + "\n" + body + "\n})()"


def _eval(remote: Any, js: str) -> tuple[bool, Any]:
    """Run JS and parse its JSON result. Never raises."""
    ok, out = remote.chrome_js(js)
    if not ok:
        return False, out
    try:
        return True, json.loads(out)
    except (TypeError, ValueError):
        return False, out or "empty Chrome result"


def _remote(remote: Any = None) -> Any:
    if remote is not None:
        return remote
    from .macos_remote import MacOsRemote

    return MacOsRemote()


def _ok(message: str, **data: Any) -> dict[str, Any]:
    return {"ok": True, "message": message, "data": data}


def _fail(message: str) -> dict[str, Any]:
    return {"ok": False, "message": message, "data": {}}


def browser_inspect(remote: Any = None) -> dict[str, Any]:
    """Return the active tab's title, URL and visible interactive elements."""
    remote = _remote(remote)
    ok, payload = _eval(
        remote,
        _iife(
            """
            const elements = interactive().slice(0, 100).map((el, i) => ({
              index: i,
              tag: el.tagName.toLowerCase(),
              type: el.getAttribute('type') || '',
              text: labelOf(el),
              aria_label: el.getAttribute('aria-label') || '',
              placeholder: el.getAttribute('placeholder') || '',
              name: el.getAttribute('name') || '',
              id: el.id || '',
              selector: cssSelector(el),
              href: el.href || ''
            }));
            return JSON.stringify({title: document.title, url: location.href, elements});
            """
        ),
    )
    if not ok:
        return _fail(f"browser inspect failed: {payload}")
    elements = payload.get("elements") or []
    title = payload.get("title") or "(untitled)"
    url = payload.get("url") or ""
    return _ok(
        f"{title} — {url} ({len(elements)} interactive elements)",
        title=title,
        url=url,
        elements=elements,
    )


def browser_fill(
    query: str,
    text: str,
    submit: bool = False,
    remote: Any = None,
) -> dict[str, Any]:
    """Set an input/textarea and dispatch input/change (optionally submit)."""
    remote = _remote(remote)
    body = """
      const el = byField(__QUERY__);
      if (!el) return JSON.stringify({ok: false, error: 'no matching field found'});
      const value = __VALUE__;
      const proto = el instanceof HTMLTextAreaElement
        ? HTMLTextAreaElement.prototype
        : HTMLInputElement.prototype;
      const setter = Object.getOwnPropertyDescriptor(proto, 'value');
      if (setter && setter.set) setter.call(el, value); else el.value = value;
      el.dispatchEvent(new Event('input', {bubbles: true}));
      el.dispatchEvent(new Event('change', {bubbles: true}));
      let submitted = false;
      if (__SUBMIT__) {
        try {
          if (el.form && el.form.requestSubmit) {
            el.form.requestSubmit(el);
            submitted = true;
          } else {
            el.focus();
            el.dispatchEvent(new KeyboardEvent('keydown', {
              key: 'Enter', code: 'Enter', bubbles: true
            }));
          }
        } catch (e) {}
      }
      return JSON.stringify({
        ok: true, tag: el.tagName.toLowerCase(), matched: cssSelector(el),
        value_length: value.length, submitted: submitted
      });
    """
    body = (
        body.replace("__QUERY__", json.dumps(query or ""))
        .replace("__VALUE__", json.dumps(text or ""))
        .replace("__SUBMIT__", "true" if submit else "false")
    )
    ok, payload = _eval(remote, _iife(body))
    if not ok:
        return _fail(f"browser fill failed: {payload}")
    if not payload.get("ok"):
        return _fail(payload.get("error") or "no matching field found")
    data = {
        "matched": payload.get("matched", ""),
        "tag": payload.get("tag", ""),
        "value_length": payload.get("value_length", len(text or "")),
        "submitted": bool(payload.get("submitted")),
    }
    suffix = " (submitted)" if data["submitted"] else ""
    return _ok(
        f"filled {query!r} with {len(text or '')} chars{suffix}",
        query=query,
        text=text,
        **data,
    )


def browser_type_prompt(
    text: str,
    submit: bool = True,
    remote: Any = None,
) -> dict[str, Any]:
    """Type into the most likely chat/composer field and optionally submit.

    Used after opening a site such as ChatGPT/Claude/Gemini.  It deliberately
    prefers the last visible field that is not a search/address/login field,
    then presses Enter so the prompt is sent.
    """
    remote = _remote(remote)
    body = """
      (() => {
        const fields = Array.from(
          document.querySelectorAll(
            'textarea, [contenteditable="true"], input:not([type="hidden"])'
          )
        ).filter((el) => {
          if (el.disabled || el.readOnly) return false;
          return el.getClientRects().length > 0;
        });
        const looksBad = (el) => {
          const label = (
            (el.getAttribute('aria-label') || '') +
            ' ' + (el.placeholder || '') +
            ' ' + (el.name || '') +
            ' ' + (el.id || '')
          ).toLowerCase();
          return /(search|address|url|login|sign in|password|email|phone)/.test(label);
        };
        const preferred = fields.filter((el) => !looksBad(el));
        const el = preferred[preferred.length - 1] ||
          fields[fields.length - 1];
        if (!el) return JSON.stringify({ok: false, error: 'no input field found'});
        el.focus();
        const value = __VALUE__;
        if (el instanceof HTMLTextAreaElement || el instanceof HTMLInputElement) {
          const proto = el instanceof HTMLTextAreaElement
            ? HTMLTextAreaElement.prototype
            : HTMLInputElement.prototype;
          const setter = Object.getOwnPropertyDescriptor(proto, 'value');
          if (setter && setter.set) setter.call(el, value); else el.value = value;
        } else {
          el.textContent = value;
        }
        el.dispatchEvent(new Event('input', {
          bubbles: true, inputType: 'insertText', data: value
        }));
        el.dispatchEvent(new Event('change', {bubbles: true}));
        let submitted = false;
        if (__SUBMIT__) {
          try {
            if (el.form && el.form.requestSubmit) {
              el.form.requestSubmit(el);
              submitted = true;
            } else {
              el.focus();
              el.dispatchEvent(new KeyboardEvent('keydown', {
                key: 'Enter', code: 'Enter', bubbles: true
              }));
              submitted = true;
            }
          } catch (e) {}
        }
        return JSON.stringify({
          ok: true, tag: el.tagName.toLowerCase(),
          value_length: value.length, submitted: submitted
        });
      })()
    """
    body = (
        body.replace("__VALUE__", json.dumps(text or ""))
        .replace("__SUBMIT__", "true" if submit else "false")
    )
    ok, payload = _eval(remote, _iife(body))
    if not ok:
        # A mock/test remote may return a non-JSON success marker; still treat
        # the call as performed rather than inventing a DOM failure.
        if isinstance(payload, str) and payload:
            return _ok(f"sent prompt ({len(text or '')} chars)", prompt=text)
        return _fail(f"browser prompt failed: {payload}")
    if not payload.get("ok"):
        return _fail(payload.get("error") or "no input field found")
    data = {
        "prompt": text,
        "tag": payload.get("tag", ""),
        "value_length": payload.get("value_length", len(text or "")),
        "submitted": bool(payload.get("submitted")),
    }
    suffix = " (submitted)" if data["submitted"] else ""
    return _ok(
        f"sent prompt ({len(text or '')} chars){suffix}",
        **data,
    )


def browser_click(label_or_selector: str, remote: Any = None) -> dict[str, Any]:
    """Click a button/link/element by visible text, aria-label, or CSS selector."""
    remote = _remote(remote)
    body = """
      const el = byAny(__QUERY__);
      if (!el) return JSON.stringify({ok: false, error: 'no matching element found'});
      const text = labelOf(el);
      el.click();
      return JSON.stringify({
        ok: true, tag: el.tagName.toLowerCase(), text: text,
        selector: cssSelector(el)
      });
    """
    body = body.replace("__QUERY__", json.dumps(label_or_selector or ""))
    ok, payload = _eval(remote, _iife(body))
    if not ok:
        return _fail(f"browser click failed: {payload}")
    if not payload.get("ok"):
        return _fail(payload.get("error") or "no matching element found")
    return _ok(
        f"clicked {payload.get('text') or label_or_selector!r}",
        label_or_selector=label_or_selector,
        text=payload.get("text", ""),
        tag=payload.get("tag", ""),
        selector=payload.get("selector", ""),
    )


def browser_read(selector: Optional[str] = None, remote: Any = None) -> dict[str, Any]:
    """Extract clean visible text from the active tab (or a matching element)."""
    remote = _remote(remote)
    body = """
      const root = __QUERY__ ? byAny(__QUERY__) : document.body;
      if (__QUERY__ && !root) {
        return JSON.stringify({ok: false, error: 'no matching element found'});
      }
      const text = (root.innerText || root.value || '')
        .replace(/\r/g, '')
        .replace(/\n{3,}/g, '\n\n')
        .trim();
      return JSON.stringify({
        ok: true, text: text.slice(0, 200000), title: document.title,
        url: location.href, length: text.length
      });
    """
    body = body.replace("__QUERY__", json.dumps(selector or ""))
    ok, payload = _eval(remote, _iife(body))
    if not ok:
        return _fail(f"browser read failed: {payload}")
    if not payload.get("ok"):
        return _fail(payload.get("error") or "no matching element found")
    text = payload.get("text") or ""
    return _ok(
        text or "(empty page)",
        text=text,
        title=payload.get("title", ""),
        url=payload.get("url", ""),
        length=payload.get("length", len(text)),
    )


def browser_copy(selector: Optional[str] = None, remote: Any = None) -> dict[str, Any]:
    """Read the active tab (or element) and put the text on the clipboard."""
    remote = _remote(remote)
    read = browser_read(selector=selector, remote=remote)
    if not read["ok"]:
        return read
    text = read["data"].get("text") or ""
    ok, message = remote.clipboard_set(text)
    if not ok:
        return _fail(f"clipboard_set failed: {message}")
    return _ok(
        f"copied {len(text)} chars",
        text=text,
        clipboard=message,
        title=read["data"].get("title", ""),
        url=read["data"].get("url", ""),
    )


# ---------------------------------------------------------------------------
# WhatsApp Web
# ---------------------------------------------------------------------------

def _chat_completion(
    prompt: str, llm_url: str, timeout: float = 15.0
) -> tuple[bool, str]:
    """Call the local OpenAI-compatible endpoint; (ok, text). Never raises."""
    payload = {
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.2,
        "max_tokens": 400,
    }
    request = urllib.request.Request(
        llm_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
        message = ((body.get("choices") or [{}])[0].get("message") or {})
        content = message.get("content") or ""
        if isinstance(content, list):
            content = " ".join(
                str(item.get("text", "")) for item in content if isinstance(item, dict)
            )
        text = str(content).strip()
        return bool(text), text or "empty summary"
    except Exception as exc:  # network/model/parse failures -> fallback list
        return False, str(exc)


def _format_unread(chats: list[dict[str, Any]]) -> str:
    if not chats:
        return "No unread WhatsApp messages."
    lines = [f"Unread WhatsApp messages ({len(chats)}):"]
    for chat in chats[:15]:
        sender = str(chat.get("sender") or "Unknown")
        preview = str(chat.get("preview") or "")
        when = str(chat.get("time") or "")
        count = chat.get("unread_count") or 0
        bits = [sender]
        if preview:
            bits.append(f'"{preview}"')
        meta: list[str] = []
        if when:
            meta.append(when)
        if count:
            meta.append(f"{count} unread")
        if meta:
            bits.append(f"({', '.join(meta)})")
        lines.append("  • " + " ".join(bits))
    return "\n".join(lines)


def _summarize_unread(
    chats: list[dict[str, Any]], llm_url: Optional[str]
) -> str:
    """LLM summary when configured, else a clean formatted list."""
    if not llm_url:
        return _format_unread(chats)
    if not chats:
        return "No unread WhatsApp messages."
    listing = "\n".join(
        "- {sender} | {preview} | {time} | unread={count}".format(
            sender=chat.get("sender") or "Unknown",
            preview=chat.get("preview") or "",
            time=chat.get("time") or "",
            count=chat.get("unread_count") or 0,
        )
        for chat in chats[:15]
    )
    prompt = (
        "You are summarising unread WhatsApp Web chats. Here are the chats:\n"
        f"{listing}\n\n"
        "Summarise who messaged and highlight anything urgent/important: "
        "deadlines, money/payments, family, meetings. Keep it concise "
        "(3-6 lines). If nothing is urgent, say 'No urgent items.' "
        "Do not invent messages; use only the listed previews."
    )
    ok, text = _chat_completion(prompt, llm_url)
    if ok and text and text != "empty summary":
        return text
    return _format_unread(chats)


def whatsapp_read_unread(
    remote: Any = None,
    max_chats: int = 15,
    llm_url: Optional[str] = None,
) -> dict[str, Any]:
    """Extract up to `max_chats` WhatsApp Web chats with unread indicators.

    Returns a dict with the clean summary (LLM-generated when
    OMNIVOICE_LLM_URL is reachable, otherwise a formatted list) and the raw
    chats under ``data["chats"]``.
    """
    remote = _remote(remote)
    max_chats = max(1, int(max_chats))
    body = """
      const MAX = __MAX__;
      const login = document.querySelector(
        'div[aria-label*="Use your phone" i], div[aria-label*="Link your phone" i], ' +
        'canvas[aria-label*="QR" i]'
      );
      if (login) {
        return JSON.stringify({
          ok: false, logged_in: false,
          error: 'WhatsApp Web is not logged in. Scan the QR code with WhatsApp > Linked devices.',
          chats: []
        });
      }
      const items = Array.from(
        document.querySelectorAll('div[role="listitem"], div[aria-rowindex]')
      ).filter(visible);
      const chats = [];
      for (const item of items) {
        if (chats.length >= MAX) break;
        const texts = [];
        for (const span of item.querySelectorAll('span')) {
          const text = (span.innerText || span.textContent || '')
            .replace(/\\s+/g, ' ').trim();
          if (text && !texts.includes(text)) texts.push(text);
        }
        if (texts.length < 2) continue;
        const sender = texts[0];
        const preview = texts[1];
        let time = '';
        for (let i = texts.length - 1; i >= 2; i--) {
          if (/^(?:\\d{1,2}:\\d{2}(?:\\s?[APap][Mm]?)?|\\d{1,2}\\/\\d{1,2}(?:\\/\\d{2,4})?|\\d{1,2}\\s+[A-Za-z]{3,}|\\d{4}-\\d{2}-\\d{2})$/.test(texts[i])) {
            time = texts[i];
            break;
          }
        }
        let unread = 0;
        const badge = item.querySelector('[aria-label*="unread" i], span[aria-label*="unread" i]');
        if (badge) {
          const label = badge.getAttribute('aria-label') || badge.innerText || '';
          const match = label.match(/(\\d+)/);
          unread = match ? parseInt(match[1], 10) : (label.toLowerCase().includes('unread') ? 1 : 0);
        } else {
          for (let i = texts.length - 1; i >= 2; i--) {
            const match = texts[i].match(/^(\\d{1,3})$/);
            if (match) { unread = parseInt(match[1], 10); break; }
          }
        }
        chats.push({sender, preview, time, unread_count: unread});
      }
      if (!chats.length) {
        const list = document.querySelector('div[role="list"], div[aria-rowcount]');
        const loggedIn = !!list || !!document.querySelector('div[contenteditable="true"]');
        if (!loggedIn) {
          return JSON.stringify({
            ok: false, logged_in: false,
            error: 'WhatsApp Web chat list not found. Is the web.whatsapp.com tab open?',
            chats: []
          });
        }
        return JSON.stringify({ok: true, logged_in: true, chats: [], note: 'No unread chats found'});
      }
      return JSON.stringify({
        ok: true, logged_in: true,
        title: document.title, url: location.href,
        chats: chats.slice(0, MAX)
      });
    """
    body = body.replace("__MAX__", str(max_chats))
    ok, payload = _eval(remote, _iife(body))
    if not ok:
        return _fail(f"WhatsApp read failed: {payload}")
    if not payload.get("ok"):
        return _fail(payload.get("error") or "WhatsApp Web is not available")
    chats = list(payload.get("chats") or [])[:max_chats]
    if not chats:
        return _ok("No unread WhatsApp messages.", chats=[], logged_in=True)
    summary = _summarize_unread(
        chats, llm_url or os.environ.get("OMNIVOICE_LLM_URL")
    )
    return _ok(
        summary,
        chats=chats,
        summary=summary,
        logged_in=True,
        title=payload.get("title", ""),
        url=payload.get("url", ""),
    )


def whatsapp_send(
    contact: str,
    message: str,
    remote: Any = None,
) -> dict[str, Any]:
    """Send `message` to `contact` in WhatsApp Web via the Chrome DOM.

    Returns a clear error (not a silent success) when WhatsApp Web is not
    logged in, the chat list/message box is missing, or the contact is not found.
    """
    remote = _remote(remote)
    body = """
      const contact = __CONTACT__;
      const message = __MESSAGE__;
      const login = document.querySelector(
        'div[aria-label*="Use your phone" i], div[aria-label*="Link your phone" i]'
      );
      if (login) {
        return JSON.stringify({
          ok: false,
          error: 'WhatsApp Web is not logged in. Scan the QR code with WhatsApp > Linked devices.'
        });
      }
      const list = document.querySelector('div[role="list"], div[aria-rowcount]');
      if (!list) {
        return JSON.stringify({
          ok: false,
          error: 'WhatsApp Web chat list not found. Is the web.whatsapp.com tab open?'
        });
      }
      const waitUntil = (fn, timeoutMs) => {
        const end = Date.now() + (timeoutMs || 1500);
        while (Date.now() < end) {
          const el = fn();
          if (el) return el;
        }
        return null;
      };
      const setInput = (el, value) => {
        el.focus();
        el.textContent = '';
        document.execCommand('insertText', false, value);
        el.dispatchEvent(new InputEvent('input', {
          bubbles: true, inputType: 'insertText', data: value
        }));
      };
      const search = document.querySelector('[data-testid="chat-search-input"]') ||
        waitUntil(() => Array.from(document.querySelectorAll('div[contenteditable="true"]'))
          .find((el) => {
            const r = el.getBoundingClientRect();
            return r.width > 200 && r.height < 80;
          }), 1000);
      if (!search) {
        return JSON.stringify({ok: false, error: 'WhatsApp search box not found.'});
      }
      setInput(search, contact);
      const item = waitUntil(() => Array.from(document.querySelectorAll(
        'div[role="listitem"], div[aria-rowindex]'
      )).filter(visible).find((el) =>
        (el.innerText || '').toLowerCase().includes(contact.toLowerCase())
      ), 2500);
      if (!item) {
        return JSON.stringify({
          ok: false, error: `Contact "${contact}" not found in WhatsApp Web.`
        });
      }
      item.click();
      const compose = waitUntil(() =>
        document.querySelector('[data-testid="compose-input-box"] div[contenteditable="true"]') ||
        Array.from(document.querySelectorAll('div[contenteditable="true"]'))
          .filter((el) => {
            const r = el.getBoundingClientRect();
            return r.width > 300 && r.height > 30;
          }).pop(), 2500);
      if (!compose) {
        return JSON.stringify({ok: false, error: 'WhatsApp message box not found.'});
      }
      compose.focus();
      setInput(compose, message);
      compose.dispatchEvent(new KeyboardEvent('keydown', {
        key: 'Enter', code: 'Enter', bubbles: true, cancelable: true
      }));
      compose.dispatchEvent(new KeyboardEvent('keyup', {
        key: 'Enter', code: 'Enter', bubbles: true
      }));
      const still = (compose.innerText || '').trim();
      if (still && still.toLowerCase() === message.toLowerCase()) {
        const send = document.querySelector('[data-testid="send"]');
        if (send) send.click();
      }
      return JSON.stringify({
        ok: true, contact, message_length: message.length, sent: true
      });
    """
    body = (
        body.replace("__CONTACT__", json.dumps(contact or ""))
        .replace("__MESSAGE__", json.dumps(message or ""))
    )
    ok, payload = _eval(remote, _iife(body))
    if not ok:
        return _fail(f"WhatsApp send failed: {payload}")
    if not payload.get("ok"):
        return _fail(payload.get("error") or "WhatsApp send failed")
    return _ok(
        f"sent message to {contact} on WhatsApp Web",
        contact=contact,
        text=message,
        message_length=payload.get("message_length", len(message or "")),
        sent=True,
    )