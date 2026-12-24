# Skydive-style desktop mode (local prototype)

This is a **local, safety-first approximation** of OpenAI's Skydive, not a
clone of its continuous video/audio streaming architecture. It uses macOS
Accessibility snapshots (optional OCR) to understand the frontmost window and
the existing `MacOsRemote` actions to click/type/open/press keys.

## What it does

- `observe` — print the front app, window, controls, visible text, and optional OCR.
  When Accessibility exposes no controls/text, OCR is used automatically as a
  fallback (`--ocr` forces OCR even when AX data exists).
- `watch` — poll the screen and print changes.
- `click <label>` — click a control/label if it still exists (uses `safe_click`).
- `type <text>` — type into the currently focused field.
- `open <App>` — launch an app.
- `key <combo>` — press a key or modifier combo, e.g. `key cmd+c`.
- Interactive mode — observe, then ask for an action; it prompts before acting.

## Run

```bash
cd /Users/rakesh/OmniVoice

python3 -m omnivoice_py.tools.skydive observe
python3 -m omnivoice_py.tools.skydive watch --interval 2
python3 -m omnivoice_py.tools.skydive act "click Search" --yes
python3 -m omnivoice_py.tools.skydive
```

Interactive example:

```text
Skydive> observe
Screen: Safari — Example — Safari
Controls: Search, URL
Text: Hello world | A second line
Skydive> click Search
Run click 'Search'? [y/N] y
clicked Search
Skydive> quit
```

## Safety model

- **No action runs without an explicit confirmation** by default.
- `act ... --yes` skips the prompt; use it only when you own the workflow.
- `safe_click` re-reads the UI immediately before clicking and refuses if the
  target disappeared or the screen changed.
- `stop`, `quit`, and `exit` do not mutate the screen.
- The prototype does not read passwords, keystrokes, or audio content. OCR is
  opt-in and can read visible screen text.
- macOS permission prompts may require Accessibility and/or Screen Recording
  permission for Terminal/the app running this command.

## Limitations

- It is snapshot-based, not continuous video/audio streaming. Expect a small
  poll interval and OCR latency; it is not real-time like Skydive.
- It does not draw a visual overlay/annotation layer.
- It targets macOS via `MacOsRemote`; it does not implement Windows/Linux.
- Accessibility snapshots only expose elements macOS exposes; canvas/ games
  and some custom-drawn controls may be invisible.
- OCR can misread text and should not be trusted for passwords or sensitive
  values.

## Tests

```bash
ruff check omnivoice_py
python3 -m pytest -q omnivoice_py/tests/test_skydive.py
```