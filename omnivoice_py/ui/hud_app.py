"""Voice Orb HUD: a dark-slate desktop front end for the OmniVoice agent.

The window is deliberately plain tkinter (no Qt/PySide/web GUI stack), but the
interesting logic lives in :class:`OmniVoiceHudController`, which never imports
tkinter. That keeps the controller testable headless: a test can drive a full
khata -> confirmation -> receipt -> undo session with no display server.

The HUD itself runs every controller call on a background thread and collects
the results in a ``queue.Queue``, drained on the Tk thread with ``after``.
Tkinter is not thread-safe, so no widget is touched from the worker.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import queue
import sqlite3
import sys
import threading
import time
from collections.abc import Callable
from typing import Any, Optional, TypedDict

from omnivoice_py.app import OmniVoiceApp
from omnivoice_py.voice.audio_loop import OfflineListener

try:  # tkinter is stdlib but not always installed on minimal systems
    import tkinter as tk
    from tkinter import ttk

    TK_AVAILABLE = True
except ImportError:  # pragma: no cover - depends on the host
    tk = None  # type: ignore[assignment]
    ttk = None  # type: ignore[assignment]
    TK_AVAILABLE = False


# -- palette ----------------------------------------------------------------
BG = "#0f172a"
PANEL = "#1e293b"
PANEL_ALT = "#334155"
TEXT = "#e2e8f0"
MUTED = "#94a3b8"
ACCENT = "#38bdf8"
ORB_IDLE = "#475569"
ORB_BUSY = "#0ea5e9"
ORB_PENDING = "#f59e0b"
ORB_DONE = "#22c55e"

# Canonical target list shared by the HUD dropdown and the CLI.
TARGET_CHOICES = ("auto", "macos", "android", "android_local", "windows", "linux")
DANGER = "#f87171"

TRANSCRIPT_MAX_CHARS = 20000

# Tk polling: the queue drain runs on a >= 50ms timer so it can never busy-spin
# the event loop. Bound the work per tick so a backlog can't freeze the UI.
DRAIN_INTERVAL_MS = 100
MAX_VIEWS_PER_TICK = 256

# In-memory transcript cap (user/agent entries), keeps the HUD box and the
# per-view transcript copies bounded on long sessions.
TRANSCRIPT_MAX_ENTRIES = 200


class HudView(TypedDict, total=False):
    """A controller view: a status/message plus parsed intent, vault tags,
    the transcript, and internal control keys the HUDs consume.

    Views are plain dicts at runtime; this type documents their shape for the
    Qt/tkinter front ends and is additive to the controller's existing API.
    """
    message: str
    pending: bool
    blocked: bool
    executed: bool
    intent: Optional[dict[str, Any]]
    action_json: str
    vault_tags: list[str]
    transcript: list[dict[str, str]]
    _no_speech: bool
    _stop_session: bool
    session_over: bool


class OmniVoiceHudController:
    """Headless turn controller shared by the HUD and the tests.

    Methods return a plain dict view for the UI; they never touch a widget.
    """

    def __init__(
        self,
        app: Optional[OmniVoiceApp] = None,
        area_name: str = "Jammu",
        target_os: str = "auto",
        remote: Any = None,
        speaker: Any = None,
        listener: Any = None,
        mic_on: bool = False,
        continuous: bool = False,
    ):
        self.app = app or OmniVoiceApp(
            target_os=target_os, area_name=area_name, remote=remote, speaker=speaker
        )
        self.transcript: list[dict[str, str]] = []
        self.vault_tags: list[str] = []
        self.last_intent: Optional[dict[str, Any]] = None
        self.last_result: dict[str, Any] = {}
        self.listener = listener if listener is not None else OfflineListener(use_mic=True)
        self.mic_on = bool(mic_on)
        self.continuous = bool(continuous)
        # Shared view queue: background threads (voice loop / action workers)
        # put controller views here; the Qt HUD drains it on the GUI thread.
        # Inert to the controller's own logic (the tkinter HUD keeps its own
        # queue); no method's behavior or return value changes.
        self._queue = queue.Queue()

    # ------------------------------------------------------------------ turns

    def submit(self, text: str) -> dict[str, Any]:
        """Send one utterance (typed or spoken) through the app."""
        text = (text or "").strip()
        if not text:
            return self._view("Kuch nahi suna. Dobolina.", {}, pending=False)
        result = self.app.handle_turn(text)
        self._record(text, result)
        self.last_result = result
        self.last_intent = result.get("intent")
        self.vault_tags = self._vault_tags(text)
        return self._view(
            result.get("message") or result.get("summary") or "",
            result,
            pending=bool(result.get("pending")),
        )

    def confirm(self) -> dict[str, Any]:
        """Confirm the pending action (the HUD's 'Confirm (Haan)' button)."""
        return self._resolve("haan")

    def cancel(self) -> dict[str, Any]:
        """Cancel the pending action (the HUD's 'Cancel' button)."""
        return self._resolve("no")

    def edit(self, correction: str) -> dict[str, Any]:
        """Submit a correction for the pending action (the HUD's 'Edit')."""
        return self.submit(correction)

    def quick_action(self, name: str) -> dict[str, Any]:
        prompts = {
            "explain": "Yeh kya likha hai, samjhao",
            "news": "Aaj ki news sunao",
            "undo": "undo",
        }
        return self.submit(prompts.get(name, ""))

    # ------------------------------------------------------------------ internals

    def _resolve(self, phrase: str) -> dict[str, Any]:
        result = self.app.handle_turn(phrase)
        self._record(phrase, result)
        self.last_result = result
        self.last_intent = result.get("intent")
        self.vault_tags = self._vault_tags(phrase)
        return self._view(
            result.get("message") or result.get("summary") or "",
            result,
            pending=bool(result.get("pending")),
        )

    def _record(self, text: str, result: dict[str, Any]) -> None:
        self.transcript.append({"speaker": "user", "text": text})
        reply = result.get("message") or result.get("summary") or ""
        if reply:
            self.transcript.append({"speaker": "agent", "text": reply})
        if len(self.transcript) > TRANSCRIPT_MAX_ENTRIES:  # keep the box bounded
            del self.transcript[: len(self.transcript) - TRANSCRIPT_MAX_ENTRIES]

    def _vault_tags(self, text: str) -> list[str]:
        try:
            _resolved, matched = self.app.brain.resolve_aliases(text or "")
        except Exception:
            return []
        if not matched:
            return []
        try:
            with sqlite3.connect(self.app.brain.db_path) as conn:
                values = dict(conn.execute("SELECT alias, real_value FROM privacy_vault"))
        except sqlite3.Error:
            return []
        return [f"{alias} -> {values.get(alias, '')}" for alias in matched if alias in values]

    def _view(
        self,
        message: str,
        result: dict[str, Any],
        pending: bool,
    ) -> dict[str, Any]:
        # The app flattens the intent into top-level fields; recover the full
        # dict so the JSON preview and the controller's last_intent stay whole.
        intent = result.get("intent") or self._intent_from_result(result)
        self.last_intent = intent or self.last_intent
        return {
            "message": message,
            "pending": pending,
            "blocked": bool(result.get("blocked")),
            "executed": bool(result.get("executed")),
            "intent": intent,
            "action_json": json.dumps(intent or {}, ensure_ascii=False, indent=2, default=str),
            "vault_tags": list(self.vault_tags),
            "transcript": [dict(entry) for entry in self.transcript],
        }

    @staticmethod
    def _intent_from_result(result: dict[str, Any]) -> Optional[dict[str, Any]]:
        if not result.get("action_domain"):
            return None
        return {
            "action_domain": result.get("action_domain"),
            "target": result.get("target"),
            "parameters": result.get("parameters") or {},
            "confidence": result.get("confidence", 0.0),
            "requires_confirmation": bool(result.get("requires_confirmation")),
            "summary": result.get("summary") or "",
        }

    # ------------------------------------------------------------------ voice mode

    def set_mic(self, enabled: bool) -> dict[str, Any]:
        # Turn the microphone input on/off (the HUD Mic toggle).
        self.mic_on = bool(enabled)
        if self.mic_on:
            return self._status_view("Mic on - speak, or click the orb to start listening.")
        return self._status_view("Mic off. Click the orb to submit a typed command.")

    def set_continuous(self, enabled: bool) -> dict[str, Any]:
        # Auto-listen for the next command after each task (the HUD checkbox).
        self.continuous = bool(enabled)
        if self.continuous:
            return self._status_view("Continuous mode on - waits for the next voice command.")
        return self._status_view("Continuous mode off - one task per orb tap.")

    def _mic_available(self) -> bool:
        checker = getattr(self.listener, "_mic_available", None)
        if checker is None:
            return True  # a test/double listener can always capture
        try:
            return bool(checker())
        except Exception:
            return False

    def _speak(self, text: str) -> None:
        if text:
            self.app.speaker.speak(text, block=True)

    @contextlib.contextmanager
    def _silent_speaker(self):
        # Mute the app auto-speak so the voice flow controls timing.
        original = self.app.speaker

        class _Silent:
            def speak(self, text="", block=False, **kwargs):
                return True

        self.app.speaker = _Silent()
        try:
            yield
        finally:
            self.app.speaker = original

    def _capture(self) -> str:
        if not self.mic_on:
            return ""
        try:
            return self.listener.listen_mic_once() or ""
        except Exception:
            return ""

    def _status_view(self, message: str) -> dict[str, Any]:
        return {
            "message": message,
            "pending": False,
            "blocked": False,
            "executed": False,
            "intent": None,
            "action_json": "{}",
            "vault_tags": [],
            "transcript": [dict(entry) for entry in self.transcript],
        }

    def _empty_capture_view(self) -> dict[str, Any]:
        if self._mic_available():
            message = "Kuch nahi suna. Dobolina."
        else:
            message = "Mic/speech model available nahi - command type karke bhejein."
        view = self._status_view(message)
        view["_no_speech"] = True
        return view

    def _is_stop(self, text: str) -> bool:
        return (text or "").strip().lower() in {
            "stop",
            "band",
            "band karo",
            "band kardo",
            "exit",
            "quit",
            "theek hai band",
        }

    def _pending_prompt_text(self) -> str:
        intent = (self.app._pending or {}).get("intent") or {}
        summary = intent.get("summary") or ""
        if summary:
            return f"{summary}. Confirm ke liye haan, cancel ke liye no, ya correction boliye."
        return "Confirm ke liye haan, cancel ke liye no, ya correction boliye."

    def _record_turn(self, text: str, result: dict[str, Any]) -> dict[str, Any]:
        self._record(text, result)
        self.last_result = result
        self.last_intent = result.get("intent")
        self.vault_tags = self._vault_tags(text)
        return self._view(
            result.get("message") or result.get("summary") or "",
            result,
            pending=bool(result.get("pending")),
        )

    def _voice_iteration(self) -> dict[str, Any]:
        # One listen -> act -> speak cycle (used by the voice loop).
        if not self.mic_on:
            return self._status_view("Mic is off - turn Mic on to use voice.")
        if self.app._pending is not None:
            # A confirmation is already owed (e.g. from a typed command).
            self._speak(self._pending_prompt_text())
            answer = self._capture()
            if not answer or not answer.strip():
                return self._empty_capture_view()
            return self._voice_confirm_answer(answer)
        text = self._capture()
        if not text or not text.strip():
            return self._empty_capture_view()
        if self._is_stop(text):
            view = self._status_view("Band. Orb dabayein to agla command.")
            view["_stop_session"] = True
            return view
        # Mute the app while parsing/executing so the controller can speak the
        # result with block=True - never let the next capture clip the prompt.
        with self._silent_speaker():
            result = self.app.handle_turn(text)
        view = self._record_turn(text, result)
        if not view["pending"]:
            self._speak(view["message"])
            return view
        # Needs confirmation: speak the prompt, then listen for the answer.
        self._speak(view["message"])
        answer = self._capture()
        if not answer or not answer.strip():
            # Empty answer = empty capture: count it so the loop auto-stops
            # instead of re-prompting forever when the mic/ASR is idle.
            return self._empty_capture_view()
        return self._voice_confirm_answer(answer)

    def _voice_confirm_answer(self, answer: str) -> dict[str, Any]:
        with self._silent_speaker():
            result = self.app.handle_turn(answer)
        view = self._record_turn(answer, result)
        self._speak(view["message"])
        return view

    def run_voice_loop(
        self,
        on_view: Callable[[dict[str, Any]], None],
        stop_event: Optional[threading.Event] = None,
        max_empty_captures: int = 2,
    ) -> None:
        """Capture -> act -> speak until stopped, once, or after consecutive
        empty/error captures.

        Every turn sleeps >= 250ms so the loop never busy-spins, and a run of
        consecutive empty/None/error captures (mic idle or ASR missing) ends the
        loop instead of looping forever in continuous mode.
        """
        stop = stop_event or threading.Event()
        empty_streak = 0
        while not stop.is_set() and self.mic_on:
            if self.continuous and not self._mic_available():
                on_view(self._status_view("Mic available nahi - continuous mode band."))
                break
            try:
                view = self._voice_iteration()
            except Exception as exc:  # an error capture counts toward the streak
                empty_streak += 1
                if not stop.is_set():
                    on_view(self._status_view(f"Capture galti: {exc}"))
                if empty_streak >= max_empty_captures:
                    if not stop.is_set():
                        on_view(
                            self._status_view(
                                "Mic/ASR capture fail ho raha hai - voice loop band."
                            )
                        )
                    break
                time.sleep(0.25)
                continue
            if stop.is_set():
                break
            if view.get("_no_speech"):
                empty_streak += 1
                if empty_streak >= max_empty_captures:
                    on_view(view)
                    if not stop.is_set():
                        on_view(
                            self._status_view("Koi aawaz nahi aayi - voice loop band.")
                        )
                    break
                if self.continuous:
                    time.sleep(0.25)
                    continue
                # One-shot (non-continuous): surface the empty capture and stop.
                on_view(view)
                break
            # A usable turn: reset the streak, then hand off to the UI thread.
            empty_streak = 0
            on_view(view)
            if view.get("_stop_session") or not self.continuous:
                break
            time.sleep(0.25)


class OmniVoiceHud:
    """Dark-slate Voice Orb window.

    Args:
        app: Optional pre-built :class:`OmniVoiceApp` (e.g. with a fake remote
            for demos). When omitted, one is built from ``target_os``/``area``.
        controller: Optional pre-built controller; wins over ``app``.
    """

    def __init__(
        self,
        app: Optional[OmniVoiceApp] = None,
        controller: Optional[OmniVoiceHudController] = None,
        area_name: str = "Jammu",
        target_os: str = "auto",
        remote: Any = None,
        speaker: Any = None,
    ):
        self.controller = controller or OmniVoiceHudController(
            app=app, area_name=area_name, target_os=target_os, remote=remote, speaker=speaker
        )
        self._initial_target = getattr(getattr(self.controller, "app", None), "target_os", None) or target_os
        self._initial_area = getattr(getattr(self.controller, "app", None), "area_name", None) or area_name
        if not TK_AVAILABLE:
            raise RuntimeError("tkinter is required for the HUD (it is not installed)")

        self._events: queue.Queue[dict[str, Any]] = queue.Queue()

        self.root = tk.Tk()
        self.root.title("OmniVoice Agent")
        self.root.geometry("1040x720")
        self.root.minsize(880, 620)
        self.root.configure(bg=BG)

        self._continuous_var = tk.BooleanVar(value=False)
        self._voice_stop = threading.Event()
        self._voice_thread: Optional[threading.Thread] = None

        self._build_styles()
        self._build_ui()
        self.root.after(DRAIN_INTERVAL_MS, self._drain)

    # ----------------------------------------------------------------- styling

    def _build_styles(self) -> None:
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("TFrame", background=BG)
        style.configure("Panel.TFrame", background=PANEL)
        style.configure("TLabel", background=PANEL, foreground=TEXT, font=("Helvetica", 11))
        style.configure("Muted.TLabel", background=PANEL, foreground=MUTED, font=("Helvetica", 10))
        style.configure("Badge.TLabel", background=PANEL_ALT, foreground=ACCENT, font=("Helvetica", 10, "bold"))
        style.configure("TButton", background=PANEL_ALT, foreground=TEXT, font=("Helvetica", 11))
        style.map("TButton", background=[("active", PANEL_ALT), ("pressed", ACCENT)], foreground=[("active", BG)])
        style.configure("Quick.TButton", background=PANEL, foreground=TEXT, font=("Helvetica", 10))
        style.map("Quick.TButton", background=[("active", PANEL_ALT)])
        style.configure("TEntry", fieldbackground=PANEL_ALT, foreground=TEXT, insertcolor=TEXT)
        style.configure("TNotebook", background=BG, borderwidth=0)
        style.configure("TNotebook.Tab", background=PANEL, foreground=MUTED, padding=(12, 6))
        style.map("TNotebook.Tab", background=[("selected", PANEL_ALT)], foreground=[("selected", TEXT)])

    def _font(self, size: int = 12, bold: bool = False) -> tuple[str, int, str]:
        return ("Helvetica", size, "bold" if bold else "normal")

    # -------------------------------------------------------------------- layout

    def _build_ui(self) -> None:
        self._build_top_bar()
        body = ttk.Frame(self.root, padding=(14, 10, 14, 14))
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=0, minsize=330)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)

        self._build_orb_column(body)
        self._build_output_column(body)

    def _build_top_bar(self) -> None:
        bar = ttk.Frame(self.root, style="Panel.TFrame", padding=(14, 10))
        bar.pack(fill="x")
        bar.columnconfigure(4, weight=1)

        ttk.Label(bar, text="OmniVoice Agent — 100% Offline", style="Badge.TLabel").grid(
            row=0, column=0, padx=(0, 18), pady=2
        )

        ttk.Label(bar, text="Target OS").grid(row=0, column=1, padx=(0, 6))
        self.target_var = tk.StringVar(value=self._initial_target)
        self.target_menu = ttk.Combobox(
            bar,
            textvariable=self.target_var,
            values=list(TARGET_CHOICES),
            state="readonly",
            width=10,
        )
        self.target_menu.grid(row=0, column=2, padx=(0, 16))

        ttk.Label(bar, text="Area").grid(row=0, column=3, padx=(0, 6))
        self.area_var = tk.StringVar(value=self._initial_area)
        self.area_entry = ttk.Entry(bar, textvariable=self.area_var, width=16)
        self.area_entry.grid(row=0, column=4, sticky="w", padx=(0, 10))

        self.apply_button = ttk.Button(bar, text="Apply", command=self._apply_settings)
        self.apply_button.grid(row=0, column=5, padx=(0, 10))

        self.status = ttk.Label(bar, text="Ready", style="Muted.TLabel")
        self.status.grid(row=0, column=6, sticky="e")

    def _build_orb_column(self, parent: ttk.Frame) -> None:
        column = ttk.Frame(parent, style="Panel.TFrame", padding=(16, 16))
        column.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        column.columnconfigure(0, weight=1)

        ttk.Label(column, text="Voice Orb", style="Muted.TLabel").grid(
            row=0, column=0, sticky="w", pady=(0, 8)
        )

        self.orb = tk.Canvas(column, width=240, height=240, bg=PANEL, highlightthickness=0)
        self.orb.grid(row=1, column=0, pady=(0, 14))
        self._draw_orb(ORB_IDLE, "Speak / Run")

        self.command = ttk.Entry(column, font=("Helvetica", 13))
        self.command.grid(row=2, column=0, sticky="ew", pady=(0, 8))
        self.command.bind("<Return>", lambda _event: self.on_submit())

        self.run_button = ttk.Button(column, text="Run", command=self.on_submit)
        self.run_button.grid(row=3, column=0, sticky="ew", pady=(0, 12))

        quick = ttk.Frame(column, style="Panel.TFrame")
        quick.grid(row=4, column=0, sticky="ew")
        for idx in (0, 1, 2):
            quick.columnconfigure(idx, weight=1, uniform="quick")
        ttk.Button(quick, text="Explain Screen", style="Quick.TButton", command=lambda: self.quick("explain")).grid(
            row=0, column=0, sticky="ew", padx=(0, 4)
        )
        ttk.Button(quick, text="Daily News Brief", style="Quick.TButton", command=lambda: self.quick("news")).grid(
            row=0, column=1, padx=4
        )
        ttk.Button(quick, text="10s Undo", style="Quick.TButton", command=lambda: self.quick("undo")).grid(
            row=0, column=2, padx=(4, 0)
        )

        self.confirm_bar = ttk.Frame(column, style="Panel.TFrame")
        self.confirm_bar.grid(row=5, column=0, sticky="ew", pady=(16, 0))
        for idx in (0, 1, 2):
            self.confirm_bar.columnconfigure(idx, weight=1)
        self.confirm_button = ttk.Button(
            self.confirm_bar, text="Confirm (Haan)", command=self.on_confirm
        )
        self.confirm_button.grid(row=0, column=0, sticky="ew", padx=(0, 4))
        self.edit_button = ttk.Button(self.confirm_bar, text="Edit", command=self.on_edit)
        self.edit_button.grid(row=0, column=1, padx=4)
        self.cancel_button = ttk.Button(self.confirm_bar, text="Cancel", command=self.on_cancel)
        self.cancel_button.grid(row=0, column=2, padx=(4, 0))
        self.confirm_bar.grid_remove()

        controls = ttk.Frame(column, style="Panel.TFrame")
        controls.grid(row=6, column=0, sticky="ew", pady=(12, 0))
        controls.columnconfigure(0, weight=1)
        self.mic_button = ttk.Button(controls, text="Mic: OFF", command=self.on_toggle_mic)
        self.mic_button.grid(row=0, column=0, sticky="ew", padx=(0, 6))
        self.continuous_check = ttk.Checkbutton(
            controls,
            text="Continuous Mode",
            variable=self._continuous_var,
            command=self.on_toggle_continuous,
        )
        self.continuous_check.grid(row=0, column=1, sticky="w")

    def _draw_orb(self, fill: str, label: str) -> None:
        self.orb.delete("all")
        self.orb.create_oval(10, 10, 230, 230, fill=fill, outline=PANEL_ALT, width=3)
        self.orb.create_oval(34, 34, 206, 206, fill="", outline=MUTED, dash=(4, 4))
        self.orb.create_text(
            120,
            112,
            text=label,
            fill=BG if fill in (ORB_BUSY, ORB_PENDING, ORB_DONE) else TEXT,
            font=self._font(15, bold=True),
            width=180,
            justify="center",
        )
        self.orb.bind("<Button-1>", lambda _event: self.on_orb_click())

    def _build_output_column(self, parent: ttk.Frame) -> None:
        output = ttk.Frame(parent, style="Panel.TFrame", padding=(12, 12))
        output.grid(row=0, column=1, sticky="nsew")
        output.columnconfigure(0, weight=1)
        output.rowconfigure(1, weight=1)

        ttk.Label(output, text="Live", style="Muted.TLabel").grid(row=0, column=0, sticky="w", pady=(0, 8))

        self.notebook = ttk.Notebook(output)
        self.notebook.grid(row=1, column=0, sticky="nsew")

        self.transcript_frame, self.transcript_box = self._make_text_tab()
        self.vault_frame, self.vault_box = self._make_text_tab()
        self.json_frame, self.json_box = self._make_text_tab()

        self.notebook.add(self.transcript_frame, text="Live Transcript")
        self.notebook.add(self.vault_frame, text="Resolved Privacy Vault")
        self.notebook.add(self.json_frame, text="Parsed Action JSON")

    def _make_text_tab(self) -> tuple[ttk.Frame, tk.Text]:
        frame = ttk.Frame(self.notebook, style="Panel.TFrame")
        box = tk.Text(
            frame,
            bg=PANEL,
            fg=TEXT,
            insertbackground=TEXT,
            relief="flat",
            wrap="word",
            font=("Helvetica", 11),
            padx=10,
            pady=10,
            height=14,
        )
        scrollbar = ttk.Scrollbar(frame, orient="vertical", command=box.yview)
        box.configure(yscrollcommand=scrollbar.set)
        box.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        box.tag_configure("user", foreground=ACCENT)
        box.tag_configure("agent", foreground=TEXT)
        box.tag_configure("muted", foreground=MUTED)
        box.tag_configure("vault", foreground="#a7f3d0")
        box.configure(state="disabled")
        return frame, box

    # -------------------------------------------------------------------- actions

    def on_submit(self) -> None:
        self._run_async(self.controller.submit, self.command.get().strip())

    def on_confirm(self) -> None:
        self._run_async(self.controller.confirm)

    def on_cancel(self) -> None:
        self._run_async(self.controller.cancel)

    def on_edit(self) -> None:
        self._edit_dialog()

    def quick(self, name: str) -> None:
        self._run_async(self.controller.quick_action, name)

    # -------------------------------------------------------------- voice controls

    def on_toggle_mic(self) -> None:
        view = self.controller.set_mic(not self.controller.mic_on)
        self.mic_button.configure(text="Mic: ON" if self.controller.mic_on else "Mic: OFF")
        if not self.controller.mic_on:
            self._stop_voice_session()
        self._enqueue_view(view)

    def on_toggle_continuous(self) -> None:
        enabled = bool(self._continuous_var.get())
        view = self.controller.set_continuous(enabled)
        self._enqueue_view(view)

    def on_orb_click(self) -> None:
        if self.controller.mic_on:
            self._toggle_voice_session()
        else:
            self.on_submit()

    def _toggle_voice_session(self) -> None:
        if self._voice_thread and self._voice_thread.is_alive():
            self._stop_voice_session()
        else:
            self._start_voice_session()

    def _start_voice_session(self) -> None:
        if self._voice_thread and self._voice_thread.is_alive():
            return
        self._voice_stop = threading.Event()
        self._set_orb(ORB_BUSY, "Listening...")
        self.status.configure(text="Listening... bolne dein")

        def worker() -> None:
            try:
                self.controller.run_voice_loop(
                    on_view=self._enqueue_view, stop_event=self._voice_stop
                )
            finally:
                self._enqueue_view(
                    {
                        "session_over": True,
                        "message": "Ready",
                        "pending": False,
                        "executed": False,
                        "blocked": False,
                        "intent": None,
                        "action_json": "{}",
                        "vault_tags": [],
                        "transcript": [dict(e) for e in self.controller.transcript],
                    }
                )

        self._voice_thread = threading.Thread(target=worker, daemon=True)
        self._voice_thread.start()

    def _stop_voice_session(self) -> None:
        self._voice_stop.set()
        self._set_orb(ORB_IDLE, "Speak / Run")
        self.status.configure(text="Ready")

    def _enqueue_view(self, view: dict[str, Any]) -> None:
        self._events.put(view)

    def _run_async(self, fn: Callable[..., dict[str, Any]], *args: Any) -> None:
        self._set_orb(ORB_BUSY, "Working…")
        self.status.configure(text="Working…")

        def worker() -> None:
            try:
                view = fn(*args)
            except Exception as exc:
                view = {
                    "message": f"Ghalat hui: {exc}",
                    "pending": False,
                    "blocked": True,
                    "executed": False,
                    "intent": None,
                    "action_json": "{}",
                    "vault_tags": [],
                    "transcript": [],
                }
            self._events.put(view)

        threading.Thread(target=worker, daemon=True).start()

    def _drain(self) -> None:
        # Tk is not thread-safe: workers only enqueue; the Tk thread drains on
        # this >= 50ms timer. Cap the work per tick so a backlog can never
        # freeze the event loop (the rest drains next tick).
        drained = 0
        while drained < MAX_VIEWS_PER_TICK:
            try:
                view = self._events.get_nowait()
            except queue.Empty:
                break
            self._apply_view(view)
            drained += 1
        self.root.after(DRAIN_INTERVAL_MS, self._drain)

    def _apply_view(self, view: dict[str, Any]) -> None:
        self._render_transcript()

        if view.get("session_over"):
            self._set_orb(ORB_IDLE, "Speak / Run")
            self.status.configure(text="Ready")
            return

        self._set_text(self.vault_box, self._format_vault(view.get("vault_tags") or []))
        self._set_text(self.json_box, str(view.get("action_json") or "{}"))

        if view.get("pending"):
            self.confirm_bar.grid()
            self._set_orb(ORB_PENDING, "Confirm?")
            self.status.configure(text=str(view.get("message") or "Awaiting confirmation"))
            return

        self.confirm_bar.grid_remove()
        session_active = self._voice_thread is not None and self._voice_thread.is_alive()
        if session_active and self.controller.continuous:
            # Hands-free: keep the orb in the listening state between commands.
            self._set_orb(ORB_BUSY, "Listening...")
            self.status.configure(text=str(view.get("message") or "Listening..."))
        else:
            self._set_orb(ORB_DONE if view.get("executed") else ORB_IDLE, "Speak / Run")
            self.status.configure(text=str(view.get("message") or "Ready"))

    def _format_vault(self, tags: list[str]) -> str:
        if not tags:
            return "No privacy-vault aliases resolved in the last turn."
        return "\n".join(f"• {tag}" for tag in tags)

    def _render_transcript(self) -> None:
        self.transcript_box.configure(state="normal")
        self.transcript_box.delete("1.0", "end")
        for entry in self.controller.transcript:
            tag = "user" if entry.get("speaker") == "user" else "agent"
            self.transcript_box.insert(
                "end",
                f"{'You' if tag == 'user' else 'OmniVoice'}: {entry.get('text', '')}\n\n",
                tag,
            )
        self.transcript_box.see("end")
        self.transcript_box.configure(state="disabled")

    def _set_text(self, box: tk.Text, text: str) -> None:
        box.configure(state="normal")
        box.delete("1.0", "end")
        box.insert("end", text)
        box.configure(state="disabled")

    def _set_orb(self, fill: str, label: str) -> None:
        self._draw_orb(fill, label)

    def _edit_dialog(self) -> None:
        dialog = tk.Toplevel(self.root)
        dialog.title("Correct the pending action")
        dialog.configure(bg=BG)
        dialog.geometry("460x170")
        dialog.transient(self.root)

        ttk.Label(dialog, text="Correction (e.g. 420 nahi, 450 likho)", style="Muted.TLabel").pack(
            padx=14, pady=(14, 8), anchor="w"
        )
        entry = ttk.Entry(dialog, font=("Helvetica", 13))
        entry.pack(padx=14, fill="x", pady=(0, 12))
        entry.focus_set()

        def apply_correction() -> None:
            value = entry.get().strip()
            dialog.destroy()
            if value:
                self._run_async(self.controller.edit, value)

        buttons = ttk.Frame(dialog)
        buttons.pack(padx=14, pady=(0, 14), fill="x")
        ttk.Button(buttons, text="Apply correction", command=apply_correction).pack(side="right")
        ttk.Button(buttons, text="Cancel", command=dialog.destroy).pack(side="right", padx=(0, 8))
        entry.bind("<Return>", lambda _event: apply_correction())

    def _apply_settings(self) -> None:
        """Rebuild the agent with the selected OS/area (keeps the vault on disk)."""
        try:
            app = OmniVoiceApp(
                target_os=self.target_var.get(),
                area_name=self.area_var.get().strip() or "Jammu",
            )
            self.controller = OmniVoiceHudController(app=app)
            self.transcript_box.configure(state="normal")
            self.transcript_box.delete("1.0", "end")
            self.transcript_box.configure(state="disabled")
            self.confirm_bar.grid_remove()
            self._set_orb(ORB_IDLE, "Speak / Run")
            self.status.configure(text=f"Ready — {self.target_var.get()} / {self.area_var.get()}")
        except Exception as exc:
            self.status.configure(text=f"Could not apply: {exc}")

    # ----------------------------------------------------------------------- run

    def run(self) -> None:
        try:
            self.root.mainloop()
        except tk.TclError:
            print("No display available; the HUD needs a graphical session.")


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="omnivoice-hud",
        description="OmniVoice Voice Orb HUD (desktop demo; drives the Rust core via the bridge).",
    )
    parser.add_argument(
        "--target",
        default="auto",
        choices=TARGET_CHOICES,
        help="Target OS for the agent (android_local = on-device bridge; default: auto).",
    )
    parser.add_argument(
        "--area",
        default="Jammu",
        help="Area name used by the privacy vault (default: Jammu).",
    )
    args = parser.parse_args(argv)

    try:
        OmniVoiceHud(target_os=args.target, area_name=args.area).run()
        return 0
    except Exception as exc:
        print(f"Could not start the HUD: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())