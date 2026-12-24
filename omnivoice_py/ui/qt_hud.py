"""Native Qt6 (PySide6) desktop HUD for OmniVoice.

Wraps the existing :class:`omnivoice_py.ui.hud_app.OmniVoiceHudController`: the
controller is pure headless logic (returns plain dict views). This window runs
the controller on background threads and drains a bounded queue of views on the
GUI thread with a ``QTimer`` (100 ms, capped at ``MAX_VIEWS_PER_TICK`` per tick),
so no Qt widget is ever touched from a non-GUI thread.

Run from the project root::

    python3 -m omnivoice_py.ui.qt_hud --target macos --area Jammu --db-dir ./data

Requires PySide6 (``pip install PySide6``).
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import sys
import threading
from collections.abc import Callable
from typing import Any, Optional

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from omnivoice_py.app import OmniVoiceApp
from omnivoice_py.ui.hud_app import (
    MAX_VIEWS_PER_TICK,
    TARGET_CHOICES,
    HudView,
    OmniVoiceHudController,
)

# -- palette (mirrors the tkinter HUD) ---------------------------------------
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

#: Live-transcript widget cap in lines (the controller also caps its in-memory
#: transcript to the same number of entries).
MAX_TRANSCRIPT_LINES = 200

QUICK_ACTIONS: tuple[tuple[str, str], ...] = (
    ("explain", "Explain Screen"),
    ("news", "Daily News Brief"),
    ("undo", "10s Undo"),
)


class OrbButton(QWidget):
    """A circular, clickable voice orb that paints itself (no image assets)."""

    clicked = Signal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setFixedSize(240, 240)
        self.setCursor(Qt.PointingHandCursor)
        self._fill = ORB_IDLE
        self._label = "Speak / Run"
        self._pressed = False

    def set_state(self, fill: str, label: str) -> None:
        self._fill = fill
        self._label = label
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        rect = self.rect().adjusted(3, 3, -3, -3)
        painter.setBrush(QColor(self._fill))
        painter.setPen(QPen(QColor(PANEL_ALT), 3))
        painter.drawEllipse(rect)
        # inner dashed ring
        painter.setBrush(Qt.NoBrush)
        painter.setPen(QPen(QColor(MUTED), 1, Qt.DashLine))
        painter.drawEllipse(rect.adjusted(30, 30, -30, -30))
        # label
        dark_text = self._fill in (ORB_BUSY, ORB_PENDING, ORB_DONE)
        painter.setPen(QColor(BG if dark_text else TEXT))
        painter.setFont(QFont("Helvetica", 15, QFont.Bold))
        painter.drawText(
            rect.adjusted(44, 44, -44, -44),
            int(Qt.AlignCenter | Qt.TextWordWrap),
            self._label,
        )

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            self._pressed = True
            self.update()
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        was_pressed = self._pressed
        self._pressed = False
        self.update()
        if (
            was_pressed
            and event.button() == Qt.LeftButton
            and self.rect().contains(event.pos())
        ):
            self.clicked.emit()
        super().mouseReleaseEvent(event)


class QtHud(QMainWindow):
    """Native Qt6 window wrapping :class:`OmniVoiceHudController`.

    A 100 ms :class:`~PySide6.QtCore.QTimer` drains ``controller._queue`` on the
    GUI thread (bounded to ``MAX_VIEWS_PER_TICK`` views per tick). Blocking
    controller work (voice loop, action turns) runs on daemon threads that only
    *enqueue* views; widgets are updated solely in ``_apply_view``/``_drain`` on
    the GUI thread.
    """

    def __init__(
        self,
        controller: Optional[OmniVoiceHudController] = None,
        app: Optional[OmniVoiceApp] = None,
        target_os: str = "auto",
        area_name: str = "Jammu",
        data_dir: Optional[str] = None,
    ) -> None:
        super().__init__()
        if controller is None:
            if app is None:
                app = OmniVoiceApp(
                    target_os=target_os, area_name=area_name, data_dir=data_dir
                )
            controller = OmniVoiceHudController(
                app=app,
                target_os=getattr(app, "target_os", target_os),
                area_name=getattr(app, "area_name", area_name),
            )
        self.controller = controller
        # The controller's view queue: background threads put views here and the
        # QTimer below drains it on the GUI thread (never the reverse).
        self._queue = controller._queue
        self._data_dir = data_dir or getattr(
            getattr(controller, "app", None), "data_dir", None
        )
        self._voice_stop = threading.Event()
        self._voice_thread: Optional[threading.Thread] = None
        self._pending = False

        self.setWindowTitle("OmniVoice Native App")
        self.resize(1040, 720)
        self._apply_stylesheet()
        self._build_ui(
            getattr(controller.app, "target_os", target_os),
            getattr(controller.app, "area_name", area_name),
        )

        self._timer = QTimer(self)
        self._timer.setInterval(100)
        self._timer.timeout.connect(self._drain)
        self._timer.start()

    # ------------------------------------------------------------------ styling
    def _apply_stylesheet(self) -> None:
        self.setStyleSheet(
            f"""
            QMainWindow, QWidget {{ background-color: {BG}; color: {TEXT}; }}
            QTextEdit, QLineEdit, QComboBox {{
                background-color: {PANEL}; border: 1px solid {PANEL_ALT};
                border-radius: 4px; padding: 4px;
            }}
            QPushButton {{
                background-color: {PANEL_ALT}; border-radius: 6px; padding: 6px 10px;
            }}
            QPushButton:hover {{ background-color: #3b4a63; }}
            QPushButton:pressed {{ background-color: {ACCENT}; }}
            QPushButton:disabled {{ color: {MUTED}; }}
            QCheckBox {{ color: {TEXT}; }}
            QLabel[muted="true"] {{ color: {MUTED}; }}
            """
        )

    # -------------------------------------------------------------------- layout
    def _build_ui(self, target_os: str, area_name: str) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(12, 12, 12, 12)
        outer.setSpacing(10)

        outer.addWidget(self._build_top_bar(target_os, area_name))
        body = QHBoxLayout()
        body.setSpacing(12)
        body.addWidget(self._build_orb_column(), 0)
        body.addWidget(self._build_output_column(), 1)
        outer.addLayout(body, 1)

    def _build_top_bar(self, target_os: str, area_name: str) -> QWidget:
        bar = QWidget()
        row = QHBoxLayout(bar)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)

        offline = QLabel("100% Offline")
        offline.setStyleSheet(
            f"background-color: {PANEL_ALT}; color: {ACCENT};"
            f" border-radius: 9px; padding: 3px 10px; font-weight: bold;"
        )
        row.addWidget(offline)
        row.addStretch(1)

        row.addWidget(QLabel("Target"))
        self.target_combo = QComboBox()
        self.target_combo.addItems(list(TARGET_CHOICES))
        if target_os in TARGET_CHOICES:
            self.target_combo.setCurrentText(target_os)
        row.addWidget(self.target_combo)

        row.addWidget(QLabel("Area"))
        self.area_edit = QLineEdit(area_name or "Jammu")
        self.area_edit.setFixedWidth(160)
        row.addWidget(self.area_edit)

        apply_btn = QPushButton("Apply")
        apply_btn.clicked.connect(self._on_apply)
        row.addWidget(apply_btn)
        row.addStretch(1)
        return bar

    def _build_orb_column(self) -> QWidget:
        col = QWidget()
        col.setFixedWidth(340)
        lay = QVBoxLayout(col)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)

        lay.addWidget(QLabel("Voice Orb"))
        self.orb = OrbButton()
        orb_row = QHBoxLayout()
        orb_row.addStretch(1)
        orb_row.addWidget(self.orb)
        orb_row.addStretch(1)
        lay.addLayout(orb_row)
        self.orb.clicked.connect(self._on_orb)

        self.command_input = QLineEdit()
        self.command_input.setPlaceholderText("Type a command\u2026  (Return submits)")
        self.command_input.returnPressed.connect(self._on_submit)
        lay.addWidget(self.command_input)

        controls = QHBoxLayout()
        controls.setSpacing(8)
        self.mic_button = QPushButton("Mic: OFF")
        self.mic_button.clicked.connect(self._on_toggle_mic)
        controls.addWidget(self.mic_button)
        self.continuous_check = QCheckBox("Continuous Mode")
        self.continuous_check.toggled.connect(self._on_toggle_continuous)
        controls.addWidget(self.continuous_check)
        lay.addLayout(controls)

        lay.addWidget(QLabel("Quick actions"))
        quick = QHBoxLayout()
        quick.setSpacing(6)
        for name, text in QUICK_ACTIONS:
            btn = QPushButton(text)
            btn.clicked.connect(
                lambda _checked=False, _name=name: self._on_quick(_name)
            )
            quick.addWidget(btn)
        lay.addLayout(quick)
        return col

    def _build_output_column(self) -> QWidget:
        col = QWidget()
        lay = QVBoxLayout(col)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)

        lay.addWidget(QLabel("Live"))
        self.transcript_box = QTextEdit()
        self.transcript_box.setReadOnly(True)
        self.transcript_box.setPlaceholderText("Live transcript appears here\u2026")
        lay.addWidget(self.transcript_box, 1)

        self.status_label = QLabel("Ready")
        self.status_label.setWordWrap(True)
        lay.addWidget(self.status_label)

        self.confirm_bar = QWidget()
        bar = QHBoxLayout(self.confirm_bar)
        bar.setContentsMargins(0, 0, 0, 0)
        bar.setSpacing(6)
        self.confirm_button = QPushButton("Confirm (Haan)")
        self.confirm_button.clicked.connect(self._on_confirm)
        self.edit_button = QPushButton("Edit")
        self.edit_button.clicked.connect(self._on_edit)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.clicked.connect(self._on_cancel)
        for btn in (self.confirm_button, self.edit_button, self.cancel_button):
            btn.setEnabled(False)
            bar.addWidget(btn)
        bar.addStretch(1)
        self.confirm_bar.setVisible(False)
        lay.addWidget(self.confirm_bar)
        return col

    # ----------------------------------------------------------------- queue/drain
    def _enqueue(self, view: HudView) -> None:
        """Thread-safe: background threads only ever put views into the queue."""
        self._queue.put(view)

    def _drain(self) -> None:
        """GUI thread: pop up to MAX_VIEWS_PER_TICK views and apply them."""
        for _ in range(MAX_VIEWS_PER_TICK):
            try:
                view = self._queue.get_nowait()
            except queue.Empty:
                break
            self._apply_view(view)

    def _apply_view(self, view: HudView) -> None:
        self._render_transcript(view.get("transcript") or [])
        self._update_status(view)

        pending = bool(view.get("pending"))
        self._pending = pending
        self.confirm_bar.setVisible(pending)
        for btn in (self.confirm_button, self.edit_button, self.cancel_button):
            btn.setEnabled(pending)

        if view.get("session_over"):
            self.orb.set_state(ORB_IDLE, "Speak / Run")
            self.status_label.setText("Ready")
        elif pending:
            self.orb.set_state(ORB_PENDING, "Confirm?")
        elif self._is_voice_active() and self.controller.continuous:
            self.orb.set_state(ORB_BUSY, "Listening...")
        elif view.get("executed"):
            self.orb.set_state(ORB_DONE, "Done")
        else:
            self.orb.set_state(ORB_IDLE, "Speak / Run")
        self.mic_button.setText("Mic: ON" if self.controller.mic_on else "Mic: OFF")

    def _render_transcript(self, entries: list[dict[str, str]]) -> None:
        lines: list[str] = []
        for entry in entries:
            speaker = "You" if entry.get("speaker") == "user" else "OmniVoice"
            lines.append(f"{speaker}: {entry.get('text', '')}")
            lines.append("")
        if len(lines) > MAX_TRANSCRIPT_LINES:
            lines = lines[-MAX_TRANSCRIPT_LINES:]
        self.transcript_box.setPlainText("\n".join(lines))

    def _update_status(self, view: HudView) -> None:
        parts: list[str] = []
        message = view.get("message") or ""
        if message:
            parts.append(message)
        intent = view.get("intent")
        action_json = view.get("action_json") or "{}"
        if intent:
            parts.append("Intent: " + json.dumps(intent, ensure_ascii=False, default=str))
        elif action_json and action_json != "{}":
            parts.append("Intent: " + str(action_json))
        tags = view.get("vault_tags") or []
        if tags:
            parts.append("Vault: " + ", ".join(str(tag) for tag in tags))
        self.status_label.setText("\n".join(parts) if parts else "Ready")

    def _is_voice_active(self) -> bool:
        return self._voice_thread is not None and self._voice_thread.is_alive()

    # ------------------------------------------------------------------- actions
    def _run_action(self, fn: Callable[..., HudView], *args: Any) -> None:
        """Run a blocking controller call off the GUI thread; enqueue the result."""
        self.orb.set_state(ORB_BUSY, "Working...")

        def worker() -> None:
            try:
                view = fn(*args)
            except Exception as exc:  # UI-safe: report, never kill the thread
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
            self._enqueue(view)

        threading.Thread(target=worker, daemon=True).start()

    def _on_submit(self) -> None:
        text = self.command_input.text().strip()
        if not text:
            return
        self.command_input.clear()
        self._run_action(self.controller.submit, text)

    def _on_orb(self) -> None:
        if self.controller.mic_on:
            self._toggle_voice_session()
        else:
            self._on_submit()

    def _on_quick(self, name: str) -> None:
        self._run_action(self.controller.quick_action, name)

    def _on_confirm(self) -> None:
        self._run_action(self.controller.confirm)

    def _on_cancel(self) -> None:
        self._run_action(self.controller.cancel)

    def _on_edit(self) -> None:
        text, ok = QInputDialog.getText(
            self, "Edit", "Correction (e.g. 420 nahi, 450 likho):"
        )
        if ok and text.strip():
            self._run_action(self.controller.edit, text.strip())

    def _on_toggle_mic(self) -> None:
        new = not self.controller.mic_on
        view = self.controller.set_mic(new)  # fast flag setter, safe on GUI thread
        if not new:
            self._stop_voice_session()
        self._enqueue(view)

    def _on_toggle_continuous(self, checked: bool = False) -> None:
        self._enqueue(self.controller.set_continuous(checked))

    def _on_apply(self) -> None:
        """Rebuild the agent with the selected OS/area (keeps the vault on disk)."""
        try:
            new_app = OmniVoiceApp(
                target_os=self.target_combo.currentText(),
                area_name=self.area_edit.text().strip() or "Jammu",
                data_dir=str(self._data_dir) if self._data_dir else None,
            )
        except Exception as exc:
            self.status_label.setText(f"Could not apply: {exc}")
            return
        self._stop_voice_session()
        self.controller = OmniVoiceHudController(
            app=new_app, target_os=new_app.target_os, area_name=new_app.area_name
        )
        self._queue = self.controller._queue
        self.target_combo.setCurrentText(new_app.target_os)
        self.area_edit.setText(new_app.area_name)
        self.continuous_check.setChecked(False)
        self.transcript_box.clear()
        self.status_label.setText(f"Ready \u2014 {new_app.target_os} / {new_app.area_name}")

    # ------------------------------------------------------------- voice session
    def _start_voice_session(self) -> None:
        if self._is_voice_active():
            return
        self._voice_stop = threading.Event()
        self.orb.set_state(ORB_BUSY, "Listening...")

        def worker() -> None:
            try:
                self.controller.run_voice_loop(
                    on_view=self._enqueue, stop_event=self._voice_stop
                )
            finally:
                self._enqueue(
                    {
                        "session_over": True,
                        "message": "Ready",
                        "pending": False,
                        "executed": False,
                        "blocked": False,
                        "intent": None,
                        "action_json": "{}",
                        "vault_tags": [],
                        "transcript": list(self.controller.transcript),
                    }
                )

        self._voice_thread = threading.Thread(target=worker, daemon=True)
        self._voice_thread.start()

    def _stop_voice_session(self) -> None:
        self._voice_stop.set()
        self.orb.set_state(ORB_IDLE, "Speak / Run")

    def _toggle_voice_session(self) -> None:
        if self._is_voice_active():
            self._stop_voice_session()
        else:
            self._start_voice_session()

    # --------------------------------------------------------------------- lifecycle
    def closeEvent(self, event) -> None:
        self._timer.stop()
        self._stop_voice_session()
        super().closeEvent(event)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="omnivoice-qt-hud",
        description="Native Qt6 Voice Orb HUD for OmniVoice.",
    )
    parser.add_argument("--target", default="auto", choices=list(TARGET_CHOICES))
    parser.add_argument("--area", default="Jammu")
    parser.add_argument("--db-dir", default=None, help="vault/khata/cache directory")
    parser.add_argument(
        "--llm-url", default=None, help="OpenAI-compatible LLM base URL"
    )
    args = parser.parse_args(argv)

    if args.llm_url:
        # BrainBridge reads OMNIVOICE_LLM_URL when no explicit llm_url is given.
        os.environ["OMNIVOICE_LLM_URL"] = args.llm_url

    app = OmniVoiceApp(
        target_os=args.target, area_name=args.area, data_dir=args.db_dir
    )
    controller = OmniVoiceHudController(
        app=app, target_os=args.target, area_name=args.area
    )
    qapp = QApplication(sys.argv)
    hud = QtHud(controller=controller)
    hud.show()
    return qapp.exec()


if __name__ == "__main__":
    raise SystemExit(main())