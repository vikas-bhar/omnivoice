"""Voice-note to khata ingestor.

A WhatsApp voice note lands in an inbox folder. The ingestor transcribes it
(``.txt`` sidecars keep the path deterministic for tests; audio goes through
faster_whisper or sherpa_onnx when one is installed), parses the Hinglish with
the BrainBridge, and hands back a pending confirmation payload. The note is
renamed to ``*.processed`` only after a successful parse.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

from ..brain_bridge import BrainBridge

AUDIO_SUFFIXES = {".wav", ".ogg", ".opus"}
NOTE_SUFFIXES = AUDIO_SUFFIXES | {".txt"}
PROCESSED_SUFFIX = ".processed"

# In a khata utterance the price is the number immediately before a currency
# word: "2 kilo cheeni 90 rupaye" -> 90, not the 2 kg quantity.
_AMOUNT_RE = re.compile(r"(\d+(?:[.,]\d+)?)\s*(?:rupaye|rupees|rs\.?|inr)\b", re.IGNORECASE)

# Hinglish names before a ledger marker: "Ramesh ke khate mein", "Ramesh ke liye",
# "Ramesh ko".
_CUSTOMER_RE = re.compile(
    r"(?:^|[\s,\.])([A-Z][A-Za-z]{2,}(?:\s+[A-Z][A-Za-z]{1,})?)\s+"
    r"(?:ke\s+khate(?:s)?|ke\s+liye|ko)\b"
)

# "2 kilo cheeni", "3 packet biscuits" — the commodity after the quantity.
_ITEM_RE = re.compile(
    r"\b\d+(?:[.,]\d+)?\s*(?:kilo|kg|liter|litre|packet|pack|bag|box|dozen)\s+([A-Za-z]+)\b",
    re.IGNORECASE,
)


class VoiceNoteIngestor:
    """Transcribe pending notes and turn them into a confirmation payload."""

    def __init__(self, inbox_dir: Path, area_name: str = "Jammu"):
        self.inbox_dir = Path(inbox_dir)
        self.area_name = area_name
        self._whisper_models: dict[str, object] = {}

    # ------------------------------------------------------------------ scan

    def scan_pending(self) -> list[Path]:
        """Notes that have not been processed yet, in a stable order."""
        if not self.inbox_dir.is_dir():
            return []
        pending: list[Path] = []
        for path in self.inbox_dir.iterdir():
            if not path.is_file():
                continue
            if path.name.endswith(PROCESSED_SUFFIX):
                continue
            if path.suffix.lower() in NOTE_SUFFIXES:
                pending.append(path)
        return sorted(pending)

    # -------------------------------------------------------------- transcribe

    def transcribe_note(self, note_path: Path) -> str:
        path = Path(note_path)
        suffix = path.suffix.lower()
        if suffix == ".txt":
            # Deterministic path for tests and for text notes dropped by hand.
            return path.read_text(encoding="utf-8", errors="replace").strip()
        if suffix not in AUDIO_SUFFIXES:
            return ""

        text = self._transcribe_with_faster_whisper(path)
        if text:
            return text
        return self._transcribe_with_sherpa(path)

    def _transcribe_with_faster_whisper(self, path: Path) -> str:
        try:
            from faster_whisper import WhisperModel  # type: ignore
        except Exception:
            return ""

        model_name = os.environ.get("OMNIVOICE_WHISPER_MODEL", "base")
        try:
            model = self._whisper_models.get(model_name)
            if model is None:
                model = WhisperModel(model_name, device="auto", compute_type="int8")
                self._whisper_models[model_name] = model
            segments, _info = model.transcribe(str(path))  # type: ignore[union-attr]
            return " ".join(segment.text.strip() for segment in segments if segment.text.strip()).strip()
        except Exception:
            return ""

    def _transcribe_with_sherpa(self, path: Path) -> str:
        try:
            import sherpa_onnx  # type: ignore
        except Exception:
            return ""

        model_dir = os.environ.get("OMNIVOICE_SHERPA_MODEL")
        if not model_dir:
            return ""

        try:
            dictionary = str(Path(model_dir) / "words.txt")
            config = sherpa_onnx.OfflineRecognizerConfig(  # type: ignore[attr-defined]
                model=str(Path(model_dir) / "model.onnx"),
                dictionary=dictionary if Path(dictionary).exists() else "",
                lang="en",
            )
            recognizer = sherpa_onnx.OfflineRecognizer(config)  # type: ignore[attr-defined]
            stream = recognizer.create_stream()
            stream.load_audio(str(path))
            recognizer.decode_stream(stream)
            return stream.result.text.strip()
        except Exception:
            return ""

    # ----------------------------------------------------------------- ingest

    def ingest_next(self, brain: BrainBridge) -> dict[str, Any] | None:
        """Transcribe and parse the oldest pending note.

        Returns a pending confirmation payload, or None when the inbox is
        empty. A note that cannot be transcribed or parsed is left pending so a
        retry (or a human) can deal with it; a successful parse is marked
        processed and the payload carries ``source`` and the raw ``text``.
        """
        pending = self.scan_pending()
        if not pending:
            return None

        note_path = pending[0]
        text = self.transcribe_note(note_path)
        if not text:
            return self._error(note_path, "no speech transcribed")

        try:
            intent = brain.parse_command(text, [], area_name=self.area_name)
        except Exception as exc:  # the bridge should not raise, but be safe
            return self._error(note_path, f"parse failed: {exc}", text=text)

        payload = self._payload(intent, text, note_path)
        self._mark_processed(note_path)
        return payload

    def _payload(self, intent: dict[str, Any], text: str, note_path: Path) -> dict[str, Any]:
        parameters = dict(intent.get("parameters") or {})
        summary = intent.get("summary") or text

        if intent.get("action_domain") == "document_excel":
            parameters = self._enrich_khata(text, parameters)
            if parameters.get("amount"):
                summary = (
                    f"Add {parameters['amount']} rupees for "
                    f"{parameters.get('customer') or 'a customer'}: "
                    f"{parameters.get('item') or 'khata entry'}."
                )

        return {
            "ok": True,
            "pending": True,
            "requires_confirmation": True,
            "action_domain": intent.get("action_domain"),
            "target": intent.get("target"),
            "parameters": parameters,
            "confidence": float(intent.get("confidence", 0.0)),
            "summary": summary,
            "source": str(note_path),
            "text": text,
            "intent": intent,
        }

    def _error(self, note_path: Path, message: str, text: str = "") -> dict[str, Any]:
        return {
            "ok": False,
            "pending": False,
            "requires_confirmation": False,
            "action_domain": None,
            "target": None,
            "parameters": {},
            "confidence": 0.0,
            "summary": message,
            "source": str(note_path),
            "text": text,
        }

    @staticmethod
    def _enrich_khata(text: str, parameters: dict[str, str]) -> dict[str, str]:
        """Add the khata fields the brain does not extract from prose.

        The brain returns the first number and the raw entry; for a note like
        "2 kilo cheeni 90 rupaye Ramesh ke khate mein likho" the amount is the
        price before "rupaye" and the customer is the name before "ke khate".
        """
        enriched = dict(parameters)

        amounts = _AMOUNT_RE.findall(text)
        if amounts:
            enriched["amount"] = amounts[-1].replace(",", "")

        match = _CUSTOMER_RE.search(text)
        if match:
            enriched["customer"] = match.group(1).strip()

        item = _ITEM_RE.search(text)
        if item:
            enriched["item"] = item.group(1).strip()

        return enriched

    def _mark_processed(self, note_path: Path) -> Path:
        destination = note_path.with_name(note_path.name + PROCESSED_SUFFIX)
        os.replace(note_path, destination)
        return destination