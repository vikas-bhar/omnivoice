"""Voice I/O: optional microphone input and offline speech.

Everything here degrades to text. Without a microphone model the listener reads
stdin; without a TTS engine the speaker prints ``[TTS] ...``. Only stdlib is
required, so the agent runs headless.
"""

from .audio_loop import (
    CONFIDENCE_THRESHOLD,
    LOW_AUDIO_MESSAGE,
    OfflineListener,
    OfflineSpeaker,
    check_asr_confidence,
)
from .speech import prepare_for_speech

__all__ = [
    "CONFIDENCE_THRESHOLD",
    "LOW_AUDIO_MESSAGE",
    "OfflineListener",
    "OfflineSpeaker",
    "check_asr_confidence",
    "prepare_for_speech",
]