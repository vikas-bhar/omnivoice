"""Voice Orb HUD: a dark-slate desktop front end for the OmniVoice agent.

The widgets are imported on first access rather than at package import time,
so ``python -m omnivoice_py.ui.hud_app`` can run the HUD as a script without a
circular pre-import of the very module being executed.
"""

from __future__ import annotations

from typing import Any

__all__ = ["OmniVoiceHud", "OmniVoiceHudController"]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from omnivoice_py.ui import hud_app

        return getattr(hud_app, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))