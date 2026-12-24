"""Serialise heavy OmniVoice model stages behind one small lock.

The app runs several "heavy" stages: ears (ASR), brain (LLM/CLI), eyes (WePM
vision) and hands (device/browser actions). Loading all of them at once wastes
RAM and can cause the model swaps to thrash. :class:`ModelGovernor` guarantees
that only one heavy stage owns the governor at a time.

In low-RAM mode (``OMNIVOICE_LOW_RAM=1`` or Android) acquiring a new stage
pre-empts the active one and reports the pre-empted stage through
``on_unload``. Normal mode waits for the active stage to finish instead of
killing work mid-flight.
"""

from __future__ import annotations

import os
import platform
import sys
import threading
from collections.abc import Callable
from functools import wraps
from typing import Optional

STAGES = ("ears", "brain", "eyes", "hands")


def _low_ram_from_environment() -> bool:
    raw = os.environ.get("OMNIVOICE_LOW_RAM", "").strip().lower()
    if raw in {"1", "true", "yes", "on", "android"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    system = platform.system().lower()
    return sys.platform.startswith("android") or system == "android"


class _Acquisition:
    """Result of ``ModelGovernor.acquire``.

    It is a context manager, but also usable as a boolean: a normal-mode
    acquisition that is blocked is falsey until ``__enter__`` waits for the
    active stage and acquires it.
    """

    def __init__(
        self,
        governor: ModelGovernor,
        stage: str,
        acquired: bool,
        old_stage: Optional[str] = None,
    ) -> None:
        self._governor = governor
        self.stage = stage
        self.acquired = acquired
        self.old_stage = old_stage

    def __enter__(self) -> str:
        if not self.acquired:
            with self._governor._condition:
                if self._governor._active is None:
                    self._governor._active = self.stage
                    self._governor._counts[self.stage] = 1
                    self._governor._condition.notify_all()
                    self.acquired = True
                else:
                    while True:
                        if self._governor._active == self.stage:
                            self._governor._counts[self.stage] = (
                                self._governor._counts.get(self.stage, 0) + 1
                            )
                            self.acquired = True
                            break
                        if self._governor.low_ram:
                            self._governor._take_locked(self.stage)
                            self.acquired = True
                            break
                        self._governor._condition.wait()
        return self.stage

    def __exit__(self, exc_type, exc, traceback) -> None:
        if self.acquired:
            self._governor.release(self.stage)

    def __bool__(self) -> bool:
        return self.acquired

    def __eq__(self, other: object) -> bool:
        if isinstance(other, bool):
            return self.acquired == other
        return NotImplemented

    def release(self) -> bool:
        if not self.acquired:
            return False
        return self._governor.release(self.stage)


class ModelGovernor:
    """Allow exactly one heavy model stage at a time.

    Parameters
    ----------
    low_ram:
        Override the environment/platform default. When omitted,
        ``OMNIVOICE_LOW_RAM`` (``1``/true/on/android) or Android decides.
    on_unload:
        Optional callback invoked with the stage name when low-RAM mode
        pre-empts or releases a stage.
    """

    def __init__(
        self,
        low_ram: Optional[bool] = None,
        on_unload: Optional[Callable[[str], None]] = None,
    ) -> None:
        self._low_ram_override = low_ram
        if low_ram is None:
            self._low_ram = _low_ram_from_environment()
        elif isinstance(low_ram, str):
            normalized = low_ram.strip().lower()
            self._low_ram = normalized not in {"0", "false", "no", "off"}
        else:
            self._low_ram = bool(low_ram)
        self.on_unload = on_unload
        self._lock = threading.RLock()
        self._condition = threading.Condition(self._lock)
        self._active: Optional[str] = None
        self._counts: dict[str, int] = {}
        self.released_stages: list[str] = []

    @property
    def low_ram(self) -> bool:
        if self._low_ram_override is None:
            return _low_ram_from_environment()
        return self._low_ram

    @low_ram.setter
    def low_ram(self, value: bool) -> None:
        self._low_ram_override = bool(value)
        self._low_ram = bool(value)

    @property
    def active_stage(self) -> Optional[str]:
        with self._lock:
            return self._active

    # Common aliases for callers/tests that prefer a shorter name.
    @property
    def active(self) -> Optional[str]:
        return self.active_stage

    def _validate_stage(self, stage: str) -> str:
        if not isinstance(stage, str) or not stage.strip():
            raise ValueError("stage must be a non-empty string")
        normalized = stage.strip().lower()
        if normalized not in STAGES:
            raise ValueError(f"unknown stage: {stage!r}")
        return normalized

    def _preempt_locked(self, stage: str) -> Optional[str]:
        """Move the active stage to ``stage``; return the old one."""
        old = self._active
        if old == stage:
            self._counts[stage] = self._counts.get(stage, 0) + 1
            return None
        if old is not None:
            if self._counts.get(old, 0) <= 1:
                # release() also unloads in low-RAM mode and notifies waiters.
                self.release(old)
            else:
                self._counts.pop(old, None)
                self._active = None
                self._condition.notify_all()
                self._unload(old)
        self._active = stage
        self._counts[stage] = 1
        self._condition.notify_all()
        return old

    def _take_locked(self, stage: str) -> Optional[str]:
        """Atomically move the active stage to ``stage``; return the old one."""
        return self._preempt_locked(stage)

    def _release_locked(self, stage: str) -> bool:
        if self._active != stage:
            return False
        count = self._counts.get(stage, 1) - 1
        if count > 0:
            self._counts[stage] = count
            return False
        self._counts.pop(stage, None)
        self._active = None
        self._condition.notify_all()
        return True

    def _unload(self, stage: str) -> None:
        if not self.low_ram:
            return
        self.released_stages.append(stage)
        if self.on_unload is not None:
            self.on_unload(stage)

    def acquire(self, stage: str) -> _Acquisition:
        """Acquire ``stage``.

        Low-RAM mode pre-empts any active stage immediately. Normal mode
        returns a falsey acquisition immediately if another stage is active;
        using it as a context manager blocks until the stage is free (or the
        governor switches to low-RAM mode). Re-entering the same stage is
        allowed and ref-counted.
        """
        stage = self._validate_stage(stage)
        with self._condition:
            if self._active is None:
                self._active = stage
                self._counts[stage] = 1
                self._condition.notify_all()
                return _Acquisition(self, stage, True)
            if self._active == stage:
                self._counts[stage] = self._counts.get(stage, 0) + 1
                return _Acquisition(self, stage, True)
            if self.low_ram:
                self._preempt_locked(stage)
                return _Acquisition(self, stage, True)
            return _Acquisition(self, stage, False)

    def try_acquire(self, stage: str) -> bool:
        """Non-blocking acquisition; useful for callers that cannot wait."""
        stage = self._validate_stage(stage)
        with self._condition:
            if self._active is None:
                self._active = stage
                self._counts[stage] = 1
                self._condition.notify_all()
                return True
            if self._active == stage:
                self._counts[stage] = self._counts.get(stage, 0) + 1
                return True
            if not self.low_ram:
                return False
            self._preempt_locked(stage)
            return True

    def release(self, stage: str) -> bool:
        """Release one reference to ``stage``; no-op when it is not active."""
        stage = self._validate_stage(stage)
        with self._condition:
            if not self._release_locked(stage):
                return False
            released_last = self._active is None
        if released_last and self.low_ram:
            self._unload(stage)
        return True

    def unload(self, stage: str) -> bool:
        """Release and report ``stage`` (alias for :meth:`release`)."""
        return self.release(stage)


def governed_stage(stage: str):
    """Decorator that runs a function while holding one governor stage."""

    def decorator(function):
        @wraps(function)
        def wrapper(*args, **kwargs):
            with GOVERNOR.acquire(stage):
                return function(*args, **kwargs)

        return wrapper

    return decorator


# One governor per process so stages in app.py, brain_bridge.py, wepm_vision.py
# and hybrid_browser.py contend for the same single heavy slot.
GOVERNOR = ModelGovernor()
MODEL_GOVERNOR = GOVERNOR