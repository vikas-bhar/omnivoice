"""Tests for the single-stage ModelGovernor (thread lock + low-RAM pre-emption)."""

import threading
from threading import Event

from omnivoice_py.resource_governor import ModelGovernor, governed_stage


def test_low_ram_preempts_and_unloads_conflicting_stage():
    released = []
    governor = ModelGovernor(low_ram=True, on_unload=released.append)

    with governor.acquire("brain") as brain:
        assert brain == "brain"
        assert governor.active_stage == "brain"

        with governor.acquire("eyes") as eyes:
            assert eyes == "eyes"
            assert governor.active_stage == "eyes"
            assert released.count("brain") == 1

    assert governor.active_stage is None
    assert "eyes" in released


def test_normal_mode_does_not_double_book_but_context_blocks():
    governor = ModelGovernor(low_ram=False)

    assert governor.try_acquire("brain") is True
    blocked = governor.acquire("eyes")
    assert bool(blocked) is False
    assert governor.try_acquire("eyes") is False

    assert governor.release("brain") is True
    assert blocked.__enter__() == "eyes"
    assert governor.active_stage == "eyes"

    assert governor.release("eyes") is True
    assert governor.active_stage is None


def test_reentrant_same_stage_is_ref_counted():
    governor = ModelGovernor(low_ram=False)

    with governor.acquire("eyes") as first:
        assert first == "eyes"
        with governor.acquire("eyes") as second:
            assert second == "eyes"
            assert governor.active_stage == "eyes"
        assert governor.active_stage == "eyes"

    assert governor.active_stage is None


def test_thread_mutex_waits_for_active_stage():
    governor = ModelGovernor(low_ram=False)
    started = Event()
    release = Event()

    def worker():
        with governor.acquire("brain"):
            started.set()
            release.wait(timeout=2)

    thread = threading.Thread(target=worker)
    thread.start()
    assert started.wait(timeout=2)
    assert governor.try_acquire("eyes") is False

    release.set()
    thread.join(timeout=2)
    assert not thread.is_alive()
    assert governor.active_stage is None
    assert governor.try_acquire("eyes") is True
    governor.release("eyes")


def test_low_ram_environment(monkeypatch):
    monkeypatch.setenv("OMNIVOICE_LOW_RAM", "1")
    assert ModelGovernor().low_ram is True

    monkeypatch.setenv("OMNIVOICE_LOW_RAM", "0")
    assert ModelGovernor().low_ram is False


def test_low_ram_reads_environment_changes(monkeypatch):
    governor = ModelGovernor()
    monkeypatch.setenv("OMNIVOICE_LOW_RAM", "1")
    assert governor.low_ram is True
    monkeypatch.setenv("OMNIVOICE_LOW_RAM", "0")
    assert governor.low_ram is False


def test_governed_stage_decorator():
    from omnivoice_py.resource_governor import GOVERNOR

    previous = GOVERNOR.low_ram
    if GOVERNOR.active_stage is not None:
        GOVERNOR.release(GOVERNOR.active_stage)
    GOVERNOR.low_ram = True
    try:

        @governed_stage("hands")
        def work():
            return GOVERNOR.active_stage

        assert work() == "hands"
        assert GOVERNOR.active_stage is None
    finally:
        GOVERNOR.low_ram = previous