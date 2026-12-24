"""Device remotes: one small adapter per platform surface.

Public surface::

    from omnivoice_py.remote import MacOsRemote, AndroidAdbRemote, get_remote_for_os

Adapters are deliberately side-effect-light at construction time: building one
never launches a process, so they are cheap to probe and safe to instantiate in
tests. See `base.DeviceRemote` for the contract and `safe_click`, the guarded
tap used by the agent.
"""

from .android_remote import AndroidAdbRemote
from .base import DeviceRemote, UiButton, UiSnapshot
from .delegator import delegate_to_app, explain_screen_context
from .desktop_remote import LinuxRemote, WindowsRemote, get_remote_for_os
from .macos_remote import MacOsRemote

__all__ = [
    "AndroidAdbRemote",
    "DeviceRemote",
    "LinuxRemote",
    "MacOsRemote",
    "UiButton",
    "UiSnapshot",
    "WindowsRemote",
    "delegate_to_app",
    "explain_screen_context",
    "get_remote_for_os",
]