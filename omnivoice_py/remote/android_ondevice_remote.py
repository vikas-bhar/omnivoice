"""On-device Android bridge client.

Talks to the accessibility service in
``android-bridge/app/src/main/java/com/omnivoice/agent/OmniRemoteService.kt``,
which serves a small HTTP API bound to 127.0.0.1:8765. This is the counterpart
to :class:`~omnivoice_py.remote.android_remote.AndroidAdbRemote`: no USB, no
uiautomator dump, just the phone's own accessibility tree over localhost.

The service re-verifies the target node immediately before each click (the
5 ms pre-click guard lives there), so the Python side only has to send the
label it intends to tap.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any

from .base import DeviceRemote, UiButton, UiSnapshot

DEFAULT_BASE_URL = "http://127.0.0.1:8765"


class AndroidOnDeviceRemote(DeviceRemote):
    """Remote backed by the phone's local accessibility HTTP bridge."""

    def __init__(self, base_url: str = DEFAULT_BASE_URL, timeout: float = 2.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = float(timeout)

    # ---------------------------------------------------------------- plumbing

    def _request(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"} if data is not None else {}
        request = urllib.request.Request(
            f"{self.base_url}{path}",
            data=data,
            method=method,
            headers=headers,
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw = response.read().decode("utf-8", "replace")
                return response.status, json.loads(raw) if raw else {}
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", "replace")
            try:
                return exc.code, json.loads(raw) if raw else {}
            except json.JSONDecodeError:
                return exc.code, {}
        except (urllib.error.URLError, OSError, ValueError) as exc:
            return 0, {"ok": False, "error": str(exc)}

    # ----------------------------------------------------------------- remote

    def get_ui_snapshot(self) -> UiSnapshot:
        status, data = self._request("GET", "/snapshot")
        if status != 200 or not isinstance(data, dict):
            return UiSnapshot(
                "",
                "",
                [],
                [],
                error=str(data.get("error") or f"snapshot failed (HTTP {status})"),
            )

        buttons: list[UiButton] = []
        for raw in data.get("buttons") or []:
            if isinstance(raw, str):
                label = raw.strip()
                if label:
                    buttons.append(UiButton(id=label, label=label))
            elif isinstance(raw, dict):
                label = str(raw.get("label") or raw.get("id") or "").strip()
                if not label:
                    continue
                buttons.append(
                    UiButton(
                        id=str(raw.get("id") or label),
                        label=label,
                        clickable=bool(raw.get("clickable", True)),
                        editable=bool(raw.get("editable", False)),
                    )
                )

        texts = [str(item) for item in (data.get("texts") or []) if item]
        return UiSnapshot(
            app_name=str(data.get("app_name") or ""),
            window_title=str(data.get("window_title") or ""),
            buttons=buttons,
            texts=texts,
        )

    def verify_button_exists(self, app_name: str, button_label: str) -> bool:
        status, data = self._request(
            "POST", "/verify", {"app": app_name, "label": button_label}
        )
        return status == 200 and bool(data.get("ok"))

    def _dispatch_click(self, app_name: str, button_label: str) -> tuple[bool, str]:
        status, data = self._request(
            "POST", "/click", {"app": app_name, "label": button_label}
        )
        if status == 200 and bool(data.get("ok")):
            return True, str(data.get("message") or f"clicked {button_label}")
        return (
            False,
            str(
                data.get("message")
                or data.get("error")
                or f"click failed (HTTP {status})"
            ),
        )

    def open_app(self, app_name: str) -> tuple[bool, str]:
        if not app_name:
            return False, "open_app requires an app name"
        status, data = self._request("POST", "/open", {"app": app_name})
        if status == 200 and bool(data.get("ok")):
            return True, str(data.get("message") or f"opened {app_name}")
        return (
            False,
            str(
                data.get("message")
                or data.get("error")
                or f"open failed (HTTP {status})"
            ),
        )

    def type_text(self, text: str) -> tuple[bool, str]:
        if not text:
            return True, "nothing to type"
        status, data = self._request("POST", "/type", {"text": text})
        if status == 200 and bool(data.get("ok")):
            return True, str(data.get("message") or f"typed {len(text)} chars")
        return (
            False,
            str(
                data.get("message")
                or data.get("error")
                or f"type failed (HTTP {status})"
            ),
        )