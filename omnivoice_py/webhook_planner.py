"""Standalone webhook planner adapter.

Kept separate so the planner module can stay focused on failover.  The webhook
is a no-API-key egress point: it receives text and compact tool schemas only,
never screenshots or audio.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Optional

from omnivoice_py.planner_provider import (
    PlannerError,
    _call_webhook,
    _env,
)


class WebhookPlanner:
    def __init__(
        self,
        url: Optional[str] = None,
        *,
        secret: Optional[str] = None,
        header: Optional[str] = None,
        header_value: Optional[str] = None,
        timeout: float = 20.0,
    ) -> None:
        self.url = url or _env("OMNIVOICE_WEBHOOK_URL")
        self.secret = secret or _env("OMNIVOICE_WEBHOOK_SECRET")
        self.header = header or _env("OMNIVOICE_WEBHOOK_HEADER")
        self.header_value = header_value or _env("OMNIVOICE_WEBHOOK_HEADER_VALUE")
        self.timeout = float(timeout)

    def plan(
        self,
        user_text: str,
        context: Optional[Mapping[str, Any]] = None,
        tool_schemas: Any = None,
    ) -> dict[str, Any]:
        return _call_webhook(
            user_text,
            context or {},
            tool_schemas,
            url=self.url,
            secret=self.secret,
            header=self.header,
            header_value=self.header_value,
            timeout=self.timeout,
        )


def webhook_plan(
    user_text: str,
    context: Optional[Mapping[str, Any]] = None,
    tool_schemas: Any = None,
    **kwargs: Any,
) -> dict[str, Any]:
    return _call_webhook(user_text, context or {}, tool_schemas, **kwargs)


__all__ = ["PlannerError", "WebhookPlanner", "webhook_plan"]