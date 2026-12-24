"""Optional stdio MCP/CLI planner hook.

The existing :mod:`omnivoice_py.mcp_server` remains the inbound MCP tool server.
This module is the outbound side: when ``OMNIVOICE_MCP_PLANNER_CMD`` is set, the
command receives a JSON line with ``user_text``, ``context`` and compact
``tool_schemas`` and must print a strict JSON plan to stdout.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Optional

from omnivoice_py.planner_provider import MCPPlanner, PlannerError, _call_mcp


def mcp_plan(
    user_text: str,
    context: Optional[Mapping[str, Any]] = None,
    tool_schemas: Any = None,
    **kwargs: Any,
) -> dict[str, Any]:
    return _call_mcp(user_text, context or {}, tool_schemas, **kwargs)


__all__ = ["MCPPlanner", "PlannerError", "mcp_plan"]