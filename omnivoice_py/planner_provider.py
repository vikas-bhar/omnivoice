"""Text-only planner routing with ordered failover.

The planner is deliberately text-only: screenshots and audio are never sent to
remote providers.  Remote calls use compact tool summaries, ``temperature=0``
and ``max_tokens=160``.  A 429/quota/connection error moves immediately to the
next provider and puts the failed provider on a 10-minute cooldown (no retry
loops).  ``OMNIVOICE_PLANNER_CHAIN`` controls order, e.g.::

    OMNIVOICE_PLANNER_CHAIN=gemini,openai,custom,webhook,mcp,local

Only the Python standard library is used for HTTP/subprocess calls; heavy SDKs
are never imported.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from omnivoice_py.command_bucket import CommandBucket

COOLDOWN_SECONDS = 600.0
DEFAULT_REMOTE_CAP = 50
REMOTE_PROVIDERS = {"gemini", "openai", "custom", "webhook", "mcp"}
ALL_PROVIDERS = ("gemini", "openai", "custom", "webhook", "mcp", "local")


class PlannerError(Exception):
    """Base planner failure with a machine-readable ``kind``."""

    kind = "error"

    def __init__(self, message: str, *, provider: str = "") -> None:
        super().__init__(message)
        self.provider = provider


class PlannerRateLimit(PlannerError):
    kind = "rate_limit"


class PlannerQuota(PlannerError):
    kind = "quota"


class PlannerConnection(PlannerError):
    kind = "connection"


class PlannerAuth(PlannerError):
    kind = "auth"


class PlannerTimeout(PlannerError):
    kind = "timeout"


class PlannerInvalidResponse(PlannerError):
    kind = "invalid_response"


def _env(name: str, default: str = "") -> str:
    return str(os.environ.get(name, default) or default)


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, "") or default)
    except (TypeError, ValueError):
        return default


def _as_plan(payload: Any) -> dict[str, Any]:
    """Extract a strict plan from a provider/webhook/MCP response."""
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except ValueError as exc:
            raise PlannerInvalidResponse(f"plan response is not JSON: {exc}") from exc
    if isinstance(payload, list):
        if not payload:
            raise PlannerInvalidResponse("plan response is empty")
        payload = payload[0]
    if not isinstance(payload, dict):
        raise PlannerInvalidResponse("plan response must be a JSON object")
    # Unwrap common envelopes without leaking unsupported fields.
    for key in ("plan", "response", "result", "data"):
        value = payload.get(key)
        if isinstance(value, dict) and ("steps" in value or "clarify" in value):
            return value
    if "steps" in payload or "clarify" in payload:
        return payload
    content = payload.get("content")
    if isinstance(content, str):
        try:
            parsed = json.loads(content)
        except ValueError:
            parsed = None
        if isinstance(parsed, dict):
            return _as_plan(parsed)
    return payload


def _extract_content(payload: Any) -> str:
    """Best-effort text extraction for chat-completions/Gemini responses."""
    if isinstance(payload, str):
        return payload
    if isinstance(payload, dict):
        choices = payload.get("choices")
        if isinstance(choices, list) and choices:
            first = choices[0]
            if isinstance(first, dict):
                message = first.get("message") or {}
                content = message.get("content")
                if isinstance(content, str):
                    return content
                if isinstance(content, list):
                    return "".join(
                        str(part.get("text", ""))
                        for part in content
                        if isinstance(part, dict)
                    )
                if content is not None:
                    return json.dumps(content, ensure_ascii=False)
            text = first.get("text")
            if text is not None:
                return str(text)
        candidates = payload.get("candidates")
        if isinstance(candidates, list) and candidates:
            first = candidates[0]
            if isinstance(first, dict):
                content = first.get("content") or {}
                parts = content.get("parts") or []
                return "".join(str(part.get("text", "")) for part in parts if isinstance(part, dict))
        if "content" in payload:
            return _extract_content(payload["content"])
    return ""


def compact_tool_schemas(tool_schemas: Any) -> Any:
    """Keep tool names and required argument keys, dropping verbose descriptions.

    The remote planner prompt budget is ~250-350 tokens.  The returned shape is
    a list of compact schema objects (or the original value when it is not a
    recognizable registry collection).
    """
    if tool_schemas is None:
        return []
    if isinstance(tool_schemas, str):
        # Already a serialized prompt; leave it intact.
        return tool_schemas
    if isinstance(tool_schemas, Mapping) and "TOOL_SCHEMAS" in tool_schemas:
        tool_schemas = tool_schemas["TOOL_SCHEMAS"]
    if isinstance(tool_schemas, Mapping) and "tools" in tool_schemas and isinstance(tool_schemas["tools"], list):
        tool_schemas = tool_schemas["tools"]
    if isinstance(tool_schemas, Mapping):
        # Either {name: schema} or a single schema object.
        if "name" in tool_schemas and "parameters" in tool_schemas:
            items = [tool_schemas]
        else:
            items = [
                {"name": name, **(schema if isinstance(schema, Mapping) else {})}
                for name, schema in tool_schemas.items()
            ]
    elif isinstance(tool_schemas, list):
        items = tool_schemas
    else:
        return tool_schemas

    compact: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, Mapping):
            continue
        name = str(item.get("name") or item.get("tool") or item.get("action") or "")
        if not name:
            continue
        spec = item.get("parameters") or item.get("schema") or {}
        properties = spec.get("properties") if isinstance(spec, Mapping) else {}
        required = list(spec.get("required") or []) if isinstance(spec, Mapping) else []
        # Keep required keys only in the compact view; descriptions are shortened.
        compact_properties = {
            key: {"type": (value or {}).get("type", "string")}
            for key, value in (properties or {}).items()
            if key in required
        }
        compact.append(
            {
                "name": name,
                # Names + required keys/types only: ~250-350 tokens for the
                # normal registry, not the full 2,373-token prompt.
                "parameters": {
                    "type": "object",
                    "properties": compact_properties,
                    "required": required,
                    "additionalProperties": True,
                },
            }
        )
    return compact


def _text_only_context(context: Optional[Mapping[str, Any]]) -> dict[str, Any]:
    """Strip screenshots/audio before any remote call."""
    if not isinstance(context, Mapping):
        return {}
    blocked = {
        "image_path",
        "images",
        "image",
        "screenshot",
        "screenshots",
        "audio",
        "audio_path",
        "wav",
        "base64",
        "attachment",
        "attachments",
        "file_content",
    }
    return {key: value for key, value in context.items() if key not in blocked}


def _prompt_for(
    user_text: str,
    context: Mapping[str, Any],
    tool_schemas: Any,
    *,
    include_context: bool = True,
) -> str:
    compact = compact_tool_schemas(tool_schemas)
    # Never serialise the full registry/prompt blobs into a compact remote call.
    safe_context = {
        key: value
        for key, value in context.items()
        if key not in {"tool_registry_prompt", "tool_registry_schemas", "tools"}
    }
    parts = [
        "You are OmniVoice's text-only tool planner.",
        (
            "Reply with ONE JSON object only: "
            '{"steps":[{"tool":"...","args":{...},"requires_confirmation":false}]} '
            "or {\"steps\":[],\"clarify\":\"...\"} when ambiguous."
        ),
        "Use only the provided tool names and required argument keys.",
        "",
        "Tools (compact):",
        json.dumps(compact, ensure_ascii=False, separators=(",", ":")),
    ]
    if include_context and context:
        parts.extend(["", "Context (text-only):", json.dumps(safe_context, ensure_ascii=False, default=str, separators=(",", ":"))])
    parts.extend(["", f"Command: {user_text}"])
    return "\n".join(parts)


def _post_json(
    url: str,
    payload: Mapping[str, Any],
    *,
    headers: Optional[Mapping[str, str]] = None,
    timeout: float = 20.0,
) -> Any:
    body = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
    request_headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if headers:
        request_headers.update(headers)
    request = urllib.request.Request(url, data=body, headers=request_headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
        except Exception as exc:  # pragma: no cover - detail is optional
            detail = f" (could not read body: {exc})"
        if exc.code == 429:
            raise PlannerRateLimit(f"HTTP 429 from {url}: {detail}") from exc
        if exc.code in (401, 403):
            raise PlannerAuth(f"HTTP {exc.code} from {url}: {detail}") from exc
        if exc.code >= 500:
            raise PlannerConnection(f"HTTP {exc.code} from {url}: {detail}") from exc
        raise PlannerError(f"HTTP {exc.code} from {url}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise PlannerConnection(f"connection failed for {url}: {exc.reason}") from exc
    except TimeoutError as exc:
        raise PlannerTimeout(f"timeout for {url}") from exc
    except json.JSONDecodeError as exc:
        raise PlannerInvalidResponse(f"invalid JSON from {url}: {exc}") from exc
    try:
        return json.loads(raw)
    except ValueError as exc:
        raise PlannerInvalidResponse(f"invalid JSON from {url}: {exc}") from exc


def _plan_from_payload(payload: Any, provider: str) -> dict[str, Any]:
    plan = _as_plan(payload)
    if not isinstance(plan, dict):
        raise PlannerInvalidResponse(f"{provider} returned a non-object plan")
    if "steps" not in plan and "clarify" not in plan:
        # Some agents return {"response": "...", "steps": [...]} or a single
        # action; treat a bare action as a one-step plan only when it has a tool.
        if any(key in plan for key in ("tool", "name", "action")):
            plan = {"steps": [plan]}
        else:
            raise PlannerInvalidResponse(f"{provider} plan has no steps/clarify")
    return plan


def _call_gemini(
    user_text: str,
    context: Mapping[str, Any],
    tool_schemas: Any,
    *,
    api_key: Optional[str] = None,
    url: Optional[str] = None,
    timeout: float = 20.0,
) -> dict[str, Any]:
    key = api_key or _env("OMNIVOICE_GEMINI_API_KEY") or _env("GEMINI_API_KEY")
    endpoint = url or _env("OMNIVOICE_GEMINI_URL") or "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent"
    if not key and not (url or _env("OMNIVOICE_GEMINI_URL")):
        raise PlannerAuth("missing Gemini API key")
    prompt = _prompt_for(user_text, context, tool_schemas)
    payload = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0, "maxOutputTokens": 160},
    }
    headers = {"X-Goog-Api-Key": key} if key else {}
    raw = _post_json(endpoint, payload, headers=headers, timeout=timeout)
    text = _extract_content(raw)
    if not text:
        try:
            return _plan_from_payload(raw, "gemini")
        except PlannerInvalidResponse:
            raise PlannerInvalidResponse("Gemini response contained no text") from None
    return _plan_from_payload(text, "gemini")


def _call_openai_compatible(
    user_text: str,
    context: Mapping[str, Any],
    tool_schemas: Any,
    *,
    api_key: Optional[str] = None,
    url: Optional[str] = None,
    model: Optional[str] = None,
    timeout: float = 20.0,
    provider: str = "openai",
    require_key: bool = True,
) -> dict[str, Any]:
    key = api_key or _env(f"OMNIVOICE_{provider.upper()}_API_KEY") or _env("OMNIVOICE_PLANNER_API_KEY") or _env("OPENAI_API_KEY")
    endpoint = (
        url
        or _env(f"OMNIVOICE_{provider.upper()}_URL")
        or _env("OMNIVOICE_CUSTOM_PLANNER_URL")
        or _env("OMNIVOICE_PLANNER_URL")
        or "https://api.openai.com/v1/chat/completions"
    )
    explicit_url = bool(url or _env(f"OMNIVOICE_{provider.upper()}_URL") or _env("OMNIVOICE_CUSTOM_PLANNER_URL") or _env("OMNIVOICE_PLANNER_URL"))
    if require_key and not key and not explicit_url:
        raise PlannerAuth(f"missing {provider} API key")
    prompt = _prompt_for(user_text, context, tool_schemas)
    payload: dict[str, Any] = {
        "model": model or _env(f"OMNIVOICE_{provider.upper()}_MODEL") or "gpt-4o-mini",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": 160,
        # Keep the text-only payload explicit for gateways that inspect it.
        "user_text": user_text,
        "tool_schemas": compact_tool_schemas(tool_schemas),
    }
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    raw = _post_json(endpoint, payload, headers=headers, timeout=timeout)
    text = _extract_content(raw)
    if not text:
        # Some local/custom gateways return the plan object directly rather
        # than an OpenAI chat-completions envelope.
        try:
            return _plan_from_payload(raw, provider)
        except PlannerInvalidResponse:
            raise PlannerInvalidResponse(f"{provider} response contained no content") from None
    return _plan_from_payload(text, provider)


def _call_custom(
    user_text: str,
    context: Mapping[str, Any],
    tool_schemas: Any,
    *,
    api_key: Optional[str] = None,
    url: Optional[str] = None,
    timeout: float = 20.0,
) -> dict[str, Any]:
    return _call_openai_compatible(
        user_text,
        context,
        tool_schemas,
        api_key=api_key,
        url=url,
        timeout=timeout,
        provider="custom",
        require_key=False,
    )


def _call_webhook(
    user_text: str,
    context: Mapping[str, Any],
    tool_schemas: Any,
    *,
    url: Optional[str] = None,
    secret: Optional[str] = None,
    header: Optional[str] = None,
    header_value: Optional[str] = None,
    timeout: float = 20.0,
) -> dict[str, Any]:
    endpoint = url or _env("OMNIVOICE_WEBHOOK_URL")
    if not endpoint:
        raise PlannerAuth("OMNIVOICE_WEBHOOK_URL is not set")
    payload = {
        "user_text": user_text,
        "context": _text_only_context(context),
        "tool_schemas": compact_tool_schemas(tool_schemas),
    }
    headers: dict[str, str] = {}
    if secret:
        if header:
            headers[header] = secret
        else:
            headers["Authorization"] = f"Bearer {secret}"
    elif header and header_value:
        headers[header] = header_value or _env("OMNIVOICE_WEBHOOK_HEADER_VALUE")
    raw = _post_json(endpoint, payload, headers=headers, timeout=timeout)
    return _plan_from_payload(raw, "webhook")


def _call_mcp(
    user_text: str,
    context: Mapping[str, Any],
    tool_schemas: Any,
    *,
    command: Optional[str] = None,
    timeout: float = 20.0,
) -> dict[str, Any]:
    import shlex as _shlex

    cmd = command or _env("OMNIVOICE_MCP_PLANNER_CMD")
    if not cmd:
        raise PlannerAuth("OMNIVOICE_MCP_PLANNER_CMD is not set")
    payload = {
        "user_text": user_text,
        "context": _text_only_context(context),
        "tool_schemas": compact_tool_schemas(tool_schemas),
    }
    try:
        completed = subprocess.run(
            _shlex.split(cmd),
            input=json.dumps(payload, ensure_ascii=False, default=str) + "\n",
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except FileNotFoundError as exc:
        raise PlannerConnection(f"MCP planner command not found: {cmd}") from exc
    except subprocess.TimeoutExpired as exc:
        raise PlannerTimeout(f"MCP planner timed out: {cmd}") from exc
    if completed.returncode != 0:
        raise PlannerConnection(
            f"MCP planner exited {completed.returncode}: {(completed.stderr or '')[:500]}"
        )
    text = (completed.stdout or "").strip()
    if not text:
        raise PlannerInvalidResponse("MCP planner returned no stdout")
    # Accept a single strict JSON document first, then fall back to the last
    # non-empty JSON line (some CLI agents log to stdout).
    try:
        return _plan_from_payload(text, "mcp")
    except PlannerInvalidResponse:
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        try:
            return _plan_from_payload(text[start : end + 1], "mcp")
        except PlannerInvalidResponse:
            pass
    for line in reversed(text.splitlines()):
        line = line.strip()
        if not line:
            continue
        try:
            return _plan_from_payload(line, "mcp")
        except PlannerInvalidResponse:
            continue
    raise PlannerInvalidResponse("MCP planner stdout is not JSON")


def _call_local(
    user_text: str,
    context: Mapping[str, Any],
    tool_schemas: Any,
    *,
    api_key: Optional[str] = None,
    url: Optional[str] = None,
    timeout: float = 20.0,
) -> dict[str, Any]:
    endpoint = (
        url
        or _env("OMNIVOICE_LLM_URL")
        or _env("OMNIVOICE_LOCAL_URL")
        or _env("OMNIVOICE_LOCAL_PLANNER_URL")
        or _env("OMNIVOICE_PLANNER_URL")
        or "http://127.0.0.1:8080/v1/chat/completions"
    )
    return _call_openai_compatible(
        user_text,
        context,
        tool_schemas,
        api_key=api_key or "",
        url=endpoint,
        model=_env("OMNIVOICE_LOCAL_PLANNER_MODEL") or "local",
        timeout=timeout,
        provider="local",
        require_key=False,
    )


def _parse_chain(chain: Optional[Sequence[str]] = None) -> list[str]:
    if chain is None:
        raw = _env("OMNIVOICE_PLANNER_CHAIN", "local")
    elif isinstance(chain, str):
        raw = chain
    else:
        raw = ",".join(str(part) for part in chain)
    providers = [part.strip().lower() for part in raw.split(",") if part.strip()]
    if not providers:
        providers = ["local"]
    return providers


@dataclass
class ProviderResult:
    provider: str
    plan: dict[str, Any]
    model: str
    duration_ms: int
    fallback_from: str = ""
    error: str = ""
    status: str = "ok"


class PlannerProvider:
    """Ordered provider chain with cooldown, remote budget, and bucket logging."""

    def __init__(
        self,
        chain: Optional[Sequence[str]] = None,
        *,
        data_dir: str | os.PathLike[str] | None = None,
        bucket: Optional[CommandBucket] = None,
        tool_schemas: Any = None,
        timeout: float = 20.0,
        max_remote_calls_per_day: Optional[int] = None,
        cooldown_seconds: float = COOLDOWN_SECONDS,
    ) -> None:
        self.chain = _parse_chain(chain)
        self.data_dir = Path(data_dir or os.environ.get("OMNIVOICE_DATA_DIR") or Path.home() / "Library" / "Application Support" / "OmniVoice").expanduser()
        self.bucket = bucket or CommandBucket(self.data_dir)
        self.tool_schemas = tool_schemas
        self.timeout = float(timeout)
        self.max_remote_calls_per_day = (
            _env_int("OMNIVOICE_MAX_REMOTE_CALLS_PER_DAY", DEFAULT_REMOTE_CAP)
            if max_remote_calls_per_day is None
            else int(max_remote_calls_per_day)
        )
        self.cooldown_seconds = float(cooldown_seconds)
        self._cooldowns: dict[str, float] = {}

    # -- budget/cooldown -------------------------------------------------
    def _in_cooldown(self, provider: str) -> bool:
        until = self._cooldowns.get(provider)
        return bool(until and time.monotonic() < until)

    def _cooldown(self, provider: str, seconds: Optional[float] = None) -> None:
        self._cooldowns[provider] = time.monotonic() + float(seconds if seconds is not None else self.cooldown_seconds)

    def _remote_today(self, provider: str) -> int:
        if self.max_remote_calls_per_day <= 0:
            return 0
        day = time.strftime("%Y-%m-%d", time.gmtime())
        count = 0
        for row in self.bucket.entries():
            if str(row.get("provider") or "") != provider:
                continue
            if str(row.get("event") or "") != "remote_call":
                continue
            ts = float(row.get("ts") or 0)
            if time.strftime("%Y-%m-%d", time.gmtime(ts)) == day:
                count += 1
        return count

    def _record_remote(self, provider: str, entry: dict[str, Any]) -> None:
        row = dict(entry)
        row.setdefault("event", "remote_call")
        row.setdefault("remote_call", True)
        self.bucket.record(row)

    # -- provider dispatch ----------------------------------------------
    def _call(self, provider: str, user_text: str, context: Mapping[str, Any], tool_schemas: Any) -> dict[str, Any]:
        kwargs = {"timeout": self.timeout}
        if provider == "gemini":
            return _call_gemini(user_text, context, tool_schemas, **kwargs)
        if provider == "openai":
            return _call_openai_compatible(user_text, context, tool_schemas, **kwargs)
        if provider == "custom":
            return _call_custom(user_text, context, tool_schemas, **kwargs)
        if provider == "webhook":
            return _call_webhook(user_text, context, tool_schemas, **kwargs)
        if provider == "mcp":
            return _call_mcp(user_text, context, tool_schemas, **kwargs)
        if provider == "local":
            return _call_local(user_text, context, tool_schemas, **kwargs)
        raise PlannerError(f"unknown planner provider: {provider}")

    def _available(self, provider: str) -> bool:
        if provider == "local":
            return True
        if provider == "webhook":
            return bool(_env("OMNIVOICE_WEBHOOK_URL"))
        if provider == "mcp":
            return bool(_env("OMNIVOICE_MCP_PLANNER_CMD"))
        if provider in {"gemini", "openai", "custom"}:
            if provider == "gemini":
                return bool(_env("OMNIVOICE_GEMINI_API_KEY") or _env("GEMINI_API_KEY") or _env("OMNIVOICE_GEMINI_URL"))
            if provider == "openai":
                return bool(_env("OMNIVOICE_OPENAI_API_KEY") or _env("OPENAI_API_KEY") or _env("OMNIVOICE_OPENAI_URL"))
            return bool(_env("OMNIVOICE_CUSTOM_PLANNER_URL") or _env("OMNIVOICE_PLANNER_URL"))
        return False

    def plan(
        self,
        user_text: str,
        context: Optional[Mapping[str, Any]] = None,
        tool_schemas: Any = None,
    ) -> dict[str, Any]:
        """Run the configured chain and return a plan/result dictionary."""
        started = time.time()
        context = _text_only_context(context or {})
        schemas = self.tool_schemas if tool_schemas is None else tool_schemas
        last_error = ""
        fallback_from = ""
        for index, provider in enumerate(self.chain):
            if self._in_cooldown(provider):
                last_error = f"{provider} is in cooldown"
                continue
            if provider in REMOTE_PROVIDERS and self.max_remote_calls_per_day > 0 and self._remote_today(provider) >= self.max_remote_calls_per_day:
                last_error = f"{provider} daily remote cap reached"
                continue
            try:
                plan = self._call(provider, user_text, context, schemas)
                if not isinstance(plan, dict):
                    raise PlannerInvalidResponse("plan is not an object")
                duration_ms = int((time.time() - started) * 1000)
                final_entry = {
                    "id": f"cmd-{int(time.time())}-{provider}",
                    "ts": time.time(),
                    "user_text": user_text,
                    "context": context,
                    "provider": provider,
                    "model": _env(f"OMNIVOICE_{provider.upper()}_MODEL") or provider,
                    "plan": plan,
                    "status": "ok",
                    "error": "",
                    "duration_ms": duration_ms,
                    "fallback_from": fallback_from,
                    "event": "final",
                }
                if provider in REMOTE_PROVIDERS:
                    self._record_remote(
                        provider,
                        {
                            **final_entry,
                            "status": "ok",
                            "event": "remote_call",
                        },
                    )
                self.bucket.record_final(final_entry)
                return {
                    "plan": plan,
                    "provider": provider,
                    "model": final_entry["model"],
                    "fallback_from": fallback_from,
                    "duration_ms": duration_ms,
                    "status": "ok",
                    "ok": True,
                }
            except PlannerError as exc:
                last_error = str(exc)
                if exc.kind in {"rate_limit", "quota"}:
                    self._cooldown(provider)
                # Record the failed attempt without treating it as a final
                # success; the next final entry carries the fallback chain.
                self.bucket.record(
                    {
                        "id": f"cmd-{int(time.time())}-{provider}-err",
                        "ts": time.time(),
                        "user_text": user_text,
                        "context": context,
                        "provider": provider,
                        "model": _env(f"OMNIVOICE_{provider.upper()}_MODEL") or provider,
                        "plan": {},
                        "status": "error",
                        "error": last_error,
                        "duration_ms": int((time.time() - started) * 1000),
                        "fallback_from": fallback_from,
                        "event": "attempt",
                    }
                )
                if provider in REMOTE_PROVIDERS:
                    self._record_remote(
                        provider,
                        {
                            "id": f"remote-{provider}-{int(time.time())}",
                            "ts": time.time(),
                            "user_text": user_text,
                            "context": context,
                            "provider": provider,
                            "plan": {},
                            "status": "error",
                            "error": last_error,
                            "duration_ms": 0,
                            "fallback_from": "",
                            "event": "remote_call",
                        },
                    )
                if fallback_from == "":
                    fallback_from = provider
                continue
            except Exception as exc:  # never let one provider crash the chain
                last_error = f"{type(exc).__name__}: {exc}"
                message = last_error.lower()
                if any(
                    marker in message
                    for marker in ("429", "quota", "rate limit", "resource exhausted", "over capacity")
                ):
                    self._cooldown(provider)
                if fallback_from == "":
                    fallback_from = provider
                continue

        # All configured providers failed.  Return a clear structured failure;
        # the app should surface it rather than inventing an action.
        final_entry = {
            "id": f"cmd-{int(time.time())}-all-failed",
            "ts": time.time(),
            "user_text": user_text,
            "context": context,
            "provider": "none",
            "model": "",
            "plan": {},
            "status": "error",
            "error": last_error or "no planner provider succeeded",
            "duration_ms": int((time.time() - started) * 1000),
            "fallback_from": fallback_from,
            "event": "final",
        }
        self.bucket.record_final(final_entry)
        return {
            "plan": {},
            "provider": "none",
            "model": "",
            "fallback_from": fallback_from,
            "duration_ms": final_entry["duration_ms"],
            "status": "error",
            "error": last_error or "no planner provider succeeded",
            "ok": False,
        }


def plan_with_fallback(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Alias for :func:`plan_with_failover`."""
    return plan_with_failover(*args, **kwargs)


def parse_chain(chain: Optional[Sequence[str]] = None) -> list[str]:
    """Public alias for the provider-chain parser."""
    return _parse_chain(chain)


def get_planner(
    chain: Optional[Sequence[str]] = None,
    **kwargs: Any,
) -> PlannerProvider:
    """Return a configured :class:`PlannerProvider`."""
    return PlannerProvider(chain, **kwargs)


def plan_with_failover(
    chain: Optional[Sequence[str]] = None,
    user_text: str = "",
    context: Optional[Mapping[str, Any]] = None,
    tool_schemas: Any = None,
    *,
    data_dir: str | os.PathLike[str] | None = None,
    bucket: Optional[CommandBucket] = None,
    timeout: float = 20.0,
    max_remote_calls_per_day: Optional[int] = None,
    provider: Optional[PlannerProvider] = None,
) -> dict[str, Any]:
    """Convenience wrapper used by app/tests.

    Accepts either a provider instance or a chain/configuration.  Returns the
    same dict shape as :meth:`PlannerProvider.plan`.
    """
    if provider is None:
        provider = PlannerProvider(
            chain,
            data_dir=data_dir,
            bucket=bucket,
            tool_schemas=tool_schemas,
            timeout=timeout,
            max_remote_calls_per_day=max_remote_calls_per_day,
        )
    else:
        if tool_schemas is not None:
            provider.tool_schemas = tool_schemas
    return provider.plan(user_text, context, tool_schemas)


# Backwards-friendly aliases for callers that prefer a noun.
PlannerFailover = PlannerProvider
FailoverPlanner = PlannerProvider
class WebhookPlanner:
    """Small standalone webhook planner (also exported by webhook_planner)."""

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


class MCPPlanner:
    """Standalone MCP/CLI planner hook."""

    def __init__(
        self,
        command: Optional[str] = None,
        *,
        timeout: float = 20.0,
    ) -> None:
        self.command = command or _env("OMNIVOICE_MCP_PLANNER_CMD")
        self.timeout = float(timeout)

    def plan(
        self,
        user_text: str,
        context: Optional[Mapping[str, Any]] = None,
        tool_schemas: Any = None,
    ) -> dict[str, Any]:
        return _call_mcp(
            user_text,
            context or {},
            tool_schemas,
            command=self.command,
            timeout=self.timeout,
        )


def mcp_plan(
    user_text: str,
    context: Optional[Mapping[str, Any]] = None,
    tool_schemas: Any = None,
    **kwargs: Any,
) -> dict[str, Any]:
    return _call_mcp(user_text, context or {}, tool_schemas, **kwargs)


__all__ = [
    "FailoverPlanner",
    "MCPPlanner",
    "PlannerAuth",
    "PlannerConnection",
    "PlannerError",
    "PlannerFailover",
    "PlannerInvalidResponse",
    "PlannerProvider",
    "PlannerQuota",
    "PlannerRateLimit",
    "PlannerTimeout",
    "ProviderResult",
    "WebhookPlanner",
    "compact_tool_schemas",
    "get_planner",
    "mcp_plan",
    "parse_chain",
    "plan_with_failover",
    "plan_with_fallback",
    "webhook_plan",
]

# Convenience aliases.
mcp_planner = mcp_plan
webhook_planner = webhook_plan
