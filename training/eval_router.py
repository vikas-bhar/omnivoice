#!/usr/bin/env python3
"""Evaluate the local router on training/eval.jsonl.

The script optionally starts the managed llama-server on :8080 when it is not
already healthy, then sends every held-out phrase through the OpenAI-compatible
chat completions endpoint.  It prints valid-JSON, tool-name and exact tool+args
rates plus every case that missed any of the three metrics.

Usage:
    python3 training/eval_router.py

Set OMNIVOICE_LLM_URL to point elsewhere, or OMNIVOICE_ROUTER_AUTOSTART=0 to
require an already-running server.
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from omnivoice_py import tool_registry

EVAL_PATH = ROOT / "training" / "eval.jsonl"
DEFAULT_URL = "http://127.0.0.1:8080/v1/chat/completions"
DEFAULT_HEALTH_URL = "http://127.0.0.1:8080/health"
REQUEST_TIMEOUT = float(os.environ.get("OMNIVOICE_ROUTER_TIMEOUT", "120"))
MAX_TOKENS = int(os.environ.get("OMNIVOICE_ROUTER_MAX_TOKENS", "1024"))
CONCURRENCY = max(1, int(os.environ.get("OMNIVOICE_ROUTER_CONCURRENCY", "4")))
AUTOSTART = os.environ.get("OMNIVOICE_ROUTER_AUTOSTART", "1") == "1"


def _health(url: str = DEFAULT_HEALTH_URL, timeout: float = 1.0) -> bool:
    try:
        request = urllib.request.Request(url, headers={"Accept": "application/json"}, method="GET")
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return 200 <= int(getattr(response, "status", 200)) < 300
    except Exception:
        return False


def _load_rows() -> list[dict[str, Any]]:
    rows = [
        json.loads(line)
        for line in EVAL_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(rows) != 50:
        raise RuntimeError(f"expected 50 eval examples, found {len(rows)} in {EVAL_PATH}")
    for index, row in enumerate(rows, 1):
        if set(row) != {"system", "user", "assistant"}:
            raise RuntimeError(f"eval row {index} has unexpected keys: {set(row)}")
        if set(row["user"]) != {
            "current_datetime",
            "frontmost_app",
            "open_apps",
            "user_text",
        }:
            raise RuntimeError(f"eval row {index} has unexpected user keys")
        assistant = row["assistant"]
        if not (("steps" in assistant) ^ ("clarify" in assistant)):
            raise RuntimeError(f"eval row {index} assistant must have steps or clarify")
    return rows


def _start_server() -> bool:
    """Start the managed local server if needed. Returns True if we own it."""
    from omnivoice_py import local_llm

    if _health():
        return False
    local_llm.ensure_local_llm()
    # ensure_local_llm waits for health, but poll once more for clarity.
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline and not _health():
        time.sleep(0.25)
    if not _health():
        raise RuntimeError("local router server did not become healthy")
    return True


def _stop_server() -> None:
    from omnivoice_py import local_llm

    local_llm.shutdown()


def _call(row: dict[str, Any]) -> tuple[dict[str, Any] | None, str]:
    user_content = (
        row["user"]
        if isinstance(row["user"], str)
        else json.dumps(row["user"], ensure_ascii=False)
    )
    payload = {
        "model": os.environ.get("OMNIVOICE_ROUTER_MODEL_NAME", "local"),
        "messages": [
            {"role": "system", "content": row["system"]},
            {"role": "user", "content": user_content},
        ],
        "temperature": 0,
        "max_tokens": MAX_TOKENS,
        "stream": False,
    }
    request = urllib.request.Request(
        os.environ.get("OMNIVOICE_LLM_URL", DEFAULT_URL),
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT) as response:
            body = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        return None, f"HTTP {exc.code}: {detail[:1000]}"
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"

    try:
        content = body["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        return None, f"unexpected response shape: {body!r} ({exc})"
    if not isinstance(content, str):
        return None, f"non-string content: {content!r}"
    return content, ""


def _parse(content: str) -> dict[str, Any] | None:
    try:
        parsed = json.loads(content.strip())
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _tools(plan: dict[str, Any] | None) -> list[str]:
    if not isinstance(plan, dict):
        return []
    steps = plan.get("steps")
    if not isinstance(steps, list):
        return []
    return [step.get("tool") for step in steps if isinstance(step, dict)]


def _score(expected: dict[str, Any], got: dict[str, Any] | None) -> tuple[bool, bool, bool]:
    valid = got is not None
    expected_tools = _tools(expected)
    got_tools = _tools(got)
    tool_names = got_tools == expected_tools
    exact = got == expected
    return valid, tool_names, exact


def _normalise_value(value: Any) -> Any:
    """Lowercase strings and canonicalise return/enter for comparison."""
    if isinstance(value, str):
        text = value.strip().lower()
        return "return" if text in {"return", "enter"} else text
    if isinstance(value, dict):
        return {str(key).lower(): _normalise_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_normalise_value(item) for item in value]
    return value


def _canonical_plan(plan: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(plan, dict):
        return None
    if "clarify" in plan:
        clarify = plan.get("clarify")
        return {"clarify": clarify.strip().lower() if isinstance(clarify, str) else clarify}
    steps = plan.get("steps")
    if not isinstance(steps, list):
        return None
    normalised: list[dict[str, Any]] = []
    for step in steps:
        if not isinstance(step, dict):
            return None
        tool = step.get("tool")
        args = step.get("args")
        if not isinstance(tool, str) or not isinstance(args, dict):
            return None
        normalised.append(
            {
                "tool": tool_registry.canonical_tool(tool.strip()).lower(),
                "args": {
                    str(key).lower(): _normalise_value(value)
                    for key, value in args.items()
                },
            }
        )
    return {"steps": normalised}


def _normalized_match(expected: dict[str, Any], got: dict[str, Any] | None) -> bool:
    return _canonical_plan(expected) == _canonical_plan(got)


def _format_plan(plan: dict[str, Any] | None) -> str:
    if plan is None:
        return "<invalid JSON>"
    return json.dumps(plan, ensure_ascii=False, sort_keys=True)


def main() -> int:
    rows = _load_rows()
    started = False
    if AUTOSTART:
        try:
            started = _start_server()
        except Exception as exc:
            print(f"ERROR: could not start/connect to router: {exc}", file=sys.stderr)
            return 2
    else:
        if not _health():
            print("ERROR: router is not healthy on :8080 (set OMNIVOICE_ROUTER_AUTOSTART=1 to start it)", file=sys.stderr)
            return 2

    results: list[
        tuple[
            int,
            dict[str, Any],
            dict[str, Any] | None,
            str,
            str,
            str,
            bool,
            bool,
            bool,
            bool,
        ]
    ] = []
    try:
        with ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
            future_map = {
                pool.submit(_call, row): index
                for index, row in enumerate(rows)
            }
            for future in as_completed(future_map):
                index = future_map[future]
                row = rows[index]
                content, error = future.result()
                got = None if error else _parse(content)
                valid, tool_names, exact = _score(row["assistant"], got)
                normalized = _normalized_match(row["assistant"], got)
                results.append(
                    (
                        index + 1,
                        row["user"]["user_text"],
                        row["assistant"],
                        got,
                        content if content is not None else error,
                        error,
                        valid,
                        tool_names,
                        exact,
                        normalized,
                    )
                )
    finally:
        if started:
            _stop_server()

    results.sort(key=lambda item: item[0])
    total = len(results)
    valid_count = sum(item[6] for item in results)
    tool_count = sum(item[7] for item in results)
    exact_count = sum(item[8] for item in results)
    normalized_count = sum(item[9] for item in results)

    print(f"Router eval: {total} held-out phrases")
    print(f"valid JSON:              {valid_count}/{total} ({valid_count / total:.1%})")
    print(f"exact tool names:        {tool_count}/{total} ({tool_count / total:.1%})")
    print(f"exact tool + args:       {exact_count}/{total} ({exact_count / total:.1%})")
    print(
        f"normalized tool + args:  {normalized_count}/{total} "
        f"({normalized_count / total:.1%})"
    )

    missed = [item for item in results if not (item[6] and item[7] and item[8])]
    print(f"\nmissed cases: {len(missed)}")
    for number, phrase, expected, got, raw, error, valid, tool_names, exact, normalized in missed:
        print(f"\n{number:02d}. {phrase}")
        print(f"  expected: {_format_plan(expected)}")
        print(f"  got:      {_format_plan(got)}")
        print(f"  normalized: {'yes' if normalized else 'no'}")
        if error:
            print(f"  error:    {error}")
        failed: list[str] = []
        if not valid:
            failed.append("valid JSON")
        if not tool_names:
            failed.append("tool names")
        if not exact:
            failed.append("exact tool + args")
        print(f"  failed:   {', '.join(failed)}")
        if raw and raw != (got or "") and not got:
            print(f"  raw:      {raw[:2000]}")
    return 0 if not missed else 1


if __name__ == "__main__":
    raise SystemExit(main())