# OmniVoice

OmniVoice is a macOS voice-first automation assistant.  This repo contains the
Python planner/runtime, the SwiftUI macOS app, and the router training/eval
data.

The defaults are deliberately local, cheap, and private:

- Plugins are **off** unless `OMNIVOICE_ENABLE_PLUGINS=1`.
- Remote planners are text-only; screenshots and audio are never sent to a
  remote provider.
- Remote calls use compact tool summaries, `temperature=0`, and `max_tokens=160`.
- The command bucket is local-only, append-only, and capped; export successful
  entries with `export_for_training()` when you want a fine-tuning dataset.

## Quick start

```bash
python3 -m pip install -r requirements.txt
python3 -m omnivoice_py.app
```

Set planner/endpoint configuration in `.env` (copy `.env.example`):

```bash
cp .env.example .env
```

## Command bucket

Every planner/remote attempt is recorded to `data_dir/command_bucket.jsonl`
(default macOS: `~/Library/Application Support/OmniVoice/command_bucket.jsonl`).
The file is gitignored and append-only, with oldest-row pruning at 5 MiB / 10,000
rows by default.

Fields include `id`, `ts`, `user_text`, `context`, `provider`, `model`, `plan`,
`status`, `error`, `duration_ms`, and `fallback_from`.  `429`, quota, timeout,
and connection failures are logged with the error text and the provider that
failed.

Export successful, validated plans in the same shape as `training/train.jsonl`:

```python
from omnivoice_py.command_bucket import CommandBucket

bucket = CommandBucket()  # or CommandBucket("/path/to/data")
examples = bucket.export_for_training("training/train.jsonl")
print(len(exported))
```

`export_for_training()` skips malformed plans and failed attempts by default.
Pass `append=True` to merge into an existing file.  The bucket is a reusable
fine-tuning source, not a remote telemetry channel.

### Rotation / cleanup

```python
from omnivoice_py.command_bucket import CommandBucket

bucket = CommandBucket(max_bytes=5 * 1024 * 1024, max_rows=10_000)
bucket.prune()  # keep newest rows under both caps
```

`omnivoice_py.storage_guard.cleanup_temp_files()` removes OmniVoice temp WAVs,
screenshots, and crops from the temp directory (post-use / shutdown).

## Provider failover chain

Set an ordered chain; the first available provider wins, and 429/quota/
connection/missing-key failures move immediately to the next provider:

```bash
export OMNIVOICE_PLANNER_CHAIN=gemini,openai,custom,webhook,mcp,local
```

Per-provider environment:

```bash
export OMNIVOICE_GEMINI_API_KEY=***
export OMNIVOICE_OPENAI_API_KEY=***
export OMNIVOICE_CUSTOM_PLANNER_URL=http://127.0.0.1:8000/v1/chat/completions
export OMNIVOICE_WEBHOOK_URL=http://127.0.0.1:5678/webhook
export OMNIVOICE_MCP_PLANNER_CMD="/path/to/agent --stdio"
export OMNIVOICE_LLM_URL=http://127.0.0.1:8080/v1/chat/completions
```

On `429`/quota the failed provider is placed on a 10-minute cooldown (no retry
loop).  Remote calls are capped per provider/day with
`OMNIVOICE_MAX_REMOTE_CALLS_PER_DAY` (default 50; set to 0 to disable); when the
cap is reached the chain moves to Local `:8080`.

Only the Python standard library is used for HTTP/subprocess planning; no
`google-genai` or `openai` install is required.

## Webhook planner

`OMNIVOICE_WEBHOOK_URL` posts exactly:

```json
{
  "user_text": "open Notes",
  "context": {"frontmost_app": "Notes"},
  "tool_schemas": [{"name": "open_app", "parameters": {...}}]
}
```

An optional `OMNIVOICE_WEBHOOK_SECRET` is sent as `Authorization: Bearer ...`
(or `OMNIVOICE_WEBHOOK_HEADER` / `OMNIVOICE_WEBHOOK_HEADER_VALUE` if you need a
different header).  The endpoint must return a validated plan such as:

```json
{"steps": [{"tool": "open_app", "args": {"app": "Notes"}}]}
```

Works with n8n, Make, Zapier webhooks, or any local/self-hosted agent.  The
payload is text-only; no screenshot or audio fields are sent.

## MCP planner

Keep `omnivoice_py/mcp_server.py` for inbound MCP tools.  For an outbound
planner, set `OMNIVOICE_MCP_PLANNER_CMD` to a stdio MCP/CLI agent.  The command
receives one JSON line with `user_text`, `context`, and compact `tool_schemas`
and must print a strict JSON plan to stdout:

```bash
export OMNIVOICE_MCP_PLANNER_CMD="/path/to/mcp-planner --stdio"
export OMNIVOICE_PLANNER_CHAIN=mcp,local
```

`omnivoice_py/mcp_planner.py` exposes `MCPPlanner` / `mcp_plan()` directly.

## Plugins

Plugins are disabled by default.  Create `data_dir/plugins/<name>.py`:

```python
PLUGIN_TOOLS = {
    "add_note": {
        "description": "Add a note to the local notebook",
        "parameters": {
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
        },
    }
}

def run(args):
    return {"ok": True, "action": "add_note", "args": args}
```

Enable explicitly:

```bash
export OMNIVOICE_ENABLE_PLUGINS=1
```

Plugins are imported only when that flag is set, are isolated in their own
module namespaces, and a broken plugin is skipped with a warning instead of
crashing the app.  `plugin_loader.load_plugins()` / `get_plugin_tools()` expose
them; `tool_registry.register_plugin_tools()` adds their schemas to validation
and the planner prompt.  Set the flag back to `0` for normal operation.

## Voice, RAM, and storage

- Kokoro assets are checked at startup with an exact health report.  Expected
  paths: `~/.cache/omnivoice/kokoro-venv`, `~/.cache/omnivoice/kokoro-v1.0.onnx`,
  and `~/.cache/omnivoice/voices-v1.0.bin`.  If any is missing/broken, the app
  logs the exact reason and falls back to macOS `AVSpeechSynthesizer` (Premium
  then Enhanced, then any available voice), with immediate barge-in on Mic /
  Option+Space.  No background Kokoro daemon is kept.
- Whisper is loaded lazily and released after 90s idle; the WePM `:8081`
  server is torn down after 60s idle.
- `command_bucket.jsonl` is capped at 5 MiB / 10,000 rows and prunes oldest.
  Temp TTS/screenshot files are removed after use and on shutdown.
- Plugins remain disabled by default; no heavy SDKs are imported.

## Credit-saving guardrails

- `learned_shortcuts.json` and fast local regexes run before any remote Brain
  call.
- Remote providers receive compact tool schemas (names + required keys), not
  the full tool prompt; `temperature=0`, `max_tokens=160`.
- 429/quota errors trigger a 10-minute cooldown and immediate failover.
- Remote calls per provider/day are counted in the bucket and capped by
  `OMNIVOICE_MAX_REMOTE_CALLS_PER_DAY`; exhaustion falls back to Local `:8080`.

## Tests

```bash
ruff check omnivoice_py
python3 -m pytest -q
bash scripts/rebuild-sign.sh
```