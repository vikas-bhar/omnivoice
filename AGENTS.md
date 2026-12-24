# AGENTS.md — JSON Bucket Coder

All coding agents operating in this repository are governed by `.ai-bucket.json` (kept strictly under **3 KB / 3072 bytes**).

## 1. Boot & Hydrate First
- Read `.ai-bucket.json` BEFORE exploring history, planning, or editing files.
- Treat `.ai-bucket.json` as the single source of truth over prior chat messages.
- If `.ai-bucket.json` is missing, ask 3 short questions (`goal`, `stack`, `rules`), output the initial `.ai-bucket.json`, and wait for approval before writing code.

## 2. Strict Lock Enforcement (`LOCKED_CORE`)
- NEVER modify, delete, or override `"LOCKED_CORE"` unless the user explicitly writes `UNLOCK:` in the current prompt.
- On conflict with `"LOCKED_CORE"`, stop immediately, state the conflict in 1-2 sentences, and ask permission.

## 3. Code & Output Standards
- Execute ONLY `LIVE_STATE.next` (or `LIVE_STATE.todo`).
- Respect `LIVE_STATE.avoid` so failed approaches are never retried.
- Deliver complete, production-ready code with zero placeholders (`// TODO` or `... rest of code`).

## 4. Mandatory End-of-Turn Bucket Sync
- At the end of every coding turn, update `.ai-bucket.json` (ONLY `"LIVE_STATE"`) and output the updated `<3072`-byte JSON block:
  - Append completed work to `built` (`"path/to/file: concise summary"`).
  - Remove completed items from `todo`.
  - Set `next` (`"file"`, `"task"`) to the exact next micro-step.
  - Record dead ends in `avoid`.