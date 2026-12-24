# omnivoice-core

Part 1 of the OmniVoice agent cross-platform core: typed intents, memory
admission control, a local privacy vault, and a Hinglish parser. Pure data plus
small I/O seams — no audio, no model, no UI — so the same code builds for
macOS, Linux and Windows and can be called from an Android/iOS FFI layer later.

## Layout

| Path | What it does |
| --- | --- |
| `src/baton.rs` | Versioned `Baton` / `PlanStep`, `Defect`, the bounded repair loop (`MAX_REPAIRS = 2`), `UiNode` |
| `src/governor.rs` | `StageSpec`, budget math, `admit`, `compute_k` (Invariant R(k)), `sample_major_faults` via `getrusage` |
| `src/vault_db.rs` | SQLite: `privacy_vault`, `learned_corrections`, `daily_news_cache`; alias resolution with whole-token matching |
| `src/brain.rs` | `normalize_hinglish` (filler + number-word handling) and `parse_hinglish_to_baton` |
| `tests/part1_tests.rs` | Acceptance tests for the four Part 1 behaviours |

## Build and test

```bash
cd omnivoice-core
cargo test          # unit + integration + doc tests
cargo clippy --all-targets -- -D warnings
cargo fmt --check
```

## Design notes

**Baton.** A baton is the only thing crossing from ASR/planner to executor. It
carries a goal, constraints, ordered steps, and a 1024-token budget by default.
`Baton::validate` checks version, non-empty goal/ids, unique step ids, and
confidence range; it deliberately does not judge plan correctness.

**Repair loop.** `repair_defects` takes a closure that attempts a fix and a
list of defects. Total attempts are capped at 2 across the whole run, so a
pathological parse cannot spin. Check `RepairReport::remaining` to decide
whether to fall back to a clarifying question.

**Memory.** `stage_budget` is
`total - os_reserve - runtime - pinned - safety_margin`, saturating at zero.
`admit` is a pure integer comparison and returns the literal
`"BudgetExceeded"` so callers can match on it. `compute_k` implements
`k = clamp(floor(free_mb / specialist_mb), 1, k_max)` — never below one
specialist, never above the cap, so a 4 GB machine stays at 1 while an
8-16 GB laptop can run several replicas.

**Vault.** Alias matching is case-insensitive, whole-token (so `shop gstn` does
not become the GSTIN), longest-alias-first. `resolve_aliases` returns the
rewritten text plus the aliases it actually substituted, in order. Corrections
store the full baton as JSON so they can be replayed or diffed; `recent_corrections`
returns an empty list rather than failing on a read error.

**Parsing.** Intent routing is keyword/phrase based by design: it is predictable,
cheap, and testable without a model, and it leaves a `respond` fallback rather
than guessing. `requires_confirmation` is set on `document_excel`,
`document_pdf` and `remote_click`, i.e. anything that writes, reads a document
or clicks on the user's behalf. `apply_self_correction` finds the old value by
matching the (normalized) original against the current baton, then rewrites
every parameter, the step target and the goal before persisting.

## Known limits (deliberate, Part 1)

- No streaming ASR or TTS; the brain takes text.
- Keyword routing will miss paraphrases; that is what the `learned_corrections`
  table is for in later parts.
- No cross-process locking; one `VaultDb` per actor.
- The news cache is a stub with TTL semantics, not a feed client.