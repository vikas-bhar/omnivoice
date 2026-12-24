//! OmniVoice core — cross-platform agent runtime (Part 1).
//!
//! Layers, bottom up:
//!
//! * [`baton`] — the versioned intent contract (`Baton`, `PlanStep`, `Defect`).
//! * [`governor`] — RAM budgeting and admission control for model stages.
//! * [`vault_db`] — privacy alias vault, learned corrections, news cache.
//! * [`brain`] — Hinglish normalization and parsing into a `Baton`.
//!
//! The crate is deliberately dependency-light and I/O-free apart from the
//! SQLite vault: everything is plain data plus pure functions, which is what
//! makes the same code compile and run on macOS, Linux and Windows and be
//! callable from an Android/iOS FFI layer later.
//!
//! ```
//! use omnivoice_core::{normalize_hinglish, parse_hinglish_to_baton, VaultDb};
//!
//! let db = VaultDb::in_memory().unwrap();
//! let baton = parse_hinglish_to_baton(&db, "char sau bees ka udhaar likho", &[]);
//! assert_eq!(baton.steps[0].action_domain, "document_excel");
//! assert_eq!(baton.steps[0].parameters.get("amount").map(String::as_str), Some("420"));
//! assert!(normalize_hinglish("haan bhai ek minute baad karo") == "baad karo");
//! ```

pub mod baton;
pub mod brain;
pub mod governor;
pub mod vault_db;

pub use baton::{repair_defects, Baton, Defect, PlanStep, UiNode, MAX_REPAIRS};
pub use brain::{apply_self_correction, normalize_hinglish, parse_hinglish_to_baton};
pub use governor::{compute_k, sample_major_faults, MemoryGovernor, StageSpec};
pub use vault_db::{NewsEntry, VaultDb};

/// Semver of this core crate.
pub const CORE_VERSION: &str = env!("CARGO_PKG_VERSION");
