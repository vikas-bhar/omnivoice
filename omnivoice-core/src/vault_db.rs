//! Local privacy vault and learned-corrections store.
//!
//! Everything here lives in one SQLite file (or in memory for tests). Three
//! concerns:
//!
//! * [`VaultDb::resolve_aliases`] rewrites spoken aliases (`"shop gst"` -> the
//!   real GSTIN) so the rest of the agent never sees a placeholder.
//! * [`VaultDb::save_correction`] / [`VaultDb::recent_corrections`] record
//!   mid-stream self-corrections so they can be inspected, replayed and later
//!   turned into better defaults.
//! * [`VaultDb::upsert_news`] / [`VaultDb::get_active_news`] are a small
//!   expiring cache for daily news briefings.

use crate::baton::Baton;
use rusqlite::{params, Connection, OptionalExtension, Result as DbResult};
use std::path::Path;

/// Schema. `IF NOT EXISTS` so opening an existing database is idempotent.
const SCHEMA: &str = r#"
CREATE TABLE IF NOT EXISTS privacy_vault (
    alias TEXT PRIMARY KEY,
    real_value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS learned_corrections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    utterance TEXT NOT NULL,
    corrected_json TEXT NOT NULL,
    created_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS daily_news_cache (
    topic TEXT PRIMARY KEY,
    summary TEXT NOT NULL,
    expires_at INTEGER NOT NULL
);
"#;

/// Seeded aliases. Values are deliberately fake but shaped like real ones.
const DEFAULT_ALIASES: &[(&str, &str)] = &[
    ("shop gst", "29ABCDE1234F1Z5"),
    ("my upi", "kirana@okaxis"),
    ("shop address", "14 Main Bazaar"),
];

fn now_epoch() -> i64 {
    use std::time::{SystemTime, UNIX_EPOCH};
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

/// A cached news item.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NewsEntry {
    pub topic: String,
    pub summary: String,
    pub expires_at: i64,
}

impl NewsEntry {
    /// True when `now` (epoch seconds) is before the expiry.
    pub fn is_valid(&self, now: i64) -> bool {
        self.expires_at > now
    }
}

/// Thin, synchronous wrapper around [`Connection`].
///
/// The agent is single-threaded per actor; if that changes, wrap in a mutex at
/// the call site rather than making this type `Sync`.
pub struct VaultDb {
    conn: Connection,
}

impl VaultDb {
    /// Open (creating if needed) a database file and seed the defaults.
    pub fn open<P: AsRef<Path>>(path: P) -> DbResult<Self> {
        let conn = Connection::open(path)?;
        Self::from_conn(conn)
    }

    /// In-memory database for tests and short-lived sessions.
    pub fn in_memory() -> DbResult<Self> {
        let conn = Connection::open_in_memory()?;
        Self::from_conn(conn)
    }

    fn from_conn(conn: Connection) -> DbResult<Self> {
        conn.execute_batch(SCHEMA)?;
        let db = VaultDb { conn };
        db.seed_defaults()?;
        Ok(db)
    }

    fn seed_defaults(&self) -> DbResult<()> {
        let mut stmt = self
            .conn
            .prepare("INSERT OR IGNORE INTO privacy_vault (alias, real_value) VALUES (?1, ?2)")?;
        for (alias, value) in DEFAULT_ALIASES {
            stmt.execute(params![alias, value])?;
        }
        Ok(())
    }

    /// Replace every vault alias in `text` with its real value.
    ///
    /// Matching is case-insensitive and whole-token (so `"shop gst"` inside
    /// `"gstn"` does not fire), longest alias first, and the returned vector
    /// lists the aliases that were actually substituted in order of appearance.
    pub fn resolve_aliases(&self, text: &str) -> (String, Vec<String>) {
        let aliases = match self.load_aliases() {
            Ok(aliases) => aliases,
            Err(_) => return (text.to_string(), Vec::new()),
        };

        let mut sorted = aliases;
        sorted.sort_by_key(|alias| std::cmp::Reverse(alias.0.len()));

        let mut out = String::with_capacity(text.len());
        let mut matched: Vec<String> = Vec::new();
        let mut cursor = 0usize;

        while cursor < text.len() {
            let mut hit: Option<(usize, String)> = None; // (byte_len, alias)
            for (alias, _value) in &sorted {
                let end = cursor + alias.len();
                if let Some(window) = text.get(cursor..end) {
                    if window.eq_ignore_ascii_case(alias) && is_token_boundary(text, cursor, end) {
                        hit = Some((end - cursor, alias.clone()));
                        break;
                    }
                }
            }

            if let Some((len, alias)) = hit {
                if let Ok(Some(value)) = self.lookup_alias(&alias) {
                    if !matched.iter().any(|m| m.eq_ignore_ascii_case(&alias)) {
                        matched.push(alias);
                    }
                    out.push_str(&value);
                    cursor += len;
                    continue;
                }
            }

            match text[cursor..].chars().next() {
                Some(ch) => {
                    out.push(ch);
                    cursor += ch.len_utf8();
                }
                None => break,
            }
        }

        (out, matched)
    }

    fn load_aliases(&self) -> DbResult<Vec<(String, String)>> {
        let mut stmt = self
            .conn
            .prepare("SELECT alias, real_value FROM privacy_vault")?;
        let rows = stmt.query_map([], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
        })?;
        rows.collect()
    }

    fn lookup_alias(&self, alias: &str) -> DbResult<Option<String>> {
        self.conn
            .query_row(
                "SELECT real_value FROM privacy_vault WHERE alias = ?1 COLLATE NOCASE",
                params![alias],
                |row| row.get::<_, String>(0),
            )
            .optional()
    }

    /// Persist a corrected baton. `utterance` is the natural-language text the
    /// correction applies to (usually the correction itself).
    ///
    /// Panics if the local vault cannot be written; a silent drop of a
    /// correction would be worse than a visible failure.
    pub fn save_correction(&self, utterance: &str, baton: &Baton) {
        self.try_save_correction(utterance, baton)
            .expect("vault: failed to persist correction");
    }

    pub fn try_save_correction(&self, utterance: &str, baton: &Baton) -> DbResult<()> {
        let json = serde_json::to_string(baton)
            .map_err(|e| rusqlite::Error::ToSqlConversionFailure(Box::new(e)))?;
        self.conn.execute(
            "INSERT INTO learned_corrections (utterance, corrected_json, created_at) VALUES (?1, ?2, ?3)",
            params![utterance, json, now_epoch()],
        )?;
        Ok(())
    }

    /// Most recent corrections first, as `(utterance, corrected_json)`.
    ///
    /// Returns an empty list if the vault cannot be read (e.g. the file was
    /// removed underneath the connection) — this is a read-side cache, so a
    /// miss must not take the agent down.
    pub fn recent_corrections(&self, limit: usize) -> Vec<(String, String)> {
        self.try_recent_corrections(limit).unwrap_or_default()
    }

    fn try_recent_corrections(&self, limit: usize) -> DbResult<Vec<(String, String)>> {
        let mut stmt = self.conn.prepare(
            "SELECT utterance, corrected_json FROM learned_corrections ORDER BY id DESC LIMIT ?1",
        )?;
        let rows = stmt.query_map(params![limit as i64], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
        })?;
        rows.collect()
    }

    /// Insert or replace a news item, expiring it after `ttl_secs` (0 = now).
    pub fn upsert_news(&self, topic: &str, summary: &str, ttl_secs: i64) -> DbResult<()> {
        let expires_at = now_epoch().saturating_add(ttl_secs.max(0));
        self.conn
            .execute(
                "INSERT INTO daily_news_cache (topic, summary, expires_at) VALUES (?1, ?2, ?3)
                 ON CONFLICT(topic) DO UPDATE SET summary = excluded.summary, expires_at = excluded.expires_at",
                params![topic, summary, expires_at],
            )
            .map(|_| ())
    }

    /// The news entry for `topic` when it still exists and has not expired.
    pub fn get_active_news(&self, topic: &str) -> DbResult<Option<NewsEntry>> {
        let mut stmt = self.conn.prepare(
            "SELECT topic, summary, expires_at FROM daily_news_cache
             WHERE topic = ?1 AND expires_at > ?2",
        )?;
        let mut rows = stmt.query(params![topic, now_epoch()])?;
        match rows.next()? {
            Some(row) => Ok(Some(NewsEntry {
                topic: row.get(0)?,
                summary: row.get(1)?,
                expires_at: row.get(2)?,
            })),
            None => Ok(None),
        }
    }

    /// Every non-expired entry, newest expiry first.
    pub fn active_news(&self) -> DbResult<Vec<NewsEntry>> {
        let mut stmt = self.conn.prepare(
            "SELECT topic, summary, expires_at FROM daily_news_cache
             WHERE expires_at > ?1 ORDER BY expires_at DESC",
        )?;
        let rows = stmt.query_map(params![now_epoch()], |row| {
            Ok(NewsEntry {
                topic: row.get(0)?,
                summary: row.get(1)?,
                expires_at: row.get(2)?,
            })
        })?;
        rows.collect()
    }
}

fn is_token_boundary(text: &str, start: usize, end: usize) -> bool {
    let before_ok = match text[..start].chars().next_back() {
        Some(ch) => !ch.is_alphanumeric(),
        None => true,
    };
    let after_ok = match text[end..].chars().next() {
        Some(ch) => !ch.is_alphanumeric(),
        None => true,
    };
    before_ok && after_ok
}
