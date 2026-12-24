//! The brain: Hinglish in, validated baton out.
//!
//! Two responsibilities only:
//!
//! 1. [`normalize_hinglish`] — strip conversational fillers and turn Hindi
//!    number words into digits (`"char sau bees"` -> `"420"`).
//! 2. [`parse_hinglish_to_baton`] — resolve privacy aliases, classify the
//!    utterance into an action domain, and build a [`Baton`].
//!
//! `apply_self_correction` handles mid-stream edits like `"420 nahi, 450
//! likho"` and persists the result to the vault's corrections table.

use crate::baton::{Baton, UiNode};
use crate::vault_db::VaultDb;

const KATA_KEYWORDS: &[&str] = &["udhaar", "udaar", "khata", "khate", "ledger"];
const PDF_KEYWORDS: &[&str] = &["pdf", "document"];
const EXPLAIN_PHRASES: &[&str] = &[
    "kya likha",
    "samjhao",
    "samajhao",
    "samjha do",
    "explain",
    "matlab kya",
    "kya hai ye",
];
const CLICK_KEYWORDS: &[&str] = &["click", "tap", "dabao", "press"];
const OPEN_KEYWORDS: &[&str] = &["kholo", "kholiye", "open", "lao", "chalo"];
const NEWS_KEYWORDS: &[&str] = &["news", "khabar", "briefing", "aaj ki khabar"];
const UNDO_KEYWORDS: &[&str] = &["undo", "peechla", "cancel"];

const TOPIC_STOPWORDS: &[&str] = &[
    "aaj", "kal", "batao", "bolo", "mujhe", "ko", "hai", "ki", "ka", "ke", "the", "a", "news",
    "khabar", "briefing", "please", "jo", "ye", "mera", "mere", "mujhe", "dikhao",
];

const FILLERS: &[&str] = &[
    "haan bhai",
    "haan",
    "ek minute",
    "ek min",
    "woh",
    "actually",
];

const NUMBER_UNITS: &[(&str, i64)] = &[
    ("zero", 0),
    ("ek", 1),
    ("do", 2),
    ("teen", 3),
    ("char", 4),
    ("chaar", 4),
    ("paanch", 5),
    ("panch", 5),
    ("chhe", 6),
    ("chhah", 6),
    ("saat", 7),
    ("aath", 8),
    ("nau", 9),
    ("dus", 10),
    ("gyarah", 11),
    ("baarah", 12),
    ("terah", 13),
    ("chaudah", 14),
    ("pandrah", 15),
    ("solah", 16),
    ("satrah", 17),
    ("athaarah", 18),
    ("unees", 19),
    ("bees", 20),
    ("tiis", 30),
    ("baalis", 40),
    ("savais", 50),
];

const MULTIPLIERS: &[(&str, i64)] = &[
    ("sau", 100),
    ("hazaar", 1000),
    ("lakh", 100_000),
    ("karor", 10_000_000),
];

/// Strip fillers and convert Hindi number words to digits.
///
/// `"char sau bees"` -> `"420"`, `"paanch hazaar"` -> `"5000"`. The rest of the
/// sentence is preserved verbatim (including case) and whitespace is collapsed.
pub fn normalize_hinglish(raw: &str) -> String {
    let words: Vec<&str> = raw.split_whitespace().collect();
    let mut out: Vec<String> = Vec::with_capacity(words.len());
    let mut index = 0;

    while index < words.len() {
        if let Some(consumed) = filler_at(&words[index..]) {
            index += consumed;
            continue;
        }
        if let Some((value, consumed)) = parse_number_phrase(&words[index..]) {
            out.push(value.to_string());
            index += consumed;
            continue;
        }
        out.push(words[index].to_string());
        index += 1;
    }

    out.join(" ")
}

/// Word count of a leading filler phrase, if any.
fn filler_at(words: &[&str]) -> Option<usize> {
    for filler in FILLERS {
        let parts: Vec<&str> = filler.split(' ').collect();
        if words.len() < parts.len() {
            continue;
        }
        let mut ok = true;
        for (offset, part) in parts.iter().enumerate() {
            if normalize_token(words[offset]) != *part {
                ok = false;
                break;
            }
        }
        if ok {
            return Some(parts.len());
        }
    }
    None
}

/// Parse a number at the start of `words`, returning `(value, words_consumed)`.
///
/// Multi-word compounds follow the Indian numbering convention: a word after a
/// multiplier attaches to the accumulated value (`"char sau bees"` -> 420),
/// while a bare word after a plain number starts a new one (`"do teen"` -> 2, 3).
fn parse_number_phrase(words: &[&str]) -> Option<(i64, usize)> {
    let mut index = 0;
    let mut current: i64 = 0;
    let mut have_value = false;
    let mut after_multiplier = false;

    while index < words.len() && index < 6 {
        let token = normalize_token(words[index]);
        if let Some(value) = lookup(NUMBER_UNITS, &token) {
            if !have_value {
                current = value;
                have_value = true;
                after_multiplier = false;
            } else if after_multiplier {
                current += value;
                after_multiplier = false;
            } else {
                break;
            }
            index += 1;
        } else if let Some(multiplier) = lookup(MULTIPLIERS, &token) {
            if !have_value {
                break;
            }
            current = current.saturating_mul(multiplier);
            after_multiplier = true;
            index += 1;
        } else {
            break;
        }
    }

    if have_value {
        Some((current, index))
    } else {
        None
    }
}

fn lookup(table: &[(&str, i64)], token: &str) -> Option<i64> {
    table
        .iter()
        .find(|(key, _)| *key == token)
        .map(|(_, value)| *value)
}

/// Trim surrounding punctuation and lower-case for lookup only.
fn normalize_token(word: &str) -> String {
    let start = word
        .char_indices()
        .find(|(_, ch)| ch.is_alphanumeric())
        .map(|(idx, _)| idx)
        .unwrap_or(word.len());
    let end = word
        .char_indices()
        .rev()
        .find(|(_, ch)| ch.is_alphanumeric())
        .map(|(idx, ch)| idx + ch.len_utf8())
        .unwrap_or(start);
    word[start..end].to_lowercase()
}

fn contains_any(text: &str, needles: &[&str]) -> bool {
    needles.iter().any(|needle| text.contains(needle))
}

fn numbers_in(text: &str) -> Vec<String> {
    let mut numbers = Vec::new();
    let mut current = String::new();
    for ch in text.chars() {
        if ch.is_ascii_digit() {
            current.push(ch);
        } else if !current.is_empty() {
            numbers.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        numbers.push(current);
    }
    numbers
}

fn baton_blob(baton: &Baton) -> String {
    serde_json::to_string(baton).unwrap_or_default()
}

fn replace_number(text: &str, old: &str, new: &str) -> String {
    if old.is_empty() || old == new {
        return text.to_string();
    }
    let mut out = String::with_capacity(text.len());
    let mut rest = text;

    while let Some(pos) = rest.find(old) {
        let end = pos + old.len();
        let before_ok = match rest[..pos].chars().next_back() {
            Some(ch) => !ch.is_ascii_digit(),
            None => true,
        };
        let after_ok = match rest[end..].chars().next() {
            Some(ch) => !ch.is_ascii_digit(),
            None => true,
        };

        out.push_str(&rest[..pos]);
        if before_ok && after_ok {
            out.push_str(new);
        } else {
            out.push_str(old);
        }
        rest = &rest[end..];
    }
    out.push_str(rest);
    out
}

fn is_opener_word(word: &str) -> bool {
    let normalized = word.to_ascii_lowercase();
    OPEN_KEYWORDS.contains(&normalized.as_str())
}

/// Verbs/particles that never belong in an app target ("open karo" -> no app).
const APP_FILLERS: &[&str] = &[
    "karo", "kar", "karna", "karke", "kholo", "kholiye", "khol", "open",
    "lao", "chalo", "shuru", "ja", "jaa", "jaka", "ka", "mein", "pe",
    "par", "se", "play", "baja", "bajao", "bhai", "bhaiya", "yaar",
    "chal", "do",
];

fn is_app_filler(word: &str) -> bool {
    APP_FILLERS.contains(&word.to_ascii_lowercase().as_str())
}

/// Verbs/prepositions that mean "this is an action phrase, not an app name".
const ACTION_WORDS: &[&str] = &[
    "ko", "message", "messages", "msg", "bhejo", "bolo", "send",
    "likho", "likh", "type", "search", "play", "or", "aur", "call", "dial",
    "txt", "text",
];

fn is_action_word(word: &str) -> bool {
    ACTION_WORDS.contains(&word.to_ascii_lowercase().as_str())
}

fn extract_app_target(text: &str) -> Option<String> {
    // The Rust core does not model open-and-type / open-and-search delegation;
    // those compounds are handled by the Python engine before the CLI is
    // invoked. Treat a delegation compound as "no app" so the Rust never emits
    // a bogus open_app target (e.g. "open karo and type hello").
    let lower_text = text.to_lowercase();
    if (lower_text.contains(" and ") || lower_text.contains(" aur "))
        && (lower_text.contains(" type ")
            || lower_text.contains(" likh ")
            || lower_text.contains(" search ")
            || lower_text.contains(" likhun "))
    {
        return None;
    }
    let words: Vec<&str> = text
        .split_whitespace()
        .map(|word| word.trim_matches(|ch: char| !ch.is_alphanumeric()))
        .filter(|word| !word.is_empty())
        .collect();

    if words.is_empty() {
        return None;
    }

    let mut start = 0;
    let mut end = words.len();

    // "open notes app": the opener leads.
    if start < end && is_opener_word(words[start]) {
        start += 1;
    }
    // "notes app kholo": the opener trails.
    if end > start && is_opener_word(words[end - 1]) {
        end -= 1;
    }
    // "notes app" / "open notes app": drop the generic " app" tail (whole
    // word, so the "App" in "WhatsApp" is preserved).
    while end > start
        && matches!(
            words[end - 1].to_ascii_lowercase().as_str(),
            "app" | "application"
        )
    {
        end -= 1;
    }
    // Drop filler verbs/particles; keep the real app name (lowercased).
    let app_words: Vec<&str> = words[start..end]
        .iter()
        .copied()
        .filter(|word| !is_app_filler(word))
        .collect();
    if app_words.is_empty() || app_words.iter().any(|w| is_action_word(w)) {
        return None;
    }
    Some(app_words.join(" ").to_ascii_lowercase())
}

fn extract_topic(text: &str) -> Option<String> {
    let mut cleaned = text.to_string();
    for keyword in NEWS_KEYWORDS {
        cleaned = cleaned.replace(keyword, " ");
    }

    let words: Vec<String> = cleaned
        .split_whitespace()
        .map(|word| {
            word.trim_matches(|ch: char| !ch.is_alphanumeric())
                .to_lowercase()
        })
        .filter(|word| !word.is_empty() && !TOPIC_STOPWORDS.contains(&word.as_str()))
        .collect();

    if words.is_empty() {
        None
    } else {
        Some(words.join(" "))
    }
}

fn find_button<'a>(buttons: &'a [UiNode], text: &str) -> Option<&'a UiNode> {
    buttons.iter().find(|node| node.matches(text))
}

/// Turn raw speech into a baton. Never panics on odd input; an unrecognised
/// utterance becomes a low-confidence `respond` step.
pub fn parse_hinglish_to_baton(db: &VaultDb, raw: &str, buttons: &[UiNode]) -> Baton {
    let (resolved, _aliases) = db.resolve_aliases(raw);
    let normalized = normalize_hinglish(&resolved);
    let lower = normalized.to_lowercase();

    let mut baton = Baton::new(&normalized);

    if contains_any(&lower, UNDO_KEYWORDS) {
        baton.step("undo", "last_action");
        return baton;
    }

    if contains_any(&lower, NEWS_KEYWORDS) {
        let step = baton.step("news_brief", "top_stories");
        if let Some(topic) = extract_topic(&lower) {
            step.param_mut("topic", &topic);
        }
        return baton;
    }

    if contains_any(&lower, KATA_KEYWORDS) {
        let step = baton.step("document_excel", "khata");
        step.param_mut("entry", &normalized);
        if let Some(amount) = numbers_in(&normalized).first() {
            step.param_mut("amount", amount);
        }
        step.confirm_mut(true);
        return baton;
    }

    if contains_any(&lower, PDF_KEYWORDS) {
        let step = baton.step("document_pdf", "document");
        step.param_mut("document", &normalized);
        step.confirm_mut(true);
        return baton;
    }

    if contains_any(&lower, EXPLAIN_PHRASES) {
        let step = baton.step("explain_screen", "screen");
        step.param_mut("text", &normalized);
        return baton;
    }

    if let Some(button) = find_button(buttons, &normalized) {
        let step = baton.step("remote_click", &button.id);
        step.param_mut("button_id", &button.id);
        step.param_mut("button_label", button.text());
        step.confirm_mut(true);
        return baton;
    }

    if contains_any(&lower, CLICK_KEYWORDS) {
        let step = baton.step("remote_click", "ui_element");
        step.param_mut("selector", &normalized);
        step.confirm_mut(true);
        return baton;
    }

    if contains_any(&lower, OPEN_KEYWORDS) {
        if let Some(target) = extract_app_target(&normalized) {
            let step = baton.step("open_app", &target);
            step.param_mut("app", &target);
            return baton;
        }
        // No valid app target (e.g. only fillers) -> fall through to respond.
    }

    let step = baton.step("respond", "reply");
    step.param_mut("text", &normalized);
    baton
}

/// Apply a mid-stream correction such as `"420 nahi, 450 likho"`.
///
/// The last number in `correction` is the new value; the last number in
/// `original` that also appears in the baton is the old value. Every parameter,
/// the step target and the goal are rewritten, then the corrected baton is
/// appended to `learned_corrections`.
pub fn apply_self_correction(
    db: &VaultDb,
    original: &str,
    baton: &mut Baton,
    correction: &str,
) -> Result<(), String> {
    let original_numbers = numbers_in(&normalize_hinglish(original));
    let correction_numbers = numbers_in(correction);
    let blob = baton_blob(baton);

    let new_value = correction_numbers.last().cloned().unwrap_or_default();

    // Prefer a value that is actually present in the baton; the correction may
    // repeat the previous value ("450 nahi, 480 likho") even when `original`
    // predates it.
    let mut old_value = original_numbers
        .iter()
        .rev()
        .find(|number| blob.contains(number.as_str()))
        .cloned()
        .unwrap_or_default();

    if old_value.is_empty() {
        // The correction may repeat the previous value ("450 nahi, 480 likho")
        // even when `original` predates it.
        old_value = correction_numbers
            .iter()
            .rev()
            .filter(|number| *number != &new_value)
            .find(|number| blob.contains(number.as_str()))
            .cloned()
            .unwrap_or_default();
    }
    if old_value.is_empty() {
        old_value = original_numbers.last().cloned().unwrap_or_default();
    }

    if !old_value.is_empty()
        && old_value != new_value
        && baton_blob(baton).contains(old_value.as_str())
    {
        for step in baton.steps.iter_mut() {
            step.target = replace_number(&step.target, &old_value, &new_value);
            for value in step.parameters.values_mut() {
                *value = replace_number(value, &old_value, &new_value);
            }
        }
        baton.goal = replace_number(&baton.goal, &old_value, &new_value);
    }

    db.try_save_correction(correction, baton)
        .map_err(|err| format!("failed to store correction: {err}"))?;
    Ok(())
}
