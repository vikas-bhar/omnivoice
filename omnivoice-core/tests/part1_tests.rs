//! Part 1 acceptance tests: governor, vault alias resolution, Hinglish
//! parsing, and mid-stream self-correction with SQLite persistence.

use omnivoice_core::{
    apply_self_correction, compute_k, normalize_hinglish, parse_hinglish_to_baton, Baton,
    MemoryGovernor, StageSpec, UiNode, VaultDb,
};

#[test]
fn governor_admits_on_4gb_and_6gb_profiles_and_rejects_tight() {
    // 4 GB profile: 4096 - 512 OS - 1024 runtime - 256 pinned - 256 margin
    let budget_4gb = MemoryGovernor::stage_budget(4096, 512, 1024, 256, 256);
    assert_eq!(budget_4gb, 2048);

    // 6 GB profile leaves 4096 MB.
    let budget_6gb = MemoryGovernor::stage_budget(6144, 512, 1024, 256, 256);
    assert_eq!(budget_6gb, 4096);

    // Comfortable on both.
    let asr = StageSpec::new("asr", 1200, 0, 512, 128, 64);
    assert_eq!(asr.total_mb(), 1904);
    assert!(MemoryGovernor::admit(&asr, budget_4gb).is_ok());
    assert!(MemoryGovernor::admit(&asr, budget_6gb).is_ok());

    // Does not fit the 4 GB profile but fits the 6 GB one.
    let tts = StageSpec::new("tts", 2000, 0, 1024, 512, 128);
    assert_eq!(tts.total_mb(), 3664);
    assert_eq!(
        MemoryGovernor::admit(&tts, budget_4gb).unwrap_err(),
        "BudgetExceeded"
    );
    assert!(MemoryGovernor::admit(&tts, budget_6gb).is_ok());

    // And the combined entry point agrees.
    assert!(MemoryGovernor::admit_for_machine(&asr, 4096, 512, 1024, 256, 256).is_ok());
}

#[test]
fn compute_k_floors_at_one_and_scales_with_ram() {
    // Floor: never below 1, even when nothing fits.
    assert_eq!(compute_k(0, 2048, 4), 1);
    assert_eq!(compute_k(1024, 2048, 4), 1);
    assert_eq!(compute_k(2048, 2048, 4), 1);

    // One replica per 2 GB of headroom.
    assert_eq!(compute_k(4096, 2048, 4), 2);
    assert_eq!(compute_k(8192, 2048, 4), 4);

    // 8-16 GB laptops scale up further (1 GB specialists).
    assert_eq!(compute_k(8192, 1024, 8), 8);
    assert_eq!(compute_k(16384, 1024, 8), 8);

    // Always capped.
    assert_eq!(compute_k(65_536, 256, 4), 4);
}

#[test]
fn resolve_aliases_replaces_local_aliases() {
    let db = VaultDb::in_memory().unwrap();

    let (resolved, matched) = db.resolve_aliases("I paid to shop gst today");
    assert_eq!(resolved, "I paid to 29ABCDE1234F1Z5 today");
    assert_eq!(matched, vec!["shop gst".to_string()]);

    // Multiple aliases in one utterance, longest-first, case-insensitive.
    let (resolved, matched) = db.resolve_aliases("Send UPI to my upi for shop address");
    assert_eq!(resolved, "Send UPI to kirana@okaxis for 14 Main Bazaar");
    assert_eq!(matched.len(), 2);
    assert!(matched.contains(&"my upi".to_string()));
    assert!(matched.contains(&"shop address".to_string()));

    // Whole-token matching: must not fire inside a longer word.
    let (resolved, matched) = db.resolve_aliases("the gstn is not shop gstn");
    assert_eq!(resolved, "the gstn is not shop gstn");
    assert!(matched.is_empty());

    // Unknown text passes through untouched.
    let (resolved, matched) = db.resolve_aliases("nothing to see here");
    assert_eq!(resolved, "nothing to see here");
    assert!(matched.is_empty());
}

#[test]
fn normalize_hinglish_converts_numbers_and_drops_fillers() {
    assert_eq!(normalize_hinglish("char sau bees"), "420");
    assert_eq!(normalize_hinglish("ek sau"), "100");
    assert_eq!(normalize_hinglish("do sau"), "200");
    assert_eq!(normalize_hinglish("paanch sau"), "500");
    assert_eq!(normalize_hinglish("ek hazaar"), "1000");
    assert_eq!(normalize_hinglish("paanch hazaar"), "5000");

    assert_eq!(
        normalize_hinglish("haan bhai ek minute baad karo"),
        "baad karo"
    );
    assert_eq!(
        normalize_hinglish("  ek   sau ka udhaar  "),
        "100 ka udhaar"
    );
    assert_eq!(normalize_hinglish("already 420 stays"), "already 420 stays");
}

#[test]
fn parse_hinglish_to_baton_produces_a_valid_baton() {
    let db = VaultDb::in_memory().unwrap();

    let baton = parse_hinglish_to_baton(&db, "char sau bees ka udhaar likho", &[]);
    assert_eq!(baton.version, 1);
    assert_eq!(baton.token_budget, 1024);
    assert_eq!(baton.steps.len(), 1);
    assert_eq!(baton.steps[0].action_domain, "document_excel");
    assert_eq!(baton.steps[0].target, "khata");
    assert_eq!(
        baton.steps[0].parameters.get("amount").map(String::as_str),
        Some("420")
    );
    assert!(baton.steps[0].requires_confirmation);
    assert_eq!(baton.steps[0].id, "s1");
    assert!(baton.validate().is_ok());

    // Alias resolution happens before parsing, so the real value lands in the
    // baton and the parameters.
    let with_alias = parse_hinglish_to_baton(&db, "shop gst ka udhaar likho", &[]);
    assert!(with_alias.goal.contains("29ABCDE1234F1Z5"));
    assert_eq!(with_alias.steps[0].action_domain, "document_excel");
}

#[test]
fn parse_hinglish_routes_other_intents() {
    let db = VaultDb::in_memory().unwrap();

    let explain = parse_hinglish_to_baton(&db, "kya likha hai yeh screen", &[]);
    assert_eq!(explain.steps[0].action_domain, "explain_screen");

    let app = parse_hinglish_to_baton(&db, "game kholo", &[]);
    assert_eq!(app.steps[0].action_domain, "open_app");
    assert_eq!(app.steps[0].target, "game");
    assert!(!app.steps[0].requires_confirmation);

    let pdf = parse_hinglish_to_baton(&db, "pdf file kholo", &[]);
    assert_eq!(pdf.steps[0].action_domain, "document_pdf");
    assert!(pdf.steps[0].requires_confirmation);

    let news = parse_hinglish_to_baton(&db, "aaj ki news batao", &[]);
    assert_eq!(news.steps[0].action_domain, "news_brief");

    let undo = parse_hinglish_to_baton(&db, "undo karo", &[]);
    assert_eq!(undo.steps[0].action_domain, "undo");

    let buttons = vec![UiNode::new("confirm", "Confirm")];
    let click = parse_hinglish_to_baton(&db, "click confirm", &buttons);
    assert_eq!(click.steps[0].action_domain, "remote_click");
    assert_eq!(click.steps[0].target, "confirm");
    assert!(click.steps[0].requires_confirmation);

    // Unknown input still yields a usable, validated baton.
    let fallback = parse_hinglish_to_baton(&db, "hello there", &[]);
    assert_eq!(fallback.steps[0].action_domain, "respond");
    assert!(fallback.validate().is_ok());
}

#[test]
fn open_app_target_strips_trailing_app_word() {
    let db = VaultDb::in_memory().unwrap();

    let trailing = parse_hinglish_to_baton(&db, "notes app kholo", &[]);
    assert_eq!(trailing.steps[0].action_domain, "open_app");
    assert_eq!(trailing.steps[0].target, "notes");
    assert_eq!(
        trailing.steps[0].parameters.get("app").map(String::as_str),
        Some("notes")
    );

    // The opener at the front must not swallow the app name either.
    let leading = parse_hinglish_to_baton(&db, "open notes app", &[]);
    assert_eq!(leading.steps[0].action_domain, "open_app");
    assert_eq!(leading.steps[0].target, "notes");
}

#[test]
fn open_app_never_extracts_filler_as_target() {
    let db = VaultDb::in_memory().unwrap();

    // Filler verbs/particles must never become the open_app target.
    for cmd in ["open karo", "kholo karo", "karo kholo"] {
        let baton = parse_hinglish_to_baton(&db, cmd, &[]);
        assert_ne!(
            baton.steps[0].action_domain, "open_app",
            "filler-only command should not open an app: {cmd}"
        );
    }

    // A real app with a trailing filler keeps the real app, lowercased.
    let music = parse_hinglish_to_baton(&db, "open music karo", &[]);
    assert_eq!(music.steps[0].action_domain, "open_app");
    assert_eq!(music.steps[0].target, "music");

    // "WhatsApp" must not be truncated to "Whats" or keep its capital.
    let whatsapp = parse_hinglish_to_baton(&db, "WhatsApp kholo", &[]);
    assert_eq!(whatsapp.steps[0].action_domain, "open_app");
    assert_eq!(whatsapp.steps[0].target, "whatsapp");

    // A delegation compound is not turned into a bogus open_app target.
    let compound = parse_hinglish_to_baton(&db, "open karo and type hello", &[]);
    assert_ne!(compound.steps[0].action_domain, "open_app");
}

#[test]
fn apply_self_correction_updates_and_persists_to_sqlite() {
    let db = VaultDb::in_memory().unwrap();
    let original = "char sau bees ka udhaar likho";
    let mut baton = parse_hinglish_to_baton(&db, original, &[]);

    assert_eq!(
        baton.steps[0].parameters.get("amount").map(String::as_str),
        Some("420")
    );

    apply_self_correction(&db, original, &mut baton, "420 nahi, 450 likho").unwrap();

    assert_eq!(
        baton.steps[0].parameters.get("amount").map(String::as_str),
        Some("450")
    );
    assert!(baton.goal.contains("450"));
    assert!(!baton.goal.contains("420"));
    assert!(baton.validate().is_ok());

    // Persisted: one correction, retrievable and deserialisable.
    let recent = db.recent_corrections(10);
    assert_eq!(recent.len(), 1);
    assert!(recent[0].0.contains("450"));
    assert!(recent[0].1.contains("450"));

    let stored: Baton = serde_json::from_str(&recent[0].1).unwrap();
    assert_eq!(
        stored.steps[0].parameters.get("amount").map(String::as_str),
        Some("450")
    );

    // Limit and ordering: newest first.
    apply_self_correction(&db, original, &mut baton, "450 nahi, 480 likho").unwrap();
    assert_eq!(
        baton.steps[0].parameters.get("amount").map(String::as_str),
        Some("480")
    );
    let recent = db.recent_corrections(1);
    assert_eq!(recent.len(), 1);
    assert!(recent[0].0.contains("480"));
    assert!(db.recent_corrections(0).is_empty());
}

#[test]
fn vault_seeds_and_news_cache_work() {
    let db = VaultDb::in_memory().unwrap();

    let (resolved, _) = db.resolve_aliases("shop gst");
    assert_eq!(resolved, "29ABCDE1234F1Z5");

    db.upsert_news("india", "markets closed", 60).unwrap();
    let active = db.get_active_news("india").unwrap().unwrap();
    assert_eq!(active.summary, "markets closed");
    assert!(active.is_valid(0));

    // Expired entries are invisible.
    db.upsert_news("sports", "match postponed", 0).unwrap();
    assert!(db.get_active_news("sports").unwrap().is_none());
    assert!(db
        .active_news()
        .unwrap()
        .iter()
        .all(|n| n.topic != "sports"));

    // Upsert replaces rather than duplicates.
    db.upsert_news("india", "markets closed early", 60).unwrap();
    assert_eq!(db.active_news().unwrap().len(), 1);
    assert_eq!(
        db.get_active_news("india").unwrap().unwrap().summary,
        "markets closed early"
    );
}
