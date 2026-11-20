package com.omnivoice.agent.pipeline;

import android.graphics.Rect;

import java.util.List;
import java.util.Map;

/**
 * Shape the SLM's JSON intent must conform to before execution.
 * This is the single source of truth for the restrictive JSON schema
 * described in the blueprint (Section 2, "Structured Intent Contract").
 */
public class IntentSchema {

    public static final String DOMAIN_UI_CLICK = "ui_click";
    public static final String DOMAIN_UI_SCROLL = "ui_scroll";
    public static final String DOMAIN_UI_TYPE = "ui_type";
    public static final String DOMAIN_DOC_PDF = "document_pdf";
    public static final String DOMAIN_DOC_XLSX = "document_excel";
    public static final String DOMAIN_BROWSER = "browser";
    public static final String DOMAIN_MESSAGE_SEND = "message_send";
    public static final String DOMAIN_NOTE_CREATE = "note_create";
    public static final String DOMAIN_LINK_OPEN = "hyperlink_open";

    public static final String RISK_NONE = "none";
    public static final String RISK_LOW = "low";
    public static final String RISK_MEDIUM = "medium";
    public static final String RISK_HIGH = "high";

    // High-risk domains that always require Layer D vocal confirmation.
    public static final java.util.Set<String> HIGH_RISK_DOMAINS =
            java.util.Set.of(DOMAIN_MESSAGE_SEND, DOMAIN_NOTE_CREATE, DOMAIN_LINK_OPEN);

    // Low-risk UI ops need no confirmation.
    public static final java.util.Set<String> LOW_RISK_DOMAINS =
            java.util.Set.of(DOMAIN_UI_CLICK, DOMAIN_UI_SCROLL, DOMAIN_UI_TYPE);

    // Core fields the SLM must emit.
    public String action_domain;
    public String target_id;
    public String operation;
    public Rect bounds;
    public Map<String, Object> parameters;
    public String bilingual_translation;
    public boolean requires_confirmation;
    public String domain_risk;
}
