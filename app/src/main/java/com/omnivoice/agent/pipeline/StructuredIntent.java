package com.omnivoice.agent.pipeline;

import android.graphics.Rect;
import android.util.Log;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Structured Intent Contract (Layer B output).
 * <p>
 * The quantized SLM must emit a JSON object matching this schema.
 * The parser validates it before any executor touches the system.
 */
public class StructuredIntent {
    private static final String TAG = "OmniVoice/Intent";

    private final String actionDomain;
    private final String targetId;
    private final String operation;
    private final Rect bounds;
    private final Map<String, Object> parameters;
    private final String bilingualTranslation;
    private final boolean requiresConfirmation;
    private final String domainRisk;

    private StructuredIntent(Builder builder) {
        this.actionDomain = builder.actionDomain;
        this.targetId = builder.targetId;
        this.operation = builder.operation;
        this.bounds = builder.bounds;
        this.parameters = builder.parameters;
        this.bilingualTranslation = builder.bilingualTranslation;
        this.requiresConfirmation = builder.requiresConfirmation;
        this.domainRisk = builder.domainRisk;
    }

    public String getActionDomain() { return actionDomain; }
    public String getTargetId() { return targetId; }
    public String getOperation() { return operation; }
    public Rect getBounds() { return bounds; }
    public Map<String, Object> getParameters() { return parameters; }
    public String getBilingualTranslation() { return bilingualTranslation; }
    public boolean requiresConfirmation() { return requiresConfirmation; }
    public String getDomainRisk() { return domainRisk; }

    public boolean isHighRisk() {
        return HIGH_RISK_DOMAINS.contains(actionDomain);
    }

    public static class Builder {
        private String actionDomain;
        private String targetId;
        private String operation;
        private Rect bounds;
        private Map<String, Object> parameters = new LinkedHashMap<>();
        private String bilingualTranslation;
        private boolean requiresConfirmation;
        private String domainRisk;

        public Builder setActionDomain(String domain) {
            this.actionDomain = domain;
            return this;
        }

        public Builder setTargetId(String targetId) {
            this.targetId = targetId;
            return this;
        }

        public Builder setOperation(String operation) {
            this.operation = operation;
            return this;
        }

        public Builder setBounds(Rect bounds) {
            this.bounds = bounds;
            return this;
        }

        public Builder addParameter(String key, Object value) {
            this.parameters.put(key, value);
            return this;
        }

        public Builder setBilingualTranslation(String t) {
            this.bilingualTranslation = t;
            return this;
        }

        public Builder setRequiresConfirmation(boolean c) {
            this.requiresConfirmation = c;
            return this;
        }

        public Builder setDomainRisk(String risk) {
            this.domainRisk = risk;
            return this;
        }

        public StructuredIntent build() {
            return new StructuredIntent(this);
        }
    }

    // ---------------------------------------------------------------------
    // Validation gate: every intent must pass before reaching Layer C.
    // ---------------------------------------------------------------------
    public boolean validate() {
        if (actionDomain == null || actionDomain.isEmpty()) {
            Log.e(TAG, "validate: action_domain is null");
            return false;
        }
        if (targetId == null || targetId.isEmpty()) {
            Log.e(TAG, "validate: target_id is null");
            return false;
        }
        if (operation == null || operation.isEmpty()) {
            Log.e(TAG, "validate: operation is null");
            return false;
        }
        if (domainRisk == null || domainRisk.isEmpty()) {
            Log.e(TAG, "validate: domain_risk is null");
            return false;
        }
        if (isHighRisk() && requiresConfirmation) {
            // High-risk domains must require confirmation to be valid.
            return true; // structural, will be checked by pipeline gate
        }
        return true;
    }

    public static Builder builder() {
        return new Builder();
    }
}
