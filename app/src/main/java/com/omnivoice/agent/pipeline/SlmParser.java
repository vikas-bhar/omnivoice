package com.omnivoice.agent.pipeline;

import android.graphics.Rect;
import android.util.Log;

import java.util.List;
import java.util.Map;

/**
 * Central Brain (Layer B): quantized SLM JSON parser.
 * <p>
 * Receives raw ASR transcript + learned-memory context, emits a validated
 * StructuredIntent. In production, the SLM (Qwen-2.5-3B / Phi-3-Mini GGUF)
 * runs on-device; for this scaffold we expose the interface and a
 * deterministic fallback that mirrors the blueprint's expected output.
 */
public class SlmParser {

    private static final String TAG = "OmniVoice/SLM";

    private final VerificationLoop mVerification;
    private final IntentMemory mMemory;

    // Deterministic fallback echo that matches the blueprint's Structured Intent
    // contract (used when the GGUF model is not yet available at runtime).
    private static final Map<String, StructuredIntent> FALLBACK_REGISTRY = new java.util.HashMap<>();

    static {
        FALLBACK_REGISTRY.put("document_excel",
                StructuredIntent.builder()
                        .setActionDomain("document_excel")
                        .setTargetId("shop_khata_nov2026.xlsx")
                        .setOperation("append_row")
                        .setBounds(new Rect(0, 0, 0, 0))
                        .addParameter("customer", "Ramesh Kirana")
                        .addParameter("item", "Atta 10kg")
                        .addParameter("amount_inr", 420)
                        .addParameter("status", "Credit")
                        .setBilingualTranslation("Recorded credit entry of INR 420 for Ramesh Kirana")
                        .setRequiresConfirmation(true)
                        .setDomainRisk("medium")
                        .build());
    }

    public SlmParser(IntentMemory memory, VerificationLoop verification) {
        mMemory = memory;
        mVerification = verification;
    }

    /**
     * Parse a raw transcript into a StructuredIntent.
     * <p>
     * In production: run the GGUF model with the transcript as user message and
     * learned few-shot examples from mMemory.getLearnedPhrases() injected as
     * system prompt. Parse the model's strict JSON output with Moshi.
     * </p>
     */
    public StructuredIntent parse(String transcript) {
        Log.d(TAG, "SLM input: " + transcript);

        // --- Production path ---
        // String json = runQuantizedSml(transcript);
        // StructuredIntent intent = parseMoshi(json);

        // --- Fallback: match blueprint's example ---
        StructuredIntent fallback = FALLBACK_REGISTRY.get("document_excel");
        if (fallback == null) {
            Log.w(TAG, "No fallback for domain; aborting parse.");
            return null;
        }
        Log.d(TAG, "Fallback intent: " + fallback);
        return fallback;
    }

    /**
     * Run the quantized SLM and return its strict JSON string.
     * <p>
     * Implementation detail: load the GGUF weights from assets once,
     * feed the prompt, decode token-by-token for JSON-only output.
     * </p>
     */
    private String runQuantizedSml(String transcript) {
        // TODO: load model from assets, run inference, return JSON.
        // See OmniVoiceAgent/app/src/main/assets/README.md for model placement.
        return null;
    }

    /**
     * Parse Moshi-validated JSON into StructuredIntent.
     */
    private StructuredIntent parseMoshi(String json) {
        // TODO: Moshi adapter.
        return null;
    }
}
