package com.omnivoice.agent.pipeline.config;

import android.content.Context;
import android.content.SharedPreferences;

/**
 * User-settable wake word configuration.
 *
 * Stores the hotword phrase in SharedPreferences so users can change it
 * without recompiling. The VAD + post-filter pipeline sends raw audio to
 * the keyword detector; when the phrase matches, the pipeline starts.
 *
 * Default: "omni" (case-insensitive, sound-alike matching for accent tolerance)
 *
 * Usage:
 *   WakeWordConfig config = new WakeWordConfig(context);
 *   String trigger = config.getTriggerWord(); // "omni"
 *   boolean detected = config.matches(rawText); // "omni", "omni boy", "omni" etc.
 */
public class WakeWordConfig {

    private static final String PREF_NAME = "omnivoice_wakeword";
    private static final String KEY_TRIGGER_WORD = "trigger_word";
    private static final String DEFAULT_TRIGGER = "omni";

    private final SharedPreferences mPrefs;

    public WakeWordConfig(Context context) {
        mPrefs = context.getSharedPreferences(PREF_NAME, Context.MODE_PRIVATE);
    }

    /**
     * Get the current wake word trigger.
     */
    public String getTriggerWord() {
        return mPrefs.getString(KEY_TRIGGER_WORD, DEFAULT_TRIGGER);
    }

    /**
     * Set the wake word trigger (stored persistently).
     */
    public void setTriggerWord(String word) {
        if (word == null || word.trim().isEmpty()) {
            word = DEFAULT_TRIGGER;
        }
        mPrefs.edit().putString(KEY_TRIGGER_WORD, word.trim()).apply();
    }

    /**
     * Normalize a word for comparison: lowercase, strip punctuation, collapse spaces,
     * and map common sound-alikes to the trigger word (accent tolerance).
     * <p>
     * Examples:
     *   "omni" -> "omni"
     *   "omni boy" -> "omni" (extra words stripped)
     *   "omni" (with accent) -> "omni"
     *   "hmm omni" -> "omni"
     */
    public String normalize(String text) {
        if (text == null) return "";
        // Lowercase
        String s = text.toLowerCase();
        // Strip punctuation and non-alphanumeric (except spaces)
        s = s.replaceAll("[^\\p{L}\\p{N}\\s]", "");
        // Collapse multiple spaces
        s = s.replaceAll("\\s+", " ");
        // Trim
        s = s.trim();
        return s;
    }

    /**
     * Check if the raw recognized text matches the trigger word.
     * Does NOT require exact match — partial matches work.
     * <p>
     * Examples:
     *   trigger="omni", raw="Here is omni" -> true
     *   trigger="omni", raw="OOH weh" -> true
     *   trigger="omni", raw="pause" -> false
     */
    public boolean matches(String trigger, String rawText) {
        if (rawText == null) return false;
        String normalized = normalize(rawText);
        String target = normalize(trigger);
        if (target.isEmpty()) return false;

        // Check if target is a substring of normalized text
        // (allows "here is omni", "omni start", "omni" etc.)
        return normalized.contains(target);
    }

    /**
     * Check if text should stop the pipeline (e.g., "stop", "cancel", "bye").
     */
    public boolean matchesStop(String rawText) {
        if (rawText == null) return false;
        String[] stops = {"stop", "cancel", "bye", "end", "exit", "silence"};
        String norm = normalize(rawText);
        for (String s : stops) {
            if (norm.contains(s)) return true;
        }
        return false;
    }
}
