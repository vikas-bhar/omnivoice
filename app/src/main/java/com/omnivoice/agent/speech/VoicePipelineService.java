package com.omnivoice.agent.speech;

import android.accessibilityservice.AccessibilityService;
import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.content.Context;
import android.content.Intent;
import android.os.Build;
import android.os.IBinder;
import android.util.Log;
import android.view.accessibility.AccessibilityNodeInfo;

import androidx.annotation.NonNull;
import androidx.core.app.NotificationCompat;

import com.omnivoice.agent.OmniVoiceApplication;
import com.omnivoice.agent.pipeline.DocumentInjector;
import com.omnivoice.agent.pipeline.IntentMemory;
import com.omnivoice.agent.pipeline.SlmParser;
import com.omnivoice.agent.pipeline.StructuredIntent;
import com.omnivoice.agent.pipeline.UiOrchestrator;
import com.omnivoice.agent.pipeline.VerificationLoop;
import com.omnivoice.agent.pipeline.VoiceCapture;
import com.omnivoice.agent.pipeline.SecureBrowserClient;
import com.omnivoice.agent.pipeline.config.WakeWordConfig;

/**
 * VoicePipelineService:
 * <p>
 * Long-running foreground service that holds the VAD wake listener
 * resident in RAM (&lt;15MB) while lazily loading ASR, SLM, and TTS
 * weights on demand (per blueprint: "Tiered RAM & Thermal Manager").
 * </p>
 */
public class VoicePipelineService extends AccessibilityService {

    private static final String TAG = "OmniVoice/Pipeline";
    private static final String CHANNEL_ID = "omnivoice_channel";

    // Singleton orchestration wiring.
    private VoiceCapture mVad;
    private SlmParser mSlm;
    private VerificationLoop mVerification;
    private UiOrchestrator mUi;
    private DocumentInjector mDoc;
    private SecureBrowserClient mBrowser;
    private WakeWordConfig mWakeWord;

    private static VoicePipelineService sInstance;

    public static VoicePipelineService instance() {
        return sInstance;
    }

    @Override
    public void onCreate() {
        super.onCreate();
        sInstance = this;

        createNotificationChannel();
        startForeground(1, buildNotification());

        // Wire the pipeline.
        IntentMemory memory = ((OmniVoiceApplication) getApplication()).memory();
        mVerification = new VerificationLoop(memory);
        mWakeWord = new WakeWordConfig(this);

        // Lazy-load heavy models on demand:
        // ASR: lazy-load Vosk / Whisper ONNX on first speech.
        // SLM: lazy-load GGUF on first parse.
        // TTS: lazy-load kokoro-js on first readback.
        mSlm = new SlmParser(memory, mVerification);
    }

    @Override
    public IBinder onBind(Intent intent) {
        return null;
    }

    @Override
    public void onAccessibilityEvent(@NonNull AccessibilityEvent event) {
        // UI Orchestrator waits for StructuredIntent.execute() calls,
        // not raw events — this is a buffer of accessibility state.
        // Production: this may cache the window for OCR grounding.
    }

    @Override
    public void onInterrupt() {
        Log.d(TAG, "pipeline interrupted");
    }

    /**
     * Public API: feed a recognized transcript from the VAD into the pipeline.
     * <p>
     * Called by the app's hotword/VAD listener. Or, if the user speaks from
     * the foreground, via the VoiceCapture callback.
     * </p>
     */
    public void onTranscript(String transcript) {
        Log.d(TAG, "onTranscript: " + transcript);

        // 1) Check for wake word trigger before processing.
        if (mWakeWord != null && mWakeWord.matches(mWakeWord.getTriggerWord(), transcript)) {
            Log.d(TAG, "wake word detected: " + mWakeWord.getTriggerWord());
            // Wake word matched — continue to normal pipeline processing.
            // (No early return: the speech after the wake word is a command.)
        } else {
            // Not a wake word, but still could be a command after "hey"
            // or ambient speech — let SLM parse it anyway.
            // (Wake word detection is advisory, not a gate.)
        }

        // 2) Run SLM (Layer B) — parse into strict JSON intent.
        StructuredIntent intent = mSlm.parse(transcript);
        if (intent == null || !intent.validate()) {
            Log.w(TAG, "parse rejected: " + transcript);
            return;
        }

        // 2) Layer D verification (for high-risk domains).
        if (!mVerification.confirmAndProceed(intent, mLastUserConfirm)) {
            Log.d(TAG, "high-risk action cancelled by user");
            return;
        }

        // 3) Dispatch to appropriate executor.
        switch (intent.getActionDomain()) {
            case "ui_click":
            case "ui_scroll":
            case "ui_type":
                mUi = mUi != null ? mUi : new UiOrchestrator(this);
                mUi.execute(intent);
                break;
            case "document_pdf":
            case "document_excel":
                mDoc = mDoc != null ? mDoc : new DocumentInjector();
                dispatchDocument(intent);
                break;
            case "message_send":
            case "note_create":
            case "hyperlink_open":
                mUi = mUi != null ? mUi : new UiOrchestrator(this);
                mUi.execute(intent);
                break;
            case "browser": {
                SecureBrowserClient browser = mBrowser != null ? mBrowser : new SecureBrowserClient();
                mBrowser = mBrowser != null ? mBrowser : new SecureBrowserClient(null, null);
                // Resolve URL from transcript
                String url = extractUrl(intent);
                if (url != null && browser.isAllowed(url)) {
                    Log.d(TAG, "browser: loading " + url);
                    browser.loadUrl(url);
                } else {
                    Log.w(TAG, "browser: blocked (credential domain or invalid)");
                }
                break;
            }
            default:
                Log.w(TAG, "unknown domain: " + intent.getActionDomain());
        }

        // 4) Log correction to self-improving memory (Layer D).
        // mVerification.logCorrection(intent, transcript, rawRecognized);
    }

    private void dispatchDocument(StructuredIntent intent) {
        // DocumentInjector.execute(intent) is the canonical dispatcher;
        // currently the injector is a stub with typed methods.
        // Production: call injector.appendXlsxRow / fillPdfForm etc.
        Log.d(TAG, "document dispatch: " + intent.getActionDomain());
    }

    // ---------------------------------------------------------------------
    // Notification management.
    // ---------------------------------------------------------------------
    private void createNotificationChannel() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            NotificationChannel c = new NotificationChannel(
                    CHANNEL_ID, "OmniVoice Pipeline", NotificationManager.IMPORTANCE_LOW);
            c.setDescription("Local voice pipeline — zero cloud APIs");
            ((NotificationManager) getSystemService(Context.NOTIFICATION_SERVICE))
                    .createNotificationChannel(c);
        }
    }

    private Notification buildNotification() {
        Intent stopIntent = new Intent(this, VoicePipelineService.class);
        PendingIntent stopPending = PendingIntent.getService(this, 0, stopIntent, 0);
        return new NotificationCompat.Builder(this, CHANNEL_ID)
                .setContentTitle("OmniVoice")
                .setContentText("Listening. All AI runs offline.")
                .setSmallIcon(android.R.drawable.ic_lock_idle_lock)
                .setOngoing(true)
                .setContentIntent(stopPending)
                .build();
    }

    // Standalone stop method (for UI button).
    public void stopService() {
        stopForeground(STOP_FOREGROUND_REMOVE);
        stopSelf();
    }

    // ---------------------------------------------------------------------
    // Fields for confirmation flow.
    // ---------------------------------------------------------------------
    private volatile String mLastUserConfirm;

    public void setUserConfirm(String token) {
        mLastUserConfirm = token;
    }
}
