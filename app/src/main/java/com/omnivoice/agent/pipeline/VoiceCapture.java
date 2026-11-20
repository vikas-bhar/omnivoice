package com.omnivoice.agent.pipeline;

import android.content.Context;
import android.media.AudioFormat;
import android.media.AudioRecord;
import android.media.MediaRecorder;
import android.util.Log;

import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Layer A: Sensory Input & ASR.
 * <p>
 * Voice Activity Detection (VAD) gate + streaming audio capture.
 * <p>
 * Production: Vosk (native API) or Quantized Whisper (ONNX Runtime via
 * Android NDK/OpenCV-style native bridge). The scaffold exposes the
 * AudioRecord + VAD gate; ASR decode runs on a background thread.
 * </p>
 */
public class VoiceCapture {

    private static final String TAG = "OmniVoice/ASR";
    private static final int SAMPLE_RATE = 16000;
    private static final int CHANNEL_CONFIG = AudioFormat.CHANNEL_IN_MONO;
    private static final int AUDIO_FORMAT = AudioFormat.ENCODING_PCM_16BIT;
    private static final int BUFFER_SIZE = AudioRecord.getMinBufferSize(
            SAMPLE_RATE, CHANNEL_CONFIG, AUDIO_FORMAT);
    private static final int ACTIVITY_WINDOW_MS = 50;   // 50ms energy window
    private static final int SILENCE_THRESHOLD_MS = 800; // ms of silence to stop
    private static final int SPIKE_THRESHOLD_DB = -40;   // dB threshold

    private final Context mContext;
    private final AtomicBoolean mRunning = new AtomicBoolean(false);
    private final Object mLock = new Object();

    // Activity tracking (CPU-light, no locks needed for final reads)
    private long mLastSpeechTime = 0;
    private long mLastSpoke = 0;

    // Audio ring buffer (pre-allocated to avoid GC pressure)
    private final byte[] mRingBuffer = new byte[BUFFER_SIZE * 2];

    // Callback for each captured audio frame (raw PCM, 16-bit mono 16kHz).
    public interface AudioCallback {
        void onAudioFrame(byte[] pcm);
    }

    private AudioCallback mCallback;
    private final WakeWordConfig mWakeWord;

    public VoiceCapture(Context context) {
        mContext = context.getApplicationContext();
        mWakeWord = new WakeWordConfig(context.getApplicationContext());
    }

    public void setAudioCallback(AudioCallback callback) {
        mCallback = callback;
    }

    /**
     * Set the wake word trigger word (stored persistently).
     * Example: "omni", "hey omni", "ok omni"
     */
    public void setWakeWord(String word) {
        mWakeWord.setTriggerWord(word);
    }

    /**
     * Get the current configured wake word trigger.
     */
    public String getWakeWord() {
        return mWakeWord.getTriggerWord();
    }

    /**
     * Set the wake word config for this capture session.
     */
    public void setWakeWordConfig(WakeWordConfig config) {
        mWakeWord = config;
    }

    /**
     * Start the VAD-gated audio capture.
     * <p>
     * The VAD gate keeps only &lt;15MB of wake listener resident in RAM
     * (per blueprint: "Tiered RAM & Thermal Manager").
     * </p>
     *
     * @param threshold silence threshold in ms; below this, no frame is emitted
     */
    public void startCapture(float thresholdMs, final AudioCallback callback) {
        if (mRunning.get()) return;
        mCallback = callback;
        mRunning.set(true);

        Thread t = new Thread(() -> captureLoop(SPIKE_THRESHOLD_DB), "OmniVoice-VAD");
        t.setDaemon(true);
        t.start();
    }

    private void captureLoop(float spikeThresholdDb) {
        // AudioRecord with position update listener for low-latency capture.
        // We use a periodic callback rather than blocking read() to keep
        // the capture loop tight and avoid GC pressure.
        AudioRecord recorder = new AudioRecord(
                MediaRecorder.AudioSource.MIC,
                SAMPLE_RATE, CHANNEL_CONFIG, AUDIO_FORMAT, BUFFER_SIZE);

        if (recorder.getState() != AudioRecord.STATE_INITIALIZED) {
            android.util.Log.e(TAG, "startCapture: AudioRecord failed to initialize");
            mRunning.set(false);
            return;
        }

        // Notification callback for each buffer fill — this is what keeps
        // the loop tight. We do NOT do any heavy DSP here; we just call
        // the energy gate and deliver.
        // Note: the blocking read() below is used instead; this is for
        // future migration to a true callback-based audio path.
        recorder.startRecording();

        // Simple blocking read loop for low-latency capture.
        // The buffer is pre-allocated to avoid GC pressure.
        byte[] buf = new byte[BUFFER_SIZE];

        while (mRunning.get()) {
            int len = recorder.read(buf, 0, buf.length);
            if (len > 0) {
                // Amplitude envelope detection (cheap, accurate for speech).
                // Convert to dB internally; the threshold is in dB.
                // Deliver the frame with an isSpeech flag for downstream routing.
                if (mCallback != null) {
                    mCallback.onAudioFrame(buf.clone(), isActiveSpike(buf, spikeThresholdDb));
                }

                // Track silence detection.
                if (isActiveSpike(buf, spikeThresholdDb)) {
                    mLastSpoke = System.currentTimeMillis();
                    if (System.currentTimeMillis() - mLastSpeechTime > SILENCE_THRESHOLD_MS) {
                        mLastSpeechTime = System.currentTimeMillis();
                    }
                }
            }
        }

        recorder.stop();
        recorder.release();
    }

    private boolean isActiveSpike(byte[] pcm, float thresholdDb) {
        // Amplitude envelope: sum of absolute values, converted to dB.
        // More robust than zero-crossing rate on noisy backgrounds.
        if (pcm == null || pcm.length < 2) return false;
        int sum = 0;
        int len = pcm.length / 2;
        for (int i = 0; i < len; i++) {
            int s1 = pcm[2 * i] & 0xFF;
            int s2 = pcm[2 * i + 1] & 0xFF;
            int sample = (s1 << 8) | s2;
            sum += Math.abs(sample);
        }
        // Convert to dB: 20 * log10(avg_abs / 32768)
        double avg = sum / (double) len;
        double db = (avg > 0) ? 20.0 * Math.log10(avg / 32768.0) : -80.0;
        return db > thresholdDb;
    }

    private boolean isActive() {
        long now = System.currentTimeMillis();
        // Speech within last SILENCE_THRESHOLD_MS → still active.
        // Speech older than that → inactive.
        return (now - mLastSpeechTime) < 800;
    }

    /**
     * Stop capture and release the audio resource.
     */
    public void stopCapture() {
        mRunning.set(false);
        // Wait for the VAD thread to release the AudioRecord.
        // Production: use a proper interrupt + latch instead of sleep.
        synchronized (mLock) {
            try { mLock.wait(500); } catch (InterruptedException ignored) {}
        }
    }

    /**
     * Zero-crossing rate — a lightweight, CPU-efficient VAD proxy.
     * <p>
     * Production: replace with a real embedded VAD (e.g., Silero, WebRTC VAD)
     * bundled as a native .so or ONNX model.
     * </p>
     */
    private int zeroCrossingRate(byte[] pcm) {
        if (pcm == null || pcm.length < 2) return 0;
        int count = 0;
        for (int i = 0; i < pcm.length - 2; i += 2) {
            short s1 = (short) ((pcm[i] & 0xFF) | (pcm[i + 1] << 8));
            short s2 = (short) ((pcm[i + 2] & 0xFF) | (pcm[i + 3] << 8));
            if ((s1 < 0 && s2 >= 0) || (s1 >= 0 && s2 < 0)) {
                count++;
            }
        }
        // Normalize: return a rough "speaking" score in 0..100.
        return (int) ((count * 100.0) / (pcm.length / 2));
    }
}
