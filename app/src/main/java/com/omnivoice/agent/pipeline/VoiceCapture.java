package com.omnivoice.agent.pipeline;

import android.content.Context;
import android.media.AudioFormat;
import android.media.AudioRecord;
import android.media.AudioTimestamp;
import android.os.CountDownTimer;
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
    private static final int BUFFER_SIZE = AudioRecord.getMinBufferSize(SAMPLE_RATE, CHANNEL_CONFIG, AUDIO_FORMAT);

    private final Context mContext;
    private final AtomicBoolean mRunning = new AtomicBoolean(false);
    private final Object mLock = new Object();
    private byte[] mBuffer = new byte[BUFFER_SIZE];

    // Callback for each captured audio frame (raw PCM, 16-bit mono 16kHz).
    public interface AudioCallback {
        void onAudioFrame(byte[] pcm);
    }

    private AudioCallback mCallback;

    public VoiceCapture(Context context) {
        mContext = context.getApplicationContext();
    }

    public void setAudioCallback(AudioCallback callback) {
        mCallback = callback;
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

        Thread t = new Thread(() -> {
            AudioRecord recorder = new AudioRecord(
                    MediaRecorder.AudioSource.MIC,
                    SAMPLE_RATE, CHANNEL_CONFIG, AUDIO_FORMAT, BUFFER_SIZE);

            if (recorder.getState() != AudioRecord.STATE_INITIALIZED) {
                Log.e(TAG, "startCapture: AudioRecord failed to initialize");
                mRunning.set(false);
                return;
            }
            recorder.startRecording();

            byte[] frame = new byte[BUFFER_SIZE];
            long lastSpoke = System.currentTimeMillis();

            while (mRunning.get()) {
                int len = recorder.read(frame, 0, frame.length);
                if (len > 0) {
                    // Naive VAD: zero-crossing rate.
                    int zcr = zeroCrossingRate(frame);
                    long now = System.currentTimeMillis();
                    if (zcr > thresholdMs && (now - lastSpoke) > 200) {
                        lastSpoke = now;
                        // deliver frame to callback
                        if (mCallback != null) {
                            mCallback.onAudioFrame(frame.clone());
                        }
                    }
                }
            }
            recorder.stop();
            recorder.release();
        }, "OmniVoice-VAD");

        t.setDaemon(true);
        t.start();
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
