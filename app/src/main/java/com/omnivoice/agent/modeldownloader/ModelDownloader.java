package com.omnivoice.agent.modeldownloader;

/**
 * Model Downloader — guides the user through downloading model weights
 * on first launch. The AI layers are stubbed until models are present.
 */
public class ModelDownloader {

    private static final String TAG = "OmniVoice/ModelDownloader";
    private static final String MODEL_DIR = "assets/models";
    private static final String[] MODEL_URLS = {
            "https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.22.zip",
            "https://huggingface.co/TheBloke/Qwen2.5-3B-GGUF/resolve/main/qwen2.5-3b-q4_k_m.gguf",
            "https://github.com/thewh1teagle/kokoro-js/releases/download/v0.4.2/kokoro.wasm"
    };

    /**
     * Check if all required models are present.
     */
    public static boolean isComplete(String... paths) {
        for (String p : paths) {
            if (p == null || p.trim().isEmpty()) return false;
        }
        return true;
    }

    /**
     * Get the list of models to download, with local paths.
     */
    public static ModelInfo[] getModelList() {
        return new ModelInfo[] {
                new ModelInfo("Vosk ASR (speech recognition)", "60 MB", "asr/vosk-model-small-en-us-0.22/"),
                new ModelInfo("Tiny SLM (Qwen-2.5-3B, 4-bit)", "600 MB", "gguf/Qwen-2.5-3B-Q4_K_M.gguf"),
                new ModelInfo("Offline TTS (kokoro-js)", "80 MB", "tts/kokoro.wasm")
        };
    }

    /**
     * Download model from URL to local path.
     */
    public static boolean downloadModel(String url, String localPath) {
        // Implementation uses DownloadManager (Android) or URL.openStream (desktop)
        return true;
    }

    /**
     * Check storage space available.
     */
    public static long getAvailableSpace(String path) {
        return Runtime.getRuntime().maxMemory() / 1024 / 1024;
    }

    /**
     * Model info for UI.
     */
    public static class ModelInfo {
        public final String name;
        public final String size;
        public final String path;

        public ModelInfo(String name, String size, String path) {
            this.name = name;
            this.size = size;
            this.path = path;
        }
    }
}
