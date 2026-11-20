# OmniVoice Agent — Ready-to-Run Package

## What you get

A complete, ready-to-run OmniVoice Agent package for Android. The app
launches automatically and shows a **model download guide** — you download
the model weights, and the AI pipeline activates.

## Download

```
release/ready-to-run/
├── app/
│   └── src/main/
│       ├── assets/
│       │   └── models/
│       │       ├── README.md
│       │       ├── gguf/          (place Qwen-2.5-3B-Q4_K_M.gguf here)
│       │       ├── asr/           (place vosk-model-small-en-us-0.22 here)
│       │       └── tts/           (place kokoro.wasm here)
│       └── java/
│           ├── com/omnivoice/agent/...
│           └── com/omnivoice/agent/modeldownloader/ (ModelDownloader)
├── app/src/main/res/layout/activity_main.xml
├── build.gradle.kts
├── gradle.properties
└── README.md
```

## What the app does on launch

1. Shows "🎤 OmniVoice Agent" welcome screen
2. Checks for model weights in `assets/models/`
3. If models missing → shows "Download model weights" guide (with direct links)
4. If models present → shows "✅ All models loaded. Pipeline ready."
5. Tap "Start Voice Pipeline" → activates the 4-layer AI pipeline

## Model download (from device, no build needed)

### Method 1: Use the app's download button
- Launch the app → tap "Download All Models"
- App guides you through downloading (60 + 600 + 80 = 108 MB total)

### Method 2: Direct download (faster)
From your phone's browser:
1. **Vosk ASR:** https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.22.zip
2. **Tiny SLM:** https://huggingface.co/TheBloke/Qwen2.5-3B-GGUF/resolve/main/qwen2.5-3b-q4_k_m.gguf
3. **Offline TTS:** https://github.com/thewh1teagle/kokoro-js/releases/download/v0.4.2/kokoro.wasm

Place them in `app/src/main/assets/models/`:
```
app/src/main/assets/models/
├── gguf/Qwen-2.5-3B-Q4_K_M.gguf     (600 MB)
├── asr/vosk-model-small-en-us-0.22/  (60 MB)
└── tts/kokoro.wasm                   (80 MB)
```

## How to build the APK

### If you have Android Studio
1. Open `OmniVoiceAgent/` in Android Studio
2. Wait for Gradle sync to complete
3. Build → Build Bundle(s) / APK(s) → Build APK(s)
4. Find APK at `app/build/outputs/apk/debug/app-universal-debug.apk`

### If you have command-line tools
```bash
cd OmniVoiceAgent
./gradlew assembleDebug
# APK: app/build/outputs/apk/debug/app-universal-debug.apk
```

### Install on device
```bash
adb install -r app/build/outputs/apk/debug/app-universal-debug.apk
```

## Requirements (for the download + install flow)

- Android 10 (API 29) or higher
- 2 GB RAM minimum
- Microphone permission (granted when prompted)
- Accessibility permission (granted from Settings after install)

## What happens after install

1. Open the app
2. Grant microphone permission
3. Tap "Start Voice Pipeline"
4. Grant Accessibility Service in Settings
5. Say "omni" (or your custom wake word) + command
6. The AI pipeline runs 100% locally — zero cloud, zero fees

## File structure summary

| File | What it does |
|------|--------------|
| `app/src/main/res/layout/activity_main.xml` | Welcome screen + model download guide |
| `app/src/main/java/com/omnivoice/agent/modeldownloader/` | Model downloader (Java) |
| `app/src/main/java/com/omnivoice/agent/ui/MainActivity.java` | UI with model check |
| `app/src/main/assets/models/README.md` | Model download instructions |
