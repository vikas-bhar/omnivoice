# OmniVoice Agent — Android Boilerplate Scaffold

Zero-cost, on-device voice OS (Bharat) — 4-layer architecture:
A. Sensory Input (VAD + ASR) → B. Central Brain (quantized SLM) → C. Dual-Mode Execution (Accessibility + Doc Injector) → D. Verification (TTS readback + local memory).

## Project Structure

```
OmniVoiceAgent/
├── app/src/main/
│   ├── java/com/omnivoice/agent/
│   │   ├── OmniVoiceApplication.java
│   │   ├── SCHEMA.json              # strict JSON intent schema (Layer B contract)
│   │   ├── pipeline/
│   │   │   ├── IntentMemory.java        # self-improving SQLite correction memory
│   │   │   ├── IntentSchema.java        # schema constants (domains, risks)
│   │   │   ├── StructuredIntent.java    # validated intent container
│   │   │   ├── SlmParser.java           # Layer B: SLM JSON parser (prod: GGUF)
│   │   │   ├── VerificationLoop.java    # Layer D: kokoro-js TTS readback + confirm gate
│   │   │   ├── UiOrchestrator.java      # Layer C1: Android Accessibility Services
│   │   │   ├── DocumentInjector.java    # Layer C2: pdf-lib / Excel (xlsx)
│   │   │   └── VoiceCapture.java        # Layer A: VAD gate + PCM capture
│   │   └── speech/VoicePipelineService.java  # foreground service: A→B→C1/C2→D
│   │   └── ui/MainActivity.java
│   ├── res/
│   │   ├── layout/activity_main.xml
│   │   ├── values/strings.xml, themes.xml
│   │   └── xml/accessibility_config.xml
│   └── assets/
│       └── model/                      # quantized GGUF + ONNX models
│           └── README.md               # model placement guide
├── build.gradle.kts, settings.gradle.kts, gradle.properties
├── SCHEMA.json
└── README.md
```

## Prerequisites

- Android Studio Hedgehog (or newer)
- JDK 17
- Android SDK 34, buildTools 34.0.0
- An Android device (Android 8.0+) with USB debugging
- For x86_64 builds: an x86_64 system image or an emulator

## First Build

```bash
cd /Users/rakesh/OmniVoiceAgent
./gradlew clean assembleDebug
```

Then install on a device:

```bash
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

> The scaffold compiles; the AI layers (ASR/SLM/TTS) are **stubs** awaiting model weights.
> Run `./gradlew assembleDebug` and you'll get a successable APK.

## Model Placement & Loading Strategy (per blueprint: "Tiered RAM & Thermal Manager")

1. **ASR (Vosk / Whisper ONNX)** — copy to `app/src/main/assets/models/`. Load the ONNX
   Runtime or native Vosk library on first speech, not at app start.
2. **SLM (Qwen-2.5-3B-4bit / Phi-3-Mini-4bit GGUF)** — copy to `assets/models/gguf/`.
   Load into a Java/JNI memory-mapped buffer on first parse. Keep only the core model
   file resident; offload shards when RAM pressure is high.
3. **TTS (kokoro-js, 80MB)** — load via WebView/JS engine on first readback, keep in
   a WASM instance that can be garbage-collected.

### RAM Budget (4–6GB budget Android)

| Component      | Load strategy                    | RAM hold |
|----------------|----------------------------------|----------|
| VAD wake listener | resident from app launch    | < 15 MB  |
| ASR            | lazy-load on first speech        | ~200–800 MB (4-bit) |
| SLM            | lazy-load on first parse         | ~1.5–3 GB (GGUF) |
| TTS            | lazy-load on readback            | ~80 MB (WASM) |
| OCR (semantic) | lazy on UI traversal             | ~100 MB  |

Use `android:largeHeap="true"` on the pipeline service for GGUF loading,
and implement a custom `Configuration` on `AccessibilityService` to keep
the accessibility node cache bounded.

## Services & Permissions

- **`VoicePipelineService`**: foreground service (specialUse) holding the VAD listener.
  Enabled: `android:foregroundServiceType="specialUse"` + `FOREGROUND_SERVICE_SPECIAL_USE`.
- **Accessibility Service**: `com.omnivoice.agent.speech.VoicePipelineService`
  declared in `AndroidManifest.xml` with `BIND_ACCESSIBILITY_SERVICE`.
  Users must approve it in **Settings > Accessibility > OmniVoice** before
  the UI Orchestrator can traverse the screen tree.

## High-Risk Action Gate (Layer D)

Fields: `requires_confirmation=true`, `domain_risk="high"`.
The pipeline **pauses** until the user speaks a confirmed token ("yes"/"confirm"/"handa").
No financial transfer, note write, or link open executes without explicit vocal confirmation.

## Self-Improving Memory (IntentMemory)

SQLite-backed log of every vocal correction and frequent Hinglish phrase.
`getLearnedPhrases(domain, limit)` injects top corrections into the SLM prompt.
Fully offline, no telemetry, no cloud sync.

## Cleanup & Compliance Notes

- All model weights and correction memory stay in the app's isolated sandbox.
- The agent never reads personal identity documents, credentials, or
  browsing history (blueprint: "Restricted Permissions").
- Financial transfers require manual PIN/passcode entry; the agent only
  navigates to the payment screen and fills the payer/amount if approved.
