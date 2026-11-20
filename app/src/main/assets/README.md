# Model Placement Guide

All heavy models load on-demand, never at app startup. This enforces
the blueprint's "Tiered RAM & Thermal Manager": <15MB VAD resident,
sequential lazy-loading of ASR, SLM, TTS.

## Where to copy model files

- **ASR (Vosk .json + .bin or Whisper ONNX .onnx)**
  `app/src/main/assets/models/asr/`
- **SLM (GGUF quantized)**
  `app/src/main/assets/models/gguf/`
  Example names: `Qwen-2.5-3B-q4_K_M.gguf`, `Phi-3-mini-4bit.gguf`
- **TTS (kokoro-js WASM)**
  `app/src/main/assets/models/tts/`
  Kokoro-js serves from a JS bundle; reference the WASM via a WebView asset path.

## Loading order (production)

1. On first speech: load Vosk / Whisper ONNX, decode streaming audio.
2. On first parse: memory-map the GGUF SLM, run JSON-only decoding.
3. On high-risk readback: spin up the kokoro-js WASM instance, speak back.

## Memory streaming notes

- Use `java.nio.MappedByteBuffer` with `FileChannel` for GGUF loading.
- Swap out SLM shards to a `SwapSpace` (disk-backed LRU) when memory pressure hits
  `ActivityManager::getMemoryClass()` times a budget.
- Keep the AccessibilityService's node cache bounded by setting
  `android:accessibilityFlags="flagRetrieveInteractiveElements"` and
  limiting `windowCacheSize` via `AccessibilityServiceInfo`.

## Testing on budget hardware

Run with an Android 8.0+ device (4–6GB RAM) and monitor via:
```
adb shell dumpsys meminfo com.omnivoice.agent
```
Look for `TOTAL`, `native` allocations, and `DALvik` heap under `getMemoryClass() * 1024 * 1024`.

## Verification

After the APK builds:
```bash
./gradlew assembleDebug
adb install -r app/build/outputs/apk/debug/app-debug.apk
```
Listening is not yet wired to real ASR — the pipeline echo is functional
and validates the layered wiring. The "Start" button intents the service,
and any transcript is parsed via the fallback registry and confirmed via
Layer D.
