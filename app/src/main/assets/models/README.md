# Model Weights (required for AI layers)

These are the quantized model files that power the offline AI pipeline.
All models are **memory-mapped on load** (not heap copies) for low-memory devices.

## Where to download

| Layer | Path | Size | Source |
|-------|------|------|--------|
| **Vosk ASR** | `asr/vosk-model-small-en-us-0.22/` | 60 MB | [alphacephei.com/vosk/models](https://alphacephei.com/vosk/models) |
| **Tiny SLM** | `gguf/Qwen-2.5-3B-Q4_K_M.gguf` | 600 MB | [HuggingFace: TheBloke/Qwen2.5-3B-GGUF](https://huggingface.co/TheBloke/Qwen2.5-3B-GGUF) |
| **Offline TTS** | `tts/kokoro.wasm` | 80 MB | [kokoro-js](https://github.com/thewh1teagle/kokoro-js) |

## Download instructions

```bash
cd app/src/main/assets/models

# 1. Vosk ASR
wget https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.22.zip
unzip vosk-model-small-en-us-0.22.zip
rm vosk-model-small-en-us-0.22.zip

# 2. Qwen-2.5-3B GGUF (4-bit quantized)
wget https://huggingface.co/TheBloke/Qwen2.5-3B-GGUF/resolve/main/qwen2.5-3b-q4_k_m.gguf

# 3. Kokoro TTS WASM
wget https://github.com/thewh1teagle/kokoro-js/releases/download/v0.4.2/kokoro.wasm
```

## Memory mapping

All models load via `java.nio.MappedByteBuffer` — not heap copies. This keeps
RAM usage at ~15 MB (VAD resident) + ~600 MB (SLM, on-demand) per the SVG architecture.

## RAM budget (4–6 GB devices)

| Component | Load strategy | RAM hold |
|-----------|---------------|----------|
| VAD wake listener | resident from app launch | < 15 MB |
| ASR (Vosk) | lazy-load on first speech | ~60 MB |
| SLM (Qwen/Phi) | lazy-load on first parse | ~600 MB |
| TTS (kokoro) | lazy-load on readback | ~80 MB |
| OCR (semantic) | lazy on UI traversal | ~100 MB |

## Verification

```bash
# Check model files are present
ls -lh app/src/main/assets/models/gguf/ app/src/main/assets/models/asr/ app/src/main/assets/models/tts/

# Expected: Qwen-2.5-3B-Q4_K_M.gguf (~600 MB), vosk-model-small-en-us-0.22 (~60 MB),
# kokoro.wasm (~80 MB)
```

## Important

- The models are **runtime dependencies** and are NOT committed to git (too large).
- The scaffold builds successfully without them — the AI layers are stubs keyed to
  `assets/README.md` for model placement.
- To skip downloading all models, build and run the app; only the non-AI path will work
  until weights are added.
