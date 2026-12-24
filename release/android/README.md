# OmniVoice Agent — Android APK

## What you get

Universal Android APK built for **all ABIs** (arm64-v8a, armeabi-v7a, x86, x86_64)
for budget Android 10+ devices (2 GB RAM and up).

## Download

After building (see below), the APK will be in:
```
app/build/outputs/apk/debug/app-universal-debug.apk
```

## How to install

### Method 1: Push APK to device + install (fastest)
```bash
# Assuming the phone is connected over USB with ADB enabled:
adb push app/build/outputs/apk/debug/app-universal-debug.apk /sdcard/Download/
adb install -r /sdcard/Download/app-universal-debug.apk
```

### Method 2: Manual installation
1. Download `app-universal-debug.apk`
2. Open it (Google Play protects against unknown sources — allow install)
3. Tap "Install"

### Method 3: Android Studio
1. Open project in Android Studio
2. Build → Build Bundle(s) / APK(s) → Build APK(s)
3. Find APK in `app/build/outputs/apk/debug/`
4. Install on device

## Requirements

- Android 10 (API 29) or higher
- 2 GB RAM minimum (supports 4–6 GB budget devices without issues)
- Microphone permission (for voice input)
- Accessibility permission (for UI automation)

## After installation

1. Open **Settings → Accessibility → OmniVoice Pipeline**
2. Enable the service
3. Open **Settings → Permissions → Microphone** (allow)
4. The app runs in the background with voice detection active

## File structure

```
release/android/
├── app-universal-debug.apk          # Universal APK (all ABIs)
├── README.md                         # This file
└── build-instructions.md             # How to rebuild
```

## Build instructions

```bash
cd OmniVoiceAgent
./gradlew clean assembleDebug
# Output: app/build/outputs/apk/debug/app-universal-debug.apk
```

X86/aarch64 variants (per-ABI):
```bash
./gradlew assembleDebug
ls app/build/outputs/apk/debug/*.apk
```

## DRM note

The APK is a debug build (unaligned, debuggable). For production:
- Use Android App Bundle (AAB) format for Play Store
- Sign with a release keystore
- Remove debug flags

See `build.gradle.kts` for signing configuration.
