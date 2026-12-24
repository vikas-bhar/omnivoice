# OmniVoice Agent — macOS DMG

## What you get

macOS app (arm64) for Apple Silicon (M1/M2/M3) and Intel Macs.
Runs on macOS 12+ (Monterey).

## Download

After building (see below), the DMG will be at:
```
OmniVoiceDesktop-darwin-arm64.zip  (Apple Silicon)
OmniVoiceDesktop-darwin-x64.zip    (Intel)
```

## How to install

1. Download `OmniVoiceDesktop-darwin-arm64.zip` (or `-x64`)
2. Unzip: `unzip OmniVoiceDesktop-darwin-arm64.zip`
3. Run: `open OmniVoiceDesktop-darwin-arm64/OmniVoiceDesktop.app`

That's it — the app runs from a zip; no installation required.
(Alternatively, drag to Applications folder.)

## Requirements

- macOS 12.0 (Monterey) or higher
- 4 GB RAM recommended (electron base + AI models)
- Node.js 18+ (for building only; runtime is bundled)

## After installation

1. Open the app
2. Click "Connect Device" and select your connected Android phone
3. Grant accessibility permissions when prompted
4. The desktop acts as a control panel for the Android pipeline

## File structure

```
release/macos/
├── OmniVoiceDesktop-darwin-arm64.zip        # Apple Silicon (M1/M2/M3)
├── OmniVoiceDesktop-darwin-x64.zip          # Intel
├── README.md                                 # This file
└── build-instructions.md                     # How to rebuild
```

## Build instructions

Requires Node.js 18+, npm, and the Android SDK (for ADB bridge):

```bash
cd OmniVoiceDesktop
npm install
npm run build:all

# Output:
# - macos: OmniVoiceDesktop-darwin-arm64.zip
# - windows: OmniVoiceDesktop-win32-x64.zip
```
