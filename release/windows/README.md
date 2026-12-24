# OmniVoice Agent — Windows Installer (NSIS)

## What you get

Windows installer (NSIS) for Windows 10/11.
Includes the Electron desktop app + ADB bridge for Android control.

## Download

After building (see below), the installer will be at:
```
release/windows/OmniVoiceDesktopSetup-x64.exe
```

## How to install

1. Download `OmniVoiceDesktopSetup-x64.exe`
2. Run the installer (mouse double-click)
3. Follow the setup wizard (default options are fine)
4. The app installs to `C:\Program Files\OmniVoice\`
5. Launch OmniVoice Agent

## Requirements

- Windows 10 (v20H2) or higher
- Node.js 18+ (for building only; runtime bundled)
- Internet connection (first run downloads ADB binaries)

## After installation

1. Launch OmniVoice Agent
2. Click "Connect Device" and select your Android phone
3. Enable USB Debugging on your device (Settings → Developer Options)
4. Grant accessibility permissions on the Android device
5. The desktop acts as a control panel for the Android pipeline

## File structure

```
release/windows/
├── OmniVoiceDesktopSetup-x64.exe        # NSIS installer
├── OmniVoiceDesktop-win32-x64.zip       # Portable zip
├── README.md                              # This file
└── build-instructions.md                  # How to rebuild
```

## Build instructions

Requires Node.js 18+, npm, and the Android SDK (for ADB):

```bash
cd OmniVoiceDesktop
npm install
npm run build:all

# Output:
# - windows: OmniVoiceDesktop-setup-x64.exe
# - macos: OmniVoiceDesktop-darwin-arm64.zip
```
