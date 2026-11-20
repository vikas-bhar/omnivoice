# OmniVoice Agent — Linux Build Instructions

## Prerequisites

### 1. Install JDK 17
```bash
# Ubuntu/Debian
sudo apt update && sudo apt install openjdk-17-jdk

# Fedora
sudo dnf install java-17-openjdk

# Arch
sudo pacman -S jdk17-openjdk
```

### 2. Install Android SDK command-line tools
```bash
cd ~
wget https://dl.google.com/android/repository/commandlinetools-linux-11076708_latest.zip
unzip commandlinetools-linux-11076708_latest.zip
mkdir -p ~/Android/sdk/cmdline-tools
mv cmdline-tools/* ~/Android/sdk/cmdline-tools/
export ANDROID_HOME=~/Android/sdk
export PATH=$PATH:$ANDROID_HOME/cmdline-tools/bin:$ANDROID_HOME/platform-tools
```

### 3. Install Gradle (or use wrapper)
```bash
cd OmniVoiceAgent
./gradlew clean assembleDebug
```

### 4. Build
```bash
cd OmniVoiceAgent
./gradlew assembleDebug
ls app/build/outputs/apk/debug/*.apk
```

### 5. Install on device
```bash
adb install -r app/build/outputs/apk/debug/app-arm64-v8a-debug.apk
```

## Desktop (macOS/Windows)

See `release/macos/README.md` and `release/windows/README.md`.

## Desktop (Linux)

```bash
cd OmniVoiceDesktop
npm install
npm run build
npm install -g electron-builder
electron-builder --linux --x64
```

Output: `dist/OmniVoiceDesktop-linux-x64.deb` (or `.rpm`)
