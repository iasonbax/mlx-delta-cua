#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"

# 1. Build VisionHarness.app (Menu Bar computer-use app + ScreenCaptureKit/CGEvent bridge)
APP="VisionHarness.app"
mkdir -p "$APP/Contents/MacOS"
cat > "$APP/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleExecutable</key><string>VisionHarness</string>
    <key>CFBundleIdentifier</key><string>local.vision.harness</string>
    <key>CFBundleName</key><string>Vision Harness</string>
    <key>CFBundleDisplayName</key><string>Vision Harness</string>
    <key>CFBundlePackageType</key><string>APPL</string>
    <key>CFBundleShortVersionString</key><string>1.0</string>
    <key>CFBundleVersion</key><string>1</string>
    <key>LSMinimumSystemVersion</key><string>14.0</string>
    <key>LSUIElement</key><true/>
    <key>NSHighResolutionCapable</key><true/>
</dict>
</plist>
PLIST
xcrun swiftc -O -swift-version 5 -parse-as-library -module-cache-path /tmp/swift-module-cache \
    Sources/Bridge/*.swift Sources/UI/*.swift \
    -o "$APP/Contents/MacOS/VisionHarness"
codesign --force --sign - "$APP"

# 2. Build VisionArena.app (Native Wasp & Fly Desktop Arena — separate PID so ScreenCaptureKit captures it)
ARENA="VisionArena.app"
mkdir -p "$ARENA/Contents/MacOS"
cat > "$ARENA/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleExecutable</key><string>VisionArena</string>
    <key>CFBundleIdentifier</key><string>local.vision.arena</string>
    <key>CFBundleName</key><string>Vision Arena</string>
    <key>CFBundlePackageType</key><string>APPL</string>
    <key>CFBundleShortVersionString</key><string>1.0</string>
    <key>CFBundleVersion</key><string>1</string>
    <key>LSMinimumSystemVersion</key><string>14.0</string>
    <key>LSUIElement</key><true/>
    <key>NSHighResolutionCapable</key><true/>
</dict>
</plist>
PLIST
xcrun swiftc -O -swift-version 5 -parse-as-library -module-cache-path /tmp/swift-module-cache \
    Sources/Arena/*.swift \
    -o "$ARENA/Contents/MacOS/VisionArena"
codesign --force --sign - "$ARENA"

printf '\nBuilt %s and %s\nRun: open %s\n' "$APP" "$ARENA" "$PWD/$APP"
