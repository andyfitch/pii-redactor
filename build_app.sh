#!/bin/bash
# Assembles "PII Redactor.app" — a tiny, terminal-free macOS app bundle.
#
# The bundle only contains the source code + launcher (a few KB). The heavy
# parts (Python packages and ML models) are downloaded on first run, with the
# user's consent, via the in-browser setup screen.
#
# Re-run this any time you change the source to refresh the bundle.

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_NAME="PII Redactor"
BUILD_DIR="$PROJECT_DIR/dist"
APP="$BUILD_DIR/$APP_NAME.app"
CONTENTS="$APP/Contents"
MACOS="$CONTENTS/MacOS"
RES_APP="$CONTENTS/Resources/app"

echo "Building $APP_NAME.app…"

rm -rf "$APP"
mkdir -p "$MACOS" "$RES_APP/static"

# --- Copy the application source into the bundle -----------------------------
cp "$PROJECT_DIR/app.py"          "$RES_APP/"
cp "$PROJECT_DIR/nopii.py"        "$RES_APP/"
cp "$PROJECT_DIR/launcher.py"     "$RES_APP/"
cp "$PROJECT_DIR/requirements.txt" "$RES_APP/"
cp "$PROJECT_DIR/static/index.html"    "$RES_APP/static/"
cp "$PROJECT_DIR/static/launcher.html" "$RES_APP/static/"

# --- The executable: launches the bootstrap with the system Python ----------
EXE="$MACOS/$APP_NAME"
cat > "$EXE" <<'LAUNCH'
#!/bin/bash
# Resolve the bundled source directory and start the launcher.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_DIR="$(cd "$HERE/../Resources/app" && pwd)"
export APP_DIR

PYBIN="$(command -v python3 || echo /usr/bin/python3)"
exec "$PYBIN" "$APP_DIR/launcher.py"
LAUNCH
chmod +x "$EXE"

# --- Info.plist --------------------------------------------------------------
cat > "$CONTENTS/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key>
  <string>$APP_NAME</string>
  <key>CFBundleDisplayName</key>
  <string>$APP_NAME</string>
  <key>CFBundleExecutable</key>
  <string>$APP_NAME</string>
  <key>CFBundleIdentifier</key>
  <string>com.local.pii-redactor</string>
  <key>CFBundleVersion</key>
  <string>1.0</string>
  <key>CFBundleShortVersionString</key>
  <string>1.0</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
  <key>LSMinimumSystemVersion</key>
  <string>11.0</string>
  <key>NSHighResolutionCapable</key>
  <true/>
</dict>
</plist>
PLIST

echo "Done. Built: $APP"
echo "Tip: drag \"$APP_NAME.app\" to /Applications or your Desktop."
