#!/bin/bash
# Double-clickable launcher for the PII Redactor app.
# Starts the local Flask server and opens it in your default browser.

# Resolve the directory this script lives in, so it works no matter where
# it's launched from (including an alias on the Desktop).
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR" || exit 1

VENV_PYTHON="$DIR/.venv/bin/python"

if [ ! -x "$VENV_PYTHON" ]; then
  echo "Could not find the virtual environment at $VENV_PYTHON"
  echo "Create it with:  python3 -m venv .venv && .venv/bin/pip install -r requirements.txt"
  read -r -p "Press Return to close this window."
  exit 1
fi

echo "Starting PII Redactor..."
exec "$VENV_PYTHON" app.py
