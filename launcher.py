#!/usr/bin/env python3
"""
Seamless bootstrap launcher for the PII Redactor app.

Runs with ONLY the Python standard library, so it works on a clean Mac that
just has the system `python3`. It:

  1. Starts a tiny local web server immediately and opens the browser to it
     (no Terminal window when launched from the .app bundle).
  2. Checks whether the virtual environment, Python dependencies, and ML
     models are present.
  3. If anything is missing, the browser page explains what's needed and asks
     the user before downloading. Progress is streamed into the page.
  4. Once ready, it starts the real Flask app (in the venv) and the browser
     is redirected to it. The whole thing feels like one app.

Environment overrides (optional):
  APP_DIR   directory containing app.py / nopii.py / static / requirements.txt
  DATA_DIR  writable location for the virtual environment
"""

import glob
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

# The ML dependencies need a reasonably modern Python. When launched from the
# .app bundle, Finder provides a minimal PATH where `python3` is often the old
# system 3.9, so we actively search for a newer interpreter to build the venv.
MIN_PY = (3, 10)
PREFERRED_PY = ["3.12", "3.11", "3.13", "3.10"]


# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------

APP_DIR = Path(os.environ.get("APP_DIR", Path(__file__).resolve().parent))

# Keep the (large) virtual environment outside the .app bundle so the bundle
# stays read-only and tiny.
DATA_DIR = Path(
    os.environ.get(
        "DATA_DIR",
        Path.home() / "Library" / "Application Support" / "PII Redactor",
    )
)
VENV_DIR = DATA_DIR / "venv"
VENV_PYTHON = VENV_DIR / "bin" / "python"
REQUIREMENTS = APP_DIR / "requirements.txt"
LAUNCHER_HTML = APP_DIR / "static" / "launcher.html"

# Model repos the app needs in the local Hugging Face cache.
REQUIRED_MODELS = ["openai/privacy-filter", "dslim/bert-base-NER"]
HF_HUB_CACHE = Path.home() / ".cache" / "huggingface" / "hub"


# ----------------------------------------------------------------------------
# Shared state (read by the web UI via /state)
# ----------------------------------------------------------------------------

state = {
    "phase": "checking",          # checking | needs_setup | setting_up | ready | error
    "missing": [],                # subset of: venv, deps, models
    "log": [],                    # progress lines shown to the user
    "app_url": None,              # set when the real app is up
    "error": None,
}
state_lock = threading.Lock()


def set_state(**kwargs):
    with state_lock:
        state.update(kwargs)


def log(line):
    with state_lock:
        state["log"].append(line)
    print(line, flush=True)


# ----------------------------------------------------------------------------
# Environment checks
# ----------------------------------------------------------------------------

def _py_info(path):
    """Return (major, minor, arch) or None if the interpreter can't be run."""
    try:
        out = subprocess.run(
            [str(path), "-c",
             "import sys, platform; "
             "print('%d.%d' % sys.version_info[:2]); "
             "print(platform.machine())"],
            capture_output=True, text=True, timeout=15,
        )
        if out.returncode == 0:
            lines = out.stdout.strip().splitlines()
            major, minor = lines[0].split(".")
            arch = lines[1] if len(lines) > 1 else "unknown"
            return (int(major), int(minor)), arch
    except Exception:
        pass
    return None, None


def _py_version(path):
    version, _ = _py_info(path)
    return version


def _host_arch():
    """Return the native architecture of this Mac (arm64 or x86_64)."""
    try:
        out = subprocess.run(["uname", "-m"], capture_output=True, text=True, timeout=5)
        return out.stdout.strip()
    except Exception:
        return "unknown"


def find_base_python():
    """Locate a Python interpreter >= MIN_PY to build the venv from.

    On Apple Silicon, native arm64 Pythons are strongly preferred over
    Intel/Rosetta builds, because PyPI only provides arm64 torch wheels
    for newer torch versions.

    Searches versioned names on PATH plus common install locations since
    the .app bundle's Finder-launched PATH is minimal.
    """
    native_arch = _host_arch()
    on_apple_silicon = (native_arch == "arm64")

    candidates = []

    # Homebrew on Apple Silicon lives in /opt/homebrew and provides arm64 builds.
    for v in PREFERRED_PY:
        for prefix in ("/opt/homebrew", "/usr/local"):
            for pattern in (
                f"{prefix}/bin/python{v}",
                f"{prefix}/opt/python@{v}/bin/python{v}",
                f"{prefix}/Cellar/python@{v}/*/bin/python{v}",
            ):
                candidates.extend(glob.glob(pattern))

    # Versioned names on PATH
    for v in PREFERRED_PY:
        p = shutil.which("python" + v)
        if p:
            candidates.append(p)

    # python.org framework builds (may be Intel on some Macs)
    for pattern in (
        "/Library/Frameworks/Python.framework/Versions/3.*/bin/python3.*",
    ):
        candidates.extend(sorted(glob.glob(pattern), reverse=True))

    # Fallbacks
    for name in ("python3", "python"):
        p = shutil.which(name)
        if p:
            candidates.append(p)
    candidates.append(sys.executable)

    # De-duplicate by real path, preserving order.
    seen, ordered = set(), []
    for c in candidates:
        try:
            rp = os.path.realpath(c)
        except Exception:
            continue
        if rp not in seen and os.path.exists(c):
            seen.add(rp)
            ordered.append(c)

    # Gather usable (version >= MIN_PY) with architecture info.
    usable = []
    for c in ordered:
        version, arch = _py_info(c)
        if version and version >= MIN_PY:
            usable.append((c, version, arch))

    if not usable:
        return None

    def score(item):
        c, version, arch = item
        # On Apple Silicon, arm64 Pythons score highest; x86_64 is a fallback.
        arch_score = 0
        if on_apple_silicon:
            arch_score = 2 if arch == "arm64" else (1 if arch == "x86_64" else 0)
        # Among same arch, prefer higher version.
        return (arch_score, version)

    usable.sort(key=score, reverse=True)
    best = usable[0]
    return best[0]


def venv_ready():
    if not VENV_PYTHON.exists():
        return False
    # A stale venv built from an too-old Python must be rebuilt.
    version = _py_version(VENV_PYTHON)
    return bool(version and version >= MIN_PY)


def deps_ready():
    if not venv_ready():
        return False
    try:
        result = subprocess.run(
            [str(VENV_PYTHON), "-c", "import flask, transformers, torch"],
            capture_output=True,
            timeout=60,
        )
        return result.returncode == 0
    except Exception:
        return False


def model_cache_dir(repo_id):
    return HF_HUB_CACHE / ("models--" + repo_id.replace("/", "--"))


def models_ready():
    for repo in REQUIRED_MODELS:
        d = model_cache_dir(repo)
        if not d.exists() or not any(d.rglob("*.json")):
            return False
    return True


def compute_missing():
    missing = []
    if not venv_ready():
        missing.append("venv")
    if not deps_ready():
        missing.append("deps")
    if not models_ready():
        missing.append("models")
    return missing


# ----------------------------------------------------------------------------
# Setup steps (run in a background thread when the user consents)
# ----------------------------------------------------------------------------

def create_venv():
    base_python = find_base_python()
    if not base_python:
        raise RuntimeError(
            "Couldn't find Python 3.10 or newer on this Mac. "
            "Please install Python from python.org (or `brew install python`), "
            "then click Try again."
        )

    version = _py_version(base_python)
    log(f"Using Python {version[0]}.{version[1]} at {base_python}")

    # Remove a stale/partial environment (e.g. one built from an old Python).
    if VENV_DIR.exists():
        log("Removing previous environment…")
        shutil.rmtree(VENV_DIR, ignore_errors=True)

    log("Creating virtual environment…")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    subprocess.run([str(base_python), "-m", "venv", str(VENV_DIR)], check=True)
    log("Virtual environment created.")


def install_deps():
    log("Installing Python packages (this can take a few minutes)…")
    subprocess.run(
        [str(VENV_PYTHON), "-m", "pip", "install", "--upgrade", "pip"],
        check=True,
    )
    proc = subprocess.Popen(
        [str(VENV_PYTHON), "-m", "pip", "install", "-r", str(REQUIREMENTS)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    for line in proc.stdout:
        line = line.rstrip()
        if line:
            # Keep the noise down: only surface meaningful lines.
            if any(k in line for k in ("Collecting", "Downloading", "Installing", "Successfully", "error", "ERROR")):
                log(line)
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError("Package installation failed.")
    log("Python packages installed.")


def download_models():
    log("Downloading language models (~1 GB)…")
    snippet = (
        "from transformers import pipeline\n"
        "for m in %r:\n"
        "    print('  fetching', m, flush=True)\n"
        "    pipeline('token-classification', model=m, aggregation_strategy='simple')\n"
        "print('  models ready', flush=True)\n"
    ) % (REQUIRED_MODELS,)

    env = dict(os.environ)
    env["TRANSFORMERS_OFFLINE"] = "0"          # allow downloads during setup
    env["HF_HUB_DISABLE_PROGRESS_BARS"] = "0"

    proc = subprocess.Popen(
        [str(VENV_PYTHON), "-c", snippet],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
    )
    for line in proc.stdout:
        line = line.rstrip()
        if line.strip():
            log(line)
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError("Model download failed.")
    log("Language models downloaded.")


def run_setup():
    try:
        set_state(phase="setting_up")
        if not venv_ready():
            create_venv()
        if not deps_ready():
            install_deps()
        if not models_ready():
            download_models()
        log("Setup complete.")
        start_real_app()
    except Exception as exc:  # noqa: BLE001
        log(f"Setup failed: {exc}")
        set_state(phase="error", error=str(exc))


# ----------------------------------------------------------------------------
# Launch the real Flask app and wait for it to be reachable
# ----------------------------------------------------------------------------

def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def start_real_app():
    port = free_port()
    url = f"http://127.0.0.1:{port}"
    log("Starting the app…")

    env = dict(os.environ)
    env["PORT"] = str(port)
    env["NO_BROWSER"] = "1"

    subprocess.Popen(
        [str(VENV_PYTHON), str(APP_DIR / "app.py")],
        cwd=str(APP_DIR),
        env=env,
    )

    # Wait until it responds (model load can take several seconds).
    health = f"{url}/healthz"
    for _ in range(120):
        try:
            with urllib.request.urlopen(health, timeout=2) as resp:
                if resp.status == 200:
                    set_state(phase="ready", app_url=url)
                    log("App is ready.")
                    return
        except Exception:
            time.sleep(1)
    set_state(phase="error", error="The app did not start in time.")


# ----------------------------------------------------------------------------
# Bootstrap HTTP server
# ----------------------------------------------------------------------------

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # silence default logging
        pass

    def _send(self, code, body, content_type="application/json"):
        data = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/" or self.path.startswith("/index"):
            try:
                html = LAUNCHER_HTML.read_text(encoding="utf-8")
            except FileNotFoundError:
                html = "<h1>Launcher UI missing</h1>"
            self._send(200, html, "text/html; charset=utf-8")
        elif self.path == "/state":
            with state_lock:
                self._send(200, json.dumps(state))
        else:
            self._send(404, json.dumps({"error": "not found"}))

    def do_POST(self):
        if self.path == "/setup":
            with state_lock:
                already = state["phase"] == "setting_up"
            if not already:
                threading.Thread(target=run_setup, daemon=True).start()
            self._send(200, json.dumps({"ok": True}))
        else:
            self._send(404, json.dumps({"error": "not found"}))


def initial_check():
    missing = compute_missing()
    if missing:
        set_state(phase="needs_setup", missing=missing)
        log("First-time setup required: " + ", ".join(missing))
    else:
        # Everything present — go straight to launching the app.
        start_real_app()


def main():
    boot_port = free_port()
    server = ThreadingHTTPServer(("127.0.0.1", boot_port), Handler)
    boot_url = f"http://127.0.0.1:{boot_port}/"

    threading.Thread(target=initial_check, daemon=True).start()
    webbrowser.open(boot_url)
    print(f"PII Redactor launcher running at {boot_url}", flush=True)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
