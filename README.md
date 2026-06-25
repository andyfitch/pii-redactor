# PII Redactor

A local web app that removes personally identifiable information (PII) from text using on-device ML models. Nothing leaves your machine.

## What it does

Paste any block of text and click **Redact**. The app runs two passes:

1. **Privacy filter** (`openai/privacy-filter`) — detects people, phone numbers, emails, addresses, account numbers, and dates.
2. **NER** (`dslim/bert-base-NER`) — detects company and organisation names.

People are replaced with stable pseudonyms (**Person A**, **Person B**, …) and companies with numbered aliases (**Company 1**, **Company 2**, …) so the text stays readable. Other PII is replaced with bracketed tags like `[private_phone]`.

After redaction, anything the models weren't confident about appears in a **"Possible PII"** section where you can click each item and classify it as a person, company, or other.

You can also paste an AI assistant's response into the input and click **Unredact input** to restore real names using the session's mappings.

---

## Running the app

### Option 1 — macOS app (no Terminal)

```bash
./build_app.sh
```

This produces `dist/PII Redactor.app`. Double-click it to launch. On the first run it will:

1. Show a setup screen in your browser explaining what needs to be downloaded.
2. Ask for your confirmation before downloading anything (~3 GB: Python packages + models).
3. Install everything into `~/Library/Application Support/PII Redactor/` and open the app.

Subsequent launches skip setup and open the app directly.

> **First launch note:** macOS may show *"cannot be opened because it is from an unidentified developer"*. Right-click the app → **Open** → **Open** once to allow it.

### Option 2 — command line

If you already have the `.venv` set up:

```bash
.venv/bin/python app.py
```

Or double-click **`PII Redactor.command`** in Finder.

---

## Requirements

- macOS 11+ (Apple Silicon or Intel)
- Python 3.10+ (the `.app` will find one automatically; arm64 native is preferred)
- Internet access on first run to download models

Python packages (installed automatically on first run):

| Package | Purpose |
|---|---|
| Flask | Local web server |
| transformers | Run the NER and privacy-filter models |
| torch | ML inference backend |
| tokenizers | Fast tokenisation |
| huggingface_hub | Model downloading and caching |

---

## Project structure

```
app.py               Flask web server and API endpoints
nopii.py             Core redaction logic (models, entity merging, pseudonymisation)
launcher.py          Stdlib-only bootstrap: checks setup, installs deps, launches app
build_app.sh         Assembles dist/PII Redactor.app
requirements.txt     Python package requirements
static/
  index.html         Main redactor UI
  launcher.html      First-run setup screen
PII Redactor.command Alternative double-clickable launcher (opens a Terminal window)
```

---

## Development

```bash
# Create and activate the venv
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Download models (once, requires internet)
TRANSFORMERS_OFFLINE=0 python -c "
from transformers import pipeline
pipeline('token-classification', model='openai/privacy-filter', aggregation_strategy='simple')
pipeline('token-classification', model='dslim/bert-base-NER', aggregation_strategy='simple')
"

# Run
python app.py
```

The app runs at [http://127.0.0.1:5000](http://127.0.0.1:5000) in debug mode with auto-reload.

After changing source files, rebuild the `.app` bundle with:

```bash
./build_app.sh
```

---

## Models

| Model | Source | Used for |
|---|---|---|
| `openai/privacy-filter` | Hugging Face | People, phones, emails, addresses, account numbers, dates |
| `dslim/bert-base-NER` | Hugging Face | Organisations, additional person names, locations |

Both models run entirely offline after the initial download. Model weights are cached in `~/.cache/huggingface/`.
