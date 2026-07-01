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

### Option 1 — Finder

Double-click **`pii-redactor.command`**. This opens a Terminal window, starts the server, and launches the app in your browser.

### Option 2 — command line

```bash
python app.py
```

The app opens at [http://127.0.0.1:5000](http://127.0.0.1:5000). If port 5000 is taken (e.g. by macOS AirPlay Receiver) it will automatically try the next available port.

---

## Setup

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
```

### OpenAI integration (optional)

To use the **Ask AI** feature, create a `.env` file in the project root:

```
OPENAI_API_KEY=sk-...
```

---

## Requirements

- macOS 11+ (Apple Silicon or Intel)
- Python 3.10+
- Internet access on first run to download models

| Package | Purpose |
|---|---|
| Flask | Local web server |
| transformers | Run the NER and privacy-filter models |
| torch | ML inference backend |
| tokenizers | Fast tokenisation |
| huggingface_hub | Model downloading and caching |
| openai | Ask AI feature |
| python-dotenv | `.env` file support |

---

## Project structure

```
app.py                  Flask web server and API endpoints
nopii.py                Core redaction logic (models, entity merging, pseudonymisation)
requirements.txt        Python package requirements
static/
  index.html            Main redactor UI
pii-redactor.command    Double-clickable launcher (opens a Terminal window)
```

---

## Models

| Model | Source | Used for |
|---|---|---|
| `openai/privacy-filter` | Hugging Face | People, phones, emails, addresses, account numbers, dates |
| `dslim/bert-base-NER` | Hugging Face | Organisations, additional person names, locations |

Both models run entirely offline after the initial download. Model weights are cached in `~/.cache/huggingface/`.
