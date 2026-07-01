import os
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from dotenv import load_dotenv
load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), ".env"))

from flask import Flask, request, jsonify, send_from_directory
from nopii import detector, merge_entities, redact_with_pseudonyms, redact_orgs, find_suggestions

app = Flask(__name__, static_folder="static")


@app.route("/")
def index():
    return send_from_directory("static", "index.html")


@app.route("/healthz")
def healthz():
    return jsonify({"ok": True})


@app.route("/redact", methods=["POST"])
def redact():
    data = request.get_json()
    text = data.get("text", "")
    redact_companies = data.get("redact_companies", False)

    if not text.strip():
        return jsonify({"redacted": "", "person_map": {}, "org_map": {}})

    # Pre-scan with privacy-filter to collect person name tokens.
    # These are passed to redact_orgs so single names like "Dana" aren't
    # misclassified as companies when the org detector runs first.
    raw_entities_prescan = detector(text)
    person_names = {
        part.lower()
        for e in raw_entities_prescan
        if e["entity_group"] == "private_person"
        for part in text[e["start"]:e["end"]].strip().split()
    }

    # Org pass first on original text — prevents company names being
    # misclassified as persons by the privacy-filter model in pass 2.
    org_map = {}
    if redact_companies:
        text, org_map = redact_orgs(text, person_names=person_names)

    raw_entities = detector(text)
    redacted_text, person_map = redact_with_pseudonyms(text, raw_entities)

    suggestions = find_suggestions(redacted_text)

    return jsonify({
        "redacted": redacted_text,
        "person_map": person_map,
        "org_map": org_map,
        "suggestions": suggestions,
    })


def _open_browser(url):
    import threading
    import webbrowser
    threading.Timer(1.5, lambda: webbrowser.open(url)).start()


@app.route("/ask", methods=["POST"])
def ask():
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        return jsonify({"error": "OPENAI_API_KEY is not set. Add it to a .env file."}), 400

    data = request.get_json()
    redacted_text = data.get("redacted_text", "").strip()
    question = data.get("question", "").strip()
    model = data.get("model", "gpt-4o-mini")

    if not redacted_text or not question:
        return jsonify({"error": "Both redacted_text and question are required."}), 400

    from openai import OpenAI
    client = OpenAI(api_key=api_key)

    system_prompt = (
        "You are a helpful assistant. The user will provide you with a piece of text "
        "that has had personally identifiable information (PII) redacted — names have been "
        "replaced with aliases like 'Person A', 'Person B', companies with 'Company 1', etc. "
        "Answer the user's question based on this redacted text. "
        "Use the same aliases in your response so that the user can unredact them afterwards."
    )

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Text:\n{redacted_text}\n\nQuestion: {question}"},
        ],
    )

    answer = response.choices[0].message.content
    return jsonify({"answer": answer})


def _find_free_port(start: int) -> int:
    import socket
    for port in range(start, start + 10):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    raise OSError(f"No free port found in range {start}–{start + 9}")


if __name__ == "__main__":
    requested = int(os.environ.get("PORT", "5000"))
    port = _find_free_port(requested)
    url = f"http://127.0.0.1:{port}"

    # The bootstrap launcher sets NO_BROWSER=1 because it controls the browser
    # (it shows a setup/handoff page and redirects here once we're ready).
    if not os.environ.get("NO_BROWSER") and not os.environ.get("WERKZEUG_RUN_MAIN"):
        _open_browser(url)
        print(f"\n  PII Redactor running at {url}\n  Press CTRL+C to quit.\n")

    app.run(port=port)
