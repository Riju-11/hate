"""Hate Speech Detection System - deployable Flask dashboard.

Loads the trained, class-balanced LinearSVC. Nothing is trained here and
submitted text is never written to disk or kept between requests.

Run locally:  python app.py      then open http://127.0.0.1:5000
On a server:  gunicorn app:app
"""
import csv
import html
import io
import re
from pathlib import Path

import joblib
from flask import Flask, jsonify, render_template, request

BASE = Path(__file__).resolve().parent
NAMES = {0: "Hate Speech", 1: "Offensive Language", 2: "Neither"}
UNKNOWN = "Not recognised"
MAX_CHARS = 500
MAX_ROWS = 25000
MAX_MB = 10
# Display rule only, chosen by hand. It never changes the predicted class.
WEAK_SCORE = 0.25

saved = joblib.load(BASE / "hate_speech_model.joblib")
vectorizer, model = saved["vectorizer"], saved["model"]
if model.class_weight != "balanced":
    raise SystemExit("This model was not trained with class_weight='balanced'.")
words = vectorizer.get_feature_names_out()

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_MB * 1024 * 1024


# Same cleaning steps as the training script. Keep the two in sync.
def clean_text(text):
    text = html.unescape(str(text)).lower()
    for pattern in (r"http\S+|www\S+", r"@\w+", r"\brt\b", r"<.*?>", r"[^\w\s]"):
        text = re.sub(pattern, "", text)
    return re.sub(r"\s+", " ", text).strip()


@app.get("/")
def home():
    return render_template("index.html", max_chars=MAX_CHARS, max_rows=MAX_ROWS,
                           vocabulary=f"{len(words):,}", max_mb=MAX_MB)


@app.post("/api/predict")
def predict():
    data = request.get_json(silent=True) or {}
    text = str(data.get("text", "")).strip()[:MAX_CHARS]
    if not text:
        return jsonify(error="Please enter the text."), 400
    cleaned = clean_text(text)
    features = vectorizer.transform([cleaned])
    if features.nnz == 0:
        return jsonify(error="Please enter text containing words the system recognises."), 400
    scores = model.decision_function(features)[0]
    label = int(model.predict(features)[0])
    row = list(model.classes_).index(label)
    # Each word's share of the winning score: TF-IDF value x SVM weight.
    impact = [(words[i], float(v * model.coef_[row][i]))
              for i, v in zip(features.indices, features.data)]
    impact.sort(key=lambda item: abs(item[1]), reverse=True)
    return jsonify(
        label=NAMES[label],
        weak=bool(scores[row] < WEAK_SCORE or features.nnz < 2),
        cleaned=cleaned,
        scores={NAMES[int(c)]: round(float(s), 3) for c, s in zip(model.classes_, scores)},
        words=[{"word": w, "impact": round(v, 3)} for w, v in impact[:8]],
    )


@app.post("/api/batch")
def batch():
    upload = request.files.get("file")
    if not upload or not upload.filename:
        return jsonify(error="Please choose a CSV file."), 400
    raw = upload.read()
    try:
        content = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        content = raw.decode("latin-1")
    try:
        reader = csv.DictReader(io.StringIO(content))
        columns = reader.fieldnames or []
        lookup = {c.strip().lower(): c for c in columns}
        column = next((lookup[n] for n in ("tweet", "text", "comment") if n in lookup),
                      columns[0] if len(columns) == 1 else None)
        if column is None:
            return jsonify(error="Name the text column 'tweet', 'text' or 'comment'."), 400
        texts = []
        for row in reader:
            value = (row.get(column) or "").strip()
            if value:
                texts.append(value)
            if len(texts) > MAX_ROWS:
                return jsonify(error=f"Please upload at most {MAX_ROWS:,} rows."), 400
    except csv.Error:
        return jsonify(error="This file could not be read as CSV."), 400
    if not texts:
        return jsonify(error="No text found in the file."), 400
    features = vectorizer.transform([clean_text(t) for t in texts])
    labels = model.predict(features)
    known = features.getnnz(axis=1)
    return jsonify(rows=[{"text": t, "label": NAMES[int(c)] if n else UNKNOWN}
                         for t, c, n in zip(texts, labels, known)])


@app.errorhandler(413)
def too_large(_):
    return jsonify(error=f"The file is larger than {MAX_MB} MB."), 413


if __name__ == "__main__":
    app.run()
