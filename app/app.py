"""
app.py

Flask API serving the trained Titanic survival prediction model.

Endpoints:
    GET  /health   - basic health check
    GET  /info     - model metadata (type, hyperparameters, expected features)
    POST /predict  - predict survival for one or more passengers

Run locally with:
    python app/app.py

Or via Docker:
    docker build -t titanic-predictor .
    docker run -p 5000:5000 titanic-predictor
"""

import json
import os

import joblib
import pandas as pd
from flask import Flask, jsonify, request

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "model", "model.pkl")
METADATA_PATH = os.path.join(BASE_DIR, "model", "model_metadata.json")

app = Flask(__name__)

model = joblib.load(MODEL_PATH)
with open(METADATA_PATH) as f:
    metadata = json.load(f)

FEATURE_COLUMNS = metadata["feature_columns"]


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"}), 200


@app.route("/info", methods=["GET"])
def info():
    return jsonify(metadata), 200


@app.route("/predict", methods=["POST"])
def predict():
    """
    Expects JSON body: either a single passenger object, or a list of
    passenger objects, each containing all keys in FEATURE_COLUMNS.

    Example single-record body:
    {
        "Title_Mr": 1, "Sex": 0, "Title_Mrs": 0, "Title_Miss": 0,
        "Pclass_3": 1, "HasCabin": 0, "Fare": -0.5, "FareGroup_VeryHigh": 0
    }
    """
    payload = request.get_json(silent=True)
    if payload is None:
        return jsonify({"error": "Request body must be valid JSON"}), 400

    records = payload if isinstance(payload, list) else [payload]

    missing_fields_errors = []
    for i, record in enumerate(records):
        missing = [c for c in FEATURE_COLUMNS if c not in record]
        if missing:
            missing_fields_errors.append({"record_index": i, "missing_fields": missing})

    if missing_fields_errors:
        return jsonify({"error": "Missing required fields", "details": missing_fields_errors}), 400

    try:
        df = pd.DataFrame(records)[FEATURE_COLUMNS]
    except Exception as e:
        return jsonify({"error": f"Failed to parse input: {str(e)}"}), 400

    predictions = model.predict(df)
    probabilities = model.predict_proba(df)[:, 1]

    results = [
        {
            "survived": bool(pred),
            "survival_probability": round(float(prob), 4),
        }
        for pred, prob in zip(predictions, probabilities)
    ]

    return jsonify({"predictions": results}), 200


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
