# Deployment Documentation: Titanic Survival Prediction API

## 1. Overview

This deploys the tuned Random Forest model (from Week 3, Task 1's RandomizedSearchCV — test accuracy 79.89%, F1 0.7391) as a REST API, containerized with Docker, exposing endpoints to predict passenger survival.

## 2. Architecture

```
Client (curl / requests / test_api.py)
        │  HTTP POST /predict
        ▼
┌─────────────────────────────┐
│   Docker container           │
│   ┌─────────────────────┐   │
│   │  Flask API (app.py)  │   │
│   │  - GET  /health       │   │
│   │  - GET  /info         │   │
│   │  - POST /predict      │   │
│   └──────────┬────────────┘   │
│              │ joblib.load()  │
│   ┌──────────▼────────────┐   │
│   │  model.pkl             │   │
│   │  (RandomForestClassifier) │
│   └────────────────────────┘   │
└─────────────────────────────┘
        exposed on port 5000
```

## 3. Model

- **Type:** `RandomForestClassifier` (scikit-learn)
- **Hyperparameters:** `max_depth=7, max_features=None, min_samples_leaf=3, min_samples_split=4, n_estimators=135` — the best configuration found via RandomizedSearchCV in Week 3, Task 1.
- **Input features (8, in order):** `Title_Mr, Sex, Title_Mrs, Title_Miss, Pclass_3, HasCabin, Fare, FareGroup_VeryHigh`
- **Serialization:** `joblib.dump()` to `model/model.pkl`; metadata (feature list, hyperparameters, test metrics) saved alongside as `model/model_metadata.json`.
- **Test performance at save time:** accuracy 0.7989, F1 0.7391 (see `model/model_metadata.json` for the exact run).

## 4. API Endpoints

### `GET /health`
Basic liveness check.
```
Response: {"status": "ok"}
```

### `GET /info`
Returns model metadata — type, hyperparameters, expected feature columns, and test-set performance.

### `POST /predict`
Accepts a single passenger object or a list of passenger objects. Each object must contain all 8 feature columns listed above (already encoded/scaled, matching the format produced by the Week 3 preprocessing pipeline).

**Request:**
```json
{
  "Title_Mr": 1, "Sex": 0, "Title_Mrs": 0, "Title_Miss": 0,
  "Pclass_3": 1, "HasCabin": 0, "Fare": -0.5, "FareGroup_VeryHigh": 0
}
```

**Response:**
```json
{"predictions": [{"survived": false, "survival_probability": 0.0352}]}
```

Batch requests (a JSON list) return one prediction object per input record, in the same order. Missing fields return a `400` with details on exactly which fields are missing, for which record.

## 5. Deployment Process

### Build the Docker image
```bash
docker build -t titanic-predictor .
```

### Run the container
```bash
docker run -p 5000:5000 titanic-predictor
```

### Test it
```bash
python test_api.py --host http://127.0.0.1:5000
```

### Cloud deployment (AWS / Google Cloud)
Once built, the same image can be pushed to a container registry and deployed to a managed container service:
- **AWS:** push to ECR (`aws ecr ...`, `docker push`), then run on ECS/Fargate or App Runner, mapping port 5000.
- **Google Cloud:** push to Artifact Registry, then deploy with `gcloud run deploy` (Cloud Run), which handles scaling and HTTPS automatically.

Both paths reuse the exact same Dockerfile and image — only the push/deploy commands differ.

## 6. Verification (Actually Run, Not Simulated)

The Flask app was started locally in this environment (`python app/app.py`) and all 5 endpoint tests in `test_api.py` were executed against the live server — not mocked. Full output is saved in `docs/api_test_output.txt`:

- `GET /health` → `200 {"status": "ok"}`
- `GET /info` → `200`, correct metadata returned
- `POST /predict` (single record) → `200`, valid prediction returned
- `POST /predict` (batch of 2) → `200`, 2 predictions returned in order
- `POST /predict` (missing fields) → `400`, correct validation error with field-level detail

## 7. Important Limitation — Please Read

**The Docker image itself was not built or run in this environment**, because no Docker daemon is available in this sandbox (`docker: not found`). To be transparent about exactly what was and wasn't verified:

- ✅ **Verified:** the model trains and serializes correctly, the Flask API starts, and all 5 endpoint tests pass against the real running Flask process (see Section 6 and `docs/api_test_output.txt`).
- ❌ **Not verified here:** that the `Dockerfile` builds successfully and that the containerized app behaves identically to the host-run version. The Dockerfile follows standard, well-tested patterns (slim Python base image, dependency layer caching, explicit port exposure), but it has not been built or run inside a container as part of this submission.

**Recommended next step before final submission:** run `docker build -t titanic-predictor .` and `docker run -p 5000:5000 titanic-predictor` on a machine with Docker installed, then re-run `python test_api.py` against it, to confirm the containerized version passes the same 5 tests the host version did.

## 8. Files in This Repository

| File | Purpose |
|---|---|
| `model/train_model.py` | Trains and serializes the final model |
| `model/model.pkl` | Serialized trained model |
| `model/model_metadata.json` | Model type, hyperparameters, feature list, test metrics |
| `app/app.py` | Flask API serving the model |
| `Dockerfile` | Container build definition |
| `requirements.txt` | Python dependencies |
| `test_api.py` | Endpoint smoke tests |
| `docs/api_test_output.txt` | Real output from running the tests against the live local server |
